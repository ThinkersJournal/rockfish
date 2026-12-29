// SPDX-License-Identifier: MIT OR Apache-2.0
//! Typed GEMM over `hipblasLtMatmul`.
//!
//! Matrices are column-major: element `(i, j)` of a matrix with leading
//! dimension `ld` is at `i + j * ld`. `C = alpha * op(A) * op(B) + beta * C`
//! with `op(A)` m by k, `op(B)` k by n and `C` m by n. Layout descriptors take
//! each matrix's shape **as stored** (as AMD's test client passes them). `f16`
//! and `bf16` compute in `f32`, and `alpha`/`beta` are `f32` for them. The
//! algorithm is searched for on every call.

use std::ffi::c_void;
use std::mem::size_of;

use rockfish_hip::{DeviceBuffer, DeviceRepr};
use rockfish_hipblaslt_sys::*;

use crate::error::{Error, Result, check};
use crate::handle::Handle;
use crate::hipblaslt;

/// Whether a matrix is used as stored or transposed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    /// Use the matrix as stored.
    None,
    /// Use its transpose.
    Transpose,
}

impl Op {
    fn raw(self) -> hipblasOperation_t {
        match self {
            Op::None => hipblasOperation_t_HIPBLAS_OP_N,
            Op::Transpose => hipblasOperation_t_HIPBLAS_OP_T,
        }
    }
}

mod sealed {
    pub trait Sealed {}
}

/// An element type GEMM is wired for: `f32`, `f64`, and with feature `half`
/// `half::f16` and `half::bf16`. Sealed.
pub trait GemmElement: DeviceRepr + sealed::Sealed {
    /// The type of `alpha` and `beta`: `f64` for `f64`, else `f32`.
    type Scalar: Copy;
    #[doc(hidden)]
    const DATATYPE: hipDataType;
    #[doc(hidden)]
    const SCALE: hipDataType;
    #[doc(hidden)]
    const COMPUTE: hipblasComputeType_t;
}

macro_rules! element {
    ($t:ty, $scalar:ty, $data:expr, $scale:expr, $compute:expr) => {
        impl sealed::Sealed for $t {}
        impl GemmElement for $t {
            type Scalar = $scalar;
            const DATATYPE: hipDataType = $data;
            const SCALE: hipDataType = $scale;
            const COMPUTE: hipblasComputeType_t = $compute;
        }
    };
}

element!(
    f32,
    f32,
    hipDataType_HIP_R_32F,
    hipDataType_HIP_R_32F,
    hipblasComputeType_t_HIPBLAS_COMPUTE_32F
);
element!(
    f64,
    f64,
    hipDataType_HIP_R_64F,
    hipDataType_HIP_R_64F,
    hipblasComputeType_t_HIPBLAS_COMPUTE_64F
);
#[cfg(feature = "half")]
element!(
    half::f16,
    f32,
    hipDataType_HIP_R_16F,
    hipDataType_HIP_R_32F,
    hipblasComputeType_t_HIPBLAS_COMPUTE_32F
);
#[cfg(feature = "half")]
element!(
    half::bf16,
    f32,
    hipDataType_HIP_R_16BF,
    hipDataType_HIP_R_32F,
    hipblasComputeType_t_HIPBLAS_COMPUTE_32F
);

/// One operand as stored: shape, leading dimension and elements spanned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Operand {
    pub rows: u64,
    pub cols: u64,
    pub ld: i64,
    pub len: usize,
}

fn operand(rows: usize, cols: usize, ld: usize, small_ld: &'static str) -> Result<Operand> {
    if ld < rows.max(1) {
        return Err(Error::Misuse(small_ld));
    }
    let len = if rows == 0 || cols == 0 {
        0
    } else {
        (cols - 1)
            .checked_mul(ld)
            .and_then(|v| v.checked_add(rows))
            .ok_or(Error::Misuse("matrix size overflows"))?
    };
    Ok(Operand {
        rows: rows as u64,
        cols: cols as u64,
        ld: long(ld, "a leading dimension does not fit in 63 bits")?,
        len,
    })
}

/// Check the shapes of one GEMM and work out A, B and C as stored.
#[allow(clippy::too_many_arguments, reason = "mirrors the GEMM argument list")]
pub(crate) fn plan(
    op_a: Op,
    op_b: Op,
    m: usize,
    n: usize,
    k: usize,
    lda: usize,
    ldb: usize,
    ldc: usize,
) -> Result<[Operand; 3]> {
    let (a_rows, a_cols) = if op_a == Op::None { (m, k) } else { (k, m) };
    let (b_rows, b_cols) = if op_b == Op::None { (k, n) } else { (n, k) };
    Ok([
        operand(
            a_rows,
            a_cols,
            lda,
            "lda is smaller than the rows of A as stored",
        )?,
        operand(
            b_rows,
            b_cols,
            ldb,
            "ldb is smaller than the rows of B as stored",
        )?,
        operand(m, n, ldc, "ldc is smaller than m")?,
    ])
}

/// Elements `batch` matrices spanning `single` each, `stride` apart, need.
fn batched_len(single: usize, stride: usize, batch: usize) -> Result<usize> {
    if batch == 0 || single == 0 {
        return Ok(0);
    }
    (batch - 1)
        .checked_mul(stride)
        .and_then(|v| v.checked_add(single))
        .ok_or(Error::Misuse("batch size overflows"))
}

fn long(v: usize, what: &'static str) -> Result<i64> {
    i64::try_from(v).map_err(|_| Error::Misuse(what))
}

fn need(have: usize, len: usize, what: &'static str) -> Result<()> {
    if have < len {
        Err(Error::Misuse(what))
    } else {
        Ok(())
    }
}

/// With something to compute, `k = 0` would mean `C = beta * C`. What hipBLASLt
/// does with a zero dimension is unverified, so it is refused.
fn refuse_zero_k(k: usize, c_len: usize) -> Result<()> {
    if k == 0 && c_len != 0 {
        return Err(Error::Misuse("k is zero; scale C directly instead"));
    }
    Ok(())
}

/// The checks of one GEMM, given the lengths of the A, B and C buffers.
fn check_single(operands: [Operand; 3], k: usize, have: [usize; 3]) -> Result<()> {
    need(
        have[0],
        operands[0].len,
        "buffer A is too short for m, k and lda",
    )?;
    need(
        have[1],
        operands[1].len,
        "buffer B is too short for k, n and ldb",
    )?;
    need(
        have[2],
        operands[2].len,
        "buffer C is too short for m, n and ldc",
    )?;
    refuse_zero_k(k, operands[2].len)
}

/// The checks of a strided batch: the batch count and strides as hipBLASLt
/// takes them.
fn check_batched(
    operands: [Operand; 3],
    k: usize,
    have: [usize; 3],
    strides: [usize; 3],
    batch: usize,
) -> Result<(i32, [i64; 3])> {
    if batch > 1 && strides[2] < operands[2].len {
        return Err(Error::Misuse("stride of C is smaller than one C matrix"));
    }
    let short = [
        "buffer A is too short for the batch",
        "buffer B is too short for the batch",
        "buffer C is too short for the batch",
    ];
    for i in 0..3 {
        need(
            have[i],
            batched_len(operands[i].len, strides[i], batch)?,
            short[i],
        )?;
    }
    if batch != 0 {
        refuse_zero_k(k, operands[2].len)?;
    }
    Ok((
        i32::try_from(batch).map_err(|_| Error::Misuse("batch does not fit in 31 bits"))?,
        [
            long(strides[0], "stride of A does not fit in 63 bits")?,
            long(strides[1], "stride of B does not fit in 63 bits")?,
            long(strides[2], "stride of C does not fit in 63 bits")?,
        ],
    ))
}

/// Refuse an algorithm that wants more workspace than the caller allows.
fn within_limit(needed: usize, limit: usize) -> Result<()> {
    if needed > limit {
        return Err(Error::WorkspaceLimit { needed, limit });
    }
    Ok(())
}

/// A hipBLASLt descriptor, destroyed when dropped.
struct Owned<P: Copy> {
    raw: P,
    destroy: unsafe extern "C" fn(P) -> hipblasStatus_t,
}

impl<P: Copy> Drop for Owned<P> {
    fn drop(&mut self) {
        // SAFETY: `raw` came from the matching create call and is destroyed once.
        let _ = unsafe { (self.destroy)(self.raw) };
    }
}

fn layout(
    api: &HipblasltApi,
    data: hipDataType,
    o: Operand,
    batch: Option<(i32, i64)>,
) -> Result<Owned<hipblasLtMatrixLayout_t>> {
    let create = api.hipblasLtMatrixLayoutCreate()?;
    let destroy = api.hipblasLtMatrixLayoutDestroy()?;
    let mut raw = std::ptr::null_mut();
    // SAFETY: `raw` is a valid out-pointer.
    check("hipblasLtMatrixLayoutCreate", unsafe {
        create(&mut raw, data, o.rows, o.cols, o.ld)
    })?;
    let owned = Owned { raw, destroy };
    if let Some((count, stride)) = batch {
        let set = api.hipblasLtMatrixLayoutSetAttribute()?;
        // The header types the batch count `int32_t` and the stride `int64_t`.
        for (attr, value, size) in [
            (
                hipblasLtMatrixLayoutAttribute_t_HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                std::ptr::from_ref(&count).cast::<c_void>(),
                size_of::<i32>(),
            ),
            (
                hipblasLtMatrixLayoutAttribute_t_HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                std::ptr::from_ref(&stride).cast::<c_void>(),
                size_of::<i64>(),
            ),
        ] {
            // SAFETY: the layout is live and `value` is readable for the size given.
            check("hipblasLtMatrixLayoutSetAttribute", unsafe {
                set(owned.raw, attr, value, size)
            })?;
        }
    }
    Ok(owned)
}

fn desc<T: GemmElement>(
    api: &HipblasltApi,
    op_a: Op,
    op_b: Op,
) -> Result<Owned<hipblasLtMatmulDesc_t>> {
    let create = api.hipblasLtMatmulDescCreate()?;
    let destroy = api.hipblasLtMatmulDescDestroy()?;
    let set = api.hipblasLtMatmulDescSetAttribute()?;
    let mut raw = std::ptr::null_mut();
    // SAFETY: `raw` is a valid out-pointer.
    check("hipblasLtMatmulDescCreate", unsafe {
        create(&mut raw, T::COMPUTE, T::SCALE)
    })?;
    let owned = Owned { raw, destroy };
    for (attr, value) in [
        (
            hipblasLtMatmulDescAttributes_t_HIPBLASLT_MATMUL_DESC_TRANSA,
            op_a.raw(),
        ),
        (
            hipblasLtMatmulDescAttributes_t_HIPBLASLT_MATMUL_DESC_TRANSB,
            op_b.raw(),
        ),
    ] {
        // SAFETY: the descriptor is live and `value` is readable for the size given.
        check("hipblasLtMatmulDescSetAttribute", unsafe {
            set(
                owned.raw,
                attr,
                std::ptr::from_ref(&value).cast(),
                size_of::<hipblasOperation_t>(),
            )
        })?;
    }
    Ok(owned)
}

fn preference(
    api: &HipblasltApi,
    max_workspace: usize,
) -> Result<Owned<hipblasLtMatmulPreference_t>> {
    let create = api.hipblasLtMatmulPreferenceCreate()?;
    let destroy = api.hipblasLtMatmulPreferenceDestroy()?;
    let set = api.hipblasLtMatmulPreferenceSetAttribute()?;
    let mut raw = std::ptr::null_mut();
    // SAFETY: `raw` is a valid out-pointer.
    check("hipblasLtMatmulPreferenceCreate", unsafe {
        create(&mut raw)
    })?;
    let owned = Owned { raw, destroy };
    // SAFETY: the preference is live and the value is readable for the size given.
    check("hipblasLtMatmulPreferenceSetAttribute", unsafe {
        set(
            owned.raw,
            hipblasLtMatmulPreferenceAttributes_t_HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
            std::ptr::from_ref(&max_workspace).cast(),
            size_of::<usize>(),
        )
    })?;
    Ok(owned)
}

/// The arguments of one call, after the safe layer's checks.
struct Call {
    ops: (Op, Op),
    operands: [Operand; 3],
    /// Batch count and the strides of A, B and C.
    batch: Option<(i32, [i64; 3])>,
}

impl Handle<'_> {
    fn same_device<T: DeviceRepr>(&self, buf: &DeviceBuffer<T>) -> Result<()> {
        if buf.device() == self.device {
            Ok(())
        } else {
            Err(Error::Misuse(
                "buffer is on a different device than the handle",
            ))
        }
    }

    /// `C = alpha * op(A) * op(B) + beta * C`, queued on the handle's stream.
    ///
    /// `op(A)` is `m` by `k`, `op(B)` is `k` by `n`, `C` is `m` by `n`, all
    /// column-major with leading dimensions `lda`, `ldb`, `ldc`. The buffers
    /// must be on the handle's device and long enough for their matrix. An empty
    /// `C` does nothing. Returns before the work finishes; see
    /// [`Handle::synchronize`]. `k = 0` with a non-empty `C` is refused.
    ///
    /// Until then the queued work reads `a` and `b` and writes `c`. Dropping
    /// one is safe (`hipFree` waits for the device), but using it from another
    /// stream, or through another handle, is not ordered after this call:
    /// synchronize first.
    ///
    /// UNVERIFIED: no GEMM has run on any machine.
    #[allow(clippy::too_many_arguments, reason = "mirrors the GEMM argument list")]
    pub fn gemm<T: GemmElement>(
        &mut self,
        op_a: Op,
        op_b: Op,
        m: usize,
        n: usize,
        k: usize,
        alpha: T::Scalar,
        a: &DeviceBuffer<T>,
        lda: usize,
        b: &DeviceBuffer<T>,
        ldb: usize,
        beta: T::Scalar,
        c: &mut DeviceBuffer<T>,
        ldc: usize,
    ) -> Result<()> {
        let operands = plan(op_a, op_b, m, n, k, lda, ldb, ldc)?;
        check_single(operands, k, [a.len(), b.len(), c.len()])?;
        let call = Call {
            ops: (op_a, op_b),
            operands,
            batch: None,
        };
        self.matmul(call, alpha, a, b, beta, c)
    }

    /// `batch` GEMMs in one call: matrix `i` of each operand starts
    /// `i * stride` elements after matrix 0. Strides may be 0 for `A` and `B`
    /// (one matrix broadcast over the batch); the stride of `C` must be at least
    /// the span of one `C` matrix, so results do not overlap. Otherwise as
    /// [`Handle::gemm`].
    ///
    /// UNVERIFIED: no GEMM has run on any machine.
    #[allow(clippy::too_many_arguments, reason = "mirrors the GEMM argument list")]
    pub fn gemm_strided_batched<T: GemmElement>(
        &mut self,
        op_a: Op,
        op_b: Op,
        m: usize,
        n: usize,
        k: usize,
        alpha: T::Scalar,
        a: &DeviceBuffer<T>,
        lda: usize,
        stride_a: usize,
        b: &DeviceBuffer<T>,
        ldb: usize,
        stride_b: usize,
        beta: T::Scalar,
        c: &mut DeviceBuffer<T>,
        ldc: usize,
        stride_c: usize,
        batch: usize,
    ) -> Result<()> {
        let operands = plan(op_a, op_b, m, n, k, lda, ldb, ldc)?;
        let batched = check_batched(
            operands,
            k,
            [a.len(), b.len(), c.len()],
            [stride_a, stride_b, stride_c],
            batch,
        )?;
        let call = Call {
            ops: (op_a, op_b),
            operands,
            batch: Some(batched),
        };
        self.matmul(call, alpha, a, b, beta, c)
    }

    fn matmul<T: GemmElement>(
        &mut self,
        call: Call,
        alpha: T::Scalar,
        a: &DeviceBuffer<T>,
        b: &DeviceBuffer<T>,
        beta: T::Scalar,
        c: &mut DeviceBuffer<T>,
    ) -> Result<()> {
        self.same_device(a)?;
        self.same_device(b)?;
        self.same_device(c)?;
        if call.operands[2].len == 0 || call.batch.is_some_and(|(count, _)| count == 0) {
            return Ok(());
        }
        self.device.set_current()?;
        let api = hipblaslt()?;
        let [oa, ob, oc] = call.operands;
        let batch = |i: usize| call.batch.map(|(count, strides)| (count, strides[i]));
        let la = layout(api, T::DATATYPE, oa, batch(0))?;
        let lb = layout(api, T::DATATYPE, ob, batch(1))?;
        // C is updated in place, so one layout describes both C and D.
        let lc = layout(api, T::DATATYPE, oc, batch(2))?;
        let md = desc::<T>(api, call.ops.0, call.ops.1)?;
        let pref = preference(api, self.max_workspace)?;

        let heuristic = api.hipblasLtMatmulAlgoGetHeuristic()?;
        // SAFETY: an all-zero result is a valid value of this plain C struct.
        let mut found: hipblasLtMatmulHeuristicResult_t = unsafe { std::mem::zeroed() };
        let mut count = 0;
        // SAFETY: every descriptor is live, and `found` holds the one result asked for.
        check("hipblasLtMatmulAlgoGetHeuristic", unsafe {
            heuristic(
                self.raw, md.raw, la.raw, lb.raw, lc.raw, lc.raw, pref.raw, 1, &mut found,
                &mut count,
            )
        })?;
        if count < 1 {
            return Err(Error::NoAlgorithm);
        }
        check("hipblasLtMatmulAlgoGetHeuristic", found.state)?;
        within_limit(found.workspaceSize, self.max_workspace)?;

        let (workspace, workspace_len) = self.workspace(found.workspaceSize)?;
        let f = api.hipblasLtMatmul()?;
        let c_ptr = c.as_raw_ptr();
        // SAFETY: the handle and descriptors are live; the buffers are live device
        // allocations on the handle's device, checked by the caller to hold every
        // element the call touches; `alpha`/`beta` are host scalars of the type
        // `T::SCALE` names; the workspace is owned by the handle, which outlives
        // the queued work. C is input and output, with the same layout.
        check("hipblasLtMatmul", unsafe {
            f(
                self.raw,
                md.raw,
                std::ptr::from_ref(&alpha).cast::<c_void>(),
                a.as_raw_ptr().cast_const(),
                la.raw,
                b.as_raw_ptr().cast_const(),
                lb.raw,
                std::ptr::from_ref(&beta).cast::<c_void>(),
                c_ptr.cast_const(),
                lc.raw,
                c_ptr,
                lc.raw,
                &found.algo,
                workspace,
                workspace_len,
                self.stream,
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn misuse<T: std::fmt::Debug>(r: Result<T>) -> &'static str {
        match r {
            Err(Error::Misuse(m)) => m,
            other => panic!("expected Misuse, got {other:?}"),
        }
    }

    #[test]
    fn plan_gives_each_operand_its_stored_shape() {
        let shapes = |p: [Operand; 3]| p.map(|o| (o.rows, o.cols, o.len));
        let p = plan(Op::None, Op::None, 3, 5, 4, 3, 4, 3).unwrap();
        assert_eq!(shapes(p), [(3, 4, 12), (4, 5, 20), (3, 5, 15)]);
        // op(A) = A^T is 3x4, so A is stored 4x3.
        let p = plan(Op::Transpose, Op::Transpose, 3, 5, 4, 4, 5, 3).unwrap();
        assert_eq!(shapes(p), [(4, 3, 12), (5, 4, 20), (3, 5, 15)]);
    }

    #[test]
    fn plan_rejects_a_small_leading_dimension() {
        let m = misuse(plan(Op::None, Op::None, 3, 5, 4, 2, 4, 3));
        assert!(m.contains("lda"), "{m}");
        let m = misuse(plan(Op::None, Op::None, 3, 5, 4, 3, 3, 3));
        assert!(m.contains("ldb"), "{m}");
        let m = misuse(plan(Op::None, Op::None, 3, 5, 4, 3, 4, 2));
        assert!(m.contains("ldc"), "{m}");
        // Control: the same call with the leading dimensions fixed passes.
        assert!(plan(Op::None, Op::None, 3, 5, 4, 3, 4, 3).is_ok());
    }

    #[test]
    fn sizes_that_overflow_are_reported_not_wrapped() {
        assert!(operand(2, usize::MAX, 2, "x").is_err());
        assert!(batched_len(12, usize::MAX, 3).is_err());
        assert_eq!(batched_len(12, 20, 3).unwrap(), 52);
        assert_eq!(batched_len(12, 0, 8).unwrap(), 12);
    }

    #[test]
    fn element_tables_match_the_header_values() {
        assert_eq!(<f32 as GemmElement>::DATATYPE, 0);
        assert_eq!(<f32 as GemmElement>::COMPUTE, 2);
        assert_eq!(<f64 as GemmElement>::DATATYPE, 1);
        assert_eq!(<f64 as GemmElement>::COMPUTE, 7);
        assert_eq!(Op::None.raw(), 111);
        assert_eq!(Op::Transpose.raw(), 112);
    }

    #[cfg(feature = "half")]
    #[test]
    fn half_types_compute_and_scale_in_f32() {
        assert_eq!(<half::f16 as GemmElement>::DATATYPE, 2);
        assert_eq!(<half::bf16 as GemmElement>::DATATYPE, 14);
        assert_eq!(<half::f16 as GemmElement>::SCALE, 0);
        assert_eq!(<half::bf16 as GemmElement>::COMPUTE, 2);
    }

    #[test]
    fn a_buffer_short_by_one_is_refused() {
        let p = plan(Op::None, Op::None, 2, 2, 2, 2, 2, 2).unwrap();
        // Control: exact lengths pass.
        assert!(check_single(p, 2, [4, 4, 4]).is_ok());
        for (i, name) in ["buffer A", "buffer B", "buffer C"].iter().enumerate() {
            let mut have = [4, 4, 4];
            have[i] = 3;
            let m = misuse(check_single(p, 2, have));
            assert!(m.contains(name), "{m}");
            // Two matrices 4 apart span 8.
            let mut have = [8, 8, 8];
            assert!(check_batched(p, 2, have, [4; 3], 2).is_ok());
            have[i] = 7;
            let m = misuse(check_batched(p, 2, have, [4; 3], 2));
            assert!(m.contains(name), "{m}");
        }
    }

    #[test]
    fn batch_stride_count_and_k_are_checked() {
        let p = plan(Op::None, Op::None, 2, 2, 2, 2, 2, 2).unwrap();
        let big = [usize::MAX; 3];
        let m = misuse(check_batched(p, 2, big, [0, 0, 3], 2));
        assert!(m.contains("stride of C"), "{m}");
        // A and B may be broadcast; an empty batch is allowed.
        assert_eq!(
            check_batched(p, 2, big, [0, 0, 4], 2).unwrap(),
            (2, [0, 0, 4])
        );
        assert!(check_batched(p, 2, [0; 3], [4; 3], 0).is_ok());
        let over = i32::MAX as usize + 1;
        let m = misuse(check_batched(p, 2, big, [0, 0, 4], over));
        assert!(m.contains("31 bits"), "{m}");
        let zero = plan(Op::None, Op::None, 2, 2, 0, 2, 1, 2).unwrap();
        assert!(misuse(check_single(zero, 0, [0, 0, 4])).contains("k is zero"));
        assert!(misuse(check_batched(zero, 0, [0, 0, 8], [0, 0, 4], 2)).contains("k is zero"));
        // Nothing to compute: `k = 0` is then harmless.
        let empty = plan(Op::None, Op::None, 0, 2, 0, 1, 1, 1).unwrap();
        assert!(check_single(empty, 0, [0; 3]).is_ok());
    }

    #[test]
    fn workspace_above_the_limit_is_refused() {
        assert!(within_limit(64, 64).is_ok());
        assert!(matches!(
            within_limit(65, 64),
            Err(Error::WorkspaceLimit {
                needed: 65,
                limit: 64
            })
        ));
    }
}
