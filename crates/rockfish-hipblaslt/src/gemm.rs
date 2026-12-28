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

fn need<T: DeviceRepr>(buf: &DeviceBuffer<T>, len: usize, what: &'static str) -> Result<()> {
    if buf.len() < len {
        Err(Error::Misuse(what))
    } else {
        Ok(())
    }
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
    batch: Option<(i64, i64)>,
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
        for (attr, value) in [
            (
                hipblasLtMatrixLayoutAttribute_t_HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                count,
            ),
            (
                hipblasLtMatrixLayoutAttribute_t_HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                stride,
            ),
        ] {
            // SAFETY: the layout is live and `value` is readable for the size given.
            check("hipblasLtMatrixLayoutSetAttribute", unsafe {
                set(
                    owned.raw,
                    attr,
                    std::ptr::from_ref(&value).cast(),
                    size_of::<i64>(),
                )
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
    batch: Option<(i64, [i64; 3])>,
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
    /// [`Handle::synchronize`].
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
        need(a, operands[0].len, "buffer A is too short for m, k and lda")?;
        need(b, operands[1].len, "buffer B is too short for k, n and ldb")?;
        need(c, operands[2].len, "buffer C is too short for m, n and ldc")?;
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
        if batch > 1 && stride_c < operands[2].len {
            return Err(Error::Misuse("stride of C is smaller than one C matrix"));
        }
        need(
            a,
            batched_len(operands[0].len, stride_a, batch)?,
            "buffer A is too short for the batch",
        )?;
        need(
            b,
            batched_len(operands[1].len, stride_b, batch)?,
            "buffer B is too short for the batch",
        )?;
        need(
            c,
            batched_len(operands[2].len, stride_c, batch)?,
            "buffer C is too short for the batch",
        )?;
        let strides = [
            long(stride_a, "stride of A does not fit in 63 bits")?,
            long(stride_b, "stride of B does not fit in 63 bits")?,
            long(stride_c, "stride of C does not fit in 63 bits")?,
        ];
        let count = long(batch, "batch does not fit in 63 bits")?;
        let call = Call {
            ops: (op_a, op_b),
            operands,
            batch: Some((count, strides)),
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
            return Err(Error::Misuse(
                "hipBLASLt offered no algorithm for this shape",
            ));
        }
        check("hipblasLtMatmulAlgoGetHeuristic", found.state)?;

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

    // The guards need `DeviceBuffer`s, so these run only with a HIP device and say
    // so otherwise. The handle is NULL: a short-by-one call must be refused with
    // the safe layer's own `Misuse`, and the unshortened control must not be.
    fn gpu() -> Option<rockfish_hip::Device> {
        match rockfish_hip::device_count() {
            Ok(n) if n > 0 => Some(rockfish_hip::Device::get(0).expect("device 0")),
            _ => {
                eprintln!("no HIP device on this machine: GPU assertions not exercised");
                None
            }
        }
    }

    #[test]
    fn a_buffer_short_by_one_is_refused_before_hipblaslt() {
        let Some(d) = gpu() else { return };
        let buf = |len| DeviceBuffer::<f32>::alloc(d, len).expect("alloc");
        let mut h = Handle::null_for_test(d);
        let (a, b, mut c, short) = (buf(4), buf(4), buf(4), buf(3));
        let mut short_c = buf(3);
        let n = Op::None;
        let control = h.gemm(n, n, 2, 2, 2, 1.0, &a, 2, &b, 2, 0.0, &mut c, 2);
        assert!(!matches!(control, Err(Error::Misuse(_))), "{control:?}");
        let m = misuse(h.gemm(n, n, 2, 2, 2, 1.0, &short, 2, &b, 2, 0.0, &mut c, 2));
        assert!(m.contains("buffer A"), "{m}");
        let m = misuse(h.gemm(n, n, 2, 2, 2, 1.0, &a, 2, &short, 2, 0.0, &mut c, 2));
        assert!(m.contains("buffer B"), "{m}");
        let m = misuse(h.gemm(n, n, 2, 2, 2, 1.0, &a, 2, &b, 2, 0.0, &mut short_c, 2));
        assert!(m.contains("buffer C"), "{m}");
        let m = misuse(
            h.gemm_strided_batched(n, n, 2, 2, 2, 1.0, &a, 2, 0, &b, 2, 0, 0.0, &mut c, 2, 3, 2),
        );
        assert!(m.contains("stride of C"), "{m}");
    }
}
