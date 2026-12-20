// SPDX-License-Identifier: MIT OR Apache-2.0
//! The HIP C++ [`unpopped::backend::Backend`]: the emit side (IR -> HIP source text) of
//! Rockfish's HIP C++ ownership (see `docs/DESIGN-R7.md`).
//!
//! **Text only.** [`Hip`] produces source; nothing here has been through a HIP compiler
//! (`hipcc`, hipRTC) and nothing was run on a GPU. Every spelling below is a claim about what
//! a HIP compiler accepts and what it computes, labelled UNVERIFIED until the rig compiles the
//! golden kernels (a rig row in `docs/DESIGN-R7.md` section 6). The emitted text deliberately
//! carries no status comment: a claim written into an artifact is invalidated by verifying it.
//!
//! # Scope (R7b, R7c, vectorized; f32, f64, f16, bf16; scalar integer)
//!
//! Integer compute (`i32`, `i64`, `u32`, `u64`) is the scalar elementwise cell only, and the
//! backend declares `Backend::total_integer_ops`: `Div`, `Shl`, `Shr` and `ConstInt` follow Unpopped's
//! total rule (`docs/int-div-shift-semantics.md`). Integer comparisons (1 or 0 in the compute
//! type) and `Select` (condition `!= 0`) are spelled too, so integer `Rem`, that document's
//! `Select(b == 0, 0, a - (a / b) * b)` over the total `Div`, composes from them; there is no native `Rem` op.
//!
//! Four shapes (the first two are the same elementwise cell at two schedules; the vectorized one
//! is `float2` / `float4`, widths 2 and 4), each one output, `f32` or `f64`, on a `rocm:` target: the scalar contiguous elementwise
//! cell ([`Schedule::Scalar`]), the sequential last-axis reduction ([`Schedule::Reduction`]) and
//! the serial prefix scan ([`Schedule::Scan`] with `block: false`). Everything else is a typed
//! [`LowerError`], never source: the rule from `Backend::lower` is *refuse rather than
//! approximate*.
//!
//! # Every spelling is stated here
//!
//! The emitter does not call `unpopped::cfamily`'s shared spellers and does not rewrite CUDA
//! output. Each operation this crate spells appears below as a literal match arm; an operation
//! with no arm is declined (see `unary` and `binary`). The set is exactly the inverse of the
//! call names `rockfish-hip-parse` lifts, which is what makes the round-trip tests meaningful.
//!
//! # Wavefront size
//!
//! `KernelPlan` carries no subgroup / wavefront size (read in Unpopped 0.38.4: the only
//! `warp` mentions in `plan.rs` are doc comments on the scan and reduce schedules), and the
//! plan will not gain one: plans stay target-neutral and the emitter owns the width. The three
//! shapes above use none (no cross-lane step). A block-parallel reduction or scan must take the
//! width from the target or from the device-side `warpSize`, never assume 32.

mod kernel;
#[cfg(feature = "hiprtc")]
mod rtc;
mod tile;
#[cfg(feature = "hiprtc")]
pub use rtc::{HipRtcCompiler, HipRtcTargetError};

use unpopped::backend::{
    Backend, Decline, DeclinedOp, DtypeSupport, GeneratedKernel, LowerError, Lowering, Spelling,
    lower_dag,
};
use unpopped::exec::Scope;
use unpopped::ir::{
    Access, ArithOp, BaseOffset, BinaryOp, DagNode, ExprDag, OobPolicy, ReduceOp, ScalarExpr,
    UnaryOp, WriteIndex,
};
use unpopped::kernel::{Block, CollectiveKind, KernelFn, Place, Stmt};
use unpopped::plan::{KernelPlan, ReduceAxisClass, Schedule};
use unpopped_vocab::{Contiguity, ElementKind, TargetId};

/// The HIP C++ backend. Lowers a [`KernelPlan`] to HIP kernel source text.
#[derive(Copy, Clone, Debug, Default)]
pub struct Hip;

/// The `TargetId` namespace this backend serves. `rocm:gfx942` is the spelling Unpopped's own
/// derivation vectors use for an AMD target.
const NAMESPACE: &str = "rocm";

impl Backend for Hip {
    fn name(&self) -> &str {
        "hip"
    }

    fn provider(&self) -> &str {
        "rockfish"
    }

    /// `f32`, `f64`, `f16`, `bf16`, `i32`, `i64`, `u32` and `u64` on a `rocm:` target are the
    /// `Supported` answers. The halves are stored as `unsigned short` and computed at `float`
    /// through Unpopped's software codec (see `emit_narrow`), on the scalar and 2/4-wide
    /// vectorized elementwise cells only.
    /// The integer four are the dtypes Unpopped's total integer rule defines (see
    /// [`Backend::total_integer_ops`] below), and only the scalar elementwise cell spells them.
    ///
    /// `float` is a type of the language, so this is a statement about the emitter's scope and
    /// not about any one gfx part's instruction set. Every other dtype answers `Unsupported`
    /// (the safe answer when unsure, per `Backend::supports_dtype`) until its HIP type name,
    /// header and per-architecture availability are read from AMD's headers or measured (the
    /// halves need none: they use the software codec, not `__half`). A target
    /// outside the `rocm:` namespace is `Unsupported` too: this text could never compile there.
    fn supports_dtype(&self, dtype: ElementKind, target: TargetId) -> DtypeSupport {
        if target.namespace() != NAMESPACE {
            return DtypeSupport::Unsupported;
        }
        match dtype {
            ElementKind::F32
            | ElementKind::F64
            | ElementKind::I32
            | ElementKind::I64
            | ElementKind::U32
            | ElementKind::U64
            | ElementKind::F16
            | ElementKind::Bf16 => DtypeSupport::Supported,
            _ => DtypeSupport::Unsupported,
        }
    }

    /// This backend spells integer `Div`, `Shl` and `Shr`, and a `ConstInt` at an integer compute
    /// dtype, by the total rule of Unpopped's `docs/int-div-shift-semantics.md`: `a / 0 = a`,
    /// signed `MIN / -1 = MIN`, the shift count taken modulo the width (31 or 63), `<<` through
    /// the unsigned type. Each is a small `__device__` helper emitted into the kernel (see
    /// `Fp::helpers`); the guard sits in a conditional, so the division is not evaluated when
    /// the guard fails. Text only: no HIP compiler has seen it (rig row).
    fn total_integer_ops(&self) -> bool {
        true
    }

    /// Kernel-layer kernels: slice S1 lowers the skeleton subset (see `kernel.rs`), and every other
    /// kernel is `UnsupportedKernel` by name. A kernel
    /// that contains an NVIDIA-only statement on the declined list is refused **by
    /// name**, so the reason is the declined list, not a missing feature. Those statements are
    /// never lowered to a hardware operation on AMD hardware (CireSnave's rulings of 2026-11-16).
    fn lower_kernel(&self, kernel: &KernelFn) -> Result<GeneratedKernel, LowerError> {
        lower_kernel_impl(kernel, None, None)
    }

    fn lower(&self, plan: &KernelPlan<'_>) -> Result<GeneratedKernel, LowerError> {
        if !self
            .supports_dtype(plan.dtype, plan.key.target)
            .is_supported()
        {
            return Err(LowerError::UnsupportedDtype {
                dtype: plan.dtype,
                detail: format!(
                    "hip backend: only f32, f64, f16, bf16, i32, i64, u32 and u64 on a `{NAMESPACE}:` target are \
                     spelled (target `{}`); see `Hip::supports_dtype`",
                    plan.key.target
                ),
            });
        }
        if plan.out_dtype != plan.dtype {
            return Err(shape(format!(
                "hip backend: output dtype {:?} differs from compute dtype {:?}",
                plan.out_dtype, plan.dtype
            )));
        }
        check_plan_shape(plan)?;
        if matches!(plan.dtype, ElementKind::F16 | ElementKind::Bf16) {
            return emit_narrow(plan);
        }
        let Some(fp) = Fp::of(plan.dtype) else {
            return Err(LowerError::UnsupportedDtype {
                dtype: plan.dtype,
                detail: "hip backend: no C type spelled for this dtype".to_string(),
            });
        };
        if fp.is_int()
            && !matches!(
                plan.schedule,
                Schedule::Scalar
                    | Schedule::Strided
                    | Schedule::Reduction { .. }
                    | Schedule::Scan { .. }
                    | Schedule::Window { .. }
            )
        {
            return Err(LowerError::UnsupportedSchedule {
                detail: format!(
                    "hip backend: integer dtype {:?} is spelled on the scalar and strided \
                     elementwise, the sequential reduction and the serial scan schedules only, \
                     got {:?}",
                    plan.dtype, plan.schedule
                ),
            });
        }
        match plan.schedule {
            Schedule::Scalar => {
                require_elementwise(plan)?;
                emit_scalar(plan, fp)
            }
            Schedule::Vectorized { width } => {
                require_elementwise(plan)?;
                emit_vectorized(plan, width, fp)
            }
            Schedule::Reduction { op, class, .. } => emit_reduction(plan, op, class, fp),
            Schedule::Scan {
                op,
                axis,
                reverse,
                exclusive,
                block,
            } => emit_scan(plan, op, axis, reverse, exclusive, block, fp),
            Schedule::Window { .. } => emit_window(plan, fp, None),
            Schedule::Strided => emit_strided(plan, fp),
            other => Err(LowerError::UnsupportedSchedule {
                detail: format!(
                    "hip backend: the scalar and vectorized elementwise, sequential reduction and serial scan schedules only, got {other:?}"
                ),
            }),
        }
    }
}

/// The shared body of `Backend::lower_kernel` (`wave: None`, no target) and
/// [`Hip::lower_kernel_for`] (`wave: Some(n)`, a target whose wavefront is `n` lanes).
fn lower_kernel_impl(
    kernel: &KernelFn,
    wave: Option<u32>,
    arch: Option<&str>,
) -> Result<GeneratedKernel, LowerError> {
    if let Some((name, reason)) = first_declined(&kernel.body, wave.is_some()) {
        return Err(LowerError::UnsupportedKernel {
            detail: format!(
                "hip backend: kernel `{}` contains `{name}`, an NVIDIA-only statement declined on AMD hardware ({reason})",
                kernel.name
            ),
        });
    }
    if let Some((name, why)) = first_unlowered(&kernel.body) {
        return Err(LowerError::UnsupportedKernel {
            detail: format!(
                "hip backend: kernel `{}` contains `{name}`, which this emitter has no lowering for ({why}); the kernel is refused",
                kernel.name
            ),
        });
    }
    if let Some(depth) = kernel.max_depth {
        return Err(LowerError::UnsupportedKernel {
            detail: format!(
                "hip backend: kernel `{}` declares `max_depth` {depth} (bounded recursion), which this emitter has no lowering for (declined by name: HIP device code has no spelling decided for a self-calling function); the kernel is refused",
                kernel.name
            ),
        });
    }
    kernel::lower(kernel, wave, arch)
}

/// Targets whose wavefront size this emitter states, for the lifted subgroup collectives
/// (CireSnave board 506 "A", 2026-11-26: RDNA1-4 and CDNA1-5 lifted; GCN3 and Vega unread).
///
/// **Facts from AMD's HIP docs** (rocm.docs.amd.com, HIP 7.17.0, `reference/cpp_language_extensions`,
/// "warpSize"): "AMD devices return 64 for gfx9 and 32 for gfx10 and above. HIP doesn't support
/// warpSize of 64 on gfx10 and above." **From the emitter's own list, UNVERIFIED against a page
/// that maps ids to generations (that page was not read):** which `gfx9` ids are CDNA
/// (gfx908 CDNA1, gfx90a CDNA2, gfx940/941/942 CDNA3, gfx950 CDNA4) and which `gfx10`+ ids are
/// RDNA (gfx101x RDNA1, gfx103x RDNA2, gfx110x and gfx115x RDNA3/3.5, gfx120x RDNA4). Anything
/// else, including Vega (gfx900, gfx902, gfx904, gfx906, gfx909, gfx90c) and GCN3 (gfx8xx), is
/// refused by name.
fn wavefront_of(target: &TargetId) -> Result<u32, LowerError> {
    let refuse = |why: String| LowerError::UnsupportedKernel {
        detail: format!("hip backend: target `{target}`: {why}"),
    };
    if target.namespace() != NAMESPACE {
        return Err(refuse(format!("not a `{NAMESPACE}:` target")));
    }
    let text = target.to_string();
    let arch = text.rsplit(':').next().unwrap_or("");
    let arch = arch.split('+').next().unwrap_or(arch);
    match arch {
        "gfx908" | "gfx90a" | "gfx940" | "gfx941" | "gfx942" | "gfx950" => Ok(64),
        a if a.starts_with("gfx8")
            || matches!(
                a,
                "gfx900" | "gfx902" | "gfx904" | "gfx906" | "gfx909" | "gfx90c"
            ) =>
        {
            Err(refuse(
                "GCN3 and Vega are declined by name: unread targets (board 506 A)".to_string(),
            ))
        }
        "gfx1010" | "gfx1011" | "gfx1012" | "gfx1013" | "gfx1030" | "gfx1031" | "gfx1032"
        | "gfx1033" | "gfx1034" | "gfx1035" | "gfx1036" | "gfx1100" | "gfx1101" | "gfx1102"
        | "gfx1103" | "gfx1150" | "gfx1151" | "gfx1152" | "gfx1153" | "gfx1200" | "gfx1201" => {
            Ok(32)
        }
        other => Err(refuse(format!(
            "`{other}` is not a target whose wavefront this emitter states (declined by name)"
        ))),
    }
}

impl Hip {
    /// Lower a kernel-layer kernel for a stated target. Unlike `Backend::lower_kernel` (which
    /// states no target and so refuses every `Collective` by name), this lowers the subgroup
    /// collectives CireSnave's board 506 "A" lifted (shuffles, votes, reductions, broadcasts) on
    /// RDNA1-4 and CDNA1-5; scans, every block-scope collective, `CollectiveTuple`, GCN3 and Vega
    /// stay declined by name (board 434 C). Basis: board 506, 2026-11-26. Text only:
    /// UNMEASURED on a device (no ROCm box).
    ///
    /// # Errors
    /// [`LowerError::UnsupportedKernel`], by name, for anything outside the lowered set.
    pub fn lower_kernel_for(
        &self,
        kernel: &KernelFn,
        target: &TargetId,
    ) -> Result<GeneratedKernel, LowerError> {
        let wave = wavefront_of(target)?;
        let text = target.to_string();
        let arch = text.rsplit(':').next().unwrap_or("");
        let arch = arch.split('+').next().unwrap_or(arch);
        lower_kernel_impl(kernel, Some(wave), Some(arch))
    }
}

/// Reason for the async-scheduling declines (board 431 hit 22, board 434 C).
const ASYNC: &str = "board 434 C";
/// Reason for the barrier-aggregation decline (board 431 hit 23, board 434 C).
const BARRIER_AGG: &str = "board 434 C";

/// The declined list (the declined list): the first NVIDIA-only statement in `block`, at any
/// nesting depth, with the reason it is declined. The wildcard is deliberate and safe: this
/// only chooses the refusal's wording, and `lower_kernel` refuses every kernel regardless.
fn first_declined(block: &Block, lift: bool) -> Option<(&'static str, &'static str)> {
    for stmt in &block.0 {
        let hit = match stmt {
            Stmt::MbarInit { .. } => Some(("MbarInit", "board 453")),
            Stmt::MbarArrive { .. } => Some(("MbarArrive", "board 453")),
            Stmt::MbarCompleteTx { .. } => Some(("MbarCompleteTx", "board 453")),
            Stmt::MbarWait { .. } => Some(("MbarWait", "board 453")),
            Stmt::CopyBulk { .. } => Some(("CopyBulk", "board 453")),
            Stmt::WgmmaWait { .. } => Some(("WgmmaWait", "CireSnave 2026-11-16")),
            Stmt::Tcgen05Commit { .. } => {
                Some(("Tcgen05Commit", "board 453, by the PM's extension"))
            }
            Stmt::CopyUnpack { .. } => Some(("CopyUnpack", "board 453")),
            Stmt::AsyncWait { .. } => Some(("AsyncWait", ASYNC)),
            Stmt::CopyAsync { .. } => Some(("CopyAsync", ASYNC)),
            Stmt::AsyncCommit => Some(("AsyncCommit", ASYNC)),
            // Board 506 "A" (CireSnave, 2026-11-26): the subgroup-scope shuffles, votes,
            // reductions and broadcasts are lifted on a stated RDNA/CDNA target; scans and every
            // block-scope collective stay declined.
            Stmt::Collective { kind, scope, .. }
                if lift
                    && *scope == Scope::Subgroup
                    && matches!(
                        kind,
                        CollectiveKind::Shuffle { .. }
                            | CollectiveKind::Vote(_)
                            | CollectiveKind::Reduce(_)
                            | CollectiveKind::Broadcast { .. }
                    ) =>
            {
                None
            }
            Stmt::Collective { .. } => Some(("Collective", BARRIER_AGG)),
            Stmt::CollectiveTuple { .. } => Some(("CollectiveTuple", BARRIER_AGG)),
            Stmt::If { then, els, .. } => {
                first_declined(then, lift).or_else(|| first_declined(els, lift))
            }
            Stmt::For { body, .. } | Stmt::While { body, .. } => first_declined(body, lift),
            _ => None,
        };
        if hit.is_some() {
            return hit;
        }
    }
    None
}

/// The byte-addressed places Unpopped 0.57.0 added (U9c): `Place::Raw` and `Place::AllocRaw`.
/// `Place` is `non_exhaustive`, so the wildcard is unavoidable; it only chooses the refusal's
/// wording, as `lower_kernel` refuses every kernel regardless. Any other variant is re-checked by
/// hand on each Unpopped bump.
fn unlowered_place(p: &Place) -> Option<(&'static str, &'static str)> {
    match p {
        Place::Raw { .. } => Some((
            "Place::Raw",
            "a byte-addressed buffer place; no HIP spelling decided",
        )),
        Place::AllocRaw { .. } => Some((
            "Place::AllocRaw",
            "a byte-addressed allocation place; no HIP spelling decided",
        )),
        _ => None,
    }
}

/// Kernel-layer statements added in Unpopped 0.57.0 (and the byte places above) that this emitter
/// has no lowering for, by name, at any nesting depth. Unlike [`first_declined`] these carry no
/// ruling: the reason is only that nothing here lowers them (`Wgmma` and `Tcgen05Mma` with
/// their `a_layout`/`b_layout` fields included). The wildcard is deliberate and safe for the same
/// reason as there.
fn first_unlowered(block: &Block) -> Option<(&'static str, &'static str)> {
    for stmt in &block.0 {
        let hit = match stmt {
            Stmt::ProxyFence { .. } => Some((
                "ProxyFence",
                "an NVIDIA async-proxy fence; decided 2026-11-27 (R7-D14): not lowered, no AMD async proxy read and `__threadfence_block` orders generic accesses only",
            )),
            Stmt::Wgmma { .. } => Some((
                "Wgmma",
                "an NVIDIA warpgroup MMA, its a_layout/b_layout operand layouts included; no lowering decided",
            )),
            Stmt::WgmmaCommit => Some((
                "WgmmaCommit",
                "an NVIDIA wgmma group commit; no lowering decided",
            )),
            Stmt::LaunchGrid { .. } => Some((
                "LaunchGrid",
                "a device-side grid launch (CUDA dynamic parallelism); declined by name, no HIP spelling decided",
            )),
            Stmt::Tcgen05Mma { .. } => Some((
                "Tcgen05Mma",
                "an NVIDIA tensor-memory MMA, its a_layout/b_layout operand layouts included; no lowering decided",
            )),
            Stmt::Tcgen05Alloc { .. } => Some((
                "Tcgen05Alloc",
                "an NVIDIA tensor-memory allocation; refused by name (board 615): NVIDIA-only, no AMD analogue read, no lowering",
            )),
            Stmt::Tcgen05Dealloc { .. } => Some((
                "Tcgen05Dealloc",
                "an NVIDIA tensor-memory release; refused by name (board 615): NVIDIA-only, no AMD analogue read, no lowering",
            )),
            Stmt::Tcgen05RelinquishPermit => Some((
                "Tcgen05RelinquishPermit",
                "an NVIDIA tensor-memory allocation-permit relinquish; refused by name (board 615): NVIDIA-only, no AMD analogue read, no lowering",
            )),
            Stmt::Tcgen05Ld { .. } => Some((
                "Tcgen05Ld",
                "an NVIDIA tensor-memory load; refused by name (board 615): NVIDIA-only, no AMD analogue read, no lowering",
            )),
            Stmt::Load { place, .. }
            | Stmt::Store { place, .. }
            | Stmt::MaskedLoad { place, .. }
            | Stmt::MaskedStore { place, .. } => unlowered_place(place),
            Stmt::If { then, els, .. } => first_unlowered(then).or_else(|| first_unlowered(els)),
            Stmt::For { body, .. } | Stmt::While { body, .. } => first_unlowered(body),
            _ => None,
        };
        if hit.is_some() {
            return hit;
        }
    }
    None
}

fn shape(detail: String) -> LowerError {
    LowerError::UnsupportedPlanShape { detail }
}

/// Everything about the plan that is not the body or the schedule. The scalar emitter writes
/// `out[i] = body` over contiguous operands; any plan feature that would change addressing,
/// the number of stores or the launch arguments is outside it, and is refused here instead of
/// being silently ignored.
fn check_plan_shape(plan: &KernelPlan<'_>) -> Result<(), LowerError> {
    if !is_c_identifier_tail(plan.op_name) {
        return Err(shape(format!(
            "hip backend: op name {:?} is not [A-Za-z0-9_]+, so it cannot form a kernel symbol \
             or sit in a comment safely",
            plan.op_name
        )));
    }
    if plan.n_outputs != 1 || !plan.extra_out_bodies.is_empty() || !plan.extra_out_dtypes.is_empty()
    {
        return Err(shape(format!(
            "hip backend: single output only; op '{}' has {}",
            plan.op_name, plan.n_outputs
        )));
    }
    if !plan.views.is_empty() || !matches!(plan.write_index, WriteIndex::Direct) {
        return Err(shape(format!(
            "hip backend: op '{}' has a view or a scatter, which no emitter here addresses",
            plan.op_name
        )));
    }
    // A gather (`ReadIndex::Indexed`) is spelled by the strided elementwise cell only, at f32/f64
    // and the integer dtypes (`emit_strided`); every other schedule would read the wrong address.
    if unpopped::plan::gather_of(plan.read_index).is_some()
        && !(matches!(plan.schedule, Schedule::Strided)
            && matches!(plan.access, Access::Elementwise)
            && !matches!(plan.dtype, ElementKind::F16 | ElementKind::Bf16))
    {
        return Err(shape(format!(
            "hip backend: op '{}' has a gather, which only the strided elementwise cell spells \
             (not at f16/bf16)",
            plan.op_name
        )));
    }
    // A runtime base offset is spelled only by the strided elementwise cell (it bumps the operand
    // pointers at kernel entry); every other schedule would silently ignore it.
    if runtime_offsets(plan).any()
        && !(matches!(plan.schedule, Schedule::Strided)
            && matches!(plan.access, Access::Elementwise))
    {
        return Err(shape(format!(
            "hip backend: op '{}' has a runtime base offset, which only the strided elementwise \
             cell spells",
            plan.op_name
        )));
    }
    Ok(())
}

/// Which operands carry a [`BaseOffset::Runtime`]: inputs by index, and the output.
struct RuntimeOffsets {
    inputs: Vec<usize>,
    output: bool,
}

impl RuntimeOffsets {
    fn any(&self) -> bool {
        !self.inputs.is_empty() || self.output
    }

    /// Name suffix (`_off1`, `_off1o`, `_offo`; empty for none), so a kernel with offset
    /// arguments never shares a symbol with one without: the launch ABI differs. Same scheme as
    /// `baracuda-cuda-emit`.
    fn name_suffix(&self) -> String {
        if !self.any() {
            return String::new();
        }
        let mut t = String::from("_off");
        for i in &self.inputs {
            t.push_str(&i.to_string());
        }
        if self.output {
            t.push('o');
        }
        t
    }

    /// Launch arguments: `long long off{i}` per runtime input (ascending), then `offo`; they sit
    /// after the output strides and before `n` (the order `baracuda-cuda-emit` freezes).
    fn args(&self) -> String {
        let mut a = String::new();
        for i in &self.inputs {
            a.push_str(&format!("    long long off{i},\n"));
        }
        if self.output {
            a.push_str("    long long offo,\n");
        }
        a
    }

    /// Pointer bumps at kernel entry, before any load through the pointer (a fully broadcast
    /// operand's `h{k} = in{k}[0]` reads element `off{k}`, not element 0).
    fn bumps(&self) -> String {
        let mut b = String::new();
        for i in &self.inputs {
            b.push_str(&format!("    in{i} += off{i};\n"));
        }
        if self.output {
            b.push_str("    out += offo;\n");
        }
        b
    }
}

fn runtime_offsets(plan: &KernelPlan<'_>) -> RuntimeOffsets {
    RuntimeOffsets {
        inputs: plan
            .base_offsets
            .iter()
            .enumerate()
            .filter(|(_, o)| matches!(o, BaseOffset::Runtime))
            .map(|(i, _)| i)
            .collect(),
        output: !matches!(plan.out_base_offset, BaseOffset::Zero),
    }
}

fn require_elementwise(plan: &KernelPlan<'_>) -> Result<(), LowerError> {
    if matches!(plan.access, Access::Elementwise) {
        Ok(())
    } else {
        Err(shape(format!(
            "hip backend: the scalar schedule needs elementwise access; op '{}' has {:?}",
            plan.op_name, plan.access
        )))
    }
}

fn is_c_identifier_tail(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

/// The scalar contiguous elementwise kernel: one grid-stride loop over `n` elements.
///
/// The loop is a grid-stride loop so the result does not depend on the launch configuration
/// covering `n` exactly. The first index is widened before the multiply (`blockIdx.x *
/// blockDim.x` is a 32-bit product otherwise). No `__restrict__`: that would assert that
/// `out` does not alias an input, which this emitter has no basis to claim.
///
/// `#pragma clang fp contract(off)`: clang's default for HIP is, to the best of the author's
/// reading, `-ffp-contract=fast`, which may fuse `a * b + c` into one rounding. The IR's
/// `Add(Mul(a, b), c)` is two roundings (an `Fma` node is the one-rounding form, and is
/// declined here), so the contraction is switched off in the kernel body. UNVERIFIED against
/// a HIP compiler.
fn emit_scalar(plan: &KernelPlan<'_>, fp: Fp) -> Result<GeneratedKernel, LowerError> {
    let (prelude, root) = lower_expr(plan, fp, plan.body, "i")?;
    let n_inputs = plan.n_inputs;
    let name = format!("rockfish_hip_{}_{}", plan.op_name, fp.tag());
    let mut s = String::new();
    s.push_str(&format!(
        "// Generated by rockfish-hip-emit (hip backend) - do not edit.\n// op: {} | cell: {}\n",
        plan.op_name,
        plan.key.to_token()
    ));
    s.push_str("#include <hip/hip_runtime.h>\n\n");
    s.push_str(&fp.helpers(&format!("{}\n{root}", prelude.join("\n"))));
    s.push_str(&format!("extern \"C\" __global__ void {name}(\n"));
    for i in 0..n_inputs {
        s.push_str(&format!("    const {}* in{i},\n", fp.c()));
    }
    s.push_str(&format!("    {}* out,\n    long long n", fp.c()));
    s.push_str(&param_args(plan.body, fp));
    s.push_str(")\n{\n");
    s.push_str("    #pragma clang fp contract(off)\n");
    s.push_str(
        "    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n;\n         \
         i += (long long)gridDim.x * blockDim.x) {\n",
    );
    for decl in &prelude {
        s.push_str(&format!("        {decl}\n"));
    }
    s.push_str(&format!("        out[i] = {root};\n    }}\n}}\n"));
    Ok(GeneratedKernel::new(name, s))
}

/// Only a `rocm:` target and the scalar and 2/4-wide vectorized elementwise cells (`ushort2` /
/// `ushort4` loads, each lane through the codec), the strided elementwise cell and the sliding-window
/// pool spell `f16`/`bf16`, and only for a body with no runtime parameter. The halves are **stored** as `unsigned short` and **computed** at `float`,
/// the rule of `unpopped::optimize::Compute` and of Unpopped's own C-family emitter: an element is
/// widened by the dtype's codec on load and narrowed (round to nearest even) on store, so each
/// intermediate is an `f32` and only the result is rounded to the half. The codec is
/// `unpopped::cfamily::half_helpers`, the plain-C software codec that `unpopped-cpu-c` checks bit
/// for bit against an independent codec; it is used unchanged except for HIP's spelling (each
/// helper is `__device__`; `INFINITY`/`NAN` are the clang builtins, because the macros' HIP
/// availability is unchecked). No `__half` / `__hip_bfloat16` is used, so no AMD header beyond
/// `hip_runtime.h` is needed. UNVERIFIED under a HIP compiler (rig row): `ldexpf`, `frexpf` and
/// `floorf` on the device are assumed from `hip_runtime.h`.
fn emit_narrow(plan: &KernelPlan<'_>) -> Result<GeneratedKernel, LowerError> {
    let kind = plan.dtype;
    let (load, store, tag) = match kind {
        ElementKind::F16 => ("unpopped_f16_load", "unpopped_f16_store", "f16"),
        ElementKind::Bf16 => ("unpopped_bf16_load", "unpopped_bf16_store", "bf16"),
        other => unreachable!("emit_narrow is reached for F16/Bf16 only, got {other:?}"),
    };
    let width = match plan.schedule {
        Schedule::Scalar => None,
        Schedule::Vectorized { width: w @ (2 | 4) } => Some(w),
        Schedule::Strided => return emit_narrow_strided(plan, load, store, tag),
        Schedule::Window { .. } => {
            return emit_window(plan, Fp::F32, Some(HalfIo { load, store, tag }));
        }
        other => {
            return Err(LowerError::UnsupportedSchedule {
                detail: format!(
                    "hip backend: {kind:?} is spelled on the scalar, 2/4-wide vectorized and \
                     strided elementwise schedules only, got {other:?}"
                ),
            });
        }
    };
    require_elementwise(plan)?;
    if !param_args(plan.body, Fp::F32).is_empty() {
        return Err(shape(format!(
            "hip backend: op '{}': a runtime parameter at {kind:?} is not spelled (its dtype is \
             not settled)",
            plan.op_name
        )));
    }
    let name = format!("rockfish_hip_{}_{tag}", plan.op_name);
    let mut s = String::new();
    s.push_str(&format!(
        "// Generated by rockfish-hip-emit (hip backend) - do not edit.\n// op: {} | cell: {}\n",
        plan.op_name,
        plan.key.to_token()
    ));
    s.push_str("#include <hip/hip_runtime.h>\n\n");
    s.push_str(&half_codec(kind));
    s.push_str(&format!("extern \"C\" __global__ void {name}(\n"));
    for i in 0..plan.n_inputs {
        s.push_str(&format!("    const unsigned short* in{i},\n"));
    }
    s.push_str("    unsigned short* out,\n    long long n)\n{\n");
    s.push_str("    #pragma clang fp contract(off)\n");
    let grid = "(long long)blockIdx.x * blockDim.x + threadIdx.x";
    let stride = "(long long)gridDim.x * blockDim.x";
    // The grid-stride scalar loop: the whole kernel for the scalar cell, the tail for a vector one.
    let scalar_loop = |s: &mut String, start: &str| -> Result<(), LowerError> {
        let (prelude, root) = lower_expr_with(plan, Fp::F32, plan.body, &|idx| {
            format!("{load}(in{idx}[i])")
        })?;
        s.push_str(&format!(
            "    for (long long i = {start}; i < n;\n         i += {stride}) {{\n"
        ));
        for decl in &prelude {
            s.push_str(&format!("        {decl}\n"));
        }
        s.push_str(&format!("        out[i] = {store}({root});\n    }}\n"));
        Ok(())
    };
    if let Some(w) = width {
        let (vty, lanes): (&str, &[&str]) = if w == 2 {
            ("ushort2", &["x", "y"])
        } else {
            ("ushort4", &["x", "y", "z", "w"])
        };
        s.push_str(&format!("    const long long nv = n / {w};\n"));
        for i in 0..plan.n_inputs {
            s.push_str(&format!(
                "    const {vty}* v{i} = reinterpret_cast<const {vty}*>(in{i});\n"
            ));
        }
        s.push_str(&format!(
            "    {vty}* vout = reinterpret_cast<{vty}*>(out);\n"
        ));
        s.push_str(&format!(
            "    for (long long i = {grid}; i < nv;\n         i += {stride}) {{\n"
        ));
        for i in 0..plan.n_inputs {
            s.push_str(&format!("        const {vty} a{i} = v{i}[i];\n"));
        }
        s.push_str(&format!("        {vty} r;\n"));
        for lane in lanes {
            let (prelude, root) = lower_expr_with(plan, Fp::F32, plan.body, &|idx| {
                format!("{load}(a{idx}.{lane})")
            })?;
            s.push_str("        {\n");
            for decl in &prelude {
                s.push_str(&format!("            {decl}\n"));
            }
            s.push_str(&format!(
                "            r.{lane} = {store}({root});\n        }}\n"
            ));
        }
        s.push_str("        vout[i] = r;\n    }\n");
        scalar_loop(&mut s, &format!("nv * {w} + {grid}"))?;
    } else {
        scalar_loop(&mut s, grid)?;
    }
    s.push_str("}\n");
    Ok(GeneratedKernel::new(name, s))
}

/// The codec spellings of one half dtype (see [`emit_narrow`]), for emitters that share a body
/// with the `f32` cell.
#[derive(Clone, Copy)]
struct HalfIo<'a> {
    load: &'a str,
    store: &'a str,
    tag: &'a str,
}

/// The strided elementwise cell at `f16`/`bf16`: [`emit_strided`]'s addressing and launch ABI
/// (element strides, in `unsigned short` units), with [`emit_narrow`]'s storage and compute rule
/// (widen on load through the codec, compute at `float`, round on store). Text only: UNVERIFIED
/// against a HIP compiler.
fn emit_narrow_strided(
    plan: &KernelPlan<'_>,
    load: &str,
    store: &str,
    tag: &str,
) -> Result<GeneratedKernel, LowerError> {
    require_elementwise(plan)?;
    if !param_args(plan.body, Fp::F32).is_empty() {
        return Err(shape(format!(
            "hip backend: op '{}': a runtime parameter at {:?} is not spelled (its dtype is \
             not settled)",
            plan.op_name, plan.dtype
        )));
    }
    let rank = usize::from(plan.key.rank);
    let n_in = usize::from(plan.n_inputs);
    let offs = runtime_offsets(plan);
    let name = format!("rockfish_hip_{}_{tag}{}", plan.op_name, offs.name_suffix());
    let full_bcast =
        |k: usize| rank > 0 && (0..rank).all(|d| plan.key.operands[k].bcast.is_set(d as u8));
    let (prelude, root) = lower_expr_coords(
        plan,
        Fp::F32,
        plan.body,
        &|idx| {
            let k = usize::from(idx);
            if full_bcast(k) {
                format!("{load}(h{k})")
            } else {
                format!("{load}(in{k}[o{k}])")
            }
        },
        rank,
    )?;
    let mut s = String::new();
    s.push_str(&format!(
        "// Generated by rockfish-hip-emit (hip backend) - do not edit.\n// op: {} (strided) | cell: {}\n",
        plan.op_name,
        plan.key.to_token()
    ));
    s.push_str("#include <hip/hip_runtime.h>\n\n");
    s.push_str(&half_codec(plan.dtype));
    s.push_str(&format!("extern \"C\" __global__ void {name}(\n"));
    for i in 0..n_in {
        s.push_str(&format!("    const unsigned short* in{i},\n"));
    }
    s.push_str("    unsigned short* out,\n");
    for d in 0..rank {
        s.push_str(&format!("    long long shape{d},\n"));
    }
    for i in 0..n_in {
        for d in 0..rank {
            s.push_str(&format!("    long long s{i}_{d},\n"));
        }
    }
    for d in 0..rank {
        s.push_str(&format!("    long long so_{d},\n"));
    }
    s.push_str(&offs.args());
    s.push_str("    long long n)\n{\n");
    s.push_str("    #pragma clang fp contract(off)\n");
    s.push_str(&offs.bumps());
    for k in 0..n_in {
        if full_bcast(k) {
            s.push_str(&format!("    const unsigned short h{k} = in{k}[0];\n"));
        }
    }
    s.push_str(
        "    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n;\n         \
         i += (long long)gridDim.x * blockDim.x) {\n",
    );
    s.push_str("        long long lin = i;\n");
    for d in (0..rank).rev() {
        s.push_str(&format!(
            "        long long c{d} = lin % shape{d};\n        lin /= shape{d};\n"
        ));
    }
    for (k, operand) in plan.key.operands.iter().enumerate().take(n_in) {
        if !full_bcast(k) {
            let off = strided_offset(*operand, &format!("s{k}"), rank);
            s.push_str(&format!("        long long o{k} = {off};\n"));
        }
    }
    let oo = strided_offset(plan.key.operands[n_in], "so", rank);
    s.push_str(&format!("        long long oo = {oo};\n"));
    for decl in &prelude {
        s.push_str(&format!("        {decl}\n"));
    }
    s.push_str(&format!("        out[oo] = {store}({root});\n    }}\n}}\n"));
    Ok(GeneratedKernel::new(name, s))
}

/// Unpopped's half codec in HIP's spelling (see [`emit_narrow`]).
fn half_codec(kind: ElementKind) -> String {
    let src = unpopped::cfamily::half_helpers(kind).expect("F16 and Bf16 have a codec");
    let out = src
        .replace("static float ", "static __device__ float ")
        .replace(
            "static unsigned short ",
            "static __device__ unsigned short ",
        )
        .replace("INFINITY", "__builtin_inff()")
        .replace("NAN", "__builtin_nanf(\"\")");
    format!("{}\n", out.trim_start_matches('\n'))
}

/// The vectorized contiguous elementwise kernel: `width` (2 or 4) lanes per thread through
/// `float2` / `float4` loads and stores, then a scalar grid-stride tail for the last `n % width`
/// elements. Each lane is the scalar body over that lane's components (`a0.x`, `a0.y`, ...), in
/// its own block so shared-subexpression temporaries never collide.
///
/// Contract, stated and not checkable here: the cell key promises that every operand pointer is
/// aligned to the vector type (16 bytes for `float4`). Any other width is a typed refusal: HIP
/// has no `float8`, and a width the emitter has not spelled is not approximated by a smaller one.
fn emit_vectorized(
    plan: &KernelPlan<'_>,
    width: u32,
    fp: Fp,
) -> Result<GeneratedKernel, LowerError> {
    let (vty, lanes): (String, &[&str]) = match width {
        2 => (format!("{}2", fp.c()), &["x", "y"]),
        4 => (format!("{}4", fp.c()), &["x", "y", "z", "w"]),
        w => {
            return Err(shape(format!(
                "hip backend: op '{}': vector width {w} is not spelled (2 and 4 are)",
                plan.op_name
            )));
        }
    };
    let n_inputs = plan.n_inputs;
    let (tail_prelude, tail_root) = lower_expr(plan, fp, plan.body, "i")?;
    let name = format!("rockfish_hip_{}_{}", plan.op_name, fp.tag());
    let mut s = String::new();
    s.push_str(&format!(
        "// Generated by rockfish-hip-emit (hip backend) - do not edit.\n// op: {} | cell: {}\n",
        plan.op_name,
        plan.key.to_token()
    ));
    s.push_str("#include <hip/hip_runtime.h>\n\n");
    s.push_str(&format!("extern \"C\" __global__ void {name}(\n"));
    for i in 0..n_inputs {
        s.push_str(&format!("    const {}* in{i},\n", fp.c()));
    }
    s.push_str(&format!("    {}* out,\n    long long n", fp.c()));
    s.push_str(&param_args(plan.body, fp));
    s.push_str(")\n{\n");
    s.push_str("    #pragma clang fp contract(off)\n");
    s.push_str(&format!("    const long long nv = n / {width};\n"));
    for i in 0..n_inputs {
        s.push_str(&format!(
            "    const {vty}* v{i} = reinterpret_cast<const {vty}*>(in{i});\n"
        ));
    }
    s.push_str(&format!(
        "    {vty}* vout = reinterpret_cast<{vty}*>(out);\n"
    ));
    s.push_str(
        "    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < nv;\n                  i += (long long)gridDim.x * blockDim.x) {\n",
    );
    for i in 0..n_inputs {
        s.push_str(&format!("        const {vty} a{i} = v{i}[i];\n"));
    }
    s.push_str(&format!("        {vty} r;\n"));
    for lane in lanes {
        let (prelude, root) =
            lower_expr_with(plan, fp, plan.body, &|idx| format!("a{idx}.{lane}"))?;
        s.push_str("        {\n");
        for decl in &prelude {
            s.push_str(&format!("            {decl}\n"));
        }
        s.push_str(&format!("            r.{lane} = {root};\n        }}\n"));
    }
    s.push_str("        vout[i] = r;\n    }\n");
    s.push_str(&format!(
        "    for (long long i = nv * {width} + (long long)blockIdx.x * blockDim.x + threadIdx.x;          i < n;\n         i += (long long)gridDim.x * blockDim.x) {{\n"
    ));
    for decl in &tail_prelude {
        s.push_str(&format!("        {decl}\n"));
    }
    s.push_str(&format!("        out[i] = {tail_root};\n    }}\n}}\n"));
    Ok(GeneratedKernel::new(name, s))
}

/// Lower one scalar expression over `inN[<index>]` leaves to `(declarations, root)`. Shared by
/// the elementwise, reduction and scan emitters: only the index expression differs.
fn lower_expr(
    plan: &KernelPlan<'_>,
    fp: Fp,
    expr: &unpopped::ir::ScalarExpr,
    index: &str,
) -> Result<(Vec<String>, String), LowerError> {
    lower_expr_with(plan, fp, expr, &|idx| format!("in{idx}[{index}]"))
}

/// The trailing launch parameters for the runtime scalars `expr` reads: a comma, a line break and
/// `float p<i>` for each distinct `Param(i)`, ascending. Lowering spells the leaf `p<i>` (the same
/// name Unpopped's CUDA emitter gives it), so the signature and the body agree by construction. A
/// param is a `float` even in the vectorized kernel (operands are `float4`, a param is never a
/// vector). The ABI is a stated contract: parameters follow the last fixed argument, in index
/// order.
fn param_args(expr: &ScalarExpr, fp: Fp) -> String {
    param_args_of(&[expr], fp)
}

/// [`param_args`] over several expressions: the distinct `Param`s of all of them, ascending.
fn param_args_of(exprs: &[&ScalarExpr], fp: Fp) -> String {
    let mut used: Vec<u8> = Vec::new();
    for expr in exprs {
        let dag = ExprDag::from_expr(expr);
        used.extend((0..dag.len() as u32).filter_map(|i| match dag.node(i) {
            DagNode::Param(p) => Some(*p),
            _ => None,
        }));
    }
    used.sort_unstable();
    used.dedup();
    used.iter()
        .map(|p| format!(",\n    {} p{p}", fp.c()))
        .collect()
}

/// As [`lower_expr`], with the spelling of input leaf `idx` supplied by `leaf_text`.
fn lower_expr_with(
    plan: &KernelPlan<'_>,
    fp: Fp,
    expr: &unpopped::ir::ScalarExpr,
    leaf_text: &dyn Fn(u8) -> String,
) -> Result<(Vec<String>, String), LowerError> {
    lower_expr_coords(plan, fp, expr, leaf_text, 0)
}

/// As [`lower_expr_with`], with `coord_rank` axis coordinates `c0..c{coord_rank-1}` in scope
/// (the strided kernel's unravel); `Coord(d)` is then spelled `(T)c{d}` for `d < coord_rank`.
/// `0` keeps every `Coord` a typed decline (the contiguous cells have no coordinates).
fn lower_expr_coords(
    plan: &KernelPlan<'_>,
    fp: Fp,
    expr: &unpopped::ir::ScalarExpr,
    leaf_text: &dyn Fn(u8) -> String,
    coord_rank: usize,
) -> Result<(Vec<String>, String), LowerError> {
    lower_expr_full(plan, fp, expr, leaf_text, coord_rank, None)
}

/// As [`lower_expr_coords`], with `reduced_text` the spelling of `Reduced(0)` (the window
/// epilogue's folded value); `None` keeps every `Reduced` leaf a typed decline.
fn lower_expr_full(
    plan: &KernelPlan<'_>,
    fp: Fp,
    expr: &unpopped::ir::ScalarExpr,
    leaf_text: &dyn Fn(u8) -> String,
    coord_rank: usize,
    reduced_text: Option<&str>,
) -> Result<(Vec<String>, String), LowerError> {
    let dag = ExprDag::from_expr(expr);
    let n_inputs = plan.n_inputs;
    let leaf = |idx: u8| {
        Ok(if idx < n_inputs {
            Spelling::Spelled(leaf_text(idx))
        } else {
            Spelling::Declined(Decline::UnsupportedOp {
                op: DeclinedOp::Leaf(idx),
                why: format!("input {idx} is past the plan's {n_inputs} input operands"),
            })
        })
    };
    // At an integer compute dtype the float seams are replaced, not reused: every float-only
    // node (unary, `Const`, `Fma`, `Select`) is a typed decline, and `Add`/`Sub`/`Mul` wrap.
    let int_only =
        |op: DeclinedOp| declined_op(op, "no integer spelling for this node in rockfish-hip-emit");
    let un = |op: UnaryOp, x: String| {
        if fp.is_int() {
            int_only(DeclinedOp::Unary(op))
        } else {
            unary(fp, op, &x)
        }
    };
    let bin = |op: BinaryOp, a: String, b: String| {
        if fp.is_int() {
            int_binary(fp, op, &a, &b)
        } else {
            binary(fp, op, &a, &b)
        }
    };
    let ar = |op: ArithOp, a: String, b: String| {
        if fp.is_int() {
            int_arith(fp, op, &a, &b)
        } else {
            arith(op, &a, &b)
        }
    };
    let cst = |v: f64| {
        if fp.is_int() {
            int_only(DeclinedOp::Constant)
        } else {
            constant(fp, v)
        }
    };
    let cst_int = |v: i128, t: ElementKind| int_const(fp, v, t);
    // `fmaf` is one rounding of `a * b + c`, the contract of `ScalarExpr::Fma`; `a * b + c`
    // would be two roundings (or a contraction the compiler chooses).
    let fma = |a: String, b: String, c: String| {
        if fp.is_int() {
            return int_only(DeclinedOp::Fma);
        }
        Ok(Spelling::Spelled(format!("fma{}({a}, {b}, {c})", fp.sfx())))
    };
    // Condition tested against zero in f32 (NaN is true, -0.0 false); arms are picked, not
    // computed, so the sign of zero and NaN payloads survive.
    let select = |c: String, a: String, b: String| {
        if fp.is_int() {
            // The condition is an integer of the compute type (a comparison's 1/0, or any
            // value), true when `!= 0`; only the arm taken is evaluated.
            return Ok(Spelling::Spelled(format!(
                "(({c}) != 0 ? ({t})({a}) : ({t})({b}))",
                t = fp.c()
            )));
        }
        Ok(Spelling::Spelled(format!(
            "((({t})({c})) != {z} ? ({t})({a}) : ({t})({b}))",
            t = fp.c(),
            z = fp.zero()
        )))
    };
    let no_reduced = |i: u8| {
        if let (0, Some(text)) = (i, reduced_text) {
            return Ok(Spelling::Spelled(text.to_string()));
        }
        Ok(Spelling::Declined(Decline::UnsupportedOp {
            op: DeclinedOp::Reduced(i),
            why: "a reduced-scalar leaf has no place in an elementwise kernel".to_string(),
        }))
    };
    let no_coord = |i: u8| {
        if usize::from(i) < coord_rank && !fp.is_int() {
            return Ok(Spelling::Spelled(format!("(({})c{i})", fp.c())));
        }
        Ok(Spelling::Declined(Decline::UnsupportedOp {
            op: DeclinedOp::Coord(i),
            why: "output coordinates need the float strided schedule (an axis inside the rank)"
                .to_string(),
        }))
    };
    // Seams not set here (cast, bitcast, qualified, `int_op`, locals) keep the
    // builder's declining defaults: those nodes are refused, not approximated.
    let lowering = Lowering::builder(&leaf, &un, &bin)
        .arith(&ar)
        .fma(&fma)
        .select(&select)
        .constant(&cst)
        .const_int(&cst_int)
        .reduced(&no_reduced)
        .coord(&no_coord)
        .compute_dtype(fp.kind())
        .build();
    lower_dag(&dag, fp.c(), &lowering)
}

/// Reject any reduction/scan feature this slice does not spell, so it is never ignored.
fn check_fold_op(plan: &KernelPlan<'_>, op: ReduceOp, allow_mean: bool) -> Result<(), LowerError> {
    if !matches!(
        op,
        ReduceOp::Sum | ReduceOp::Mean | ReduceOp::Prod | ReduceOp::Max | ReduceOp::Min
    ) {
        return Err(shape(format!(
            "hip backend: op '{}': reduce op {op:?} is not spelled by this emitter (Sum/Mean/Prod/Max/Min only)",
            plan.op_name
        )));
    }
    if matches!(op, ReduceOp::Mean) && !allow_mean {
        return Err(shape(format!(
            "hip backend: op '{}': Mean is not a monoid, so it has no scan",
            plan.op_name
        )));
    }
    Ok(())
}

fn require_identity_post(plan: &KernelPlan<'_>, post: &ScalarExpr) -> Result<(), LowerError> {
    if matches!(post, ScalarExpr::Reduced(0)) {
        Ok(())
    } else {
        Err(shape(format!(
            "hip backend: op '{}' has a fused post-expression; only the identity epilogue is emitted",
            plan.op_name
        )))
    }
}

/// The serial fold kernel header: one thread per row, `rows` rows of `k` contiguous elements.
fn fold_header(
    plan: &KernelPlan<'_>,
    fp: Fp,
    what: &str,
    body: &ScalarExpr,
    helpers: &str,
) -> (String, String) {
    let name = format!("rockfish_hip_{}_{}", plan.op_name, fp.tag());
    let mut s = String::new();
    s.push_str(&format!(
        "// Generated by rockfish-hip-emit (hip backend) - do not edit.\n// op: {} ({what}) | cell: {}\n",
        plan.op_name,
        plan.key.to_token()
    ));
    s.push_str("#include <hip/hip_runtime.h>\n\n");
    s.push_str(helpers);
    s.push_str(&format!("extern \"C\" __global__ void {name}(\n"));
    for i in 0..plan.n_inputs {
        s.push_str(&format!("    const {}* in{i},\n", fp.c()));
    }
    s.push_str(&format!(
        "    {}* out,\n    long long rows,\n    long long k",
        fp.c()
    ));
    s.push_str(&param_args(body, fp));
    s.push_str(")\n{\n");
    s.push_str("    #pragma clang fp contract(off)\n");
    s.push_str(
        "    for (long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x; r < rows;\n         \
         r += (long long)gridDim.x * blockDim.x) {\n",
    );
    (name, s)
}

/// The sequential last-axis reduction: one thread per output, `double` accumulator.
///
/// Wavefront width plays no part (no cross-lane step), so none is assumed. The accumulator is
/// `double` because that is what `unpopped`'s oracle folds in (`eval_reduction` is an `f64`
/// fold); the result is narrowed to `float` at the store. Max/Min follow the oracle's NaN rule
/// (a NaN element wins, and a NaN accumulator stays) and its empty-axis answer (`0`). The
/// launch ABI is `(in0.., out, rows, k)` over contiguous rows; the plan carries no shape, so
/// this is a stated contract, not a checked one. UNVERIFIED against a HIP compiler.
fn emit_reduction(
    plan: &KernelPlan<'_>,
    op: ReduceOp,
    class: ReduceAxisClass,
    fp: Fp,
) -> Result<GeneratedKernel, LowerError> {
    check_fold_op(plan, op, true)?;
    if !matches!(class, ReduceAxisClass::InnerContig) {
        return Err(LowerError::UnsupportedSchedule {
            detail: format!(
                "hip backend: only the contiguous trailing reduce axis is emitted, got {class:?}"
            ),
        });
    }
    match plan.access {
        Access::Reduction { post, .. } => require_identity_post(plan, post)?,
        other => {
            return Err(shape(format!(
                "hip backend: reduction schedule with access {other:?}"
            )));
        }
    }
    let (prelude, root) = lower_expr(plan, fp, plan.body, "r * k + j")?;
    let helpers = fp.helpers(&format!("{}\n{root}", prelude.join("\n")));
    let (name, mut s) = fold_header(plan, fp, "reduction", plan.body, &helpers);
    if fp.is_int() {
        return emit_int_reduction(plan, op, fp, &prelude, &root, name, s);
    }
    let init = match op {
        ReduceOp::Prod => "1.0",
        _ => "0.0",
    };
    s.push_str(&format!("        double acc = {init};\n"));
    let have = matches!(op, ReduceOp::Max | ReduceOp::Min);
    if have {
        s.push_str("        bool have = false;\n");
    }
    s.push_str("        for (long long j = 0; j < k; ++j) {\n");
    for decl in &prelude {
        s.push_str(&format!("            {decl}\n"));
    }
    s.push_str(&format!("            double v = (double)({root});\n"));
    match op {
        ReduceOp::Sum | ReduceOp::Mean => s.push_str("            acc = acc + v;\n"),
        ReduceOp::Prod => s.push_str("            acc = acc * v;\n"),
        ReduceOp::Max => s.push_str("            if (!have || v != v || v > acc) { acc = v; }\n"),
        ReduceOp::Min => s.push_str("            if (!have || v != v || v < acc) { acc = v; }\n"),
        _ => unreachable!("check_fold_op admits Sum/Mean/Prod/Max/Min for a reduction"),
    }
    if have {
        s.push_str("            have = true;\n");
    }
    s.push_str("        }\n");
    let fin = if matches!(op, ReduceOp::Mean) {
        "acc / (double)k"
    } else {
        "acc"
    };
    s.push_str(&format!(
        "        out[r] = ({})({fin});\n    }}\n}}\n",
        fp.c()
    ));
    Ok(GeneratedKernel::new(name, s))
}

/// The sequential last-axis reduction at an integer compute dtype (`i32`/`i64`/`u32`/`u64`):
/// `Sum`, `Prod`, `Max`, `Min`. Unpopped's oracle folds these exactly and wraps on store, and for
/// `Sum` and `Prod` wrapping at the end equals wrapping at every step, so the accumulator is the
/// **unsigned** type of the same width: C++ signed overflow is undefined, unsigned wraps. `Max`
/// and `Min` compare in the dtype itself (no NaN, no promotion) and, like the oracle, answer `0`
/// for an empty axis (`have` stays false). `Mean`, `And`, `Or` and `Xor` are typed refusals:
/// the oracle has no integer `Mean`, and the bitwise folds' identities are not settled here.
/// The body is lowered by the integer seams (so a total `Div`, a `Select` or a comparison inside
/// it work), and its helpers are emitted ahead of the kernel by the caller. Text only: UNVERIFIED
/// against a HIP compiler (rig row).
fn emit_int_reduction(
    plan: &KernelPlan<'_>,
    op: ReduceOp,
    fp: Fp,
    prelude: &[String],
    root: &str,
    name: String,
    mut s: String,
) -> Result<GeneratedKernel, LowerError> {
    if !matches!(
        op,
        ReduceOp::Sum | ReduceOp::Prod | ReduceOp::Max | ReduceOp::Min
    ) {
        return Err(shape(format!(
            "hip backend: op '{}': an integer reduction spells Sum/Prod/Max/Min only, got {op:?}",
            plan.op_name
        )));
    }
    let (t, u) = (fp.c(), fp.unsigned_c());
    let folds_by_compare = matches!(op, ReduceOp::Max | ReduceOp::Min);
    if folds_by_compare {
        s.push_str(&format!(
            "        {t} acc = 0;\n        bool have = false;\n"
        ));
    } else {
        let init = if matches!(op, ReduceOp::Prod) {
            "1"
        } else {
            "0"
        };
        s.push_str(&format!("        {u} acc = ({u}){init};\n"));
    }
    s.push_str("        for (long long j = 0; j < k; ++j) {\n");
    for decl in prelude {
        s.push_str(&format!("            {decl}\n"));
    }
    s.push_str(&format!("            {t} v = ({t})({root});\n"));
    match op {
        ReduceOp::Sum => s.push_str(&format!("            acc = acc + ({u})v;\n")),
        ReduceOp::Prod => s.push_str(&format!("            acc = acc * ({u})v;\n")),
        ReduceOp::Max => s.push_str("            if (!have || v > acc) { acc = v; }\n"),
        ReduceOp::Min => s.push_str("            if (!have || v < acc) { acc = v; }\n"),
        _ => unreachable!("checked above"),
    }
    if folds_by_compare {
        s.push_str("            have = true;\n");
    }
    s.push_str("        }\n");
    s.push_str(&format!("        out[r] = ({t})acc;\n    }}\n}}\n"));
    Ok(GeneratedKernel::new(name, s))
}

/// The serial-fold prefix scan (`block: false`, the deterministic base): one thread per row
/// walks the axis, `double` running prefix, narrowed at each store. Exclusive writes the
/// identity (`0`, `1`, `-inf`, `+inf`) before the first visited element, as the oracle does.
/// The block-parallel variant, which is where a wavefront width would appear, is declined.
fn emit_scan(
    plan: &KernelPlan<'_>,
    op: ReduceOp,
    axis: u8,
    reverse: bool,
    exclusive: bool,
    block: bool,
    fp: Fp,
) -> Result<GeneratedKernel, LowerError> {
    check_fold_op(plan, op, false)?;
    if block {
        return Err(LowerError::UnsupportedSchedule {
            detail: "hip backend: the cooperative block scan is not emitted (serial base only)"
                .to_string(),
        });
    }
    if plan.key.rank == 0 || axis != plan.key.rank - 1 {
        return Err(shape(format!(
            "hip backend: scan axis {axis} is not the innermost axis of rank {}",
            plan.key.rank
        )));
    }
    let (pre, post) = match plan.access {
        Access::Scan { pre, post, .. } => (pre, post),
        other => {
            return Err(shape(format!(
                "hip backend: scan schedule with access {other:?}"
            )));
        }
    };
    require_identity_post(plan, post)?;
    let (prelude, root) = lower_expr(plan, fp, pre, "r * k + j")?;
    let helpers = fp.helpers(&format!("{}\n{root}", prelude.join("\n")));
    let (name, mut s) = fold_header(plan, fp, "scan", pre, &helpers);
    if fp.is_int() {
        return emit_int_scan(plan, op, reverse, exclusive, fp, &prelude, &root, name, s);
    }
    let ident = match op {
        ReduceOp::Sum => "0.0",
        ReduceOp::Prod => "1.0",
        ReduceOp::Max => "-__builtin_inf()",
        ReduceOp::Min => "__builtin_inf()",
        _ => unreachable!("check_fold_op admits Sum/Prod/Max/Min for a scan"),
    };
    s.push_str(&format!("        double acc = {ident};\n"));
    s.push_str("        for (long long t = 0; t < k; ++t) {\n");
    let j = if reverse { "k - 1 - t" } else { "t" };
    s.push_str(&format!("            long long j = {j};\n"));
    for decl in &prelude {
        s.push_str(&format!("            {decl}\n"));
    }
    s.push_str(&format!("            double v = (double)({root});\n"));
    if exclusive {
        s.push_str(&format!("            out[r * k + j] = ({})acc;\n", fp.c()));
    }
    match op {
        ReduceOp::Sum => s.push_str("            acc = acc + v;\n"),
        ReduceOp::Prod => s.push_str("            acc = acc * v;\n"),
        ReduceOp::Max => s.push_str("            if (v != v || v > acc) { acc = v; }\n"),
        ReduceOp::Min => s.push_str("            if (v != v || v < acc) { acc = v; }\n"),
        _ => unreachable!("check_fold_op admits Sum/Prod/Max/Min for a scan"),
    }
    if !exclusive {
        s.push_str(&format!("            out[r * k + j] = ({})acc;\n", fp.c()));
    }
    s.push_str("        }\n    }\n}\n");
    Ok(GeneratedKernel::new(name, s))
}

/// The serial-fold prefix scan at an integer compute dtype (`i32`/`i64`/`u32`/`u64`): `Sum`,
/// `Prod`, `Max`, `Min`, mirroring Unpopped's `eval_scan`. `Sum`/`Prod` run in the **unsigned**
/// type of the same width (wrapping equals the oracle's wrap-at-every-step; C++ signed overflow
/// is undefined). `Max`/`Min` compare in the dtype with a `have` flag; an exclusive scan writes
/// the dtype's extreme (`Max` -> the minimum, `Min` -> the maximum) before the first visited
/// element, as the oracle's `scan_identity` does. `Mean`, `And`, `Or`, `Xor` are typed refusals
/// (the oracle rejects the bitwise ops in a scan and has no integer `Mean`). Text only:
/// UNVERIFIED against a HIP compiler (rig row).
#[allow(
    clippy::too_many_arguments,
    reason = "one parameter per piece of the scan cell; a struct would only rename them"
)]
fn emit_int_scan(
    plan: &KernelPlan<'_>,
    op: ReduceOp,
    reverse: bool,
    exclusive: bool,
    fp: Fp,
    prelude: &[String],
    root: &str,
    name: String,
    mut s: String,
) -> Result<GeneratedKernel, LowerError> {
    if !matches!(
        op,
        ReduceOp::Sum | ReduceOp::Prod | ReduceOp::Max | ReduceOp::Min
    ) {
        return Err(shape(format!(
            "hip backend: op '{}': an integer scan spells Sum/Prod/Max/Min only, got {op:?}",
            plan.op_name
        )));
    }
    let (t, u) = (fp.c(), fp.unsigned_c());
    let by_compare = matches!(op, ReduceOp::Max | ReduceOp::Min);
    if by_compare {
        s.push_str(&format!(
            "        {t} acc = 0;\n        bool have = false;\n"
        ));
    } else {
        let init = if matches!(op, ReduceOp::Prod) {
            "1"
        } else {
            "0"
        };
        s.push_str(&format!("        {u} acc = ({u}){init};\n"));
    }
    s.push_str("        for (long long t = 0; t < k; ++t) {\n");
    let j = if reverse { "k - 1 - t" } else { "t" };
    s.push_str(&format!("            long long j = {j};\n"));
    for decl in prelude {
        s.push_str(&format!("            {decl}\n"));
    }
    s.push_str(&format!("            {t} v = ({t})({root});\n"));
    if exclusive {
        if by_compare {
            let ident = fp.extreme(matches!(op, ReduceOp::Max));
            s.push_str(&format!(
                "            out[r * k + j] = have ? acc : ({t})({ident});\n"
            ));
        } else {
            s.push_str(&format!("            out[r * k + j] = ({t})acc;\n"));
        }
    }
    match op {
        ReduceOp::Sum => s.push_str(&format!("            acc = acc + ({u})v;\n")),
        ReduceOp::Prod => s.push_str(&format!("            acc = acc * ({u})v;\n")),
        ReduceOp::Max => s.push_str("            if (!have || v > acc) { acc = v; }\n"),
        ReduceOp::Min => s.push_str("            if (!have || v < acc) { acc = v; }\n"),
        _ => unreachable!("checked above"),
    }
    if by_compare {
        s.push_str("            have = true;\n");
    }
    if !exclusive {
        s.push_str(&format!("            out[r * k + j] = ({t})acc;\n"));
    }
    s.push_str("        }\n    }\n}\n");
    Ok(GeneratedKernel::new(name, s))
}

/// The sliding-window pool (`Schedule::Window`, `Access::Window`): `Sum`, `Mean`, `Prod`, `Max`,
/// `Min` over one pooled axis (any axis), at `f32`/`f64` (integers below). One thread per **output** cell, a
/// grid-stride loop; each cell is an independent fixed-order fold (ascending tap `kk`), so no
/// wavefront width plays a part. The fold is `double`, narrowed once at the store, as Unpopped's
/// `eval_window` folds in `f64`. Tap `kk` of output `o` reads input position
/// `p = o*stride - pad_lo + kk*dilation` and is skipped when `p` is outside `[0, k_in)`.
/// `Mean` divides by `size` (`count_include_pad`) or by the valid-tap count (`0` when none);
/// `Max`/`Min` keep the oracle's NaN rule and answer the monoid identity when no tap was valid.
///
/// Launch ABI (a stated contract, not a checked one; the plan carries no shape):
/// `(in0.., out, outer, k_in, k_out, inner, params..)`, where the tensor splits as
/// `(outer, k, inner)` around the pooled axis, every input is full-width dense, and the output
/// has `k_out` on the pooled axis and the other extents unchanged. The geometry is baked in as
/// constants. The caller owes the oracle's precondition (every window holds a real tap).
/// At `i32`/`i64`/`u32`/`u64` it spells `Sum`/`Prod`/`Max`/`Min` (no `Mean`: Unpopped's plan gate
/// refuses an integer average pool) folding in the dtype itself, as `eval_window` does: `Sum`/`Prod`
/// wrap in the unsigned type of the same width, `Max`/`Min` compare in the dtype. At `f16`/`bf16`
/// (`half` is `Some`) each tap is widened by the codec, folded in `double` (as the oracle does) and
/// rounded once on store; no runtime parameter is spelled there. A
/// post-expression over the folded value (`Reduced(0)`, constants, parameters; `res` is the fold narrowed
/// to the compute type, as the oracle's prefix) is spelled; one that reads an input operand, and a
/// non-dense operand, are typed refusals. UNVERIFIED: the oracle hands the epilogue the unrounded
/// `f64` fold, this kernel the compute-type value, so a float epilogue may differ in the last bit.
/// Text only: UNVERIFIED against a HIP compiler (rig row).
fn emit_window(
    plan: &KernelPlan<'_>,
    fp: Fp,
    half: Option<HalfIo<'_>>,
) -> Result<GeneratedKernel, LowerError> {
    let Schedule::Window {
        op,
        axis,
        size,
        stride,
        dilation,
        pad_lo,
        count_include_pad,
        ..
    } = plan.schedule
    else {
        return Err(shape(
            "hip backend: emit_window on a non-Window schedule".to_string(),
        ));
    };
    let (pre, post) = match plan.access {
        Access::Window { pre, post, .. } => (pre, post),
        other => {
            return Err(shape(format!(
                "hip backend: window schedule with access {other:?}"
            )));
        }
    };
    if !matches!(
        op,
        ReduceOp::Sum | ReduceOp::Mean | ReduceOp::Prod | ReduceOp::Max | ReduceOp::Min
    ) {
        return Err(shape(format!(
            "hip backend: op '{}': window op {op:?} is not spelled (Sum/Mean/Prod/Max/Min only)",
            plan.op_name
        )));
    }
    if fp.is_int() && matches!(op, ReduceOp::Mean) {
        return Err(LowerError::UnsupportedDtype {
            dtype: plan.dtype,
            detail: "hip backend: an integer window spells Sum/Prod/Max/Min only: Unpopped's plan \
                     gate refuses an integer average pool (it would round)"
                .to_string(),
        });
    }
    if axis >= plan.key.rank || size == 0 || stride == 0 || dilation == 0 {
        return Err(shape(format!(
            "hip backend: op '{}': window axis {axis} (rank {}), size {size}, stride {stride}, dilation {dilation} is malformed",
            plan.op_name, plan.key.rank
        )));
    }
    let post_identity = matches!(post, ScalarExpr::Reduced(0));
    let (post_prelude, post_root) = if post_identity {
        (Vec::new(), String::new())
    } else {
        let post_dag = ExprDag::from_expr(post);
        if (0..post_dag.len() as u32).any(|i| matches!(post_dag.node(i), DagNode::Input(_))) {
            return Err(shape(format!(
                "hip backend: op '{}': a window post-expression that reads an input operand is \
                 not spelled (only the folded value, constants and parameters)",
                plan.op_name
            )));
        }
        lower_expr_full(plan, fp, post, &|_| String::new(), 0, Some("res"))?
    };
    for i in 0..usize::from(plan.n_inputs) {
        let o = plan.key.operands[i];
        if o.contig != Contiguity::Contig || o.flipped || o.dequant.is_some() {
            return Err(shape(format!(
                "hip backend: op '{}': window input {i} must be full-width dense (contiguous, not flipped, not dequantised)",
                plan.op_name
            )));
        }
    }
    if half.is_some() && !param_args_of(&[pre, post], fp).is_empty() {
        return Err(shape(format!(
            "hip backend: op '{}': a runtime parameter at {:?} is not spelled (its dtype is \
             not settled)",
            plan.op_name, plan.dtype
        )));
    }
    let (prelude, root) = match &half {
        Some(h) => lower_expr_with(plan, fp, pre, &|idx| {
            format!("{}(in{idx}[base + p * inner])", h.load)
        })?,
        None => lower_expr(plan, fp, pre, "base + p * inner")?,
    };
    let helpers = match &half {
        Some(_) => half_codec(plan.dtype),
        None => fp.helpers(&format!(
            "{}\n{root}\n{}\n{post_root}",
            prelude.join("\n"),
            post_prelude.join("\n")
        )),
    };
    let name = match &half {
        Some(h) => format!("rockfish_hip_{}_{}", plan.op_name, h.tag),
        None => format!("rockfish_hip_{}_{}", plan.op_name, fp.tag()),
    };
    let in_ty = if half.is_some() {
        "unsigned short"
    } else {
        fp.c()
    };
    let mut s = String::new();
    s.push_str(&format!(
        "// Generated by rockfish-hip-emit (hip backend) - do not edit.\n// op: {} (window) | cell: {}\n",
        plan.op_name,
        plan.key.to_token()
    ));
    s.push_str("#include <hip/hip_runtime.h>\n\n");
    s.push_str(&helpers);
    s.push_str(&format!("extern \"C\" __global__ void {name}(\n"));
    for i in 0..plan.n_inputs {
        s.push_str(&format!("    const {in_ty}* in{i},\n"));
    }
    s.push_str(&format!(
        "    {in_ty}* out,\n    long long outer,\n    long long k_in,\n    long long k_out,\n    long long inner"
    ));
    s.push_str(&param_args_of(&[pre, post], fp));
    s.push_str(")\n{\n");
    s.push_str("    #pragma clang fp contract(off)\n");
    s.push_str("    const long long total = outer * k_out * inner;\n");
    s.push_str(
        "    for (long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x; t < total;\n         \
         t += (long long)gridDim.x * blockDim.x) {\n",
    );
    s.push_str("        const long long ob = t / (k_out * inner);\n");
    s.push_str("        const long long rem = t - ob * (k_out * inner);\n");
    s.push_str("        const long long o = rem / inner;\n");
    s.push_str("        const long long ib = rem - o * inner;\n");
    s.push_str("        const long long base = ob * k_in * inner + ib;\n");
    // `unsigned_c` exists only for integer dtypes: a float window never asks for it.
    let t = fp.c();
    let u = if fp.is_int() { fp.unsigned_c() } else { "" };
    let by_compare = matches!(op, ReduceOp::Max | ReduceOp::Min);
    if fp.is_int() && !by_compare {
        let init = if matches!(op, ReduceOp::Prod) {
            "1"
        } else {
            "0"
        };
        s.push_str(&format!("        {u} acc = ({u}){init};\n"));
    } else if fp.is_int() {
        s.push_str(&format!("        {t} acc = 0;\n"));
    } else {
        let init = if matches!(op, ReduceOp::Prod) {
            "1.0"
        } else {
            "0.0"
        };
        s.push_str(&format!("        double acc = {init};\n"));
    }
    s.push_str("        long long cnt = 0;\n        bool have = false;\n");
    s.push_str(&format!(
        "        for (int kk = 0; kk < {size}; ++kk) {{\n            \
         const long long p = o * {stride} - {pad_lo} + (long long)kk * {dilation};\n            \
         if (p < 0 || p >= k_in) {{ continue; }}\n"
    ));
    for decl in &prelude {
        s.push_str(&format!("            {decl}\n"));
    }
    if fp.is_int() {
        // The oracle folds integers exactly and wraps: Sum/Prod in the unsigned type of the same
        // width (C++ signed overflow is undefined), Max/Min compare in the dtype itself. A window
        // with no in-bounds tap is refused by the reader, so no empty-window value is spelled.
        s.push_str(&format!("            {t} v = ({t})({root});\n"));
        match op {
            ReduceOp::Sum => s.push_str(&format!("            acc = acc + ({u})v;\n")),
            ReduceOp::Prod => s.push_str(&format!("            acc = acc * ({u})v;\n")),
            ReduceOp::Max => s.push_str("            if (!have || v > acc) { acc = v; }\n"),
            ReduceOp::Min => s.push_str("            if (!have || v < acc) { acc = v; }\n"),
            _ => unreachable!("checked above"),
        }
    } else {
        s.push_str(&format!("            double v = (double)({root});\n"));
        match op {
            ReduceOp::Sum | ReduceOp::Mean => s.push_str("            acc = acc + v;\n"),
            ReduceOp::Prod => s.push_str("            acc = acc * v;\n"),
            ReduceOp::Max => {
                s.push_str("            if (!have || v != v || v > acc) { acc = v; }\n");
            }
            ReduceOp::Min => {
                s.push_str("            if (!have || v != v || v < acc) { acc = v; }\n");
            }
            _ => unreachable!("checked above"),
        }
    }
    s.push_str("            cnt += 1;\n            have = true;\n        }\n");
    s.push_str("        (void)cnt;\n        (void)have;\n");
    let fin = match op {
        _ if fp.is_int() => "acc".to_string(),
        ReduceOp::Mean if count_include_pad => format!("acc / (double){size}"),
        ReduceOp::Mean => "(cnt > 0) ? (acc / (double)cnt) : 0.0".to_string(),
        ReduceOp::Max => "have ? acc : -__builtin_inf()".to_string(),
        ReduceOp::Min => "have ? acc : __builtin_inf()".to_string(),
        _ => "acc".to_string(),
    };
    // The epilogue reads the folded value `res` at the compute type, as the oracle's `Reduced(0)`.
    let value = if post_identity {
        fin
    } else {
        s.push_str(&format!("        const {t} res = ({t})({fin});\n"));
        for decl in &post_prelude {
            s.push_str(&format!("        {decl}\n"));
        }
        post_root
    };
    match &half {
        Some(h) => s.push_str(&format!(
            "        out[t] = {}((float)({value}));\n    }}\n}}\n",
            h.store
        )),
        None => s.push_str(&format!(
            "        out[t] = ({})({value});\n    }}\n}}\n",
            fp.c()
        )),
    }
    Ok(GeneratedKernel::new(name, s))
}

/// `base + c0*s0 + c1*s1 + ...` over the axes that are not broadcast (`stride` is `"s0"` for the
/// per-operand argument names `s0_0`, `s0_1`, ...). A broadcast axis has stride 0 and drops out;
/// no axis left is the constant `0`.
fn strided_offset(o: unpopped_vocab::OperandKey, stride: &str, rank: usize) -> String {
    let terms: Vec<String> = (0..rank)
        .filter(|&d| !o.bcast.is_set(d as u8))
        .map(|d| format!("c{d}*{stride}_{d}"))
        .collect();
    if terms.is_empty() {
        "0".to_string()
    } else {
        terms.join(" + ")
    }
}

/// The strided elementwise cell (`Schedule::Strided`, `Access::Elementwise`) at `f32`/`f64` and
/// `i32`/`i64`/`u32`/`u64`: one
/// grid-stride loop over the `n` output elements, each unravelled row-major (last axis fastest)
/// into coordinates `c0..c{rank-1}` against the iteration shape, then every input and the output
/// addressed by its own element strides, so a transposed, sliced or broadcast operand is read in
/// place. A broadcast axis drops its term; an operand broadcast on every axis is loaded once
/// before the loop. A `Coord(d)` leaf reads `c{d}`. Spelling follows the argument names of
/// `baracuda-cuda-emit`'s strided kernel so a runner can share them.
///
/// Launch ABI (a stated contract, not a checked one; element strides, not bytes):
/// `(in0.., out, shape0..shape{rank-1}, s{i}_{d} for each input i and axis d, so_0..so_{rank-1},
/// n, params..)`. Views and scatter are refused by `check_plan_shape`. A gather (`ReadIndex::Indexed`, one
/// gathered input; f32/f64 and the integer dtypes) takes the index operand as an `int`/`long long` pointer, adds
/// `long long gext` (the data extent on the gathered axis) between `so_*` and the offsets, suffixes the name
/// with the index dtype (`_i32`/`_i64`), clamps the load address, and applies the out-of-range policy to the
/// store (Skip leaves the cell, ZeroFill stores 0, Clamp stores the clamped read). A runtime base offset adds
/// `long long off{i}` (runtime inputs, ascending) then `offo` between `so_*` and `n`, bumps the
/// pointers at entry, and suffixes the kernel name (`_off1o`), as `baracuda-cuda-emit` does;
/// halves go to `emit_narrow_strided`. Text only: UNVERIFIED against a HIP compiler.
fn emit_strided(plan: &KernelPlan<'_>, fp: Fp) -> Result<GeneratedKernel, LowerError> {
    require_elementwise(plan)?;
    let rank = usize::from(plan.key.rank);
    let n_in = usize::from(plan.n_inputs);
    let offs = runtime_offsets(plan);
    // The single gathered input: `(g, index operand, axis, oob, index dtype)`. The index dtype
    // rides the kernel name (`_i32`/`_i64`), as in `baracuda-cuda-emit`.
    let gather = unpopped::plan::gather_of(plan.read_index);
    let index_ctype = |dt: ElementKind| match dt {
        ElementKind::I32 => Ok("int"),
        ElementKind::I64 => Ok("long long"),
        other => Err(shape(format!(
            "hip backend: gather index dtype {other:?}; only i32 and i64 are spelled"
        ))),
    };
    let idx_infix = match gather {
        Some((_, _, _, _, idt)) => {
            index_ctype(idt)?;
            format!("_{}", format!("{idt:?}").to_lowercase())
        }
        None => String::new(),
    };
    let name = format!(
        "rockfish_hip_{}_{}{}{}",
        plan.op_name,
        fp.tag(),
        idx_infix,
        offs.name_suffix()
    );
    let full_bcast =
        |k: usize| rank > 0 && (0..rank).all(|d| plan.key.operands[k].bcast.is_set(d as u8));
    if let Some((g, idx_op, axis, _, _)) = gather
        && (usize::from(axis) >= rank || full_bcast(g) || usize::from(idx_op) >= n_in)
    {
        return Err(shape(format!(
            "hip backend: op '{}' has a gather whose axis, operand or index slot the plan gate \
             should have refused",
            plan.op_name
        )));
    }
    let (prelude, root) = lower_expr_coords(
        plan,
        fp,
        plan.body,
        &|idx| {
            let k = usize::from(idx);
            if full_bcast(k) {
                format!("h{k}")
            } else {
                format!("in{k}[o{k}]")
            }
        },
        rank,
    )?;
    let mut s = String::new();
    s.push_str(&format!(
        "// Generated by rockfish-hip-emit (hip backend) - do not edit.\n// op: {} (strided) | cell: {}\n",
        plan.op_name,
        plan.key.to_token()
    ));
    s.push_str("#include <hip/hip_runtime.h>\n\n");
    s.push_str(&fp.helpers(&format!("{}\n{root}", prelude.join("\n"))));
    s.push_str(&format!("extern \"C\" __global__ void {name}(\n"));
    for i in 0..n_in {
        // The index operand is an integer tensor: its pointer takes the index type.
        let ptype = match gather {
            Some((_, idx_op, _, _, idt)) if usize::from(idx_op) == i => index_ctype(idt)?,
            _ => fp.c(),
        };
        s.push_str(&format!("    const {ptype}* in{i},\n"));
    }
    s.push_str(&format!("    {}* out,\n", fp.c()));
    for d in 0..rank {
        s.push_str(&format!("    long long shape{d},\n"));
    }
    for i in 0..n_in {
        for d in 0..rank {
            s.push_str(&format!("    long long s{i}_{d},\n"));
        }
    }
    for d in 0..rank {
        s.push_str(&format!("    long long so_{d},\n"));
    }
    // The gathered operand's extent along the gathered axis (the out-of-range bound), between
    // `so_*` and the offsets, as in `baracuda-cuda-emit`.
    if gather.is_some() {
        s.push_str("    long long gext,\n");
    }
    s.push_str(&offs.args());
    s.push_str("    long long n");
    s.push_str(&param_args(plan.body, fp));
    s.push_str(")\n{\n");
    s.push_str("    #pragma clang fp contract(off)\n");
    s.push_str(&offs.bumps());
    for k in 0..n_in {
        let is_index = matches!(gather, Some((_, idx_op, _, _, _)) if usize::from(idx_op) == k);
        if full_bcast(k) && !is_index {
            s.push_str(&format!("    const {} h{k} = in{k}[0];\n", fp.c()));
        }
    }
    s.push_str(
        "    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n;\n         \
         i += (long long)gridDim.x * blockDim.x) {\n",
    );
    s.push_str("        long long lin = i;\n");
    for d in (0..rank).rev() {
        s.push_str(&format!(
            "        long long c{d} = lin % shape{d};\n        lin /= shape{d};\n"
        ));
    }
    // GATHER pre-pass: load the index through its own strides, clamp it into `[0, gext - 1]` for
    // the data load (always in bounds for a non-empty axis), and keep `goob` for the store. A
    // negative index is out of range (no from-end wrap).
    if let Some((g, idx_op, axis, oob, _)) = gather {
        let idx_op = usize::from(idx_op);
        let ioff = strided_offset(plan.key.operands[idx_op], &format!("s{idx_op}"), rank);
        s.push_str(&format!("        long long gidx_off = {ioff};\n"));
        s.push_str(&format!(
            "        long long gidx_raw = (long long)in{idx_op}[gidx_off];\n"
        ));
        s.push_str(
            "        long long gidx_clamped = gidx_raw < 0 ? 0 : (gidx_raw >= gext ? gext - 1 : gidx_raw);\n",
        );
        if matches!(oob, OobPolicy::Skip | OobPolicy::ZeroFill) {
            s.push_str("        bool goob = (gidx_raw < 0) || (gidx_raw >= gext);\n");
        }
        // The gathered operand's offset: `gidx_clamped` replaces `c{axis}` in the axis term.
        let o = plan.key.operands[g];
        let terms: Vec<String> = (0..rank)
            .filter_map(|d| {
                if d == usize::from(axis) {
                    Some(format!("(gidx_clamped)*s{g}_{d}"))
                } else if o.bcast.is_set(d as u8) {
                    None
                } else {
                    Some(format!("c{d}*s{g}_{d}"))
                }
            })
            .collect();
        s.push_str(&format!(
            "        long long o{g} = {};\n",
            terms.join(" + ")
        ));
    }
    for (k, operand) in plan.key.operands.iter().enumerate().take(n_in) {
        let handled =
            matches!(gather, Some((g, idx_op, _, _, _)) if k == g || usize::from(idx_op) == k);
        if !full_bcast(k) && !handled {
            let off = strided_offset(*operand, &format!("s{k}"), rank);
            s.push_str(&format!("        long long o{k} = {off};\n"));
        }
    }
    let oo = strided_offset(plan.key.operands[n_in], "so", rank);
    s.push_str(&format!("        long long oo = {oo};\n"));
    for decl in &prelude {
        s.push_str(&format!("        {decl}\n"));
    }
    // The out-of-range policy shapes only the store: Skip leaves the cell, ZeroFill stores 0,
    // Clamp always stores the clamped-index value.
    match gather {
        Some((_, _, _, OobPolicy::Skip, _)) => {
            s.push_str(&format!(
                "        if (!goob) out[oo] = {root};\n    }}\n}}\n"
            ));
        }
        Some((_, _, _, OobPolicy::ZeroFill, _)) => {
            let zero = if fp.is_int() {
                "0"
            } else if matches!(fp, Fp::F32) {
                "0.0f"
            } else {
                "0.0"
            };
            s.push_str(&format!(
                "        out[oo] = goob ? ({zero}) : ({root});\n    }}\n}}\n"
            ));
        }
        _ => s.push_str(&format!("        out[oo] = {root};\n    }}\n}}\n")),
    }
    Ok(GeneratedKernel::new(name, s))
}

fn declined_op(op: DeclinedOp, why: &str) -> Result<Spelling, LowerError> {
    Ok(Spelling::Declined(Decline::UnsupportedOp {
        op,
        why: why.to_string(),
    }))
}

/// The unary operations spelled, as `f32` C library calls available in HIP device code.
/// A [`UnaryOp`] with no arm is declined. Notable absences, each because the IR's definition
/// and the C library function are not obviously the same function (or no spelling has been
/// decided): `Round` (ties-to-even vs C `roundf`, ties away), `Sign`, `Relu`/`Step`/`Sigmoid`/
/// `Gelu`/`Silu` (compositions), `Rsqrt`/`Recip`/`Sqr` (an accuracy or form decision),
/// `Erf` and the hyperbolic/inverse families (library availability unchecked).
fn unary(fp: Fp, op: UnaryOp, x: &str) -> Result<Spelling, LowerError> {
    let f = |name: &str| Ok(Spelling::Spelled(format!("{name}{}({x})", fp.sfx())));
    match op {
        UnaryOp::Neg => Ok(Spelling::Spelled(format!("(-{x})"))),
        UnaryOp::Abs => f("fabs"),
        UnaryOp::Sqrt => f("sqrt"),
        UnaryOp::Exp => f("exp"),
        UnaryOp::Log => f("log"),
        UnaryOp::Tanh => f("tanh"),
        UnaryOp::Sin => f("sin"),
        UnaryOp::Cos => f("cos"),
        UnaryOp::Floor => f("floor"),
        UnaryOp::Ceil => f("ceil"),
        UnaryOp::Trunc => f("trunc"),
        UnaryOp::Exp2 => f("exp2"),
        // The 15 unary members of the libm set (Unpopped 0.66.0). Each name is the C / CUDA name the
        // IR's doc cites, which HIP's device math library also provides. UNVERIFIED: no HIP header
        // declaring these is vendored here and nothing was compiled or run on a device.
        UnaryOp::Erfinv => f("erfinv"),
        UnaryOp::Erfcinv => f("erfcinv"),
        UnaryOp::Erfcx => f("erfcx"),
        UnaryOp::Normcdf => f("normcdf"),
        UnaryOp::Normcdfinv => f("normcdfinv"),
        UnaryOp::Tgamma => f("tgamma"),
        UnaryOp::Sinpi => f("sinpi"),
        UnaryOp::Cospi => f("cospi"),
        UnaryOp::J0 => f("j0"),
        UnaryOp::J1 => f("j1"),
        UnaryOp::Y0 => f("y0"),
        UnaryOp::Y1 => f("y1"),
        UnaryOp::CylBesselI0 => f("cyl_bessel_i0"),
        UnaryOp::CylBesselI1 => f("cyl_bessel_i1"),
        // Ties away from zero (C `round`), not `Round` (rint, ties to even).
        UnaryOp::RoundAway => f("round"),
        other => declined_op(
            DeclinedOp::Unary(other),
            "no HIP spelling decided for this unary op in rockfish-hip-emit",
        ),
    }
}

/// The binary operations spelled. `FmaxIeee`/`FminIeee` are C `fmaxf`/`fminf` (NaN-suppressing);
/// the NaN-propagating `Max`/`Min` are different functions and are declined, as are the
/// comparisons, remainders, `Nextafter`, and every integer, bitwise and logical op.
fn binary(fp: Fp, op: BinaryOp, a: &str, b: &str) -> Result<Spelling, LowerError> {
    let f = |name: &str| Ok(Spelling::Spelled(format!("{name}{}({a}, {b})", fp.sfx())));
    match op {
        // NaN-propagating, A on ties (`>=` / `<=`): the IR's `Max` / `Min`, which are not C
        // `fmaxf` / `fminf` (those suppress NaN). Operands appear three times, so they must be
        // side-effect free; every expression this emitter builds is.
        BinaryOp::Max => Ok(Spelling::Spelled(format!(
            "({a} != {a} ? {a} : ({b} != {b} ? {b} : ({a} >= {b} ? {a} : {b})))"
        ))),
        BinaryOp::Min => Ok(Spelling::Spelled(format!(
            "({a} != {a} ? {a} : ({b} != {b} ? {b} : ({a} <= {b} ? {a} : {b})))"
        ))),
        BinaryOp::FmaxIeee => f("fmax"),
        BinaryOp::FminIeee => f("fmin"),
        BinaryOp::Pow => f("pow"),
        BinaryOp::Atan2 => f("atan2"),
        BinaryOp::Copysign => f("copysign"),
        // The 7 binary members of the libm set (Unpopped 0.66.0); UNVERIFIED as for `unary`.
        BinaryOp::Hypot => f("hypot"),
        BinaryOp::Rhypot => f("rhypot"),
        // IEEE remainder (ties to even), C `remainder`; not `fmod`.
        BinaryOp::RemIeee => f("remainder"),
        BinaryOp::Fdim => f("fdim"),
        // The IR carries the exponent / order as an integer-valued float (the type gate refuses
        // anything else), so it is cast to `int` at the call.
        BinaryOp::Ldexp => Ok(Spelling::Spelled(format!(
            "ldexp{}({a}, (int)({b}))",
            fp.sfx()
        ))),
        BinaryOp::Jn => Ok(Spelling::Spelled(format!(
            "jn{}((int)({a}), {b})",
            fp.sfx()
        ))),
        BinaryOp::Yn => Ok(Spelling::Spelled(format!(
            "yn{}((int)({a}), {b})",
            fp.sfx()
        ))),
        other => declined_op(
            DeclinedOp::Binary(other),
            "no HIP spelling decided for this binary op in rockfish-hip-emit",
        ),
    }
}

fn arith(op: ArithOp, a: &str, b: &str) -> Result<Spelling, LowerError> {
    let sym = match op {
        ArithOp::Add => "+",
        ArithOp::Sub => "-",
        ArithOp::Mul => "*",
        ArithOp::Div => "/",
        other => {
            return declined_op(
                DeclinedOp::Arith(other),
                "no HIP spelling for this arithmetic node",
            );
        }
    };
    Ok(Spelling::Spelled(format!("({a} {sym} {b})")))
}

/// A literal of the compute type for a body constant.
///
/// The IR defines a constant at a compute dtype as rounded to that dtype, round to nearest
/// even (`unpopped::optimize::Compute`: "the bits the device would hold"), and `generate` does
/// not run the optimizer, so an authored `0.1` arrives here as the `f64` `0.1`. At `f32`,
/// spelling `(v as f32)` with an `f` suffix is that same rounding done once, here, and the
/// printed digits are the shortest that name that exact `f32`, so the compiler's own
/// decimal-to-float conversion lands on the same bits. At `f64` the value is already the f64 and
/// is printed unsuffixed (a `double` literal in C++), shortest round-trip digits.
///
/// Refused rather than approximated: a non-finite value (`NAN`/`INFINITY` are macros whose HIP
/// availability is unchecked), a finite value that overflows `f32` to infinity, and a nonzero
/// value that underflows to zero. Those change the value's class, which rounding does not.
fn constant(fp: Fp, v: f64) -> Result<Spelling, LowerError> {
    let (lit, negative) = match fp {
        Fp::F32 => {
            let narrowed = v as f32;
            if !v.is_finite() || !narrowed.is_finite() || (v != 0.0 && narrowed == 0.0) {
                return declined_op(
                    DeclinedOp::Constant,
                    "constant is non-finite, overflows f32, or underflows f32 to zero",
                );
            }
            (format!("{narrowed:?}f"), narrowed.is_sign_negative())
        }
        Fp::F64 => {
            if !v.is_finite() {
                return declined_op(DeclinedOp::Constant, "constant is non-finite");
            }
            (format!("{v:?}"), v.is_sign_negative())
        }
        Fp::I32 | Fp::I64 | Fp::U32 | Fp::U64 => {
            return declined_op(DeclinedOp::Constant, "a float Const at an integer dtype");
        }
    };
    // Debug of a float is always a literal body ("1.0", "0.1", "1e-7"); a negative value is
    // parenthesised so it can follow any operator.
    Ok(Spelling::Spelled(if negative {
        format!("({lit})")
    } else {
        lit
    }))
}

/// `Add`/`Sub`/`Mul` and the total `Div` at an integer compute dtype. Signed `+ - *` wrap in two's
/// complement through the unsigned type (C++ signed overflow is undefined); unsigned wrap natively.
fn int_arith(fp: Fp, op: ArithOp, a: &str, b: &str) -> Result<Spelling, LowerError> {
    let (t, u) = (fp.c(), fp.unsigned_c());
    let wrap = |sym: &str| {
        if fp.is_signed() {
            Spelling::Spelled(format!("(({t})(({u}){a} {sym} ({u}){b}))"))
        } else {
            Spelling::Spelled(format!("({a} {sym} {b})"))
        }
    };
    Ok(match op {
        ArithOp::Add => wrap("+"),
        ArithOp::Sub => wrap("-"),
        ArithOp::Mul => wrap("*"),
        ArithOp::Div => Spelling::Spelled(format!("rockfish_div_{}({a}, {b})", fp.tag())),
        other => {
            return declined_op(
                DeclinedOp::Arith(other),
                "no HIP spelling for this integer arithmetic node",
            );
        }
    })
}

/// The integer binary ops the plan gate admits at an integer compute dtype: the bitwise three,
/// the total `Shl`/`Shr`, the comparisons and `Max`/`Min` (Unpopped 0.45.17 admits integer
/// `Max`/`Min`). Everything else (the logical ops, the float functions) is a typed decline.
fn int_binary(fp: Fp, op: BinaryOp, a: &str, b: &str) -> Result<Spelling, LowerError> {
    Ok(match op {
        BinaryOp::BitAnd => Spelling::Spelled(format!("({a} & {b})")),
        BinaryOp::BitOr => Spelling::Spelled(format!("({a} | {b})")),
        BinaryOp::BitXor => Spelling::Spelled(format!("({a} ^ {b})")),
        BinaryOp::Shl => Spelling::Spelled(format!("rockfish_shl_{}({a}, {b})", fp.tag())),
        BinaryOp::Shr => Spelling::Spelled(format!("rockfish_shr_{}({a}, {b})", fp.tag())),
        // Integers have no NaN: a plain compare is the whole definition (operands are pure).
        BinaryOp::Max => Spelling::Spelled(format!("(({a}) > ({b}) ? ({a}) : ({b}))")),
        BinaryOp::Min => Spelling::Spelled(format!("(({a}) < ({b}) ? ({a}) : ({b}))")),
        // A comparison is exactly 1 or 0 in the compute type (the IR's `Cmp*` rule); integer
        // operands have no NaN, so the C operator is the whole definition.
        BinaryOp::CmpEq => int_cmp(fp, "==", a, b),
        BinaryOp::CmpNe => int_cmp(fp, "!=", a, b),
        BinaryOp::CmpLt => int_cmp(fp, "<", a, b),
        BinaryOp::CmpLe => int_cmp(fp, "<=", a, b),
        BinaryOp::CmpGt => int_cmp(fp, ">", a, b),
        BinaryOp::CmpGe => int_cmp(fp, ">=", a, b),
        other => {
            return declined_op(
                DeclinedOp::Binary(other),
                "no HIP spelling decided for this binary op at an integer dtype",
            );
        }
    })
}

fn int_cmp(fp: Fp, c_op: &str, a: &str, b: &str) -> Spelling {
    Spelling::Spelled(format!("(({a} {c_op} {b}) ? ({t})1 : ({t})0)", t = fp.c()))
}

/// An exact integer literal of the compute type. The type must be the kernel's own; a value
/// outside its range, or a negative one for an unsigned type, is declined, never wrapped. The
/// signed minimum is spelled `(-MAX - 1)` because `-MIN` is not a literal.
fn int_const(fp: Fp, v: i128, t: ElementKind) -> Result<Spelling, LowerError> {
    let decline = |why: &str| declined_op(DeclinedOp::Integer, why);
    if !fp.is_int() || t != fp.kind() {
        return decline("a ConstInt must have the kernel's own integer compute type");
    }
    let lit = match fp {
        Fp::I32 => match i32::try_from(v) {
            Ok(i32::MIN) => "(-2147483647 - 1)".to_string(),
            Ok(x) if x < 0 => format!("({x})"),
            Ok(x) => format!("{x}"),
            Err(_) => return decline("ConstInt is outside the i32 range"),
        },
        Fp::I64 => match i64::try_from(v) {
            Ok(i64::MIN) => "(-9223372036854775807LL - 1)".to_string(),
            Ok(x) if x < 0 => format!("({x}LL)"),
            Ok(x) => format!("{x}LL"),
            Err(_) => return decline("ConstInt is outside the i64 range"),
        },
        Fp::U32 => match u32::try_from(v) {
            Ok(x) => format!("{x}u"),
            Err(_) => return decline("ConstInt is outside the u32 range"),
        },
        Fp::U64 => match u64::try_from(v) {
            Ok(x) => format!("{x}ull"),
            Err(_) => return decline("ConstInt is outside the u64 range"),
        },
        Fp::F32 | Fp::F64 => unreachable!("is_int checked above"),
    };
    Ok(Spelling::Spelled(lit))
}

/// The type a kernel computes in. The type name, the math-function suffix and the
/// literal spelling follow from it; nothing else in the emitter is dtype-specific.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Fp {
    F32,
    F64,
    I32,
    I64,
    U32,
    U64,
}

impl Fp {
    fn of(kind: ElementKind) -> Option<Fp> {
        match kind {
            ElementKind::F32 => Some(Fp::F32),
            ElementKind::F64 => Some(Fp::F64),
            ElementKind::I32 => Some(Fp::I32),
            ElementKind::I64 => Some(Fp::I64),
            ElementKind::U32 => Some(Fp::U32),
            ElementKind::U64 => Some(Fp::U64),
            _ => None,
        }
    }

    fn kind(self) -> ElementKind {
        match self {
            Fp::F32 => ElementKind::F32,
            Fp::F64 => ElementKind::F64,
            Fp::I32 => ElementKind::I32,
            Fp::I64 => ElementKind::I64,
            Fp::U32 => ElementKind::U32,
            Fp::U64 => ElementKind::U64,
        }
    }

    fn is_int(self) -> bool {
        matches!(self, Fp::I32 | Fp::I64 | Fp::U32 | Fp::U64)
    }

    fn is_signed(self) -> bool {
        matches!(self, Fp::I32 | Fp::I64)
    }

    /// The C literal of this integer dtype's most negative (`most_negative`) or most positive
    /// value: the scan identity of `Max` and `Min` (Unpopped's `int_extreme`).
    fn extreme(self, most_negative: bool) -> &'static str {
        match (self, most_negative) {
            (Fp::I32, true) => "(-2147483647 - 1)",
            (Fp::I32, false) => "2147483647",
            (Fp::I64, true) => "(-9223372036854775807LL - 1)",
            (Fp::I64, false) => "9223372036854775807LL",
            (Fp::U32, true) | (Fp::U64, true) => "0",
            (Fp::U32, false) => "4294967295u",
            (Fp::U64, false) => "18446744073709551615ull",
            (Fp::F32 | Fp::F64, _) => unreachable!("only integer types have an integer extreme"),
        }
    }

    /// The unsigned type of the same width (the type itself when already unsigned).
    fn unsigned_c(self) -> &'static str {
        match self {
            Fp::I32 | Fp::U32 => "unsigned int",
            Fp::I64 | Fp::U64 => "unsigned long long",
            Fp::F32 | Fp::F64 => unreachable!("only integer types have an unsigned form"),
        }
    }

    /// The `__device__` helpers whose names appear in `body`, as source text ending in a blank
    /// line (empty for a float kernel or a body that uses none). The total integer rule of
    /// Unpopped's `docs/int-div-shift-semantics.md`: a zero divisor gives the dividend, signed
    /// `MIN / -1` gives `MIN`, the shift count is `count & (N - 1)` and `<<` runs through the
    /// unsigned type. The division sits in a conditional arm so it is not evaluated when a guard
    /// fails.
    fn helpers(self, body: &str) -> String {
        if !self.is_int() {
            return String::new();
        }
        let (t, u, tag) = (self.c(), self.unsigned_c(), self.tag());
        let (mask, min) = match self {
            Fp::I32 => ("31u", "(-2147483647 - 1)"),
            Fp::I64 => ("63ull", "(-9223372036854775807LL - 1)"),
            Fp::U32 => ("31u", ""),
            _ => ("63ull", ""),
        };
        let mut out = String::new();
        let mut add = |name: &str, args: &str, expr: String| {
            let full = format!("rockfish_{name}_{tag}");
            if body.contains(&full) {
                out.push_str(&format!(
                    "static __device__ __forceinline__ {t} {full}({args})\n{{\n    return {expr};\n}}\n\n"
                ));
            }
        };
        let args = format!("{t} a, {t} b");
        if self.is_signed() {
            add(
                "div",
                &args,
                format!("b == 0 ? a : ((a == {min} && b == -1) ? a : a / b)"),
            );
            add("shl", &args, format!("({t})(({u})a << (({u})b & {mask}))"));
            add("shr", &args, format!("a >> (({u})b & {mask})"));
        } else {
            add("div", &args, "b == 0 ? a : a / b".to_string());
            add("shl", &args, format!("a << (b & {mask})"));
            add("shr", &args, format!("a >> (b & {mask})"));
        }
        out
    }

    /// The C++ type name.
    fn c(self) -> &'static str {
        match self {
            Fp::F32 => "float",
            Fp::F64 => "double",
            Fp::I32 => "int",
            Fp::I64 => "long long",
            Fp::U32 => "unsigned int",
            Fp::U64 => "unsigned long long",
        }
    }

    /// The kernel-name suffix.
    fn tag(self) -> &'static str {
        match self {
            Fp::F32 => "f32",
            Fp::F64 => "f64",
            Fp::I32 => "i32",
            Fp::I64 => "i64",
            Fp::U32 => "u32",
            Fp::U64 => "u64",
        }
    }

    /// The C math-function suffix: `sqrtf` for `float`, `sqrt` for `double`.
    fn sfx(self) -> &'static str {
        match self {
            Fp::F32 => "f",
            Fp::F64 | Fp::I32 | Fp::I64 | Fp::U32 | Fp::U64 => "",
        }
    }

    fn zero(self) -> &'static str {
        match self {
            Fp::F32 => "0.0f",
            Fp::F64 => "0.0",
            Fp::I32 | Fp::I64 | Fp::U32 | Fp::U64 => "0",
        }
    }
}
