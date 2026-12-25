// SPDX-License-Identifier: MIT OR Apache-2.0
//! The HIP C++ [`unpopped_convert::Frontend`]: the parse side (HIP source -> IR) of Rockfish's
//! HIP C++ ownership (see `docs/DESIGN-R7.md`).
//!
//! Shape follows Baracuda's `baracuda-cuda-parse` (read for structure only; nothing copied): a
//! grammar binding ([`parse_hip`]), a residue list ([`HIP_RESIDUE`]) and a [`HIP`] descriptor. The
//! shared walkers stay in `unpopped_convert`.
//!
//! **Grammar.** No HIP grammar exists on crates.io. This crate binds `tree-sitter-cuda` 0.21,
//! which `tests/convert.rs` shows parses the HIP kernel idioms used there (the corpus is
//! hand-written in that file, and `corpus_parses_without_error_nodes` states which constructs
//! were checked). Anything else is unmeasured.
//!
//! **Not a correctness proof.** The tests are golden vectors for these idioms. A green suite is
//! evidence about them, not about HIP parsing in general. Nothing here compiles or runs HIP.

use tree_sitter::{Parser, Tree};
use unpopped::ir::{BinaryOp, UnaryOp};
use unpopped_convert::Frontend;

/// Parse HIP C++ source into a tree-sitter CST (error-tolerant: constructs the grammar does not
/// know become `ERROR` nodes rather than failing). `None` only if the grammar cannot be loaded or
/// the parse is cancelled.
pub fn parse_hip(src: &str) -> Option<Tree> {
    let mut parser = Parser::new();
    parser
        .set_language(&tree_sitter_cuda::LANGUAGE.into())
        .ok()?;
    parser.parse(src, None)
}

/// HIP constructs the neutral IR does not hold. Their presence (as a substring, checked before
/// parsing) refuses the kernel as inexpressible: shared memory, atomics, barriers and fences,
/// wavefront/lane intrinsics, inline assembly and AMDGCN builtins, library calls, and host-side
/// launch syntax. Substring matching is deliberately conservative: it may refuse a kernel that
/// merely names, say, a variable `plasma` (contains `asm`), never the reverse.
pub const HIP_RESIDUE: &[&str] = &[
    "__shared__",
    "HIP_DYNAMIC_SHARED",
    "atomic",
    "__syncthreads",
    "__threadfence",
    "__shfl",
    "__ballot",
    "__activemask",
    "__lane_id",
    "__builtin_amdgcn",
    "hipblas",
    "rocblas",
    "miopen",
    "hipLaunchKernelGGL",
    "<<<",
    "printf",
    "asm",
];

/// HIP unary math call -> [`UnaryOp`], or `None` (the lift then refuses the call). `Frontend::new` names no math
/// spellings since unpopped 0.166, so HIP supplies its own. Same C names as the table `unpopped-convert` keeps in its
/// tests (MIT OR Apache-2.0, as this crate). A fast-math spelling (`__expf`) is absent on purpose: lifting it to the
/// accurate op would silently strip a numerics-changing choice.
fn hip_unary(name: &str) -> Option<UnaryOp> {
    Some(match name {
        "expf" => UnaryOp::Exp,
        "logf" => UnaryOp::Log,
        "sqrtf" | "__fsqrt_rn" => UnaryOp::Sqrt,
        "rsqrtf" => UnaryOp::Rsqrt,
        "fabsf" | "fabs" | "abs" => UnaryOp::Abs,
        "tanhf" => UnaryOp::Tanh,
        "sinf" => UnaryOp::Sin,
        "cosf" => UnaryOp::Cos,
        "floorf" => UnaryOp::Floor,
        "ceilf" => UnaryOp::Ceil,
        "truncf" => UnaryOp::Trunc,
        "exp2f" => UnaryOp::Exp2,
        _ => return None,
    })
}

/// HIP binary math call -> [`BinaryOp`], or `None`. `fmaxf`/`fminf` are IEEE NaN-suppressing.
fn hip_binary(name: &str) -> Option<BinaryOp> {
    Some(match name {
        "fmaxf" | "fmax" => BinaryOp::FmaxIeee,
        "fminf" | "fmin" => BinaryOp::FminIeee,
        "pow" | "powf" => BinaryOp::Pow,
        "atan2f" => BinaryOp::Atan2,
        "copysignf" => BinaryOp::Copysign,
        _ => return None,
    })
}

/// HIP: `__global__` kernels, `out` / `in{K}` buffers (the same naming convention as the shared
/// walkers' default), with the math-call tables above (`expf`, `sqrtf`, ...).
pub const HIP: Frontend = Frontend::new("hip", "__global__", HIP_RESIDUE, "out", "in", parse_hip)
    .with_intrinsics(hip_unary, hip_binary);
