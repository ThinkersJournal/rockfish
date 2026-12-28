// SPDX-License-Identifier: MIT OR Apache-2.0
//! Safe Rust layer over AMD hipBLASLt.
//!
//! A [`Handle`] binds hipBLASLt to a `rockfish-hip` device and, optionally, a
//! [`rockfish_hip::Stream`]; [`Handle::gemm`] and [`Handle::gemm_strided_batched`]
//! multiply column-major matrices held in [`rockfish_hip::DeviceBuffer`]s, for
//! `f32`, `f64` and (feature `half`) `half::f16` / `half::bf16`. Nothing links
//! against ROCm at build time, and hipBLASLt is optional: a machine without it
//! gets [`Error::Load`].
//!
//! Every shape, leading dimension, buffer length and device mismatch is checked
//! before hipBLASLt is called, and reported as [`Error::Misuse`].
//!
//! **UNVERIFIED.** No handle has been created and no GEMM has run on any
//! machine. Whether the symbols resolve is what `rockfish-hipblaslt-sys`
//! reports; the call sequence follows the vendored header and AMD's samples.
//! Only the argument checks are tested.

mod error;
mod gemm;
mod handle;

use std::sync::{Mutex, OnceLock, PoisonError};

use rockfish_hipblaslt_sys::HipblasltApi;

pub use error::{Error, Result, builtin_name};
pub use gemm::{GemmElement, Op};
pub use handle::{DEFAULT_MAX_WORKSPACE_BYTES, Handle};
pub use rockfish_core::LoadError;

/// The process-wide hipBLASLt table, loading the library on first use.
///
/// A failed load is not cached, so installing hipBLASLt and calling again works.
pub fn hipblaslt() -> Result<&'static HipblasltApi> {
    static API: OnceLock<HipblasltApi> = OnceLock::new();
    static INIT: Mutex<()> = Mutex::new(());
    if let Some(api) = API.get() {
        return Ok(api);
    }
    let _guard = INIT.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(api) = API.get() {
        return Ok(api);
    }
    let api = HipblasltApi::load()?;
    Ok(API.get_or_init(|| api))
}
