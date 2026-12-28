// SPDX-License-Identifier: MIT OR Apache-2.0
//! Safe Rust layer over AMD rocFFT.
//!
//! A [`Plan`] is made from a [`PlanSpec`] on a `rockfish-hip` device and,
//! optionally, a [`rockfish_hip::Stream`]; [`Plan::execute`] and
//! [`Plan::execute_in_place`] transform data held in
//! [`rockfish_hip::DeviceBuffer`]s of `f32` or `f64`. Nothing links against
//! ROCm at build time, and rocFFT is optional: a machine without it gets
//! [`Error::Load`].
//!
//! # Data layout
//!
//! Only rocFFT's default, contiguous layout is offered. `lengths[0]` is the
//! fastest-moving dimension, and the `batch` transforms follow one another.
//! Complex values are interleaved (real, imaginary), so a complex buffer holds
//! two values of `T` per element. A real transform's complex side has
//! `lengths[0] / 2 + 1` elements along the first dimension. In-place real
//! transforms are not offered.
//!
//! Every spec, buffer length and device mismatch is checked before rocFFT is
//! called, and reported as [`Error::Misuse`].
//!
//! **UNVERIFIED.** No plan has been created or executed on any machine, the
//! `rockfish-rocfft-sys` library names and symbols have not been checked against
//! an install, and the default layout above is assumed, not measured. Only the
//! argument checks are tested.

mod error;
mod plan;

use std::sync::{Mutex, OnceLock, PoisonError};

use rockfish_rocfft_sys::RocfftApi;

pub use error::{Error, Result, builtin_name};
pub use plan::{FftElement, Plan, PlanSpec, Transform};
pub use rockfish_core::LoadError;

/// The process-wide rocFFT table, loading the library and calling
/// `rocfft_setup` on first use. `rocfft_cleanup` is never called.
///
/// A failure is not cached, so installing rocFFT and calling again works.
pub fn rocfft() -> Result<&'static RocfftApi> {
    static API: OnceLock<RocfftApi> = OnceLock::new();
    static INIT: Mutex<()> = Mutex::new(());
    if let Some(api) = API.get() {
        return Ok(api);
    }
    let _guard = INIT.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(api) = API.get() {
        return Ok(api);
    }
    let api = RocfftApi::load()?;
    let setup = api.rocfft_setup()?;
    // SAFETY: no arguments; the lock makes this the only setup in progress.
    error::check("rocfft_setup", unsafe { setup() })?;
    Ok(API.get_or_init(|| api))
}
