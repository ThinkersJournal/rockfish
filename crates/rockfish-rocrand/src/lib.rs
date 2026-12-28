// SPDX-License-Identifier: MIT OR Apache-2.0
//! Safe Rust layer over AMD rocRAND (the host API).
//!
//! A [`Generator`] is made on a `rockfish-hip` device and, optionally, a
//! [`rockfish_hip::Stream`]; its `fill` methods fill whole
//! [`rockfish_hip::DeviceBuffer`]s with uniform, normal, log-normal, Poisson or
//! raw integer values. Nothing links against ROCm at build time, and rocRAND is
//! optional: a machine without it gets [`Error::Load`].
//!
//! Only the pseudorandom generators are offered: no quasirandom ones, custom
//! discrete distributions or half precision. Distribution parameters and the
//! device are checked before rocRAND is called, and reported as
//! [`Error::Misuse`]. Some generators also restrict the count or alignment of a
//! request; rocRAND reports that as [`Error::Api`].
//!
//! **UNVERIFIED.** No generator has been created on any machine, no number has
//! been generated, and the `rockfish-rocrand-sys` library names and symbols
//! have not been checked against an install. Only the argument checks are
//! tested.

mod error;
mod generator;

use std::sync::{Mutex, OnceLock, PoisonError};

use rockfish_rocrand_sys::RocrandApi;

pub use error::{Error, Result, builtin_name};
pub use generator::{Generator, RandomBits, RandomFloat, Rng};
pub use rockfish_core::LoadError;

/// The process-wide rocRAND table, loading the library on first use.
///
/// A failed load is not cached, so installing rocRAND and calling again works.
pub fn rocrand() -> Result<&'static RocrandApi> {
    static API: OnceLock<RocrandApi> = OnceLock::new();
    static INIT: Mutex<()> = Mutex::new(());
    if let Some(api) = API.get() {
        return Ok(api);
    }
    let _guard = INIT.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(api) = API.get() {
        return Ok(api);
    }
    let api = RocrandApi::load()?;
    Ok(API.get_or_init(|| api))
}
