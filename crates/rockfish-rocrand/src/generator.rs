// SPDX-License-Identifier: MIT OR Apache-2.0
//! Generators and the typed fills.

use std::marker::PhantomData;

use rockfish_hip::{Device, DeviceBuffer, DeviceRepr, Stream};
use rockfish_hip_sys::hipStream_t;
use rockfish_rocrand_sys::*;

use crate::error::{Error, Result, check};
use crate::rocrand;

/// Which pseudorandom algorithm a [`Generator`] uses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
#[allow(missing_docs, reason = "the variants are the algorithms' own names")]
pub enum Rng {
    /// rocRAND's default pseudorandom generator.
    #[default]
    Default,
    Xorwow,
    Mrg32k3a,
    Mtgp32,
    Philox4x32x10,
    Mrg31k3p,
    Lfsr113,
    Mt19937,
    ThreeFry2x32x20,
    ThreeFry2x64x20,
    ThreeFry4x32x20,
    ThreeFry4x64x20,
}

impl Rng {
    fn raw(self) -> rocrand_rng_type {
        match self {
            Self::Default => rocrand_rng_type_ROCRAND_RNG_PSEUDO_DEFAULT,
            Self::Xorwow => rocrand_rng_type_ROCRAND_RNG_PSEUDO_XORWOW,
            Self::Mrg32k3a => rocrand_rng_type_ROCRAND_RNG_PSEUDO_MRG32K3A,
            Self::Mtgp32 => rocrand_rng_type_ROCRAND_RNG_PSEUDO_MTGP32,
            Self::Philox4x32x10 => rocrand_rng_type_ROCRAND_RNG_PSEUDO_PHILOX4_32_10,
            Self::Mrg31k3p => rocrand_rng_type_ROCRAND_RNG_PSEUDO_MRG31K3P,
            Self::Lfsr113 => rocrand_rng_type_ROCRAND_RNG_PSEUDO_LFSR113,
            Self::Mt19937 => rocrand_rng_type_ROCRAND_RNG_PSEUDO_MT19937,
            Self::ThreeFry2x32x20 => rocrand_rng_type_ROCRAND_RNG_PSEUDO_THREEFRY2_32_20,
            Self::ThreeFry2x64x20 => rocrand_rng_type_ROCRAND_RNG_PSEUDO_THREEFRY2_64_20,
            Self::ThreeFry4x32x20 => rocrand_rng_type_ROCRAND_RNG_PSEUDO_THREEFRY4_32_20,
            Self::ThreeFry4x64x20 => rocrand_rng_type_ROCRAND_RNG_PSEUDO_THREEFRY4_64_20,
        }
    }
}

mod sealed {
    use super::*;

    pub trait Bits: DeviceRepr {
        const CALL: &'static str;
        /// # Safety
        /// `generator` must be live and `out` must hold `n` values on its device.
        unsafe fn generate(
            api: &RocrandApi,
            generator: rocrand_generator,
            out: *mut Self,
            n: usize,
        ) -> Result<rocrand_status>;
    }

    pub trait Float: DeviceRepr {
        fn finite(self) -> bool;
        fn negative(self) -> bool;
        /// # Safety
        /// As [`Bits::generate`].
        unsafe fn uniform(
            api: &RocrandApi,
            generator: rocrand_generator,
            out: *mut Self,
            n: usize,
        ) -> Result<rocrand_status>;
        /// # Safety
        /// As [`Bits::generate`].
        unsafe fn normal(
            api: &RocrandApi,
            generator: rocrand_generator,
            out: *mut Self,
            n: usize,
            mean: Self,
            stddev: Self,
        ) -> Result<rocrand_status>;
        /// # Safety
        /// As [`Bits::generate`].
        unsafe fn log_normal(
            api: &RocrandApi,
            generator: rocrand_generator,
            out: *mut Self,
            n: usize,
            mean: Self,
            stddev: Self,
        ) -> Result<rocrand_status>;
    }
}

/// An integer type rocRAND fills with raw random bits: `u8`, `u16`, `u32` and
/// `u64`. Sealed.
pub trait RandomBits: sealed::Bits {}

macro_rules! bits {
    ($t:ty, $f:ident) => {
        impl sealed::Bits for $t {
            const CALL: &'static str = stringify!($f);
            unsafe fn generate(
                api: &RocrandApi,
                generator: rocrand_generator,
                out: *mut Self,
                n: usize,
            ) -> Result<rocrand_status> {
                let f = api.$f()?;
                // SAFETY: the caller's contract is this function's.
                Ok(unsafe { f(generator, out, n) })
            }
        }
        impl RandomBits for $t {}
    };
}

bits!(u8, rocrand_generate_char);
bits!(u16, rocrand_generate_short);
bits!(u32, rocrand_generate);
bits!(u64, rocrand_generate_long_long);

/// A floating type the distributions are wired for: `f32` and `f64`. Sealed.
pub trait RandomFloat: sealed::Float {}

macro_rules! float {
    ($t:ty, $uniform:ident, $normal:ident, $log_normal:ident) => {
        impl sealed::Float for $t {
            fn finite(self) -> bool {
                self.is_finite()
            }
            fn negative(self) -> bool {
                self < 0.0
            }
            unsafe fn uniform(
                api: &RocrandApi,
                generator: rocrand_generator,
                out: *mut Self,
                n: usize,
            ) -> Result<rocrand_status> {
                let f = api.$uniform()?;
                // SAFETY: the caller's contract is this function's.
                Ok(unsafe { f(generator, out, n) })
            }
            unsafe fn normal(
                api: &RocrandApi,
                generator: rocrand_generator,
                out: *mut Self,
                n: usize,
                mean: Self,
                stddev: Self,
            ) -> Result<rocrand_status> {
                let f = api.$normal()?;
                // SAFETY: the caller's contract is this function's.
                Ok(unsafe { f(generator, out, n, mean, stddev) })
            }
            unsafe fn log_normal(
                api: &RocrandApi,
                generator: rocrand_generator,
                out: *mut Self,
                n: usize,
                mean: Self,
                stddev: Self,
            ) -> Result<rocrand_status> {
                let f = api.$log_normal()?;
                // SAFETY: the caller's contract is this function's.
                Ok(unsafe { f(generator, out, n, mean, stddev) })
            }
        }
        impl RandomFloat for $t {}
    };
}

float!(
    f32,
    rocrand_generate_uniform,
    rocrand_generate_normal,
    rocrand_generate_log_normal
);
float!(
    f64,
    rocrand_generate_uniform_double,
    rocrand_generate_normal_double,
    rocrand_generate_log_normal_double
);

fn check_shape<T: sealed::Float>(mean: T, stddev: T) -> Result<()> {
    if !mean.finite() {
        return Err(Error::Misuse("the mean is not finite"));
    }
    if !stddev.finite() || stddev.negative() {
        return Err(Error::Misuse(
            "the standard deviation is negative or not finite",
        ));
    }
    Ok(())
}

fn check_lambda(lambda: f64) -> Result<()> {
    if lambda.is_finite() && lambda > 0.0 {
        Ok(())
    } else {
        Err(Error::Misuse("lambda is not a positive finite number"))
    }
}

/// A rocRAND generator bound to one device and, optionally, one stream.
///
/// Fills are queued on the generator's stream (the default stream for
/// [`Generator::new`]) and return before they finish: call
/// [`Generator::synchronize`] before reading results back on the host. The
/// lifetime `'s` ties a generator made by [`Generator::on_stream`] to its
/// stream.
#[derive(Debug)]
pub struct Generator<'s> {
    raw: rocrand_generator,
    device: Device,
    stream: hipStream_t,
    _stream: PhantomData<&'s Stream>,
}

// SAFETY: the generator may move between threads; every call that uses it takes
// `&mut self` or makes its device current on the calling thread first.
// `Generator` is `Send` but not `Sync`.
unsafe impl Send for Generator<'_> {}

impl Generator<'static> {
    /// A generator on `device`'s default stream.
    pub fn new(device: Device, rng: Rng) -> Result<Self> {
        Self::create(device, std::ptr::null_mut(), rng)
    }
}

impl<'s> Generator<'s> {
    /// A generator whose work is queued on `stream`.
    pub fn on_stream(stream: &'s Stream, rng: Rng) -> Result<Self> {
        Self::create(stream.device(), stream.as_raw(), rng)
    }

    fn create(device: Device, stream: hipStream_t, rng: Rng) -> Result<Self> {
        device.set_current()?;
        let api = rocrand()?;
        let create = api.rocrand_create_generator()?;
        let mut raw = std::ptr::null_mut();
        // SAFETY: `raw` is a valid out-pointer for the call.
        check("rocrand_create_generator", unsafe {
            create(&mut raw, rng.raw())
        })?;
        // Owned from here, so a failure below destroys it.
        let generator = Self {
            raw,
            device,
            stream,
            _stream: PhantomData,
        };
        if !stream.is_null() {
            let set = api.rocrand_set_stream()?;
            // SAFETY: the generator is live, and `'s` keeps the stream alive as
            // long as it.
            check("rocrand_set_stream", unsafe { set(generator.raw, stream) })?;
        }
        Ok(generator)
    }

    /// The device this generator works on.
    pub fn device(&self) -> Device {
        self.device
    }

    /// Set the seed.
    pub fn set_seed(&mut self, seed: u64) -> Result<()> {
        self.device.set_current()?;
        let f = rocrand()?.rocrand_set_seed()?;
        // SAFETY: the generator is live.
        check("rocrand_set_seed", unsafe { f(self.raw, seed) })
    }

    /// Set the absolute offset into the sequence.
    pub fn set_offset(&mut self, offset: u64) -> Result<()> {
        self.device.set_current()?;
        let f = rocrand()?.rocrand_set_offset()?;
        // SAFETY: the generator is live.
        check("rocrand_set_offset", unsafe { f(self.raw, offset) })
    }

    /// Fill `out` with raw random bits.
    pub fn fill_bits<T: RandomBits>(&mut self, out: &mut DeviceBuffer<T>) -> Result<()> {
        let (api, ptr, n) = self.target(out)?;
        // SAFETY: the generator is live and `ptr` holds `n` values on its device.
        check(T::CALL, unsafe { T::generate(api, self.raw, ptr, n)? })
    }

    /// Fill `out` with uniform values from the unit interval.
    pub fn fill_uniform<T: RandomFloat>(&mut self, out: &mut DeviceBuffer<T>) -> Result<()> {
        let (api, ptr, n) = self.target(out)?;
        // SAFETY: as `fill_bits`.
        check("rocrand_generate_uniform", unsafe {
            T::uniform(api, self.raw, ptr, n)?
        })
    }

    /// Fill `out` with normally distributed values.
    pub fn fill_normal<T: RandomFloat>(
        &mut self,
        out: &mut DeviceBuffer<T>,
        mean: T,
        stddev: T,
    ) -> Result<()> {
        check_shape(mean, stddev)?;
        let (api, ptr, n) = self.target(out)?;
        // SAFETY: as `fill_bits`.
        check("rocrand_generate_normal", unsafe {
            T::normal(api, self.raw, ptr, n, mean, stddev)?
        })
    }

    /// Fill `out` with log-normally distributed values; `mean` and `stddev` are
    /// those of the underlying normal distribution.
    pub fn fill_log_normal<T: RandomFloat>(
        &mut self,
        out: &mut DeviceBuffer<T>,
        mean: T,
        stddev: T,
    ) -> Result<()> {
        check_shape(mean, stddev)?;
        let (api, ptr, n) = self.target(out)?;
        // SAFETY: as `fill_bits`.
        check("rocrand_generate_log_normal", unsafe {
            T::log_normal(api, self.raw, ptr, n, mean, stddev)?
        })
    }

    /// Fill `out` with Poisson distributed counts.
    pub fn fill_poisson(&mut self, out: &mut DeviceBuffer<u32>, lambda: f64) -> Result<()> {
        check_lambda(lambda)?;
        let (api, ptr, n) = self.target(out)?;
        let f = api.rocrand_generate_poisson()?;
        // SAFETY: as `fill_bits`.
        check("rocrand_generate_poisson", unsafe {
            f(self.raw, ptr, n, lambda)
        })
    }

    /// Check `out` is on this device, make the device current, and give back
    /// what a generate call needs.
    fn target<T: DeviceRepr>(
        &self,
        out: &mut DeviceBuffer<T>,
    ) -> Result<(&'static RocrandApi, *mut T, usize)> {
        if out.device() != self.device {
            return Err(Error::Misuse(
                "the buffer and the generator are on different devices",
            ));
        }
        self.device.set_current()?;
        Ok((rocrand()?, out.as_raw_ptr().cast(), out.len()))
    }

    /// Wait until everything queued on this generator's stream has finished.
    pub fn synchronize(&self) -> Result<()> {
        self.device.set_current()?;
        let f = rockfish_hip::hip()?.hipStreamSynchronize()?;
        // SAFETY: `self.stream` is null (the default stream) or a live stream.
        let code = unsafe { f(self.stream) };
        if code == 0 {
            Ok(())
        } else {
            Err(rockfish_hip::Error::Api {
                call: "hipStreamSynchronize",
                code,
                name: rockfish_hip::builtin_name(code)
                    .map_or_else(|| format!("hipError({code})"), str::to_owned),
            }
            .into())
        }
    }
}

impl Drop for Generator<'_> {
    fn drop(&mut self) {
        // A failure cannot be reported from `drop`. Queued work may still use
        // the generator's state, so it is leaked if the stream cannot be waited
        // for.
        if self.synchronize().is_err() {
            return;
        }
        if let Ok(f) = rocrand().and_then(|api| Ok(api.rocrand_destroy_generator()?)) {
            // SAFETY: `self.raw` is a live generator, destroyed exactly once here.
            let _ = unsafe { f(self.raw) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distribution_parameters_are_checked() {
        assert!(check_shape(0.0f32, 1.0).is_ok());
        assert!(check_shape(-3.0f64, 0.0).is_ok());
        for (mean, stddev) in [
            (f64::NAN, 1.0),
            (f64::INFINITY, 1.0),
            (0.0, -1.0),
            (0.0, f64::NAN),
        ] {
            assert!(matches!(check_shape(mean, stddev), Err(Error::Misuse(_))));
        }
        assert!(check_lambda(0.5).is_ok());
        for lambda in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(matches!(check_lambda(lambda), Err(Error::Misuse(_))));
        }
    }
}
