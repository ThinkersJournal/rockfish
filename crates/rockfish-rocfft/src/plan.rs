// SPDX-License-Identifier: MIT OR Apache-2.0
//! Plans, the work buffer and execution info they own, and execution.

use std::ffi::c_void;
use std::marker::PhantomData;

use rockfish_hip::{Device, DeviceBuffer, DeviceRepr, Stream};
use rockfish_hip_sys::hipStream_t;
use rockfish_rocfft_sys::*;

use crate::error::{Error, Result, check};
use crate::rocfft;

mod sealed {
    pub trait Sealed {}
}

/// An element type rocFFT is wired for: `f32` and `f64`. Sealed.
pub trait FftElement: DeviceRepr + sealed::Sealed {
    #[doc(hidden)]
    const PRECISION: rocfft_precision;
}

impl sealed::Sealed for f32 {}
impl FftElement for f32 {
    const PRECISION: rocfft_precision = rocfft_precision_e_rocfft_precision_single;
}
impl sealed::Sealed for f64 {}
impl FftElement for f64 {
    const PRECISION: rocfft_precision = rocfft_precision_e_rocfft_precision_double;
}

/// The kind of transform.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transform {
    /// Complex to complex, forward.
    ComplexForward,
    /// Complex to complex, inverse (unscaled).
    ComplexInverse,
    /// Real to Hermitian, forward.
    RealForward,
    /// Hermitian to real, inverse (unscaled).
    RealInverse,
}

impl Transform {
    fn raw(self) -> rocfft_transform_type {
        match self {
            Self::ComplexForward => rocfft_transform_type_e_rocfft_transform_type_complex_forward,
            Self::ComplexInverse => rocfft_transform_type_e_rocfft_transform_type_complex_inverse,
            Self::RealForward => rocfft_transform_type_e_rocfft_transform_type_real_forward,
            Self::RealInverse => rocfft_transform_type_e_rocfft_transform_type_real_inverse,
        }
    }

    fn is_real(self) -> bool {
        matches!(self, Self::RealForward | Self::RealInverse)
    }
}

/// What to plan.
#[derive(Clone, Copy, Debug)]
pub struct PlanSpec<'a> {
    /// The kind of transform.
    pub transform: Transform,
    /// One to three lengths, fastest-moving first.
    pub lengths: &'a [usize],
    /// How many transforms, stored one after another.
    pub batch: usize,
    /// Write the result over the input. Complex transforms only.
    pub in_place: bool,
    /// Multiply every result by this; `None` leaves results unscaled.
    pub scale: Option<f64>,
}

impl<'a> PlanSpec<'a> {
    /// One unscaled, not-in-place transform.
    pub fn new(transform: Transform, lengths: &'a [usize]) -> Self {
        Self {
            transform,
            lengths,
            batch: 1,
            in_place: false,
            scale: None,
        }
    }

    /// Check the spec and work out how many values of `T` the input and output
    /// buffers must hold.
    pub(crate) fn buffer_lengths(&self) -> Result<(usize, usize)> {
        if !(1..=3).contains(&self.lengths.len()) {
            return Err(Error::Misuse("a transform has one to three dimensions"));
        }
        if self.lengths.contains(&0) {
            return Err(Error::Misuse("a transform length is zero"));
        }
        if self.batch == 0 {
            return Err(Error::Misuse("the batch is zero"));
        }
        if self.scale.is_some_and(|s| !s.is_finite()) {
            return Err(Error::Misuse("the scale factor is not finite"));
        }
        if self.in_place && self.transform.is_real() {
            return Err(Error::Misuse("in-place real transforms are not offered"));
        }
        let overflow = || Error::Misuse("transform size overflows");
        // Values of `T` in all `batch` transforms: `first` elements along the
        // fastest dimension, each `width` values wide.
        let count = |first: usize, width: usize| {
            self.lengths[1..]
                .iter()
                .try_fold(first, |n, &len| n.checked_mul(len))
                .and_then(|n| n.checked_mul(width))
                .and_then(|n| n.checked_mul(self.batch))
                .ok_or_else(overflow)
        };
        let n0 = self.lengths[0];
        Ok(match self.transform {
            Transform::ComplexForward | Transform::ComplexInverse => {
                let both = count(n0, 2)?;
                (both, both)
            }
            Transform::RealForward => (count(n0, 1)?, count(n0 / 2 + 1, 2)?),
            Transform::RealInverse => (count(n0 / 2 + 1, 2)?, count(n0, 1)?),
        })
    }
}

/// A rocFFT plan bound to one device and, optionally, one stream.
///
/// Work is queued on the plan's stream (the default stream for [`Plan::new`])
/// and returns before it finishes: call [`Plan::synchronize`] before reading
/// results back on the host. The plan owns the work buffer that queued work
/// uses, and waits for its stream before freeing it; that is why execution takes
/// `&mut self`. The lifetime `'s` ties a plan made by [`Plan::on_stream`] to its
/// stream.
#[derive(Debug)]
pub struct Plan<'s, T: FftElement> {
    raw: rocfft_plan,
    info: rocfft_execution_info,
    work: Option<DeviceBuffer<u8>>,
    device: Device,
    stream: hipStream_t,
    input_len: usize,
    output_len: usize,
    in_place: bool,
    _element: PhantomData<T>,
    _stream: PhantomData<&'s Stream>,
}

// SAFETY: the plan, its info and its work buffer may move between threads; every
// call that uses them takes `&mut self` or makes the plan's device current on
// the calling thread first. `Plan` is `Send` but not `Sync`.
unsafe impl<T: FftElement> Send for Plan<'_, T> {}

impl<T: FftElement> Plan<'static, T> {
    /// A plan whose work is queued on `device`'s default stream.
    pub fn new(device: Device, spec: &PlanSpec<'_>) -> Result<Self> {
        Self::create(device, std::ptr::null_mut(), spec)
    }
}

impl<'s, T: FftElement> Plan<'s, T> {
    /// A plan whose work is queued on `stream`.
    pub fn on_stream(stream: &'s Stream, spec: &PlanSpec<'_>) -> Result<Self> {
        Self::create(stream.device(), stream.as_raw(), spec)
    }

    fn create(device: Device, stream: hipStream_t, spec: &PlanSpec<'_>) -> Result<Self> {
        let (input_len, output_len) = spec.buffer_lengths()?;
        device.set_current()?;
        let api = rocfft()?;
        // Built up in place, so that `drop` releases whatever exists if a later
        // step fails.
        let mut plan = Self {
            raw: std::ptr::null_mut(),
            info: std::ptr::null_mut(),
            work: None,
            device,
            stream,
            input_len,
            output_len,
            in_place: spec.in_place,
            _element: PhantomData,
            _stream: PhantomData,
        };

        let description = Description::scaled(api, spec.scale)?;
        let create = api.rocfft_plan_create()?;
        let placement = if spec.in_place {
            rocfft_result_placement_e_rocfft_placement_inplace
        } else {
            rocfft_result_placement_e_rocfft_placement_notinplace
        };
        // SAFETY: `plan.raw` is a valid out-pointer, `lengths` is readable for
        // the dimension count given, and the description is null or live.
        check("rocfft_plan_create", unsafe {
            create(
                &mut plan.raw,
                placement,
                spec.transform.raw(),
                T::PRECISION,
                spec.lengths.len(),
                spec.lengths.as_ptr(),
                spec.batch,
                description.as_ref().map_or(std::ptr::null_mut(), |d| d.raw),
            )
        })?;

        let info_create = api.rocfft_execution_info_create()?;
        // SAFETY: `plan.info` is a valid out-pointer.
        check("rocfft_execution_info_create", unsafe {
            info_create(&mut plan.info)
        })?;
        if !stream.is_null() {
            let set = api.rocfft_execution_info_set_stream()?;
            // SAFETY: the info is live; rocFFT takes the stream itself, not its
            // address, and `'s` keeps it alive as long as the plan.
            check("rocfft_execution_info_set_stream", unsafe {
                set(plan.info, stream.cast())
            })?;
        }

        let size = api.rocfft_plan_get_work_buffer_size()?;
        let mut bytes = 0;
        // SAFETY: the plan is live and `bytes` is a valid out-pointer.
        check("rocfft_plan_get_work_buffer_size", unsafe {
            size(plan.raw, &mut bytes)
        })?;
        if bytes > 0 {
            let work = DeviceBuffer::<u8>::alloc(device, bytes)?;
            let set = api.rocfft_execution_info_set_work_buffer()?;
            // SAFETY: the info is live, and `work` holds `bytes` bytes and is
            // owned by the plan for as long as the info.
            check("rocfft_execution_info_set_work_buffer", unsafe {
                set(plan.info, work.as_raw_ptr(), bytes)
            })?;
            plan.work = Some(work);
        }
        Ok(plan)
    }

    /// The device this plan works on.
    pub fn device(&self) -> Device {
        self.device
    }

    /// Values of `T` the input buffer must hold.
    pub fn input_len(&self) -> usize {
        self.input_len
    }

    /// Values of `T` the output buffer must hold.
    pub fn output_len(&self) -> usize {
        self.output_len
    }

    /// Transform `input` into `output`. rocFFT may overwrite `input`.
    pub fn execute(
        &mut self,
        input: &mut DeviceBuffer<T>,
        output: &mut DeviceBuffer<T>,
    ) -> Result<()> {
        if self.in_place {
            return Err(Error::Misuse("an in-place plan needs execute_in_place"));
        }
        self.fits(input, self.input_len, "the input buffer is too short")?;
        self.fits(output, self.output_len, "the output buffer is too short")?;
        let mut out = [output.as_raw_ptr()];
        self.run(input, out.as_mut_ptr())
    }

    /// Transform `data` over itself.
    pub fn execute_in_place(&mut self, data: &mut DeviceBuffer<T>) -> Result<()> {
        if !self.in_place {
            return Err(Error::Misuse("a not-in-place plan needs execute"));
        }
        self.fits(data, self.input_len, "the data buffer is too short")?;
        self.run(data, std::ptr::null_mut())
    }

    fn fits(&self, buffer: &DeviceBuffer<T>, len: usize, short: &'static str) -> Result<()> {
        if buffer.device() != self.device {
            return Err(Error::Misuse(
                "the buffer and the plan are on different devices",
            ));
        }
        if buffer.len() < len {
            return Err(Error::Misuse(short));
        }
        Ok(())
    }

    fn run(&mut self, input: &mut DeviceBuffer<T>, out: *mut *mut c_void) -> Result<()> {
        self.device.set_current()?;
        let execute = rocfft()?.rocfft_execute()?;
        let mut inp = [input.as_raw_ptr()];
        // SAFETY: the plan and info are live; each array holds the one pointer an
        // interleaved or real buffer needs (`out` is null for in-place plans),
        // and the buffers were checked against the plan's lengths.
        check("rocfft_execute", unsafe {
            execute(self.raw, inp.as_mut_ptr(), out, self.info)
        })
    }

    /// Wait until everything queued on this plan's stream has finished.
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

impl<T: FftElement> Drop for Plan<'_, T> {
    fn drop(&mut self) {
        // A failure cannot be reported from `drop`. If the stream cannot be
        // waited for, everything queued work may use is leaked.
        if self.raw.is_null() {
            return;
        }
        if self.synchronize().is_err() {
            std::mem::forget(self.work.take());
            return;
        }
        let Ok(api) = rocfft() else { return };
        if !self.info.is_null()
            && let Ok(f) = api.rocfft_execution_info_destroy()
        {
            // SAFETY: `self.info` is live and destroyed exactly once here.
            let _ = unsafe { f(self.info) };
        }
        if let Ok(f) = api.rocfft_plan_destroy() {
            // SAFETY: `self.raw` is a live plan, destroyed exactly once here.
            let _ = unsafe { f(self.raw) };
        }
    }
}

/// A plan description, destroyed when dropped. rocFFT allows that any time after
/// the plan is created.
struct Description {
    raw: rocfft_plan_description,
    destroy: rocfft_plan_description_destroy_fn,
}

impl Description {
    /// A description carrying `scale`, or nothing when there is no scale.
    fn scaled(api: &RocfftApi, scale: Option<f64>) -> Result<Option<Self>> {
        let Some(scale) = scale else { return Ok(None) };
        let create = api.rocfft_plan_description_create()?;
        let destroy = api.rocfft_plan_description_destroy()?;
        let set = api.rocfft_plan_description_set_scale_factor()?;
        let mut raw = std::ptr::null_mut();
        // SAFETY: `raw` is a valid out-pointer.
        check("rocfft_plan_description_create", unsafe {
            create(&mut raw)
        })?;
        let owned = Self { raw, destroy };
        // SAFETY: the description is live and `scale` is finite, as checked.
        check("rocfft_plan_description_set_scale_factor", unsafe {
            set(owned.raw, scale)
        })?;
        Ok(Some(owned))
    }
}

impl Drop for Description {
    fn drop(&mut self) {
        // SAFETY: `raw` came from the matching create call and is destroyed once.
        let _ = unsafe { (self.destroy)(self.raw) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lengths_of(transform: Transform, lengths: &[usize], batch: usize) -> (usize, usize) {
        PlanSpec {
            batch,
            ..PlanSpec::new(transform, lengths)
        }
        .buffer_lengths()
        .expect("a valid spec")
    }

    #[test]
    fn buffer_lengths_count_interleaved_and_hermitian_values() {
        use Transform::*;
        assert_eq!(lengths_of(ComplexForward, &[8], 1), (16, 16));
        assert_eq!(lengths_of(ComplexInverse, &[4, 3, 2], 5), (240, 240));
        // 8 reals become 5 complex values; the other dimensions are whole.
        assert_eq!(lengths_of(RealForward, &[8, 3], 2), (48, 60));
        assert_eq!(lengths_of(RealInverse, &[8, 3], 2), (60, 48));
        // An odd length rounds down before the one is added.
        assert_eq!(lengths_of(RealForward, &[7], 1), (7, 8));
    }

    fn refused(spec: PlanSpec<'_>) -> &'static str {
        match spec.buffer_lengths() {
            Err(Error::Misuse(why)) => why,
            other => panic!("expected Misuse, got {other:?}"),
        }
    }

    #[test]
    fn bad_specs_are_refused() {
        use Transform::*;
        let new = PlanSpec::new;
        assert!(refused(new(ComplexForward, &[])).contains("dimensions"));
        assert!(refused(new(ComplexForward, &[2; 4])).contains("dimensions"));
        assert!(refused(new(ComplexForward, &[4, 0])).contains("zero"));
        let spec = new(ComplexForward, &[4]);
        assert!(refused(PlanSpec { batch: 0, ..spec }).contains("batch"));
        for scale in [f64::NAN, f64::INFINITY] {
            let scale = Some(scale);
            assert!(refused(PlanSpec { scale, ..spec }).contains("finite"));
        }
        for transform in [RealForward, RealInverse] {
            let spec = PlanSpec {
                in_place: true,
                ..new(transform, &[4])
            };
            assert!(refused(spec).contains("in-place"));
        }
        let in_place = PlanSpec {
            in_place: true,
            ..spec
        };
        assert!(in_place.buffer_lengths().is_ok());
        assert!(refused(new(ComplexForward, &[usize::MAX])).contains("overflows"));
        assert!(refused(new(RealForward, &[2, usize::MAX])).contains("overflows"));
    }
}
