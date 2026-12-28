// SPDX-License-Identifier: MIT OR Apache-2.0
//! The hipBLASLt handle and the workspace it owns.

use std::marker::PhantomData;

use rockfish_hip::{Device, DeviceBuffer, Stream};
use rockfish_hip_sys::hipStream_t;
use rockfish_hipblaslt_sys::hipblasLtHandle_t;

use crate::error::{Result, check};
use crate::hipblaslt;

/// The workspace limit a new [`Handle`] gives hipBLASLt's algorithm search.
pub const DEFAULT_MAX_WORKSPACE_BYTES: usize = 128 * 1024 * 1024;

/// A hipBLASLt context bound to one device and, optionally, one stream.
///
/// Work is queued on the handle's stream (the default stream for
/// [`Handle::new`]) and returns before it finishes: call
/// [`Handle::synchronize`] before reading results back on the host. The handle
/// owns the scratch workspace that queued work uses, and waits for its stream
/// before replacing or freeing it; that is why the GEMM calls take `&mut self`.
/// The lifetime `'s` ties a handle made by [`Handle::on_stream`] to its stream.
#[derive(Debug)]
pub struct Handle<'s> {
    pub(crate) raw: hipblasLtHandle_t,
    pub(crate) device: Device,
    pub(crate) stream: hipStream_t,
    pub(crate) max_workspace: usize,
    workspace: Option<DeviceBuffer<u8>>,
    _stream: PhantomData<&'s Stream>,
}

// SAFETY: the handle and its workspace may move between threads; every call that
// uses them takes `&mut self` or makes the handle's device current on the calling
// thread first. `Handle` is `Send` but not `Sync`.
unsafe impl Send for Handle<'_> {}

impl Handle<'static> {
    /// A handle on `device`'s default stream.
    pub fn new(device: Device) -> Result<Self> {
        Self::create(device, std::ptr::null_mut())
    }
}

#[cfg(test)]
impl Handle<'static> {
    /// A handle with a NULL raw pointer, for tests that must stop at the safe
    /// layer's own checks.
    pub(crate) fn null_for_test(device: Device) -> Self {
        Self::empty(std::ptr::null_mut(), device, std::ptr::null_mut())
    }
}

impl<'s> Handle<'s> {
    /// A handle whose work is queued on `stream`.
    pub fn on_stream(stream: &'s Stream) -> Result<Self> {
        Self::create(stream.device(), stream.as_raw())
    }

    fn empty(raw: hipblasLtHandle_t, device: Device, stream: hipStream_t) -> Self {
        Self {
            raw,
            device,
            stream,
            max_workspace: DEFAULT_MAX_WORKSPACE_BYTES,
            workspace: None,
            _stream: PhantomData,
        }
    }

    fn create(device: Device, stream: hipStream_t) -> Result<Self> {
        device.set_current()?;
        let api = hipblaslt()?;
        let create = api.hipblasLtCreate()?;
        let mut raw = std::ptr::null_mut();
        // SAFETY: `raw` is a valid out-pointer for the call.
        check("hipblasLtCreate", unsafe { create(&mut raw) })?;
        Ok(Self::empty(raw, device, stream))
    }

    /// The device this handle works on.
    pub fn device(&self) -> Device {
        self.device
    }

    /// Limit the workspace the algorithm search may ask for, in bytes.
    /// Starts at [`DEFAULT_MAX_WORKSPACE_BYTES`].
    pub fn set_max_workspace_bytes(&mut self, bytes: usize) {
        self.max_workspace = bytes;
    }

    /// Wait until everything queued on this handle's stream has finished.
    pub fn synchronize(&self) -> Result<()> {
        self.device.set_current()?;
        let api = rockfish_hip::hip()?;
        let f = api.hipStreamSynchronize()?;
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

    /// The workspace, at least `bytes` long: its pointer and length (null and
    /// zero while nothing has needed one).
    pub(crate) fn workspace(&mut self, bytes: usize) -> Result<(*mut std::ffi::c_void, usize)> {
        if bytes > self.workspace.as_ref().map_or(0, DeviceBuffer::len) {
            // Queued work may still be using the old buffer.
            if self.workspace.is_some() {
                self.synchronize()?;
            }
            self.workspace = Some(DeviceBuffer::alloc(self.device, bytes)?);
        }
        Ok(self
            .workspace
            .as_ref()
            .map_or((std::ptr::null_mut(), 0), |w| (w.as_raw_ptr(), w.len())))
    }
}

impl Drop for Handle<'_> {
    fn drop(&mut self) {
        // A failure cannot be reported from `drop`. If the stream cannot be
        // waited for, the workspace is leaked rather than freed under queued work.
        if self.workspace.is_some() && self.synchronize().is_err() {
            std::mem::forget(self.workspace.take());
        }
        if self.raw.is_null() || self.device.set_current().is_err() {
            return;
        }
        if let Ok(f) = hipblaslt().and_then(|api| Ok(api.hipblasLtDestroy()?)) {
            // SAFETY: `self.raw` is a live handle, destroyed exactly once here.
            let _ = unsafe { f(self.raw) };
        }
    }
}
