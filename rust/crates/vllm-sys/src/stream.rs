// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! CUDA streams and events of libtorch, with the semantics of `torch.cuda`
//! (`Stream`, `current_stream`, `set_stream`, `stream()` context, `Event`).
//!
//! The current stream is per thread and per device. Operators called through
//! [`crate::Operator`] launch their kernels on the current stream of their
//! device, as in the reference.

use std::marker::PhantomData;
use std::os::raw::c_void;
use std::ptr::{self, NonNull};

use crate::error::{check, Error, Result};
use crate::ffi;

/// A CUDA stream (`c10::cuda::CUDAStream`). A plain value: streams belong to
/// libtorch's per-device pools and are never destroyed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Stream {
    raw: ffi::VsStream,
}

impl Stream {
    fn from_shim(f: impl FnOnce(*mut ffi::VsStream) -> i32) -> Result<Self> {
        let mut raw = ffi::VsStream::default();
        check(f(&mut raw))?;
        Ok(Self { raw })
    }

    pub(crate) fn to_raw(self) -> ffi::VsStream {
        self.raw
    }

    /// `torch.cuda.current_stream(device)` of the calling thread.
    pub fn current(device: i32) -> Result<Self> {
        Self::from_shim(|out| {
            // SAFETY: out is a valid out-pointer; the shim checks the device.
            unsafe { ffi::vs_stream_current(device, out) }
        })
    }

    /// `torch.cuda.default_stream(device)`.
    pub fn default_for(device: i32) -> Result<Self> {
        Self::from_shim(|out| {
            // SAFETY: out is a valid out-pointer; the shim checks the device.
            unsafe { ffi::vs_stream_default(device, out) }
        })
    }

    /// `torch.cuda.Stream(device, priority)`: a stream from libtorch's pool.
    /// Lower numbers are higher priorities; libtorch clamps values outside
    /// the supported range.
    pub fn from_pool(device: i32, priority: i32) -> Result<Self> {
        Self::from_shim(|out| {
            // SAFETY: out is a valid out-pointer; the shim checks the device.
            unsafe { ffi::vs_stream_from_pool(device, priority, out) }
        })
    }

    /// Device index of the stream.
    pub fn device(self) -> i32 {
        self.raw.device
    }

    /// libtorch stream id (`torch.cuda.Stream.stream_id`).
    pub fn id(self) -> i64 {
        self.raw.id
    }

    /// Effective priority of the stream.
    pub fn priority(self) -> Result<i32> {
        let mut out = 0;
        // SAFETY: self.raw was produced by the shim; out is a valid out-pointer.
        check(unsafe { ffi::vs_stream_priority(self.raw, &mut out) })?;
        Ok(out)
    }

    /// The `cudaStream_t`, for kernel launches outside the dispatcher.
    pub fn as_raw(self) -> Result<*mut c_void> {
        let mut out = ptr::null_mut();
        // SAFETY: self.raw was produced by the shim; out is a valid out-pointer.
        check(unsafe { ffi::vs_stream_raw(self.raw, &mut out) })?;
        Ok(out)
    }

    /// `torch.cuda.set_stream(self)`: makes this the current stream of its
    /// device for the calling thread. [`Stream::guard`] restores the
    /// previous stream automatically.
    pub fn set_current(self) -> Result<()> {
        // SAFETY: self.raw was produced by the shim.
        check(unsafe { ffi::vs_stream_set_current(self.raw) })
    }

    /// `with torch.cuda.stream(self)`: makes this stream and its device
    /// current until the guard is dropped.
    pub fn guard(self) -> Result<StreamGuard> {
        let mut raw = ptr::null_mut();
        // SAFETY: self.raw was produced by the shim; raw is a valid out-pointer.
        check(unsafe { ffi::vs_stream_guard_new(self.raw, &mut raw) })?;
        NonNull::new(raw)
            .map(|ptr| StreamGuard {
                ptr,
                _thread_bound: PhantomData,
            })
            .ok_or_else(|| Error::new("shim returned a null stream guard"))
    }

    /// Waits until all work on the stream has completed.
    pub fn synchronize(self) -> Result<()> {
        // SAFETY: self.raw was produced by the shim.
        check(unsafe { ffi::vs_stream_synchronize(self.raw) })
    }

    /// `true` if all work on the stream has completed.
    pub fn query(self) -> Result<bool> {
        let mut out = 0;
        // SAFETY: self.raw was produced by the shim; out is a valid out-pointer.
        check(unsafe { ffi::vs_stream_query(self.raw, &mut out) })?;
        Ok(out != 0)
    }

    /// Whether work on this stream is recorded into a graph
    /// (`torch.cuda.is_current_stream_capturing()` for the current stream).
    pub fn is_capturing(self) -> Result<bool> {
        let mut out = 0;
        // SAFETY: self.raw was produced by the shim; out is a valid out-pointer.
        check(unsafe { ffi::vs_stream_is_capturing(self.raw, &mut out) })?;
        Ok(out != 0)
    }

    /// `torch.cuda.Stream.wait_event`: later work on this stream waits for
    /// the work recorded in `event`.
    pub fn wait_event(self, event: &Event) -> Result<()> {
        event.wait(self)
    }

    /// `torch.cuda.Stream.wait_stream`: later work on this stream waits for
    /// the work submitted to `other` so far. As in torch, through a new event
    /// without timing recorded on `other`.
    pub fn wait_stream(self, other: Stream) -> Result<()> {
        let event = other.record_event(EventOptions::default())?;
        self.wait_event(&event)
    }

    /// `torch.cuda.Stream.record_event`: a new event recorded on this stream.
    pub fn record_event(self, options: EventOptions) -> Result<Event> {
        let mut event = Event::new(options)?;
        event.record(self)?;
        Ok(event)
    }
}

/// Restores the previous current stream and device when dropped
/// (`c10::cuda::CUDAStreamGuard`). Bound to the thread that created it,
/// because the current stream is thread-local.
#[derive(Debug)]
pub struct StreamGuard {
    ptr: NonNull<ffi::VsStreamGuard>,
    _thread_bound: PhantomData<*const ()>,
}

impl Drop for StreamGuard {
    fn drop(&mut self) {
        // SAFETY: ptr came from vs_stream_guard_new and is released exactly
        // once, on the thread that created it (StreamGuard is !Send).
        unsafe { ffi::vs_stream_guard_free(self.ptr.as_ptr()) }
    }
}

/// Flags of `torch.cuda.Event(enable_timing, blocking)`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct EventOptions {
    /// Needed for [`Event::elapsed_ms`].
    pub enable_timing: bool,
    /// [`Event::synchronize`] blocks the thread instead of spinning.
    pub blocking: bool,
}

/// A CUDA event (`at::cuda::CUDAEvent`). It takes its device on the first
/// [`Event::record`].
#[derive(Debug)]
pub struct Event {
    ptr: NonNull<ffi::VsEvent>,
}

impl Event {
    pub fn new(options: EventOptions) -> Result<Self> {
        let mut raw = ptr::null_mut();
        // SAFETY: raw is a valid out-pointer.
        let status = unsafe {
            ffi::vs_event_new(
                i32::from(options.enable_timing),
                i32::from(options.blocking),
                &mut raw,
            )
        };
        check(status)?;
        NonNull::new(raw)
            .map(|ptr| Self { ptr })
            .ok_or_else(|| Error::new("shim returned a null event"))
    }

    /// Captures the work submitted to `stream` so far. The stream must be on
    /// the device of earlier records.
    pub fn record(&mut self, stream: Stream) -> Result<()> {
        // SAFETY: the event handle is live and exclusively borrowed;
        // stream.raw was produced by the shim.
        check(unsafe { ffi::vs_event_record(self.ptr.as_ptr(), stream.raw) })
    }

    /// `torch.cuda.Event.wait(stream)`: later work on `stream` waits for
    /// this event. No effect before the first record.
    pub fn wait(&self, stream: Stream) -> Result<()> {
        // SAFETY: the event handle is live; CUDAEvent::block does not change
        // the event; stream.raw was produced by the shim.
        check(unsafe { ffi::vs_event_wait(self.ptr.as_ptr(), stream.raw) })
    }

    /// `true` if the recorded work has completed (or nothing was recorded).
    pub fn query(&self) -> Result<bool> {
        let mut out = 0;
        // SAFETY: the event handle is live; out is a valid out-pointer.
        check(unsafe { ffi::vs_event_query(self.ptr.as_ptr(), &mut out) })?;
        Ok(out != 0)
    }

    /// Waits until the recorded work has completed.
    pub fn synchronize(&self) -> Result<()> {
        // SAFETY: the event handle is live.
        check(unsafe { ffi::vs_event_synchronize(self.ptr.as_ptr()) })
    }

    /// Milliseconds from this event to `end`. Both need
    /// [`EventOptions::enable_timing`] and must have completed.
    pub fn elapsed_ms(&self, end: &Event) -> Result<f32> {
        let mut out = 0.0;
        // SAFETY: both event handles are live; out is a valid out-pointer.
        check(unsafe { ffi::vs_event_elapsed_ms(self.ptr.as_ptr(), end.ptr.as_ptr(), &mut out) })?;
        Ok(out)
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: ptr came from vs_event_new and is released exactly once.
        unsafe { ffi::vs_event_free(self.ptr.as_ptr()) }
    }
}
