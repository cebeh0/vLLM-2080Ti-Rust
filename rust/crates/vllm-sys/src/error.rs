// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

use std::ffi::CStr;
use std::fmt;

use crate::ffi;

/// Failure reported by libtorch, the shim, argument checks in this crate, or
/// the crates of the port built on it (which share this error type).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    message: String,
}

impl Error {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }

    /// Message text, as produced by libtorch or the shim.
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Error {}

/// Result type of this crate.
pub type Result<T> = std::result::Result<T, Error>;

/// Turns a shim status code into a `Result`, fetching the thread's last error.
pub(crate) fn check(status: i32) -> Result<()> {
    if status == 0 {
        return Ok(());
    }
    // SAFETY: vs_last_error has no preconditions; it returns the thread-local
    // error buffer of the shim.
    let ptr = unsafe { ffi::vs_last_error() };
    if ptr.is_null() {
        return Err(Error::new(format!("shim call failed with status {status}")));
    }
    // SAFETY: ptr is non-null and points to the NUL-terminated thread-local
    // buffer, which stays valid until the next shim call on this thread; it is
    // copied before any further call.
    let text = unsafe { CStr::from_ptr(ptr) };
    Err(Error::new(text.to_string_lossy().into_owned()))
}
