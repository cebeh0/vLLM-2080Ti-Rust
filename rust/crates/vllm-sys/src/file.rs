// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! What the standard library lacks for files.

use std::fs::File;
use std::io;
use std::os::fd::AsRawFd;
use std::os::raw::c_int;

/// `POSIX_FADV_WILLNEED` of Linux.
const WILL_NEED: c_int = 3;

extern "C" {
    /// `posix_fadvise(3)`; `off_t` has 64 bits on x86-64 Linux.
    fn posix_fadvise(fd: c_int, offset: i64, len: i64, advice: c_int) -> c_int;
}

/// `os.posix_fadvise(file, offset, len, POSIX_FADV_WILLNEED)`: the kernel
/// starts to read these bytes into the page cache, and the call does not wait
/// for them.
pub fn will_need(file: &File, offset: u64, len: u64) -> io::Result<()> {
    let signed = |n: u64| i64::try_from(n).map_err(io::Error::other);
    let (offset, len) = (signed(offset)?, signed(len)?);
    // SAFETY: the descriptor is open as long as the borrowed file; the call
    // takes no pointers.
    match unsafe { posix_fadvise(file.as_raw_fd(), offset, len, WILL_NEED) } {
        0 => Ok(()),
        // It returns the error instead of setting errno.
        error => Err(io::Error::from_raw_os_error(error)),
    }
}
