// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! What the standard library lacks for files.

use std::fs::File;
use std::io::{self, IoSliceMut};
use std::os::fd::AsRawFd;
use std::os::raw::c_int;

/// `POSIX_FADV_WILLNEED` of Linux.
const WILL_NEED: c_int = 3;
/// `RWF_NOWAIT` of Linux.
const NO_WAIT: c_int = 8;

extern "C" {
    /// `posix_fadvise(3)`; `off_t` has 64 bits on x86-64 Linux.
    fn posix_fadvise(fd: c_int, offset: i64, len: i64, advice: c_int) -> c_int;

    /// `preadv2(2)`. `IoSliceMut` has the layout of `struct iovec`.
    fn preadv2(
        fd: c_int,
        iov: *const IoSliceMut<'_>,
        iovcnt: c_int,
        offset: i64,
        flags: c_int,
    ) -> isize;
}

/// Reads `dst.len()` bytes at `offset` if the page cache has them all; the
/// call does not wait for the disk. If not, or if the file system cannot tell,
/// it returns false, and `dst` may hold anything.
pub fn read_cached(file: &File, offset: u64, dst: &mut [u8]) -> bool {
    let Ok(offset) = i64::try_from(offset) else {
        return false;
    };
    let len = dst.len();
    let iov = [IoSliceMut::new(dst)];
    // SAFETY: the descriptor is open as long as the borrowed file, and `iov`
    // is one buffer that is borrowed mutably until the call returns.
    let read = unsafe { preadv2(file.as_raw_fd(), iov.as_ptr(), 1, offset, NO_WAIT) };
    usize::try_from(read) == Ok(len)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_page_cache_has_what_was_just_written() {
        // Next to the test itself: the overlay file system of a container,
        // where its temporary files are, cannot tell what is cached.
        let name = format!("file-test-{}", std::process::id());
        let path = std::env::current_exe().unwrap().with_file_name(name);
        let bytes: Vec<u8> = (0..10_000).map(|i| (i % 251) as u8).collect();
        std::fs::write(&path, &bytes).unwrap();
        let file = File::open(&path).unwrap();
        will_need(&file, 0, bytes.len() as u64).unwrap();
        let mut dst = [0; 300];
        // Across a page boundary.
        assert!(read_cached(&file, 4000, &mut dst));
        assert_eq!(dst[..], bytes[4000..4300]);
        // Not all of it is there: the file ends before.
        assert!(!read_cached(&file, 9900, &mut dst));
        assert!(!read_cached(&file, u64::MAX, &mut dst));
        std::fs::remove_file(&path).unwrap();
    }
}
