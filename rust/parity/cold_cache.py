# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Takes files out of the kernel's page cache, for a cold start (Phase 6,
building block 18; run_bench.sh with RUSTPORT_COLD=1).

posix_fadvise(DONTNEED) needs only read access, unlike
/proc/sys/vm/drop_caches. It leaves pages that are dirty or mapped by a running
process; mincore counts what stayed. Only what is on the file system of the
given path is touched: "/" in a container is the image without its mounts. The
files themselves do not change.

Usage: cold_cache.py [--stay-under MIB] PATH...
Exit status 0 when at most --stay-under MiB (default 64) stay in the cache.
"""
import argparse
import ctypes
import mmap
import os
import stat
import sys

LIBC = ctypes.CDLL(None, use_errno=True)
LIBC.mmap.restype = ctypes.c_void_p
LIBC.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
LIBC.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
LIBC.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]


def files_under(path: str):
    device = os.stat(path).st_dev
    if not os.path.isdir(path):
        yield path
        return
    for directory, names, files in os.walk(path):
        names[:] = [n for n in names if os.lstat(os.path.join(directory, n)).st_dev == device]
        for name in files:
            file = os.path.join(directory, name)
            try:
                status = os.stat(file)
            except OSError:
                continue
            if stat.S_ISREG(status.st_mode) and status.st_size and os.access(file, os.R_OK):
                yield file


def cached_bytes(fd: int) -> int:
    """Bytes of the file in the page cache. Of a file the user may neither own
    nor write the kernel says that all of it is."""
    size = os.fstat(fd).st_size
    pages = (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE
    address = LIBC.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
    if address == ctypes.c_void_p(-1).value:
        raise OSError(ctypes.get_errno(), "mmap")
    present = ctypes.create_string_buffer(pages)
    failed = LIBC.mincore(address, size, present)
    error = ctypes.get_errno()
    LIBC.munmap(address, size)
    if failed:
        raise OSError(error, "mincore")
    return mmap.PAGESIZE * sum(byte & 1 for byte in present.raw)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stay-under", type=float, default=64)
    ap.add_argument("paths", nargs="+")
    a = ap.parse_args()
    # Links reach a file outside its folder, too: a model folder may hold nothing else.
    files = sorted({os.path.realpath(f) for path in a.paths for f in files_under(path)})
    before = after = 0
    for file in files:
        fd = os.open(file, os.O_RDONLY)
        try:
            before += cached_bytes(fd)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            after += cached_bytes(fd)
        finally:
            os.close(fd)
    print(f"{len(files)} files, in the page cache: {before / 2**20:.0f} MiB before, {after / 2**20:.0f} MiB after")
    return 0 if after / 2**20 <= a.stay_under else 1


if __name__ == "__main__":
    sys.exit(main())
