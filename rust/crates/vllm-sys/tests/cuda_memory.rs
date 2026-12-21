// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Caching-allocator counters. A test binary of its own with a single test,
//! so no other test allocates on the device at the same time.

use vllm_sys::{cuda, DType, Device, Tensor};

#[test]
fn allocator_counters_follow_allocations() {
    const BYTES: i64 = 64 << 20;
    let device = 0;
    let before = cuda::memory_stats(device).unwrap();

    let t = Tensor::empty(&[BYTES / 2], DType::F16, Device::Cuda(device)).unwrap();
    let during = cuda::memory_stats(device).unwrap();
    assert_eq!(during.allocated_bytes - before.allocated_bytes, BYTES);
    assert!(during.reserved_bytes >= during.allocated_bytes);
    assert!(during.allocated_peak_bytes >= during.allocated_bytes);

    drop(t);
    cuda::synchronize(device).unwrap();
    let after = cuda::memory_stats(device).unwrap();
    assert_eq!(after.allocated_bytes, before.allocated_bytes);
    // The caching allocator keeps the block reserved.
    assert_eq!(after.reserved_bytes, during.reserved_bytes);
    assert!(after.allocated_peak_bytes >= during.allocated_bytes);

    cuda::reset_peak_memory_stats(device).unwrap();
    let reset = cuda::memory_stats(device).unwrap();
    assert_eq!(reset.allocated_peak_bytes, reset.allocated_bytes);

    // empty_cache gives the unused block back to CUDA: the allocator
    // reserves less, and CUDA reports at least the block's bytes more free.
    let held = cuda::mem_get_info(device).unwrap();
    assert!(held.free_bytes > 0 && held.free_bytes <= held.total_bytes);
    cuda::empty_cache().unwrap();
    let emptied = cuda::memory_stats(device).unwrap();
    assert!(emptied.reserved_bytes <= after.reserved_bytes - BYTES);
    let released = cuda::mem_get_info(device).unwrap();
    assert_eq!(released.total_bytes, held.total_bytes);
    assert!(released.free_bytes - held.free_bytes >= BYTES);
    assert!(cuda::mem_get_info(-1).is_err());
}
