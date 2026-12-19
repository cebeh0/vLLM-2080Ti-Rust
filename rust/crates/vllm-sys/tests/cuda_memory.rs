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
}
