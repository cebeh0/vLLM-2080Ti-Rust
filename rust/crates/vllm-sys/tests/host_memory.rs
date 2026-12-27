// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Page-locked host memory as a tensor of the device.

use vllm_sys::{cuda, DType, Device, HostMemory, Tensor};

#[test]
fn the_device_reads_what_the_host_wrote() {
    const LEN: usize = 3 * 5000;
    let mut memory = HostMemory::new(LEN, 0).unwrap();
    for (i, byte) in memory.bytes_mut().iter_mut().enumerate() {
        *byte = (i % 251) as u8;
    }
    let address = memory.bytes_mut().as_ptr() as u64;
    let stats = cuda::memory_stats(0).unwrap();
    let view = memory.into_tensor(&[3, 5000], DType::U8).unwrap();
    assert_eq!(view.device().unwrap(), Device::Cuda(0));
    assert_eq!(view.sizes().unwrap(), [3, 5000]);
    // The kernels get the address of the host; nothing was copied.
    assert_eq!(view.data_ptr().unwrap(), address);
    assert_eq!(
        cuda::memory_stats(0).unwrap().allocated_bytes,
        stats.allocated_bytes
    );
    let expected: Vec<u8> = (0..LEN).map(|i| (i % 251) as u8).collect();
    // The view holds the memory: `memory` is gone.
    assert_eq!(view.to_vec::<u8>().unwrap(), expected);
}

#[test]
fn sizes_and_devices_that_do_not_fit_are_refused() {
    let memory = HostMemory::new(64, 0).unwrap();
    assert!(memory.into_tensor(&[63], DType::U8).is_err());
    let memory = HostMemory::new(64, 0).unwrap();
    let view: Tensor = memory.into_tensor(&[2, 4], DType::F64).unwrap();
    assert_eq!(view.numel().unwrap(), 8);
    assert!(HostMemory::new(0, 0).is_err());
    assert!(HostMemory::new(64, 99).is_err());
    // More than the machine has.
    assert!(HostMemory::new(1 << 50, 0).is_err());
}
