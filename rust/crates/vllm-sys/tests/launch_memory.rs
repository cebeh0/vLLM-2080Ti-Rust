// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! A kernel whose local memory no longer fits beside the caching allocator's
//! unused blocks: the shim gives them back and launches again. A test binary
//! of its own with a single test, because it fills the device.
//!
//! The runner met this with `_qsa_sparse_paged_gqa_splitk_kernel`, whose first
//! launch takes 0.26 GiB (`docs/rust-port/BEFUND-PHASE5.md`, section 23).

mod common;

use std::fs;
use std::process::Command;

use vllm_sys::cubin::{CubinModule, KernelArg, LaunchConfig};
use vllm_sys::{cuda, DType, Device, Stream, Tensor};

/// 16 KiB of local memory per thread, which the compiler cannot drop.
const SOURCE: &str = r#"
extern "C" __global__ void through_local_memory(int *out) {
    volatile int scratch[4096];
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    for (int j = 0; j < 4096; ++j) scratch[(j + i) & 4095] = i + j;
    out[i] = scratch[(2 * i + 5) & 4095];
}
"#;
const THREADS: i64 = 256;

#[test]
fn a_launch_gets_the_memory_the_allocator_does_not_use() {
    let device = 0;
    let dir = common::scratch_dir("launch-memory");
    let (source, cubin) = (dir.join("kernel.cu"), dir.join("kernel.cubin"));
    fs::write(&source, SOURCE).unwrap();
    let status = Command::new("nvcc")
        .args(["-cubin", "-arch=sm_75", "-o"])
        .args([&cubin, &source])
        .status()
        .expect("nvcc of the reference image");
    assert!(status.success());
    let module = CubinModule::load(device, &fs::read(&cubin).unwrap()).unwrap();
    fs::remove_dir_all(&dir).unwrap();
    let kernel = module.function("through_local_memory").unwrap();

    // The driver sizes local memory for all threads the device can hold:
    // 1024 per multiprocessor on SM75.
    let local = i64::from(kernel.attributes().unwrap().local_size_bytes);
    assert!(local >= 16 << 10, "{local} bytes of local memory");
    let need = local * 1024 * i64::from(cuda::multi_processor_count(device).unwrap());

    let bytes = |n: i64| Tensor::empty(&[n], DType::U8, Device::Cuda(device)).unwrap();
    let out = Tensor::empty(&[THREADS], DType::I32, Device::Cuda(device)).unwrap();
    let launch = || {
        kernel.launch(
            &LaunchConfig {
                grid: [1, 1, 1],
                block: [THREADS as u32, 1, 1],
                shared_bytes: 0,
                stream: Stream::current(device).unwrap(),
                cooperative: false,
                programmatic_serialization: false,
            },
            &[KernelArg::Tensor(&out)],
        )
    };

    // Fill the device: a quarter of the need stays free, and one block could
    // cover it.
    let free = cuda::mem_get_info(device).unwrap().free_bytes;
    let block = need + need / 4;
    let _rest = bytes(free - block - need / 4);
    let block = bytes(block);
    let left = cuda::mem_get_info(device).unwrap().free_bytes;
    assert!(left < need, "{left} bytes free, {need} needed");

    // The block is in use: there is nothing to give back.
    let error = launch().unwrap_err().to_string();
    assert!(error.contains("CUDA_ERROR_OUT_OF_MEMORY"), "{error}");
    assert_eq!(cuda::driver_memory_retries(), 1);

    // Unused, it stays reserved, until the launch needs it.
    drop(block);
    cuda::synchronize(device).unwrap();
    let held = cuda::mem_get_info(device).unwrap().free_bytes;
    assert!(held < need, "{held} bytes free, {need} needed");
    launch().unwrap();
    assert_eq!(cuda::driver_memory_retries(), 2);
    let expected: Vec<i32> = (0..THREADS as i32).map(|i| i + ((i + 5) & 4095)).collect();
    assert_eq!(out.to_vec::<i32>().unwrap(), expected);

    // The driver keeps the memory.
    launch().unwrap();
    assert_eq!(cuda::driver_memory_retries(), 2);
}
