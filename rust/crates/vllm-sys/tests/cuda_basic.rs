// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! CUDA through libtorch. Requires the GPUs of the reference host
//! (`docker run --gpus ...`); there is no CPU fallback.

use half::f16;
use vllm_sys::{cuda, Arg, DType, Device, Operator, Tensor, Value};

fn devices() -> Vec<i32> {
    let n = cuda::device_count().unwrap();
    assert!(n >= 1, "no CUDA device visible; run the tests with --gpus");
    (0..n).collect()
}

#[test]
fn roundtrip_on_every_visible_device() {
    let data: Vec<f16> = (0..4096)
        .map(|i| f16::from_f32(i as f32 * 0.25 - 512.0))
        .collect();
    for device in devices() {
        let t = Tensor::from_slice(&data, &[64, 64], Device::Cuda(device)).unwrap();
        assert_eq!(t.device().unwrap(), Device::Cuda(device));
        assert_eq!(t.dtype().unwrap(), DType::F16);
        assert_eq!(t.to_vec::<f16>().unwrap(), data);
        cuda::synchronize(device).unwrap();
    }
}

#[test]
fn aten_matmul_on_gpu_matches_host() {
    // 2x3 @ 3x2 with small integers: exact in f32 on any GEMM path.
    let a = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let b = [7.0f32, 8.0, 9.0, 10.0, 11.0, 12.0];
    let ga = Tensor::from_slice(&a, &[2, 3], Device::Cuda(0)).unwrap();
    let gb = Tensor::from_slice(&b, &[3, 2], Device::Cuda(0)).unwrap();
    let mm = Operator::find("aten::mm", "").unwrap();
    let out = mm.call(&[Arg::Tensor(&ga), Arg::Tensor(&gb)]).unwrap();
    let [Value::Tensor(c)] = out.as_slice() else {
        panic!("expected one tensor, got {out:?}");
    };
    assert_eq!(c.device().unwrap(), Device::Cuda(0));
    assert_eq!(c.to_vec::<f32>().unwrap(), [58.0, 64.0, 139.0, 154.0]);
}

#[test]
fn multiprocessor_count_of_the_reference_gpus() {
    // RTX 2080 Ti (TU102 as shipped): 68 SMs. vLLM sizes grids from this
    // (num_compute_units), e.g. the rows per block of the FLA layer norm.
    for device in devices() {
        assert_eq!(cuda::multi_processor_count(device).unwrap(), 68);
    }
}

#[test]
fn current_device_is_per_thread() {
    let last = *devices().last().unwrap();
    std::thread::scope(|s| {
        s.spawn(|| {
            cuda::set_device(last).unwrap();
            assert_eq!(cuda::current_device().unwrap(), last);
            cuda::require_current_device(last, "test").unwrap();
        });
        // A fresh thread starts on device 0, whatever other threads chose.
        s.spawn(|| {
            assert_eq!(cuda::current_device().unwrap(), 0);
            if last != 0 {
                assert!(cuda::require_current_device(last, "test").is_err());
            }
        });
    });
}

#[test]
fn invalid_device_index_is_an_error() {
    let n = cuda::device_count().unwrap();
    assert!(cuda::synchronize(n).is_err());
    assert!(cuda::multi_processor_count(n).is_err());
    assert!(cuda::set_device(n).is_err());
    assert!(cuda::memory_stats(-1).is_err());
    assert!(Tensor::empty(&[1], DType::F32, Device::Cuda(n)).is_err());
}
