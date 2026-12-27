// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! CUDA through libtorch. Requires the GPUs of the reference host
//! (`docker run --gpus ...`); there is no CPU fallback.

use half::f16;
use vllm_sys::dist::physical_device_id;
use vllm_sys::nvml::Nvml;
use vllm_sys::{cuda, Arg, DType, Device, EventOptions, Operator, Stream, Tensor, Value};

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

/// NVML has a value for each sensor of a 2080 Ti, and an error for a card
/// that is not there.
#[test]
fn every_card_has_its_sensors() {
    let nvml = Nvml::open().unwrap();
    for device in devices() {
        let card = nvml.card(physical_device_id(device).unwrap()).unwrap();
        println!("{card:?}");
        assert!(card.name.contains("RTX 2080 Ti"), "{}", card.name);
        assert!((10..100).contains(&card.temperature.unwrap()));
        assert!((80..100).contains(&card.slowdown_temperature.unwrap()));
        assert!(card.fan.unwrap() <= 100 && card.load.unwrap() <= 100);
        assert!((1_000..400_000).contains(&card.power_milliwatts.unwrap()));
        assert!((100_000..400_000).contains(&card.power_limit_milliwatts.unwrap()));
        assert!(card.clock.unwrap() <= card.max_clock.unwrap());
        assert!(card.memory_clock.unwrap() > 0);
        let total = card.memory_total_bytes.unwrap();
        assert!(total > 10 << 30 && card.memory_used_bytes.unwrap() <= total);
        assert!(card.throttle_reasons.is_some());
    }
    assert!(nvml.card(99).is_err() && nvml.card(-1).is_err());
    // One user less: the other goes on.
    let other = Nvml::open().unwrap();
    drop(nvml);
    assert!(other.card(physical_device_id(0).unwrap()).is_ok());
}

/// Writes to the same tensor take effect in the order of the stream: the
/// kernels between two of them see the values of the first, although the
/// device has not come to it when the host makes the second.
#[test]
fn writes_keep_their_place_among_the_kernels() {
    let device = Device::Cuda(0);
    let t = Tensor::empty(&[4, 256], DType::I64, device).unwrap();
    let address = t.data_ptr().unwrap();
    let copy = Operator::find("aten::clone", "").unwrap();
    // About 0.2 s at 1.6 GHz.
    cuda::set_device(0).unwrap();
    cuda::sleep(300_000_000).unwrap();
    let slept = Stream::current(0)
        .unwrap()
        .record_event(EventOptions::default())
        .unwrap();
    let mut seen = Vec::new();
    for round in 0..20i64 {
        let values: Vec<i64> = (0..1024).map(|i| round * 10_000 + i).collect();
        t.write(&values).unwrap();
        let [Value::Tensor(copied)] = &copy.call(&[Arg::Tensor(&t), Arg::None]).unwrap()[..] else {
            panic!("expected one tensor");
        };
        seen.push((values, copied.shallow_clone().unwrap()));
        // Computed in the pinned memory itself.
        let values: Vec<i64> = (0..1024).map(|i| round * 30_000 + i).collect();
        t.write_with(|bytes| {
            for (value, bytes) in values.iter().zip(bytes.chunks_exact_mut(8)) {
                bytes.copy_from_slice(&value.to_ne_bytes());
            }
            Ok(())
        })
        .unwrap();
        let [Value::Tensor(copied)] = &copy.call(&[Arg::Tensor(&t), Arg::None]).unwrap()[..] else {
            panic!("expected one tensor");
        };
        seen.push((values, copied.shallow_clone().unwrap()));
        // A new tensor, too, whose memory another one of the round had.
        let values: Vec<i64> = (0..1024).map(|i| round * 20_000 + i).collect();
        let new = Tensor::from_slice_async(&values, &[4, 256], device).unwrap();
        let [Value::Tensor(copied)] = &copy.call(&[Arg::Tensor(&new), Arg::None]).unwrap()[..]
        else {
            panic!("expected one tensor");
        };
        seen.push((values, copied.shallow_clone().unwrap()));
    }
    assert!(!slept.query().unwrap(), "a write waited for the device");
    for (values, copied) in &seen {
        assert_eq!(&copied.to_vec::<i64>().unwrap(), values);
    }
    assert_eq!(t.data_ptr().unwrap(), address);
    assert!(t.write(&[0i64; 1023]).is_err());
    assert!(t.write(&[0f64; 1024]).is_err());
    // An operator's output, which is an inference tensor.
    let (_, last) = &seen[0];
    last.write(&[5i64; 1024]).unwrap();
    assert_eq!(last.to_vec::<i64>().unwrap(), [5; 1024]);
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
