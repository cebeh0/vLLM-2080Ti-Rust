// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Streams and events with the semantics of torch.cuda. Needs a GPU.

use vllm_sys::{cuda, Arg, Device, Event, EventOptions, Operator, Stream, Tensor};

/// Long enough (about 0.1 s on a 2080 Ti) that work queued behind it is
/// still pending when the host checks.
const BUSY_CYCLES: i64 = 200_000_000;
const ELEMENTS: usize = 1 << 20;

fn fill(t: &Tensor, value: f64) {
    Operator::find("aten::fill_", "Scalar")
        .unwrap()
        .call(&[Arg::Tensor(t), Arg::Double(value)])
        .unwrap();
}

/// A zeroed GPU tensor, after one launch of every kernel the ordering tests
/// use. Neither the fork nor torch 2.14 sets CUDA_MODULE_LOADING, so CUDA 13
/// loads kernel modules lazily, as in the reference, and the first launch of
/// a kernel can wait for all work on the device. Without the warm-up that
/// wait, not the event, would order the streams.
fn warm_zeros_on_gpu() -> Tensor {
    let t =
        Tensor::from_slice(&vec![0.0f32; ELEMENTS], &[ELEMENTS as i64], Device::Cuda(0)).unwrap();
    cuda::sleep(1).unwrap();
    fill(&t, 0.0);
    cuda::synchronize(0).unwrap();
    t
}

/// On `stream`: hold the stream busy, then fill `t` with 7.
fn assert_all_seven(t: &Tensor) {
    let v = t.to_vec::<f32>().unwrap();
    let sevens = v.iter().filter(|&&x| x == 7.0).count();
    assert_eq!(
        sevens,
        v.len(),
        "first {:?}, last {:?}",
        v.first(),
        v.last()
    );
}

fn busy_then_fill(stream: Stream, t: &Tensor) {
    let _guard = stream.guard().unwrap();
    cuda::sleep(BUSY_CYCLES).unwrap();
    fill(t, 7.0);
}

#[test]
fn current_stream_starts_as_default_stream() {
    let default = Stream::default_for(0).unwrap();
    assert_eq!(Stream::current(0).unwrap(), default);
    assert_eq!(default.device(), 0);
    // Kernels launched on the default stream go to the legacy stream 0, as
    // torch.cuda.default_stream().cuda_stream == 0 in the reference.
    assert!(default.as_raw().unwrap().is_null());
}

#[test]
fn pool_streams_are_distinct_and_prioritized() {
    let default = Stream::default_for(0).unwrap();
    let low = Stream::from_pool(0, 0).unwrap();
    assert_ne!(low, default);
    assert!(!low.as_raw().unwrap().is_null());
    assert_eq!(low.priority().unwrap(), 0);
    // Out-of-range priorities are clamped, as torch.cuda.Stream documents.
    assert_eq!(Stream::from_pool(0, 100).unwrap().priority().unwrap(), 0);
    let high = Stream::from_pool(0, -100).unwrap().priority().unwrap();
    assert!(high < 0, "highest priority {high}");
    assert!(Stream::from_pool(0, 99).is_ok());
    assert!(Stream::from_pool(99, 0).is_err());
}

#[test]
fn guard_sets_and_restores_the_thread_local_current_stream() {
    let default = Stream::default_for(0).unwrap();
    let pool = Stream::from_pool(0, 0).unwrap();
    {
        let _guard = pool.guard().unwrap();
        assert_eq!(Stream::current(0).unwrap(), pool);
        // Other threads keep their own current stream.
        let other = std::thread::spawn(|| Stream::current(0).unwrap())
            .join()
            .unwrap();
        assert_eq!(other, default);
    }
    assert_eq!(Stream::current(0).unwrap(), default);

    pool.set_current().unwrap();
    assert_eq!(Stream::current(0).unwrap(), pool);
    default.set_current().unwrap();
}

#[test]
fn event_orders_work_across_streams() {
    let t = warm_zeros_on_gpu();
    let side = Stream::from_pool(0, 0).unwrap();
    busy_then_fill(side, &t);
    let mut event = Event::new(EventOptions::default()).unwrap();
    event.record(side).unwrap();
    // The side stream is still busy, so the wait below is what orders the copy.
    assert!(!event.query().unwrap());
    assert!(!side.query().unwrap());

    Stream::current(0).unwrap().wait_event(&event).unwrap();
    // to_vec copies on the current (default) stream.
    assert_all_seven(&t);
    assert!(event.query().unwrap());
    assert!(side.query().unwrap());
}

#[test]
fn fill_on_side_stream_completes_after_synchronize() {
    let t = warm_zeros_on_gpu();
    let side = Stream::from_pool(0, 0).unwrap();
    busy_then_fill(side, &t);
    side.synchronize().unwrap();
    assert_all_seven(&t);
}

#[test]
fn wait_stream_orders_work_across_streams() {
    let t = warm_zeros_on_gpu();
    let side = Stream::from_pool(0, 0).unwrap();
    busy_then_fill(side, &t);
    assert!(!side.query().unwrap());
    Stream::current(0).unwrap().wait_stream(side).unwrap();
    assert_all_seven(&t);
}

#[test]
fn timing_events_measure_elapsed_time() {
    let stream = Stream::current(0).unwrap();
    let timing = EventOptions {
        enable_timing: true,
        blocking: true,
    };
    let mut start = Event::new(timing).unwrap();
    let mut end = Event::new(timing).unwrap();
    start.record(stream).unwrap();
    cuda::sleep(BUSY_CYCLES).unwrap();
    end.record(stream).unwrap();
    end.synchronize().unwrap();
    let ms = start.elapsed_ms(&end).unwrap();
    assert!(ms > 10.0, "{BUSY_CYCLES} cycles took {ms} ms");

    let mut plain = stream.record_event(EventOptions::default()).unwrap();
    plain.synchronize().unwrap();
    let err = plain.elapsed_ms(&end).unwrap_err();
    assert!(err.to_string().contains("enable_timing=True"), "{err}");
    // Re-recording on the same device is allowed.
    plain.record(stream).unwrap();
}

#[test]
fn event_rejects_streams_of_another_device() {
    if cuda::device_count().unwrap() < 2 {
        return;
    }
    let mut event = Event::new(EventOptions::default()).unwrap();
    event.record(Stream::current(0).unwrap()).unwrap();
    let err = event.record(Stream::current(1).unwrap()).unwrap_err();
    assert!(err.to_string().contains("Event device"), "{err}");
}

#[test]
fn stream_arguments_reach_the_dispatcher() {
    let op = Operator::find("aten::record_stream", "").unwrap();
    assert_eq!(
        op.schema().unwrap(),
        "aten::record_stream(Tensor(a!) self, Stream s) -> ()"
    );
    let t = warm_zeros_on_gpu();
    let side = Stream::from_pool(0, 0).unwrap();
    let returned = op.call(&[Arg::Tensor(&t), Arg::Stream(side)]).unwrap();
    assert!(returned.is_empty());
    side.synchronize().unwrap();
}
