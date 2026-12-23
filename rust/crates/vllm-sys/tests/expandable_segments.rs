// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! When [`cuda::default_to_expandable_segments`] turns them on, and that the
//! caching allocator then really joins freed neighbours. Both belong to the
//! process, so every case runs in one of its own.

use std::env;
use std::process::Command;

use vllm_sys::dist::test_args;
use vllm_sys::{cuda, DType, Device, Tensor};

const NAME: &str = "expandable_segments_are_the_default_not_a_must";
/// Set in the process of a case: whether the segments are to be on.
const EXPECTED: &str = "RUSTPORT_TEST_EXPECTED";
const ALLOC: &str = "PYTORCH_ALLOC_CONF";
const CUDA_ALLOC: &str = "PYTORCH_CUDA_ALLOC_CONF";

/// The variables of a case, and whether the segments are on.
const CASES: [(&[(&str, &str)], bool); 7] = [
    (&[], true),
    (&[(ALLOC, ""), (CUDA_ALLOC, "")], true),
    (&[(CUDA_ALLOC, "expandable_segments:True")], true),
    (&[(CUDA_ALLOC, "expandable_segments:False")], false),
    (&[(ALLOC, "expandable_segments:False")], false),
    // Settings about something else are the user's as well.
    (&[(CUDA_ALLOC, "max_split_size_mb:512")], false),
    (&[(ALLOC, "max_split_size_mb:512")], false),
];

/// In a case's process: the setting, and what the allocator makes of it.
fn check(expected: bool) {
    let device = 0;
    assert_eq!(cuda::default_to_expandable_segments().unwrap(), expected);
    assert_eq!(cuda::expandable_segments().unwrap(), expected);
    let mib = |n: i64| Tensor::empty(&[n << 20], DType::U8, Device::Cuda(device)).unwrap();
    let reserved = || cuda::memory_stats(device).unwrap().reserved_bytes >> 20;
    // Two freed neighbours of 60 MiB: a segment of its own for each cannot
    // hold 120 MiB, one that expands can.
    let two = (mib(60), mib(60));
    assert_eq!(reserved(), 120);
    drop(two);
    let _one = mib(120);
    assert_eq!(reserved(), if expected { 120 } else { 240 });
}

#[test]
fn expandable_segments_are_the_default_not_a_must() {
    if let Ok(expected) = env::var(EXPECTED) {
        return check(expected == "true");
    }
    for (variables, expected) in CASES {
        let output = Command::new(env::current_exe().unwrap())
            .args(test_args(NAME))
            .env_remove(ALLOC)
            .env_remove(CUDA_ALLOC)
            .envs(variables.iter().copied())
            .env(EXPECTED, expected.to_string())
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{variables:?}: {}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}
