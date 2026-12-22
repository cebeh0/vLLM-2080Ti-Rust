// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! What the golden tests share.

use std::path::PathBuf;

use serde_json::Value as Json;

pub fn env(name: &str) -> PathBuf {
    std::env::var(name)
        .unwrap_or_else(|_| panic!("{name} (run through scripts/cargo-in-reference.sh)"))
        .into()
}

/// The lines of a golden of the reference's HTTP server.
pub fn lines(file: &str, count: usize) -> Vec<Json> {
    let path = env("RUSTPORT_GOLDEN_DIR").join("p5-http/out").join(file);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let cases: Vec<Json> = text
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(cases.len(), count, "{file}");
    cases
}

/// Splits `items` over the cores and runs `check` on each part.
pub fn in_parallel<T: Sync>(items: &[T], check: impl Fn(&[T]) + Sync) {
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    std::thread::scope(|scope| {
        for part in items.chunks(items.len().div_ceil(threads)) {
            scope.spawn(|| check(part));
        }
    });
}

/// The bytes of a request; the goldens hold them as Latin-1.
pub fn body(case: &Json) -> Vec<u8> {
    let text = case["body"].as_str().unwrap();
    text.chars().map(|c| u8::try_from(c).unwrap()).collect()
}
