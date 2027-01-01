// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! What the golden tests share.

#[allow(dead_code)]
pub mod answers;

use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use serde_json::Value as Json;
use vllm_text::{ClientError, Tokenizer};

pub fn env(name: &str) -> PathBuf {
    std::env::var(name)
        .unwrap_or_else(|_| panic!("{name} (run through scripts/cargo-in-reference.sh)"))
        .into()
}

pub fn golden(run: &str, file: &str) -> String {
    let path = env("RUSTPORT_GOLDEN_DIR").join(run).join("out").join(file);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The cases of a JSONL golden. Python writes infinity as JSON does not know
/// it; it becomes a string. With `RUSTPORT_DAMAGE_GOLDENS` they are others than
/// the recorded ones (`GOLDEN_SEED` in `kernels-aot/golden/text.sh`) and may be
/// of any number.
pub fn lines(run: &str, file: &str, count: usize) -> Vec<Json> {
    let cases: Vec<Json> = golden(run, file)
        .lines()
        .map(|line| match serde_json::from_str(line) {
            Ok(case) => case,
            Err(_) => serde_json::from_str(&line.replace("-Infinity", "\"-inf\"")).unwrap(),
        })
        .collect();
    let other = std::env::var_os("RUSTPORT_DAMAGE_GOLDENS").is_some();
    assert!(
        other || cases.len() == count,
        "{file}: {} cases",
        cases.len()
    );
    cases
}

#[allow(dead_code)]
pub fn tokenizer() -> &'static Arc<Tokenizer> {
    static TOKENIZER: OnceLock<Arc<Tokenizer>> = OnceLock::new();
    TOKENIZER.get_or_init(|| {
        let dir = env("RUSTPORT_MODEL_DIR");
        Arc::new(Tokenizer::from_dir(Path::new(&dir)).unwrap())
    })
}

/// The tokenizer of the Muse Glimmer 1.5 checkpoint.
#[allow(dead_code)]
pub fn muse_tokenizer() -> &'static Arc<Tokenizer> {
    static TOKENIZER: OnceLock<Arc<Tokenizer>> = OnceLock::new();
    TOKENIZER.get_or_init(|| {
        let dir = env("RUSTPORT_MODEL_DIR_MUSE");
        Arc::new(Tokenizer::from_dir(Path::new(&dir)).unwrap())
    })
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

pub fn ids(v: &Json) -> Vec<u32> {
    let list = v.as_array().unwrap_or_else(|| panic!("not ids: {v}"));
    list.iter().map(|id| id.as_u64().unwrap() as u32).collect()
}

#[allow(dead_code)]
pub fn assert_error(got: &ClientError, want: &Json, context: &dyn std::fmt::Display) {
    assert_eq!(got.message, want["message"].as_str().unwrap(), "{context}");
    assert_eq!(got.parameter, want["parameter"].as_str(), "{context}");
}
