// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The M-RoPE positions of prompts with images against the reference's
//! (`kernels-aot/golden/image.py`, part `positions` of run `p5-image`). No
//! GPU.
//!
//! Needs `RUSTPORT_GOLDEN_DIR` (`scripts/cargo-in-reference.sh` sets it).

use std::path::Path;

use serde_json::Value;
use sha2::{Digest, Sha256};
use vllm_model::rope::{ImagePlace, RequestPositions, StepPositions};

#[test]
fn positions_match_the_reference() {
    let golden = std::env::var("RUSTPORT_GOLDEN_DIR")
        .expect("RUSTPORT_GOLDEN_DIR (run through scripts/cargo-in-reference.sh)");
    let path = Path::new(&golden).join("p5-image/out/positions.jsonl");
    let cases =
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let (mut compared, mut images) = (0, 0);
    for line in cases.lines() {
        let case: Value = serde_json::from_str(line).unwrap();
        let tokens = case["tokens"].as_i64().unwrap();
        let merge = case["merge"].as_i64().unwrap();
        let places: Vec<ImagePlace> = (case["images"].as_array().unwrap().iter())
            .map(|image| ImagePlace {
                offset: image[0].as_i64().unwrap(),
                height: image[1].as_i64().unwrap() / merge,
                width: image[2].as_i64().unwrap() / merge,
            })
            .collect();
        let request = RequestPositions::new(&places).unwrap();
        // In steps, the last one past the prompt.
        let mut step = StepPositions::default();
        let chunk = tokens / 3 + 1;
        let mut at = 0;
        while at < tokens {
            let len = chunk.min(tokens - at);
            request.extend(at, len, &mut step);
            at += len;
        }
        let bytes: Vec<u8> = (step.rows().iter().flatten())
            .flat_map(|position| position.to_le_bytes())
            .collect();
        let digest: String = (Sha256::digest(bytes).iter())
            .map(|byte| format!("{byte:02x}"))
            .collect();
        assert_eq!(digest, case["sha256"].as_str().unwrap(), "{line}");
        let mut after = StepPositions::default();
        request.extend(tokens + 7, 1, &mut after);
        let next = tokens + 7 + case["delta"].as_i64().unwrap();
        assert_eq!(after.rows(), &[[next], [next], [next]], "{line}");
        compared += 1;
        images += places.len();
    }
    println!("{compared} prompts with {images} images");
    assert!(compared > 2800);
}
