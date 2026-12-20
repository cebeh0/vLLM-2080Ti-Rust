// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Greedy token selection and the top-20 logprobs against what the
//! reference server answered in the tape run (prompt `short-sky-blue`,
//! `requests.jsonl`): from the dumped logits of each of its four steps on
//! both ranks, the sampled token and the 20 top tokens with their logprobs
//! must equal the served ones exactly.

mod common;

use std::path::Path;

use serde_json::Value as Json;
use vllm_model::model::LOGITS_PROCESSOR;
use vllm_model::sampler::{compute_topk_scores, gumbel_sample};
use vllm_model::Runtime;
use vllm_sys::library::{load_reference_libraries, DEFAULT_SITE_PACKAGES};
use vllm_sys::{cuda, Device, Tensor};

const PROMPT: &str = "short-sky-blue";
const NUM_LOGPROBS: i64 = 20;

/// The served record of the prompt in the tape run.
fn served() -> Json {
    let path = common::tape_trace_dir()
        .parent()
        .expect("tape run directory")
        .join("requests.jsonl");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    text.lines()
        .map(|line| serde_json::from_str::<Json>(line).unwrap())
        .find(|r| r["id"] == PROMPT)
        .unwrap_or_else(|| panic!("{PROMPT} not in {}", path.display()))
}

#[test]
fn greedy_tokens_and_logprobs_match_the_served_ones() {
    load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES)).unwrap();
    let record = served();
    let outputs: Vec<i64> = record["output_token_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t.as_i64().unwrap())
        .collect();
    let top = record["top_logprobs"].as_array().unwrap();
    let prompt_len = record["prompt_token_ids"].as_array().unwrap().len() as i64;
    let mut problems = Vec::new();
    for rank in 0..2 {
        cuda::set_device(rank as i32).unwrap();
        let device = Device::Cuda(rank as i32);
        let rt = Runtime::new(rank as i32, &common::triton_aot_dir()).unwrap();
        // One request in state slot 0, greedy (temperature 0).
        let idx_mapping = Tensor::from_slice(&[0i64], &[1], device).unwrap();
        let temperature = Tensor::from_slice(&[0f32], &[1], device).unwrap();
        let seeds = Tensor::from_slice(&[0i64], &[1], device).unwrap();
        for (step, served_token) in outputs.iter().enumerate() {
            let dumps = common::StepDumps::open(PROMPT, rank, &format!("step{}.sample", step + 1));
            let logits = common::dump_tensor(&dumps.one(LOGITS_PROCESSOR), "out.0", device);
            // The position of the step's last token.
            let pos = Tensor::from_slice(&[prompt_len - 1 + step as i64], &[1], device).unwrap();
            let sampled =
                gumbel_sample(&rt, &logits, &idx_mapping, &temperature, &seeds, &pos).unwrap();
            let scores = compute_topk_scores(&rt, &logits, NUM_LOGPROBS, &sampled).unwrap();
            let what = format!("rank {rank} step {}", step + 1);
            let token = sampled.to_vec::<i64>().unwrap()[0];
            if token != *served_token {
                problems.push(format!("{what}: sampled {token}, served {served_token}"));
            }
            let ids = scores.token_ids.to_vec::<i64>().unwrap();
            let logprobs = scores.logprobs.to_vec::<f32>().unwrap();
            assert_eq!(ids.len(), 1 + NUM_LOGPROBS as usize, "{what}");
            let served_top = top[step].as_array().unwrap();
            assert_eq!(served_top.len(), NUM_LOGPROBS as usize, "{what}");
            for (k, pair) in served_top.iter().enumerate() {
                let (id, logprob) = (pair[0].as_i64().unwrap(), pair[1].as_f64().unwrap());
                let (port_id, port_logprob) = (ids[1 + k], f64::from(logprobs[1 + k]));
                if port_id != id || port_logprob != logprob {
                    problems.push(format!(
                        "{what} top {k}: port ({port_id}, {port_logprob}), served ({id}, {logprob})"
                    ));
                }
            }
            let rank_of_sampled = scores.ranks.to_vec::<i64>().unwrap()[0];
            if rank_of_sampled < 1 {
                problems.push(format!("{what}: sampled token rank {rank_of_sampled}"));
            }
        }
    }
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}
