// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The runs of `parity/tape_multi.py`: the client's requests and the
//! scheduler's plan of every step.

use std::path::PathBuf;

use serde_json::Value as Json;
use vllm_model::sampler::SamplingParams;

use crate::common;

/// Fields of the client's bodies that the API server reads and the sampling
/// parameters do not (building block 10).
const API_FIELDS: [&str; 4] = [
    "prompt",
    "stream",
    "return_token_ids",
    "return_tokens_as_token_ids",
];

/// A request of a scenario as the client recorded it.
#[derive(Debug)]
pub struct Record {
    pub name: String,
    pub prompt: Vec<i64>,
    pub body: Json,
    pub tokens: Vec<i64>,
    pub top_logprobs: Vec<Vec<(i64, f64)>>,
}

pub fn ints(v: &Json) -> Vec<i64> {
    v.as_array()
        .unwrap_or_else(|| panic!("not a list: {v}"))
        .iter()
        .map(|t| t.as_i64().unwrap())
        .collect()
}

/// A request body without its API fields.
fn sampling_fields(body: &Json) -> Json {
    let mut body = body.clone();
    let fields = body.as_object_mut().expect("request body is an object");
    for key in API_FIELDS {
        fields.remove(key);
    }
    body
}

pub fn block_lists(v: &Json) -> Vec<Vec<i32>> {
    v.as_array()
        .unwrap_or_else(|| panic!("not a list of block lists: {v}"))
        .iter()
        .map(|g| ints(g).into_iter().map(|b| b as i32).collect())
        .collect()
}

fn run_dir(tape: &str) -> PathBuf {
    common::tape_run_trace_dir(tape)
        .parent()
        .expect("tape run directory")
        .to_path_buf()
}

/// The client's records of `scenario` (`requests.jsonl`).
pub fn records(tape: &str, scenario: &str) -> Vec<Record> {
    let path = run_dir(tape).join("requests.jsonl");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    text.lines()
        .map(|line| serde_json::from_str::<Json>(line).unwrap())
        .filter(|r| r["scenario"] == scenario)
        .map(|r| Record {
            name: r["name"].as_str().unwrap().to_owned(),
            prompt: ints(&r["prompt_token_ids"]),
            body: sampling_fields(&r["request"]),
            tokens: ints(&r["output_token_ids"]),
            top_logprobs: r["top_logprobs"]
                .as_array()
                .unwrap()
                .iter()
                .map(|position| {
                    position
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|e| (e[0].as_i64().unwrap(), e[1].as_f64().unwrap()))
                        .collect()
                })
                .collect(),
        })
        .collect()
}

/// A step of the tape: the scheduler's plan and the slots of its requests.
#[derive(Debug)]
pub struct TapeStep {
    pub plan: Json,
    pub slots: Vec<(String, usize)>,
}

/// The steps of `scenario`, from rank 0's events (both ranks run the same
/// plans).
pub fn tape_steps(tape: &str, scenario: &str) -> Vec<TapeStep> {
    let dir = common::tape_run_trace_dir(tape)
        .join("tape")
        .join(scenario)
        .join("rank0");
    let mut steps = Vec::new();
    for k in 1.. {
        let path = dir.join(format!("step{k}.jsonl"));
        let Ok(text) = std::fs::read_to_string(&path) else {
            break;
        };
        let mut plan = None;
        let mut slots = None;
        for line in text.lines() {
            let event: Json = serde_json::from_str(line).unwrap();
            match event["k"].as_str() {
                Some("plan") => plan = Some(event),
                Some("slots") => {
                    slots = Some(
                        event["slots"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|s| {
                                (
                                    s[0].as_str().unwrap().to_owned(),
                                    s[1].as_u64().unwrap() as usize,
                                )
                            })
                            .collect(),
                    )
                }
                _ => {}
            }
        }
        steps.push(TapeStep {
            plan: plan.unwrap_or_else(|| panic!("{}: no plan", path.display())),
            slots: slots.unwrap_or_else(|| panic!("{}: no slots", path.display())),
        });
    }
    assert!(!steps.is_empty(), "{}: no steps", dir.display());
    steps
}

/// Where the parameters the route made differ from the recorded ones.
pub fn param_differences(id: &str, ours: &SamplingParams, recorded: &Json) -> Vec<String> {
    let f = |key: &str| recorded[key].as_f64();
    let i = |key: &str| recorded[key].as_i64();
    let mut differences = Vec::new();
    let mut check = |what: &str, equal: bool, ours: String| {
        if !equal {
            differences.push(format!(
                "request {id}: {what} {ours}, the reference's {}",
                recorded[what]
            ));
        }
    };
    check(
        "temperature",
        f("temperature") == Some(ours.temperature),
        ours.temperature.to_string(),
    );
    check(
        "top_p",
        f("top_p") == Some(ours.top_p),
        ours.top_p.to_string(),
    );
    check(
        "top_k",
        i("top_k") == Some(ours.top_k),
        ours.top_k.to_string(),
    );
    check(
        "min_p",
        f("min_p") == Some(ours.min_p),
        ours.min_p.to_string(),
    );
    check("seed", i("seed") == ours.seed, format!("{:?}", ours.seed));
    check(
        "max_tokens",
        i("max_tokens") == ours.max_tokens,
        format!("{:?}", ours.max_tokens),
    );
    check(
        "min_tokens",
        i("min_tokens") == Some(ours.min_tokens),
        ours.min_tokens.to_string(),
    );
    check(
        "presence_penalty",
        f("presence_penalty") == Some(ours.presence_penalty),
        ours.presence_penalty.to_string(),
    );
    check(
        "frequency_penalty",
        f("frequency_penalty") == Some(ours.frequency_penalty),
        ours.frequency_penalty.to_string(),
    );
    check(
        "repetition_penalty",
        f("repetition_penalty") == Some(ours.repetition_penalty),
        ours.repetition_penalty.to_string(),
    );
    check(
        "logprobs",
        i("logprobs") == ours.logprobs,
        format!("{:?}", ours.logprobs),
    );
    check(
        "ignore_eos",
        recorded["ignore_eos"].as_bool() == Some(ours.ignore_eos),
        ours.ignore_eos.to_string(),
    );
    check(
        "stop_token_ids",
        ints(&recorded["stop_token_ids"]) == ours.stop_token_ids,
        format!("{:?}", ours.stop_token_ids),
    );
    differences
}
