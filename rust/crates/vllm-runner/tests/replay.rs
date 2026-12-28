// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The replay test of deviation A6 (`docs/rust-port/FINDINGS-PHASE2.md` §1).
//! Above the QSA indexer budget the reference's `persistent_topk` selects
//! blocks nondeterministically. Here the runner gets the selections the tape
//! run recorded (`<n>-qsa_topk.safetensors`, per rank in call order) in place
//! of `persistent_topk`'s, and must then reproduce the served tokens and
//! top-20 logprobs bit for bit.
//!
//! The test runs a tape run's first three prompts, in the run's order, on
//! fresh pools, for the FP8-KV route (`p2-tape`) and the NVFP4-KV route
//! (`p3-tape-nvfp4kv`). Each was recorded from its first step. Not for the
//! INT4 route: its reference differs from itself already below the budget
//! (the routed experts, `tests/modules.rs`), which the recorded selections
//! do not fix.
//! very-long-64k was recorded only from its last chunks, so it cannot be
//! replayed.

#[path = "../../vllm-model/tests/common/mod.rs"]
mod common;
mod support;

use std::cell::RefCell;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use serde_json::json;
use vllm_loader::Checkpoint;
use vllm_model::ModelConfig;
use vllm_runner::rank::RankSetup;
use vllm_runner::runner::{GenerateRequest, Generation};
use vllm_sys::dist::{run_ranks, test_args};
use vllm_sys::library::{load_reference_libraries, DEFAULT_SITE_PACKAGES};
use vllm_sys::Error;

use support::{
    replay_next, route_files, served, Served, TapeRoute, DEVICES, FP8_TAPE, NUM_LOGPROBS,
    NVFP4_TAPE, TOPK_DUMP, WORLD,
};

const PROMPTS: [&str; 3] = ["short-sky-blue", "medium-04", "raw-repeat-9k"];

/// The recorded selections of a prompt on a rank, in call order.
fn recorded_selections(tape: &str, r: &Served, rank: usize) -> VecDeque<PathBuf> {
    assert_eq!(
        r.skip, 0,
        "{} was not recorded from its first step",
        r.label
    );
    (1..=r.steps)
        .flat_map(|k| {
            common::StepDumps::open_in(tape, r.label, rank, &format!("step{k}"))
                .files
                .into_iter()
                .filter(|(_, module, _)| module == TOPK_DUMP)
                .map(|(_, _, path)| path)
        })
        .collect()
}

#[test]
fn runner_reproduces_the_tape_run_with_its_block_selections() {
    replay(
        "runner_reproduces_the_tape_run_with_its_block_selections",
        FP8_TAPE,
    );
}

#[test]
fn runner_reproduces_the_nvfp4_tape_run_with_its_block_selections() {
    replay(
        "runner_reproduces_the_nvfp4_tape_run_with_its_block_selections",
        NVFP4_TAPE,
    );
}

/// The tape run's first three prompts with its recorded block selections.
fn replay(name: &str, tape: TapeRoute) {
    let _gpus = support::gpus();
    let problems = run_ranks(WORLD, &test_args(name), |group| {
        load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES))?;
        let files = route_files(&tape.route);
        let ckpt = Checkpoint::open(&files.model_dir)?;
        let config = ModelConfig::from_checkpoint(&files.model_dir)?;
        let requests: Vec<Served> = PROMPTS.into_iter().map(|p| served(tape.tape, p)).collect();
        let setup = RankSetup {
            files: &files,
            ckpt: &ckpt,
            config: &config,
            group,
            devices: &DEVICES,
            route: tape.route,
            images: None,
            draft: None,
        };
        let rank = group.rank();
        let route = setup.route_sampling()?;
        let generations: Vec<(Generation, usize)> = setup.with_runner(|runner| {
            let queue = Rc::new(RefCell::new(VecDeque::new()));
            let source = Rc::clone(&queue);
            runner
                .runtime()
                .set_topk_replay(Some(Box::new(move |visible, out| {
                    replay_next(&source, visible, out)
                })));
            requests
                .iter()
                .map(|r| {
                    let selections = recorded_selections(tape.tape, r, rank);
                    let count = selections.len();
                    *queue.borrow_mut() = selections;
                    // The Phase-2 parity client's body: greedy, 20 logprobs.
                    let params = route.params(
                        &json!({
                            "max_tokens": r.tokens.len(),
                            "ignore_eos": true,
                            "temperature": 0.0,
                            "logprobs": NUM_LOGPROBS,
                        }),
                        r.prompt.len(),
                    )?;
                    let g = runner.generate(&GenerateRequest {
                        prompt_token_ids: &r.prompt,
                        params: &params,
                        forced_output: None,
                        record: false,
                    })?;
                    let left = queue.borrow().len();
                    if left != 0 {
                        return Err(Error::new(format!(
                            "{}: {left} of {count} recorded selections unused",
                            r.label
                        )));
                    }
                    eprintln!(
                        "rank {rank} {}: {} + {} tokens, {count} selections replayed",
                        r.label,
                        r.prompt.len(),
                        g.output_token_ids.len()
                    );
                    Ok((g, count))
                })
                .collect()
        })?;
        group.all_gather_strings(&check_generations(rank, &requests, &generations))
    })
    .unwrap();
    let problems: Vec<String> = problems.into_iter().flatten().collect();
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}

/// The problems of one rank's generations: all must be bitwise equal to the
/// served ones.
fn check_generations(
    rank: usize,
    requests: &[Served],
    generations: &[(Generation, usize)],
) -> Vec<String> {
    let mut problems = Vec::new();
    for (r, (g, count)) in requests.iter().zip(generations) {
        if *count == 0 {
            problems.push(format!("rank {rank} {}: no recorded selections", r.label));
        }
        if g.output_token_ids != r.tokens {
            problems.push(format!(
                "rank {rank} {}: tokens {:?}, served {:?}",
                r.label, g.output_token_ids, r.tokens
            ));
        }
        for (i, (ours, theirs)) in g.top_logprobs.iter().zip(&r.top_logprobs).enumerate() {
            if ours != theirs {
                problems.push(format!(
                    "rank {rank} {} token {i}: top logprobs\n  ours   {ours:?}\n  served {theirs:?}",
                    r.label
                ));
            }
        }
    }
    problems
}
