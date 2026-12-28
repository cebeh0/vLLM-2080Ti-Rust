// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The runner with several requests per step against tape runs of
//! `parity/tape_multi.py` on route fp8kv4x. A run's scenarios run in the
//! run's order on one runner, each step from the plan the tape recorded:
//! the scheduler's new and running requests with their blocks and
//! prefix-cache hits, the scheduled tokens and the finished requests.
//! Checked per step and rank:
//! - each scheduled request has the slot the reference gave it;
//! - every module output equals its dump bit for bit: in a scenario with
//!   every module dumped every module's, else the text model's and the
//!   logits, the only ones that run dumped;
//! - the sampling parameters the route makes of a request's body equal
//!   those the reference's scheduler recorded.
//!
//! The runner commits the served tokens (teacher forcing); its own samples
//! must equal them, and the served top logprobs must equal the client's
//! records bit for bit.
//!
//! Runs:
//! - `p5-b2-tape4x` (Phase 5, building block 2): multi-short (every module) and
//!   multi-medium, below the QSA indexer budget and within the first block
//!   of mode `align`. The reference finished the requests left at the end
//!   of multi-short in a step the tape did not record (after its last step
//!   and before the first of multi-medium); the test finishes them between
//!   the scenarios.
//! - `p5-b3-tape-align` (building block 3): align-chunks and align-prefix, whose
//!   GDN and PLE states cross block boundaries and start from a prefix-cache
//!   hit (mode `align`). Their contexts pass the indexer budget, where the
//!   reference selects blocks nondeterministically, so the runner gets each
//!   step's recorded selections (`tests/replay.rs`) and must use them all.

#[path = "../../vllm-model/tests/common/mod.rs"]
mod common;
mod support;

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::path::Path;
use std::rc::Rc;

use vllm_loader::Checkpoint;
use vllm_model::ModelConfig;
use vllm_runner::rank::RankSetup;
use vllm_runner::route::FP8_KV_4X;
use vllm_runner::runner::{CachedRequest, NewRequest, StepPlan};
use vllm_sys::dist::{run_ranks, test_args};
use vllm_sys::library::{load_reference_libraries, DEFAULT_SITE_PACKAGES};

use support::tape::{block_lists, ints, param_differences, records, tape_steps};
use support::{replay_next, route_files, step_selections, Position, DEVICES, WORLD};

/// A tape run of `parity/tape_multi.py`.
#[derive(Debug, Clone, Copy)]
struct TapeRun {
    tape: &'static str,
    scenarios: &'static [&'static str],
    /// The scenario whose steps the run dumped every module of.
    full_dumps: Option<&'static str>,
    /// Whether the runner replays the recorded QSA block selections.
    replay_topk: bool,
}

const BLOCK2: TapeRun = TapeRun {
    tape: "p5-b2-tape4x",
    scenarios: &["multi-short", "multi-medium"],
    full_dumps: Some("multi-short"),
    replay_topk: false,
};

const BLOCK3: TapeRun = TapeRun {
    tape: "p5-b3-tape-align",
    scenarios: &["align-chunks", "align-prefix"],
    full_dumps: None,
    replay_topk: true,
};

/// What the runner produced for a request.
#[derive(Debug, Default)]
struct Output {
    tokens: Vec<i64>,
    own_tokens: Vec<i64>,
    top_logprobs: Vec<Vec<(i64, f64)>>,
}

#[test]
fn runner_replays_the_multi_request_tape() {
    replay_tape("runner_replays_the_multi_request_tape", BLOCK2);
}

#[test]
fn runner_moves_the_align_states_of_the_tape() {
    replay_tape("runner_moves_the_align_states_of_the_tape", BLOCK3);
}

fn replay_tape(name: &str, run: TapeRun) {
    let _gpus = support::gpus();
    let problems = run_ranks(WORLD, &test_args(name), |group| {
        load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES))?;
        let files = route_files(&FP8_KV_4X);
        let ckpt = Checkpoint::open(&files.model_dir)?;
        let config = ModelConfig::from_checkpoint(&files.model_dir)?;
        let setup = RankSetup {
            files: &files,
            ckpt: &ckpt,
            config: &config,
            group,
            devices: &DEVICES,
            route: FP8_KV_4X,
            images: None,
            draft: None,
        };
        let rank = group.rank();
        let route = setup.route_sampling()?;
        let position = Rc::new(RefCell::new(Position::new(rank, run.tape, run.full_dumps)));
        let selections = Rc::new(RefCell::new(VecDeque::new()));
        let problems = setup.with_runner(|runner| {
            let observer = Rc::clone(&position);
            runner
                .runtime()
                .set_observer(Some(Box::new(move |module, outputs| {
                    observer.borrow_mut().observe(module, outputs);
                    Ok(())
                })));
            if run.replay_topk {
                let source = Rc::clone(&selections);
                runner
                    .runtime()
                    .set_topk_replay(Some(Box::new(move |visible, out| {
                        replay_next(&source, visible, out)
                    })));
            }
            let mut problems = Vec::new();
            let mut running = BTreeSet::new();
            for &scenario in run.scenarios {
                if !running.is_empty() {
                    runner.step(&StepPlan {
                        finished: std::mem::take(&mut running).into_iter().collect(),
                        ..StepPlan::default()
                    })?;
                }
                let records = records(run.tape, scenario);
                // Request id -> its record.
                let mut record_of: HashMap<String, usize> = HashMap::new();
                let mut outputs: HashMap<String, Output> = HashMap::new();
                for (k, step) in tape_steps(run.tape, scenario).iter().enumerate() {
                    let plan = &step.plan;
                    let mut new = Vec::new();
                    for n in plan["new"].as_array().unwrap() {
                        let id = n["req"].as_str().unwrap().to_owned();
                        let prompt = ints(&n["prompt"]);
                        let r = records
                            .iter()
                            .position(|r| r.prompt == prompt)
                            .unwrap_or_else(|| panic!("{scenario}: no record of {id}'s prompt"));
                        let params = route.params(&records[r].body, prompt.len())?;
                        problems.extend(param_differences(&id, &params, &n["params"]));
                        record_of.insert(id.clone(), r);
                        running.insert(id.clone());
                        new.push(NewRequest {
                            id,
                            prompt_len: prompt.len() as i64,
                            images: Vec::new(),
                            prefill_token_ids: prompt,
                            params,
                            block_ids: block_lists(&n["blocks"]),
                            num_computed_tokens: n["computed"].as_i64().unwrap(),
                            forced_output: Some(records[r].tokens.clone()),
                            record: false,
                        });
                    }
                    let cached = plan["cached"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|c| CachedRequest {
                            id: c["req"].as_str().unwrap().to_owned(),
                            num_computed_tokens: c["computed"].as_i64().unwrap(),
                            new_block_ids: (!c["new_blocks"].is_null())
                                .then(|| block_lists(&c["new_blocks"])),
                        })
                        .collect();
                    let finished: Vec<String> = plan["finished"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|id| id.as_str().unwrap().to_owned())
                        .collect();
                    for id in &finished {
                        running.remove(id);
                    }
                    let step_plan = StepPlan {
                        new,
                        cached,
                        num_scheduled_tokens: plan["tokens"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|t| (t[0].as_str().unwrap().to_owned(), t[1].as_i64().unwrap()))
                            .collect(),
                        finished,
                        ..StepPlan::default()
                    };
                    position.borrow_mut().begin(scenario, k + 1);
                    let recorded = if run.replay_topk {
                        step_selections(run.tape, scenario, rank, k + 1)
                    } else {
                        VecDeque::new()
                    };
                    let count = recorded.len();
                    *selections.borrow_mut() = recorded;
                    let rows = runner.step(&step_plan)?;
                    problems.extend(position.borrow_mut().end());
                    let left = selections.borrow().len();
                    if left != 0 {
                        problems.push(format!(
                            "rank {rank} {scenario} step{}: {left} of {count} recorded \
                                 block selections unused",
                            k + 1
                        ));
                    }
                    for (id, slot) in &step.slots {
                        if runner.slot_of(id) != Some(*slot) {
                            problems.push(format!(
                                "rank {rank} {scenario} step{}: request {id} in slot {:?}, \
                                     the reference's {slot}",
                                k + 1,
                                runner.slot_of(id)
                            ));
                        }
                    }
                    for row in rows {
                        if row.tokens.is_empty() {
                            continue;
                        }
                        let out = outputs.entry(row.id).or_default();
                        out.tokens.extend(row.tokens);
                        out.own_tokens.extend(row.own_tokens);
                        out.top_logprobs.extend(row.top_logprobs);
                    }
                }
                for (id, &r) in &record_of {
                    let record = &records[r];
                    let what = format!("rank {rank} {scenario} {} ({id})", record.name);
                    let out = outputs.remove(id).unwrap_or_default();
                    let n = record.tokens.len();
                    if out.tokens.len() < n || out.tokens[..n] != record.tokens[..] {
                        problems.push(format!(
                            "{what}: tokens {:?}, served {:?}",
                            out.tokens, record.tokens
                        ));
                    }
                    if out.own_tokens.get(..n) != Some(&record.tokens[..]) {
                        problems.push(format!(
                            "{what}: sampled {:?}, served {:?}",
                            out.own_tokens, record.tokens
                        ));
                    }
                    if out.top_logprobs.len() < record.top_logprobs.len() {
                        problems.push(format!(
                            "{what}: {} logprob positions, served {}",
                            out.top_logprobs.len(),
                            record.top_logprobs.len()
                        ));
                    }
                    for (i, (ours, theirs)) in out
                        .top_logprobs
                        .iter()
                        .zip(&record.top_logprobs)
                        .enumerate()
                    {
                        if ours != theirs {
                            problems.push(format!(
                                "{what} token {i}: top logprobs\n  ours   {ours:?}\n  \
                                     served {theirs:?}"
                            ));
                        }
                    }
                    eprintln!(
                        "{what}: {} + {} tokens",
                        record.prompt.len(),
                        out.tokens.len()
                    );
                }
            }
            runner.runtime().set_observer(None);
            runner.runtime().set_topk_replay(None);
            Ok(problems)
        })?;
        group.all_gather_strings(&problems)
    })
    .unwrap();
    let problems: Vec<String> = problems.into_iter().flatten().collect();
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}
