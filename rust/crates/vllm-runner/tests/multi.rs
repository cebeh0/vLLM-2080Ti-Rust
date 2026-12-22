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
//! - `p5-b2-tape4x` (Phase 5, Baustein 2): multi-short (every module) and
//!   multi-medium, below the QSA indexer budget and within the first block
//!   of mode `align`. The reference finished the requests left at the end
//!   of multi-short in a step the tape did not record (after its last step
//!   and before the first of multi-medium); the test finishes them between
//!   the scenarios.
//! - `p5-b3-tape-align` (Baustein 3): align-chunks and align-prefix, whose
//!   GDN and PLE states cross block boundaries and start from a prefix-cache
//!   hit (mode `align`). Their contexts pass the indexer budget, where the
//!   reference selects blocks nondeterministically, so the runner gets each
//!   step's recorded selections (`tests/replay.rs`) and must use them all.

#[path = "../../vllm-model/tests/common/mod.rs"]
mod common;
mod support;

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::rc::Rc;

use serde_json::Value as Json;
use vllm_loader::Checkpoint;
use vllm_model::model::{LOGITS_PROCESSOR, TEXT_MODEL};
use vllm_model::sampler::SamplingParams;
use vllm_model::TextConfig;
use vllm_runner::rank::RankSetup;
use vllm_runner::route::FP8_KV_4X;
use vllm_runner::runner::{CachedRequest, NewRequest, StepPlan};
use vllm_sys::dist::{run_ranks, test_args};
use vllm_sys::library::{load_reference_libraries, DEFAULT_SITE_PACKAGES};
use vllm_sys::Tensor;

use support::{replay_next, route_files, DEVICES, TOPK_DUMP, WORLD};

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

/// Dumps no module output is compared with: the recorded QSA block
/// selections (the `indexer` outputs cover them; [`BLOCK3`] replays them)
/// and the root module, whose output is the text model's.
const ROOT: &str = "";
/// Fields of the client's bodies that the API server reads and the sampling
/// parameters do not (Baustein 10).
const API_FIELDS: [&str; 4] = [
    "prompt",
    "stream",
    "return_token_ids",
    "return_tokens_as_token_ids",
];

/// A request of a scenario as the client recorded it.
#[derive(Debug)]
struct Record {
    name: String,
    prompt: Vec<i64>,
    body: Json,
    tokens: Vec<i64>,
    top_logprobs: Vec<Vec<(i64, f64)>>,
}

fn ints(v: &Json) -> Vec<i64> {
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

fn block_lists(v: &Json) -> Vec<Vec<i32>> {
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
fn records(tape: &str, scenario: &str) -> Vec<Record> {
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
struct TapeStep {
    plan: Json,
    slots: Vec<(String, usize)>,
}

/// The steps of `scenario`, from rank 0's events (both ranks run the same
/// plans).
fn tape_steps(tape: &str, scenario: &str) -> Vec<TapeStep> {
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
fn param_differences(id: &str, ours: &SamplingParams, recorded: &Json) -> Vec<String> {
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

/// The recorded block selections of a step on a rank, in call order.
fn step_selections(tape: &str, scenario: &str, rank: usize, step: usize) -> VecDeque<PathBuf> {
    let dir = common::tape_run_trace_dir(tape)
        .join("tape")
        .join(scenario)
        .join(format!("rank{rank}"))
        .join(format!("step{step}"));
    if !dir.exists() {
        return VecDeque::new();
    }
    common::StepDumps::open_in(tape, scenario, rank, &format!("step{step}"))
        .files
        .into_iter()
        .filter(|(_, module, _)| module == TOPK_DUMP)
        .map(|(_, _, path)| path)
        .collect()
}

/// The module comparison of the step the runner is in.
#[derive(Debug, Default)]
struct Position {
    rank: usize,
    tape: &'static str,
    full_dumps: Option<&'static str>,
    scenario: &'static str,
    step: usize,
    /// How often each module ran so far in the step.
    seen: BTreeMap<String, usize>,
    /// The step's dumps and those of its sampling, once a module ran.
    dumps: Option<(common::StepDumps, common::StepDumps)>,
    compared: Vec<String>,
    problems: Vec<String>,
}

impl Position {
    fn begin(&mut self, scenario: &'static str, step: usize) {
        self.scenario = scenario;
        self.step = step;
        self.seen.clear();
        self.dumps = None;
        self.compared.clear();
    }

    fn step_dir(&self) -> String {
        format!("step{}", self.step)
    }

    fn what(&self) -> String {
        format!("rank {} {} {}", self.rank, self.scenario, self.step_dir())
    }

    /// Compares a module's outputs with their dump, right as the module
    /// returns them.
    fn observe(&mut self, module: &str, outputs: &[&Tensor]) {
        let count = self.seen.entry(module.to_owned()).or_default();
        let occurrence = *count;
        *count += 1;
        if self.dumps.is_none() {
            let step = self.step_dir();
            self.dumps = Some((
                common::StepDumps::open_in(self.tape, self.scenario, self.rank, &step),
                common::StepDumps::open_in(
                    self.tape,
                    self.scenario,
                    self.rank,
                    &format!("{step}.sample"),
                ),
            ));
        }
        let (dumps, sample) = self.dumps.as_ref().expect("opened above");
        let mut files = if module == LOGITS_PROCESSOR {
            sample.of(module)
        } else {
            dumps.of(module)
        };
        if occurrence >= files.len() {
            if self.full_dumps == Some(self.scenario) {
                self.problems.push(format!(
                    "{} {module}: run {} of the module, the tape dumped {}",
                    self.what(),
                    occurrence + 1,
                    files.len()
                ));
            }
            return;
        }
        let file = files.remove(occurrence);
        for (i, t) in outputs.iter().enumerate() {
            let what = format!("{} {module} out.{i}", self.what());
            if let Some(mismatch) = common::compare_with_dump(&what, t, &file, &format!("out.{i}"))
            {
                self.problems.push(mismatch);
            }
        }
        self.compared.push(module.to_owned());
    }

    /// The step's problems, after checking that every dump was compared.
    fn end(&mut self) -> Vec<String> {
        match &self.dumps {
            None => {
                let dir = common::tape_run_trace_dir(self.tape)
                    .join("tape")
                    .join(self.scenario)
                    .join(format!("rank{}", self.rank))
                    .join(self.step_dir());
                if dir.exists() {
                    self.problems.push(format!(
                        "{}: the tape dumped modules, the runner ran none",
                        self.what()
                    ));
                }
            }
            Some((dumps, sample)) => {
                let mut expected: Vec<&str> = dumps
                    .files
                    .iter()
                    .chain(&sample.files)
                    .map(|(_, module, _)| module.as_str())
                    .filter(|m| *m != TOPK_DUMP && *m != ROOT)
                    .collect();
                expected.sort_unstable();
                let mut compared: Vec<&str> = self.compared.iter().map(String::as_str).collect();
                compared.sort_unstable();
                if compared != expected {
                    let missing: Vec<&&str> = expected
                        .iter()
                        .filter(|m| !compared.contains(m))
                        .take(5)
                        .collect();
                    self.problems.push(format!(
                        "{}: compared {} modules, the tape dumped {} (not compared: {missing:?})",
                        self.what(),
                        compared.len(),
                        expected.len()
                    ));
                }
                if !compared.contains(&TEXT_MODEL) {
                    self.problems
                        .push(format!("{}: no {TEXT_MODEL} output", self.what()));
                }
                eprintln!("{}: compared {} modules", self.what(), compared.len());
            }
        }
        std::mem::take(&mut self.problems)
    }
}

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
        let config = TextConfig::from_checkpoint(&files.model_dir)?;
        let setup = RankSetup {
            files: &files,
            ckpt: &ckpt,
            config: &config,
            group,
            devices: &DEVICES,
            route: FP8_KV_4X,
        };
        let rank = group.rank();
        let route = setup.route_sampling()?;
        let position = Rc::new(RefCell::new(Position {
            rank,
            tape: run.tape,
            full_dumps: run.full_dumps,
            ..Position::default()
        }));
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
                        let Some(token) = row.token else {
                            continue;
                        };
                        let out = outputs.entry(row.id).or_default();
                        out.tokens.push(token);
                        out.own_tokens.push(row.own_token);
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
