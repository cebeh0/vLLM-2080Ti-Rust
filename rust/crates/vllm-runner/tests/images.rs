// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Chats with images on both TP2 ranks against the tape runs `p5-tape-image`
//! (`parity/tape_image.py`, route fp8kv) and `p8-b9-tape` (Muse Glimmer):
//! rank 0's engine core gets the prompts and the picture files the reference
//! was sent, one after the other on one engine, and plans, embeds and
//! generates by itself.
//!
//! Checked for every step with tokens:
//! - the plan: the tokens of the step, the images it embeds, those whose
//!   embeddings it drops, and that the runner keeps the others;
//! - on both ranks each module output that the tape dumped, bit for bit: in
//!   `image-full` every module of the tower, with Qwen4 those of the text
//!   model too, else the tower's stages, the text model's output and the
//!   logits.
//!
//! Then the tokens and top logprobs of each chat must equal the served ones.
//!
//! The scenarios have two images in one run of the tower, an image that comes
//! twice, more images than a step may embed, an image that the budget cuts in
//! two, and twelve shapes. With Qwen4 the reference selects QSA blocks
//! nondeterministically once a context passes the indexer's budget, so the
//! runner gets each step's recorded selections (`tests/replay.rs`) and must
//! use them all.

#[path = "../../vllm-model/tests/common/mod.rs"]
mod common;
mod support;

use std::cell::RefCell;
use std::collections::{BTreeSet, VecDeque};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;

use serde_json::{json, Value as Json};
use vllm_core::Scheduler;
use vllm_loader::Checkpoint;
use vllm_media::image;
use vllm_media::processor::{Processor, PromptImage};
use vllm_model::{ModelConfig, TpRank};
use vllm_runner::engine::{
    kv_cache_config, scheduler_config, EngineCore, EngineRequest, NoHooks, StepExecutor,
};
use vllm_runner::images::ImageSettings;
use vllm_runner::kv_cache::KvLayout;
use vllm_runner::plan::{encode_shutdown, encode_step, RankMessage};
use vllm_runner::rank::RankSetup;
use vllm_runner::route::{Route, FP8_KV, MUSE, MUSE_INT4};
use vllm_runner::runner::{Runner, SampledRow, StepPlan};
use vllm_sys::dist::{run_ranks, test_args, ProcessGroup};
use vllm_sys::library::{load_reference_libraries, DEFAULT_SITE_PACKAGES};
use vllm_sys::{Error, Result};

use support::{replay_next, route_files, step_selections, Position, DEVICES, WORLD};

/// The chats of a model with images.
#[derive(Debug, Clone, Copy)]
struct ImageTape {
    run: &'static str,
    route: Route,
    /// The scenario whose steps the run dumped every module of.
    full_dumps: Option<&'static str>,
    /// The checkpoint's file with the options of its image processor.
    processor: &'static str,
    /// The largest image: its patches down and across.
    largest: [usize; 2],
}

const QWEN4: ImageTape = ImageTape {
    run: "p5-tape-image",
    route: FP8_KV,
    full_dumps: Some("image-full"),
    processor: "preprocessor_config.json",
    largest: [64, 64],
};

/// The steps of `image-full` have no dumps of the text model's layers.
const MUSE_GLIMMER: ImageTape = ImageTape {
    run: "p8-b9-tape",
    route: MUSE,
    full_dumps: None,
    processor: "processor_config.json",
    largest: [128, 128],
};

const MUSE_GLIMMER_INT4: ImageTape = ImageTape {
    run: "p10-tape-images",
    route: MUSE_INT4,
    ..MUSE_GLIMMER
};

fn run_dir(run: &str) -> PathBuf {
    common::tape_run_trace_dir(run)
        .parent()
        .expect("tape run directory")
        .to_path_buf()
}

/// The chats of the tape run, in order.
fn chats(run: &str) -> Vec<Json> {
    let path = run_dir(run).join("requests.jsonl");
    std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

fn list(v: &Json) -> &[Json] {
    v.as_array().map_or(&[], Vec::as_slice)
}

fn text(v: &Json) -> &str {
    v.as_str().unwrap_or_else(|| panic!("not a string: {v}"))
}

fn ints(v: &Json) -> Vec<i64> {
    list(v).iter().map(|t| t.as_i64().unwrap()).collect()
}

/// A step of the tape that has tokens, with the scheduler's plan. Those
/// without only tell the ranks that a request has ended, when the timing of
/// the engine's loop leaves room for them.
#[derive(Debug)]
struct TapeStep {
    label: String,
    step: usize,
    plan: Json,
}

fn tape_steps(run: &str, label: &str) -> Vec<TapeStep> {
    let dir = common::tape_run_trace_dir(run).join("tape").join(label);
    let mut steps = Vec::new();
    for step in 1.. {
        let path = dir.join("rank0").join(format!("step{step}.jsonl"));
        let Ok(events) = std::fs::read_to_string(&path) else {
            break;
        };
        let plan: Json = serde_json::from_str(events.lines().next().unwrap()).unwrap();
        assert_eq!(plan["k"], "plan", "{}", path.display());
        if plan["total"] != 0 {
            steps.push(TapeStep {
                label: label.to_owned(),
                step,
                plan,
            });
        }
    }
    assert!(!steps.is_empty(), "{label}: no steps");
    steps
}

/// One rank's place in the tape, and what differed.
struct Tape {
    run: &'static str,
    rank: usize,
    steps: VecDeque<TapeStep>,
    position: Rc<RefCell<Position>>,
    selections: Rc<RefCell<VecDeque<PathBuf>>>,
    /// The images that the plans so far embed and do not drop.
    embedded: BTreeSet<Arc<str>>,
    problems: Vec<String>,
}

impl Tape {
    /// Runs a step of the engine as the next one of the tape.
    fn run(&mut self, plan: &StepPlan, runner: &mut Runner<'_, '_, '_>) -> Result<Vec<SampledRow>> {
        for identifier in &plan.free_images {
            self.embedded.remove(identifier);
        }
        let encode = plan.encode.iter().map(|image| image.identifier.clone());
        self.embedded.extend(encode);
        let rows = self.run_step(plan, runner)?;
        assert_eq!(runner.num_embedded_images(), self.embedded.len());
        Ok(rows)
    }

    fn run_step(
        &mut self,
        plan: &StepPlan,
        runner: &mut Runner<'_, '_, '_>,
    ) -> Result<Vec<SampledRow>> {
        if plan.num_scheduled_tokens.is_empty() {
            return runner.step(plan);
        }
        let Some(TapeStep {
            label,
            step,
            plan: theirs,
        }) = self.steps.pop_front()
        else {
            return Err(Error::new("more steps than the tape has"));
        };
        let rank = self.rank;
        let ours = plan_json(plan);
        for (what, theirs) in [
            ("tokens", theirs["tokens"].clone()),
            ("encode", theirs["encode"].clone()),
            ("free", json!(list(&theirs["free_encoder"]))),
        ] {
            if ours[what] != theirs {
                self.problems.push(format!(
                    "rank {rank} {label} step{step}: {what} {}, the reference's {theirs}",
                    ours[what]
                ));
            }
        }
        self.position.borrow_mut().begin(&label, step);
        *self.selections.borrow_mut() = step_selections(self.run, &label, rank, step);
        let rows = runner.step(plan)?;
        self.problems.extend(self.position.borrow_mut().end());
        let left = self.selections.borrow().len();
        if left != 0 {
            self.problems.push(format!(
                "rank {rank} {label} step{step}: {left} recorded block selections unused"
            ));
        }
        Ok(rows)
    }
}

/// The parts of a plan that do not depend on which blocks were free.
fn plan_json(plan: &StepPlan) -> Json {
    let encode = plan.encode.iter().map(|image| &*image.identifier);
    let free = plan.free_images.iter().map(|identifier| &**identifier);
    json!({
        "tokens": plan.num_scheduled_tokens,
        "encode": encode.collect::<Vec<_>>(),
        "free": free.collect::<Vec<_>>(),
    })
}

/// Rank 0: gives the other rank each plan and runs it.
struct TapeExecutor<'a, 'm, 'w, 'c> {
    tape: Tape,
    runner: &'a mut Runner<'m, 'w, 'c>,
    group: &'a ProcessGroup,
}

impl StepExecutor for TapeExecutor<'_, '_, '_, '_> {
    fn execute(&mut self, plan: &StepPlan) -> Result<Vec<SampledRow>> {
        self.group.broadcast(0, &encode_step(plan)?)?;
        self.tape.run(plan, self.runner)
    }
}

/// A chat of the tape as the engine gets it.
#[derive(Debug)]
struct Chat {
    label: String,
    id: String,
    prompt: Vec<i64>,
    images: Vec<PromptImage>,
    params: Json,
    tokens: Vec<i64>,
    top_logprobs: Json,
}

impl Chat {
    /// Reads the chat's files and its first step, and notes in `steps` the
    /// identifiers of the images each step embeds.
    fn new(run: &str, chat: &Json, steps: &mut [TapeStep], processor: &Processor) -> Self {
        let new = &steps[0].plan["new"][0];
        let id = text(&new["req"]).to_owned();
        let features = list(&new["mm"]).to_vec();
        let names = list(&chat["images"]);
        assert_eq!(features.len(), names.len());
        let images = features.iter().zip(names).map(|(feature, name)| {
            let data = std::fs::read(run_dir(run).join("images").join(text(name))).unwrap();
            let patches = processor.run(&image::decode(&data).unwrap()).unwrap();
            let image = PromptImage {
                identifier: text(&feature["identifier"]).into(),
                offset: usize::try_from(feature["offset"].as_u64().unwrap()).unwrap(),
                tokens: processor.tokens(&patches),
                frame: processor.placeholder().frame.map_or(0, |_| 1),
                patches: Arc::new(patches),
            };
            assert_eq!(feature["length"], image.len(), "{name}");
            assert_eq!(feature["grid"], json!(image.patches.grid), "{name}");
            image
        });
        let images = images.collect();
        let prompt = ints(&chat["prompt_token_ids"]);
        assert_eq!(prompt, ints(&new["prompt"]));
        let params = json!({
            "max_tokens": new["params"]["max_tokens"],
            "temperature": 0.0,
            "logprobs": new["params"]["logprobs"],
        });
        for step in steps {
            let mut encode = Vec::new();
            for entry in list(&step.plan["encoder"]) {
                assert_eq!(entry[0], *id, "one request at a time");
                for input in ints(&entry[1]) {
                    let feature = &features[usize::try_from(input).unwrap()];
                    encode.push(feature["identifier"].clone());
                }
            }
            step.plan["encode"] = json!(encode);
        }
        Self {
            label: text(&chat["label"]).to_owned(),
            id,
            prompt,
            images,
            params,
            tokens: ints(&chat["output_token_ids"]),
            top_logprobs: chat["top_logprobs"].clone(),
        }
    }
}

#[test]
fn engine_answers_the_chats_with_images_of_the_tape() {
    replay(
        "engine_answers_the_chats_with_images_of_the_tape",
        QWEN4,
        // The launcher's options.
        &json!({"size": {"shortest_edge": 65_536, "longest_edge": 1_048_576}}),
    );
}

#[test]
fn engine_answers_the_chats_with_images_of_muse() {
    let name = "engine_answers_the_chats_with_images_of_muse";
    replay(name, MUSE_GLIMMER, &json!({}));
}

#[test]
fn engine_answers_the_chats_with_images_of_muse_int4() {
    let name = "engine_answers_the_chats_with_images_of_muse_int4";
    replay(name, MUSE_GLIMMER_INT4, &json!({}));
}

fn replay(name: &str, of: ImageTape, options: &Json) {
    let _gpus = support::gpus();
    let problems = run_ranks(WORLD, &test_args(name), |group| {
        load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES))?;
        let route = of.route;
        let files = route_files(&route);
        let ckpt = Checkpoint::open(&files.model_dir)?;
        let config = ModelConfig::from_checkpoint(&files.model_dir)?;
        let processor = std::fs::read(files.model_dir.join(of.processor)).unwrap();
        let processor = Processor::from_config(&serde_json::from_slice(&processor).unwrap())
            .unwrap()
            .with_options(options)
            .unwrap();
        let images = ImageSettings::new(64, &processor, true)?;
        assert_eq!(images.unwrap().largest[1..], of.largest);
        let setup = RankSetup {
            files: &files,
            ckpt: &ckpt,
            config: &config,
            group,
            devices: &DEVICES,
            route,
            images,
            draft: None,
        };
        let sampling = setup.route_sampling()?;
        let mut steps = VecDeque::new();
        let mut chats: Vec<Chat> = Vec::new();
        for chat in self::chats(of.run) {
            let mut own = tape_steps(of.run, text(&chat["label"]));
            chats.push(Chat::new(of.run, &chat, &mut own, &processor));
            steps.extend(own);
        }
        assert_eq!(chats.len(), 17);
        let rank = group.rank();
        let position = Rc::new(RefCell::new(Position::new(rank, of.run, of.full_dumps)));
        let selections = Rc::new(RefCell::new(VecDeque::new()));
        let problems = setup.with_runner(|runner| {
            let observer = Rc::clone(&position);
            let source = Rc::clone(&selections);
            let rt = runner.runtime();
            rt.set_observer(Some(Box::new(move |module, outputs| {
                observer.borrow_mut().observe(module, outputs);
                Ok(())
            })));
            rt.set_topk_replay(Some(Box::new(move |visible, out| {
                replay_next(&source, visible, out)
            })));
            let mut tape = Tape {
                run: of.run,
                rank,
                steps,
                position,
                selections,
                embedded: BTreeSet::new(),
                problems: Vec::new(),
            };
            if rank != 0 {
                while let RankMessage::Step(plan) = RankMessage::decode(&group.broadcast(0, &[])?)?
                {
                    tape.run(&plan, runner)?;
                }
            } else {
                let layout = KvLayout::new(&config, TpRank::new(0, WORLD)?, &route.kv_settings())?;
                let (kv, manager) = kv_cache_config(&layout, route.kv_plan)?;
                let pace = route.prefill_pace(false, WORLD);
                let settings = scheduler_config(&route, pace, setup.images.as_ref(), None)?;
                let max_model_len = manager.max_model_len;
                let scheduler = Scheduler::new(settings, kv, &manager)
                    .map_err(|e| Error::new(e.to_string()))?;
                let executor = TapeExecutor {
                    tape,
                    runner: &mut *runner,
                    group,
                };
                let mut engine = EngineCore::new(scheduler, executor, max_model_len);
                let mut problems = Vec::new();
                for chat in chats {
                    let params = sampling.params(&chat.params, chat.prompt.len())?;
                    let mut request =
                        EngineRequest::new(chat.id, chat.prompt, params, max_model_len, None)?;
                    request.images = chat.images;
                    engine.add_request(request)?;
                    let (mut tokens, mut top_logprobs) = (Vec::new(), Vec::new());
                    while engine.has_work() {
                        for output in engine.step(&mut NoHooks)?.outputs {
                            tokens.extend(output.new_token_ids);
                            top_logprobs.extend(output.logprobs);
                        }
                    }
                    if tokens != chat.tokens {
                        problems.push(format!(
                            "{}: tokens {tokens:?}, served {:?}",
                            chat.label, chat.tokens
                        ));
                    }
                    if json!(top_logprobs) != chat.top_logprobs {
                        problems.push(format!(
                            "{}: top logprobs {top_logprobs:?}, served {}",
                            chat.label, chat.top_logprobs
                        ));
                    }
                }
                tape = engine.into_executor().tape;
                tape.problems.extend(problems);
                group.broadcast(0, &encode_shutdown())?;
            }
            if let Some(step) = tape.steps.front() {
                tape.problems.push(format!(
                    "rank {rank}: {} steps of the tape left, from {} step{}",
                    tape.steps.len(),
                    step.label,
                    step.step
                ));
            }
            rt.set_observer(None);
            rt.set_topk_replay(None);
            Ok(tape.problems)
        })?;
        group.all_gather_strings(&problems)
    })
    .unwrap();
    let problems: Vec<String> = problems.into_iter().flatten().collect();
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}
