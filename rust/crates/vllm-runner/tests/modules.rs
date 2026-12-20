// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Every module output of the NVFP4-KV route against its tape run
//! (`p3-tape-nvfp4kv`), bit for bit: the runner generates the dumped
//! prompt (short-sky-blue, a prefill and three decode steps) on the route's
//! compact pools, and each step's outputs must equal the step's dumps. This
//! is the FP8-KV route's `text_model_matches_reference_on_both_ranks`
//! (`vllm-model/tests/model.rs`) through the runner, whose KV layout the
//! NVFP4 store and attention read: the QSA layers' main K/V in nvfp4.

#[path = "../../vllm-model/tests/common/mod.rs"]
mod common;
mod support;

use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;

use serde_json::json;
use vllm_loader::Checkpoint;
use vllm_model::model::{LOGITS_PROCESSOR, TEXT_MODEL};
use vllm_model::{ops, TextConfig};
use vllm_runner::rank::RankSetup;
use vllm_runner::runner::GenerateRequest;
use vllm_sys::dist::{run_ranks, test_args};
use vllm_sys::library::{load_reference_libraries, DEFAULT_SITE_PACKAGES};
use vllm_sys::{Error, Tensor};

use support::{route_files, served, DEVICES, NUM_LOGPROBS, NVFP4_TAPE, WORLD};

const PROMPT: &str = "short-sky-blue";
/// Dumps no module output is compared with: the recorded QSA block
/// selections (the `indexer` outputs cover them) and the root module, whose
/// output is the text model's.
const QSA_TOPK: &str = "qsa_topk";
const ROOT: &str = "";

type Observed = Rc<RefCell<Vec<(String, Vec<Tensor>)>>>;

#[test]
fn runner_modules_match_the_nvfp4_tape() {
    let tape = NVFP4_TAPE;
    let name = "runner_modules_match_the_nvfp4_tape";
    let _gpus = support::gpus();
    let problems = run_ranks(WORLD, &test_args(name), |group| {
        load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES))?;
        let files = route_files(&tape.route);
        let ckpt = Checkpoint::open(&files.model_dir)?;
        let config = TextConfig::from_checkpoint(&files.model_dir)?;
        let request = served(tape.tape, PROMPT);
        assert_eq!(request.skip, 0, "{PROMPT} was recorded from its first step");
        let setup = RankSetup {
            files: &files,
            ckpt: &ckpt,
            config: &config,
            group,
            devices: &DEVICES,
            route: tape.route,
        };
        let rank = group.rank();
        let route = setup.route_sampling()?;
        let observed: Observed = Rc::default();
        let generation = setup.with_runner(|runner| {
            let sink = Rc::clone(&observed);
            // Clones: the decode's conv update overwrites in_proj_qkvz in
            // place.
            runner
                .runtime()
                .set_observer(Some(Box::new(move |module, outputs| {
                    let copies = outputs
                        .iter()
                        .map(|t| ops::clone(t))
                        .collect::<vllm_sys::Result<Vec<_>>>()?;
                    sink.borrow_mut().push((module.to_owned(), copies));
                    Ok(())
                })));
            // The parity client's body: greedy, 20 logprobs.
            let params = route.params(
                &json!({
                    "max_tokens": request.tokens.len(),
                    "ignore_eos": true,
                    "temperature": 0.0,
                    "logprobs": NUM_LOGPROBS,
                }),
                request.prompt.len(),
            )?;
            let g = runner.generate(&GenerateRequest {
                prompt_token_ids: &request.prompt,
                params: &params,
                forced_output: None,
                record: false,
            });
            runner.runtime().set_observer(None);
            g
        })?;
        let mut problems = Vec::new();
        if generation.output_token_ids != request.tokens {
            problems.push(format!(
                "rank {rank}: tokens {:?}, served {:?}",
                generation.output_token_ids, request.tokens
            ));
        }
        // One step per generated token; each ends with the logits.
        let mut steps: Vec<Vec<(String, Vec<Tensor>)>> = vec![Vec::new()];
        for entry in observed.borrow_mut().drain(..) {
            let last = entry.0 == LOGITS_PROCESSOR;
            steps.last_mut().expect("a step").push(entry);
            if last {
                steps.push(Vec::new());
            }
        }
        if steps.pop().is_some_and(|rest| !rest.is_empty()) {
            return Err(Error::new("observations after the last logits"));
        }
        if steps.len() != request.steps {
            problems.push(format!(
                "rank {rank}: {} steps, the tape recorded {}",
                steps.len(),
                request.steps
            ));
        }
        for (k, outputs) in steps.iter().enumerate() {
            let step = format!("step{}", k + 1);
            let dumps = common::StepDumps::open_in(tape.tape, PROMPT, rank, &step);
            let sample_dumps =
                common::StepDumps::open_in(tape.tape, PROMPT, rank, &format!("{step}.sample"));
            let mut modules = Vec::new();
            for (module, tensors) in outputs {
                let file = if module == LOGITS_PROCESSOR {
                    sample_dumps.one(module)
                } else {
                    dumps.one(module)
                };
                for (i, t) in tensors.iter().enumerate() {
                    problems.extend(common::compare_with_dump(
                        &format!("rank {rank} {step} {module} out.{i}"),
                        t,
                        &file,
                        &format!("out.{i}"),
                    ));
                }
                modules.push(module.clone());
            }
            modules.sort();
            let mut expected: Vec<String> = dumps
                .files
                .iter()
                .chain(&sample_dumps.files)
                .map(|(_, module, _)| module.clone())
                .filter(|m| m != QSA_TOPK && m != ROOT)
                .collect();
            expected.sort();
            if modules != expected {
                problems.push(format!(
                    "rank {rank} {step}: compared {} modules, the tape dumped {}",
                    modules.len(),
                    expected.len()
                ));
            }
            if !modules.iter().any(|m| m == TEXT_MODEL) {
                problems.push(format!("rank {rank} {step}: no {TEXT_MODEL} output"));
            }
            eprintln!("rank {rank} {step}: compared {} modules", modules.len());
        }
        group.all_gather_strings(&problems)
    })
    .unwrap();
    let problems: Vec<String> = problems.into_iter().flatten().collect();
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}
