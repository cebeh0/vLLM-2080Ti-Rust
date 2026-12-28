// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Every module output of a route against its tape run, bit for bit: the
//! runner generates the dumped prompt (short-sky-blue, a prefill and three
//! decode steps) on the route's pools, and each step's outputs must equal
//! the step's dumps. This is the FP8-KV route's
//! `text_model_matches_reference_on_both_ranks` (`vllm-model/tests/model.rs`)
//! through the runner, for
//! - the NVFP4-KV route (`p3-tape-nvfp4kv`), whose compact KV layout the
//!   NVFP4 store and attention read: the QSA layers' main K/V in nvfp4;
//! - the INT4 route (`p3-tape-int4`): the INT4 W4A16 checkpoint, whose
//!   token-mixer projections and routed experts run the Humming INT4 GEMMs.
//!
//! The INT4 reference is not deterministic: two tape runs
//! (`p3-tape-int4`, `p3-tape-int4-b`) first differ in the prefill's
//! `layers.1.mlp.experts` (7324 of 57344 elements, at most 1.2e-4), and
//! from there on in nearly every module. The routed experts' w13 GEMM
//! splits K across CTAs (Humming stream-K, `use_stream_k`): the first slice
//! of a tile writes its partial sum to the fp16 output and the others add
//! theirs, so a row's result depends on where its tile is split. Which tile
//! a row lands in follows the order of an expert's rows in
//! `moe_align_block_size`'s output; that this order varies between runs is
//! the likely cause, not measured on its own. The INT4 test therefore feeds
//! every module the tape's
//! inputs: each output is compared, then overwritten with the tape's
//! (`Inputs::Reference`). Every module must then equal the tape bit for
//! bit, except the routed experts of a prefill step
//! (`NONDETERMINISTIC_EXPERTS`), whose differences must stay within
//! `EXPERT_TOLERANCE`.

#[path = "../../vllm-model/tests/common/mod.rs"]
mod common;
mod support;

use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;

use serde_json::json;
use vllm_loader::{Checkpoint, SafetensorsFile};
use vllm_model::model::{LOGITS_PROCESSOR, TEXT_MODEL};
use vllm_model::{ops, ModelConfig};
use vllm_runner::rank::RankSetup;
use vllm_runner::runner::GenerateRequest;
use vllm_sys::dist::{run_ranks, test_args};
use vllm_sys::library::{load_reference_libraries, DEFAULT_SITE_PACKAGES};
use vllm_sys::{DType, Error, Tensor};

use support::{
    route_files, served, TapeRoute, DEVICES, INT4_TAPE, NUM_LOGPROBS, NVFP4_TAPE, WORLD,
};

const PROMPT: &str = "short-sky-blue";
/// Dumps no module output is compared with: the recorded QSA block
/// selections (the `indexer` outputs cover them) and the root module, whose
/// output is the text model's.
const QSA_TOPK: &str = "qsa_topk";
const ROOT: &str = "";
/// Module name suffix of the routed experts (`FusedMoE`).
const NONDETERMINISTIC_EXPERTS: &str = ".mlp.experts";
/// Largest difference of a routed-experts output from the tape, relative to
/// the largest magnitude of the tape's output: 2^-8. Measured on the tape's
/// inputs (2026-12-21): at most 8.3e-4, in 36 of the 40 layers of the
/// prefill; the decode steps' experts equal the tape. A wrong scale or
/// weight group would differ by the order of the values themselves.
const EXPERT_TOLERANCE: f32 = 1.0 / 256.0;

/// What the modules of a step read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Inputs {
    /// The port's own outputs: the whole run must equal the tape.
    Own,
    /// The tape's: each module output is compared, then overwritten with the
    /// tape's dump, so that the next modules read the reference's values.
    Reference,
}

type Observed = Rc<RefCell<Vec<(String, Vec<Tensor>)>>>;

#[test]
fn runner_modules_match_the_nvfp4_tape() {
    modules_match(
        "runner_modules_match_the_nvfp4_tape",
        NVFP4_TAPE,
        Inputs::Own,
    );
}

#[test]
fn runner_modules_match_the_int4_tape() {
    modules_match(
        "runner_modules_match_the_int4_tape",
        INT4_TAPE,
        Inputs::Reference,
    );
}

/// The single dump of `module` in step `step` (1-based) of the prompt, if
/// the tape has one (the logits in the step's sampling dumps).
fn step_dump(tape: &str, rank: usize, step: usize, module: &str) -> Option<SafetensorsFile> {
    let dir = if module == LOGITS_PROCESSOR {
        format!("step{step}.sample")
    } else {
        format!("step{step}")
    };
    let mut all = common::StepDumps::open_in(tape, PROMPT, rank, &dir).of(module);
    (all.len() == 1).then(|| all.remove(0))
}

/// Overwrites `outputs` with the tape's dump of them, where shapes and
/// dtypes agree (the comparison reports the others).
fn force_reference(file: &SafetensorsFile, outputs: &[&Tensor]) -> vllm_sys::Result<()> {
    for (i, t) in outputs.iter().enumerate() {
        let key = format!("out.{i}");
        if file.info(&key).is_err() {
            continue;
        }
        let reference = common::dump_tensor(file, &key, t.device()?);
        if reference.sizes()? == t.sizes()? && reference.dtype()? == t.dtype()? {
            ops::copy_(t, &reference, false)?;
        }
    }
    Ok(())
}

/// How far a routed-experts output lies from the tape: the largest absolute
/// difference over the largest magnitude of the tape's output.
fn relative_difference(actual: &Tensor, file: &SafetensorsFile, key: &str) -> f32 {
    let as_f32 = |t: &Tensor| {
        ops::to_dtype(t, DType::F32)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
    };
    let reference = common::dump_tensor(file, key, actual.device().unwrap());
    let (a, e) = (as_f32(actual), as_f32(&reference));
    let scale = e.iter().fold(0f32, |m, x| m.max(x.abs()));
    let worst = a
        .iter()
        .zip(&e)
        .fold(0f32, |m, (x, y)| m.max((x - y).abs()));
    if scale == 0.0 {
        worst
    } else {
        worst / scale
    }
}

fn modules_match(name: &str, tape: TapeRoute, inputs: Inputs) {
    let _gpus = support::gpus();
    let problems = run_ranks(WORLD, &test_args(name), |group| {
        load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES))?;
        let files = route_files(&tape.route);
        let ckpt = Checkpoint::open(&files.model_dir)?;
        let config = ModelConfig::from_checkpoint(&files.model_dir)?;
        let request = served(tape.tape, PROMPT);
        assert_eq!(request.skip, 0, "{PROMPT} was recorded from its first step");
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
        let observed: Observed = Rc::default();
        let generation = setup.with_runner(|runner| {
            let sink = Rc::clone(&observed);
            // Clones: the decode's conv update overwrites in_proj_qkvz in
            // place.
            let mut step = 1;
            runner
                .runtime()
                .set_observer(Some(Box::new(move |module, outputs| {
                    let copies = outputs
                        .iter()
                        .map(|t| ops::clone(t))
                        .collect::<vllm_sys::Result<Vec<_>>>()?;
                    if inputs == Inputs::Reference {
                        if let Some(file) = step_dump(tape.tape, rank, step, module) {
                            force_reference(&file, outputs)?;
                        }
                    }
                    if module == LOGITS_PROCESSOR {
                        step += 1;
                    }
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
                    let what = format!("rank {rank} {step} {module} out.{i}");
                    let key = format!("out.{i}");
                    let Some(mismatch) = common::compare_with_dump(&what, t, &file, &key) else {
                        continue;
                    };
                    // A prefill step's routed experts, on the tape's inputs.
                    let tolerated = inputs == Inputs::Reference
                        && module.ends_with(NONDETERMINISTIC_EXPERTS)
                        && t.sizes()?.first().is_some_and(|&rows| rows > 1);
                    if !tolerated {
                        problems.push(mismatch);
                        continue;
                    }
                    let relative = relative_difference(t, &file, &key);
                    eprintln!("{mismatch}; relative {relative:.3e}");
                    if relative > EXPERT_TOLERANCE {
                        problems.push(format!(
                            "{mismatch}; relative {relative:.3e} over {EXPERT_TOLERANCE:.3e}"
                        ));
                    }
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
