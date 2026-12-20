// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The replay test of deviation A6 (`docs/rust-port/BEFUND-PHASE2.md` §1).
//! Above the QSA indexer budget the reference's `persistent_topk` selects
//! blocks nondeterministically. Here the runner gets the selections the tape
//! run recorded (`<n>-qsa_topk.safetensors`, per rank in call order) in place
//! of `persistent_topk`'s, and must then reproduce the served tokens and
//! top-20 logprobs bit for bit.
//!
//! The test runs the tape run's first three prompts, in the run's order, on
//! one fresh pool. Each was recorded from its first step. very-long-64k was
//! recorded only from step 15, so it cannot be replayed.

#[path = "../../vllm-model/tests/common/mod.rs"]
mod common;
mod support;

use std::cell::RefCell;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use vllm_loader::{Checkpoint, SafetensorsFile};
use vllm_model::{ops, TextConfig};
use vllm_runner::rank::RankSetup;
use vllm_runner::runner::{GenerateRequest, Generation};
use vllm_sys::dist::ThreadGroup;
use vllm_sys::library::{load_reference_libraries, DEFAULT_SITE_PACKAGES};
use vllm_sys::{DType, Error, Result, Tensor};

use support::{
    route_files, served, Served, DEVICES, MAX_MODEL_LEN, MAX_NUM_BATCHED_TOKENS, NUM_BLOCKS,
    NUM_LOGPROBS, WORLD,
};

const PROMPTS: [&str; 3] = ["short-sky-blue", "medium-04", "raw-repeat-9k"];
const TOPK_DUMP: &str = "qsa_topk";

/// The recorded selections of a prompt on a rank, in call order.
fn recorded_selections(r: &Served, rank: usize) -> VecDeque<PathBuf> {
    assert_eq!(
        r.skip, 0,
        "{} was not recorded from its first step",
        r.label
    );
    (1..=r.steps)
        .flat_map(|k| {
            common::StepDumps::open(r.label, rank, &format!("step{k}"))
                .files
                .into_iter()
                .filter(|(_, module, _)| module == TOPK_DUMP)
                .map(|(_, _, path)| path)
        })
        .collect()
}

/// Tensor `key` of a recorded selection, on `like`'s device.
fn recorded(file: &SafetensorsFile, key: &str, like: &Tensor) -> Result<Tensor> {
    let info = file.info(key)?;
    let sizes: Vec<i64> = info.shape.iter().map(|&d| d as i64).collect();
    Tensor::from_bytes(&file.read(key)?, &sizes, info.dtype, like.device()?)
}

/// Fills one selection from the next recorded one, after checking that the
/// forward asks for the same rows with the same visible blocks.
fn replay_next(
    queue: &RefCell<VecDeque<PathBuf>>,
    visible: &Tensor,
    block_indices: &Tensor,
) -> Result<bool> {
    let path = queue
        .borrow_mut()
        .pop_front()
        .ok_or_else(|| Error::new("the forward selects more often than the tape recorded"))?;
    let file = SafetensorsFile::open(&path)?;
    let recorded_visible = recorded(&file, "visible_blocks", visible)?;
    let recorded_indices = recorded(&file, "block_indices", block_indices)?;
    let what = path.display();
    if recorded_visible.dtype()? != DType::I32 || visible.dtype()? != DType::I32 {
        return Err(Error::new(format!("{what}: visible blocks are not int32")));
    }
    if recorded_visible.to_vec::<i32>()? != visible.to_vec::<i32>()? {
        return Err(Error::new(format!(
            "{what}: the forward's visible blocks differ from the recorded ones"
        )));
    }
    if recorded_indices.sizes()? != block_indices.sizes()?
        || recorded_indices.dtype()? != block_indices.dtype()?
    {
        return Err(Error::new(format!(
            "{what}: recorded selection {:?} {:?}, the forward's {:?} {:?}",
            recorded_indices.sizes()?,
            recorded_indices.dtype()?,
            block_indices.sizes()?,
            block_indices.dtype()?
        )));
    }
    ops::copy_(block_indices, &recorded_indices, false)?;
    Ok(true)
}

#[test]
fn runner_reproduces_the_tape_run_with_its_block_selections() {
    load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES)).unwrap();
    let files = route_files();
    let ckpt = Checkpoint::open(&files.model_dir).unwrap();
    let config = TextConfig::from_checkpoint(&files.model_dir).unwrap();
    let requests: Vec<Served> = PROMPTS.into_iter().map(served).collect();
    let group = ThreadGroup::new(WORLD).unwrap();
    let setup = RankSetup {
        files: &files,
        ckpt: &ckpt,
        config: &config,
        group: &group,
        devices: &DEVICES,
        num_blocks: NUM_BLOCKS,
        max_num_batched_tokens: MAX_NUM_BATCHED_TOKENS,
        max_model_len: MAX_MODEL_LEN,
        num_logprobs: NUM_LOGPROBS,
    };
    let results: Vec<Vec<(Generation, usize)>> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..WORLD)
            .map(|rank| {
                let (setup, requests) = (&setup, &requests);
                s.spawn(move || {
                    let run =
                        setup.with_runner(rank, |runner| {
                            let queue = Rc::new(RefCell::new(VecDeque::new()));
                            let source = Rc::clone(&queue);
                            runner.runtime().set_topk_replay(Some(Box::new(
                                move |visible, out| replay_next(&source, visible, out),
                            )));
                            requests
                                .iter()
                                .map(|r| {
                                    let selections = recorded_selections(r, rank);
                                    let count = selections.len();
                                    *queue.borrow_mut() = selections;
                                    let g = runner.generate(&GenerateRequest {
                                        prompt_token_ids: &r.prompt,
                                        max_tokens: r.tokens.len(),
                                        ignore_eos: true,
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
                        });
                    // A failed rank would leave the other one waiting in a
                    // collective.
                    run.unwrap_or_else(|e| {
                        eprintln!("rank {rank}: {e}");
                        std::process::exit(1)
                    })
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut problems = Vec::new();
    for (rank, generations) in results.iter().enumerate() {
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
    }
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}
