// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! A rank whose runner fails while the other rank waits for it in the
//! model's collectives. The rank's error must be seen and the group must end:
//! before `RankSetup` gave the communicators up at once, the failed rank
//! waited for the other one while it released them, and the engine stood
//! still without a word (`docs/rust-port/FINDINGS-PHASE5.md`, section 23).

#[path = "../../vllm-sys/tests/common/again.rs"]
mod again;
#[path = "../../vllm-model/tests/common/mod.rs"]
mod common;
mod support;

use std::path::Path;
use std::time::Duration;

use again::{case, run_case};
use support::{route_files, DEVICES, WORLD};
use vllm_loader::Checkpoint;
use vllm_model::sampler::SamplingParams;
use vllm_model::ModelConfig;
use vllm_runner::blocks::RequestBlocks;
use vllm_runner::rank::{DraftSetup, RankSetup, DFLASH_DRAFTS};
use vllm_runner::route::{Mode, FP8_KV, FP8_KV_1X};
use vllm_runner::runner::{CachedRequest, NewRequest, Runner, StepPlan};
use vllm_sys::dist::{log_line, run_ranks, test_args, ProcessGroup};
use vllm_sys::library::{load_reference_libraries, DEFAULT_SITE_PACKAGES};
use vllm_sys::{Error, Result};

const NAME: &str = "a_failed_runner_ends_the_group";
const NAME_IN_GRAPHS: &str = "a_runner_that_fails_between_graphs_ends_the_group";
/// Longer than a rank takes to load the model and rank 0's grace after
/// another rank failed (30 s) together.
const LIMIT: Duration = Duration::from_secs(180);

/// Rank `failing` fails with its runner; the other rank runs steps.
fn fail(group: &ProcessGroup, failing: usize) -> Result<()> {
    load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES))?;
    let files = route_files(&FP8_KV);
    let ckpt = Checkpoint::open(&files.model_dir)?;
    let config = ModelConfig::from_checkpoint(&files.model_dir)?;
    let setup = RankSetup {
        files: &files,
        ckpt: &ckpt,
        config: &config,
        group,
        devices: &DEVICES,
        route: FP8_KV,
        images: None,
        draft: None,
    };
    setup.with_runner(|runner| {
        if group.rank() == failing {
            return Err(Error::new("injected failure"));
        }
        runner.profile_run(&[])
    })
}

/// A step of a request that verifies its drafts, which runs in a graph.
fn verify_drafts(runner: &mut Runner<'_, '_, '_>, id: &str, computed: i64) -> Result<()> {
    let rows = runner.step(&StepPlan {
        cached: vec![CachedRequest {
            id: id.to_owned(),
            num_computed_tokens: computed,
            new_block_ids: None,
        }],
        num_scheduled_tokens: vec![(id.to_owned(), 1 + DFLASH_DRAFTS)],
        num_draft_tokens: vec![(id.to_owned(), DFLASH_DRAFTS)],
        ..StepPlan::default()
    })?;
    assert_eq!(rows.len(), 1);
    Ok(())
}

/// Rank `failing` fails after a step in a graph; the other rank replays the
/// graph again, whose all-reduces then wait for the failed rank.
fn fail_in_graphs(group: &ProcessGroup, failing: usize) -> Result<()> {
    const PROMPT: i64 = 17;
    load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES))?;
    // With every kind of graph in the pool.
    let route = FP8_KV_1X.in_mode(Mode::Aggressive, true)?;
    let files = route_files(&route);
    let ckpt = Checkpoint::open(&files.model_dir)?;
    let config = ModelConfig::from_checkpoint(&files.model_dir)?;
    let draft = DraftSetup::open(&common::draft_model_dir(), DFLASH_DRAFTS)?;
    let setup = RankSetup {
        files: &files,
        ckpt: &ckpt,
        config: &config,
        group,
        devices: &DEVICES,
        route,
        images: None,
        draft: Some(&draft),
    };
    setup.with_runner(|runner| {
        let kinds = runner.kv_cache().group_kinds();
        let mut blocks = RequestBlocks::new(&kinds);
        blocks.grow(&mut runner.kv_cache().block_pools()?, 4 * PROMPT)?;
        let id = "graphs";
        runner.step(&StepPlan {
            new: vec![NewRequest {
                id: id.to_owned(),
                prefill_token_ids: vec![0; PROMPT as usize],
                prompt_len: PROMPT,
                images: Vec::new(),
                params: SamplingParams::default(),
                block_ids: (0..kinds.len()).map(|g| blocks.group(g).to_vec()).collect(),
                num_computed_tokens: 0,
                forced_output: None,
                record: false,
            }],
            num_scheduled_tokens: vec![(id.to_owned(), PROMPT)],
            ..StepPlan::default()
        })?;
        verify_drafts(runner, id, PROMPT)?;
        assert_eq!(runner.graph_steps().get(&1), Some(&1));
        log_line(format_args!("rank {}: a step in a graph", group.rank()));
        if group.rank() == failing {
            return Err(Error::new("injected failure"));
        }
        verify_drafts(runner, id, PROMPT + 1 + DFLASH_DRAFTS)?;
        Err(Error::new("a graph ran without the other rank"))
    })
}

#[test]
fn a_failed_runner_ends_the_group() {
    ends_the_group(NAME, fail);
}

#[test]
fn a_runner_that_fails_between_graphs_ends_the_group() {
    ends_the_group(NAME_IN_GRAPHS, fail_in_graphs);
}

fn ends_the_group(name: &str, fail: fn(&ProcessGroup, usize) -> Result<()>) {
    if let Some(case) = case() {
        let failing = case.parse().unwrap();
        run_ranks(WORLD, &test_args(name), |group| fail(group, failing)).unwrap();
        return;
    }
    let _gpus = support::gpus();
    for failing in ["0", "1"] {
        let ended = run_case(name, failing, LIMIT);
        let seen = format!("rank {failing}: injected failure");
        assert!(
            ended.status.is_some_and(|s| !s.success()) && ended.stderr.contains(&seen),
            "rank {failing} failed: {ended:?}"
        );
        assert!(
            name != NAME_IN_GRAPHS || ended.stderr.matches("a step in a graph").count() == WORLD,
            "rank {failing} failed: {ended:?}"
        );
        // Rank 0 returns its error by itself; it sees another rank end.
        let by_itself = !ended.stderr.contains("is still running");
        let saw_rank_1 = ended.stderr.contains("rank 1 ended with exit status: 1");
        assert!(
            if failing == "0" {
                by_itself
            } else {
                saw_rank_1
            },
            "rank {failing} failed: {ended:?}"
        );
        eprintln!(
            "rank {failing} failed: ended after {:.1} s",
            ended.took.as_secs_f64()
        );
    }
}
