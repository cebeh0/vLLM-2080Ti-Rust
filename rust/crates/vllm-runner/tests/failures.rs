// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! A rank whose runner fails while the other rank waits for it in the
//! model's collectives. The rank's error must be seen and the group must end:
//! before `RankSetup` gave the communicators up at once, the failed rank
//! waited for the other one while it released them, and the engine stood
//! still without a word (`docs/rust-port/BEFUND-PHASE5.md`, section 23).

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
use vllm_model::TextConfig;
use vllm_runner::rank::RankSetup;
use vllm_runner::route::FP8_KV;
use vllm_sys::dist::{run_ranks, test_args, ProcessGroup};
use vllm_sys::library::{load_reference_libraries, DEFAULT_SITE_PACKAGES};
use vllm_sys::{Error, Result};

const NAME: &str = "a_failed_runner_ends_the_group";
/// Longer than a rank takes to load the model and rank 0's grace after
/// another rank failed (30 s) together.
const LIMIT: Duration = Duration::from_secs(180);

/// Rank `failing` fails with its runner; the other rank runs steps.
fn fail(group: &ProcessGroup, failing: usize) -> Result<()> {
    load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES))?;
    let files = route_files(&FP8_KV);
    let ckpt = Checkpoint::open(&files.model_dir)?;
    let config = TextConfig::from_checkpoint(&files.model_dir)?;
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

#[test]
fn a_failed_runner_ends_the_group() {
    if let Some(case) = case() {
        let failing = case.parse().unwrap();
        run_ranks(WORLD, &test_args(NAME), |group| fail(group, failing)).unwrap();
        return;
    }
    let _gpus = support::gpus();
    for failing in ["0", "1"] {
        let ended = run_case(NAME, failing, LIMIT);
        let seen = format!("rank {failing}: injected failure");
        assert!(
            ended.status.is_some_and(|s| !s.success()) && ended.stderr.contains(&seen),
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
