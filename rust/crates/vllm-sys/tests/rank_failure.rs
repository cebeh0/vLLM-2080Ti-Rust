// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! A TP rank that fails while the other one waits for it on the GPU: the
//! error is reported and the group ends. Releasing an NCCL communicator
//! waits for the other ranks, so without [`TpCommunicator::abort`] and
//! [`ProcessGroup::report_failure`] both ranks would wait for each other.
//! `vllm-runner/tests/failures.rs` has the same with the model's runner.
//! And what the ranks report at the same time stays readable.

#[path = "common/again.rs"]
mod again;

use std::path::Path;
use std::thread;
use std::time::Duration;

use again::{case, run_case, Ended};
use vllm_sys::dist::{log_line, run_ranks, test_args, ProcessGroup, TpCommunicator};
use vllm_sys::library::{load_reference_libraries, DEFAULT_SITE_PACKAGES};
use vllm_sys::{cuda, Device, Error, Result, Stream, Tensor};

const NAME: &str = "a_failed_rank_ends_the_group";
const DEVICES: [i32; 2] = [0, 1];
/// Longer than a group takes to start and rank 0's grace after another rank
/// failed (30 s) together.
const LIMIT: Duration = Duration::from_secs(90);

/// `<what> <rank>`: rank `rank` fails, the other waits for it in a collective.
fn fail(group: &ProcessGroup, what: &str, failing: usize) -> Result<()> {
    load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES))?;
    let device = DEVICES[group.rank()];
    let _current = Stream::current(device)?.guard()?;
    let comm = TpCommunicator::new(group, &DEVICES)?;
    // Both ranks have the communicator.
    group.all_gather(&[])?;
    if group.rank() != failing {
        let row = Tensor::from_slice(&[1f32; 1024], &[1024], Device::Cuda(device))?;
        for _ in 0..4 {
            comm.all_reduce(&row)?;
        }
        return cuda::synchronize(device);
    }
    assert_ne!(what, "panic", "injected failure");
    let e = Error::new("injected failure");
    group.report_failure(Some(&e));
    comm.abort();
    // The communicator is gone for good.
    let row = Tensor::from_slice(&[1f32; 1024], &[1, 1024], Device::Cuda(device))?;
    let after = comm.all_gather(&row, 0).unwrap_err().to_string();
    assert!(after.contains("was aborted"), "{after}");
    Err(e)
}

/// What is wrong with the end of the group of `case`.
fn problems(case: &str, ended: &Ended) -> Vec<String> {
    let (what, failing) = case.split_once(' ').unwrap();
    let mut wrong = Vec::new();
    let mut check = |ok: bool, what: &str| {
        if !ok {
            wrong.push(what.to_owned());
        }
    };
    let stderr = &ended.stderr;
    check(
        ended.status.is_some_and(|s| !s.success()),
        "the process did not fail by itself",
    );
    check(stderr.contains("injected failure"), "the error is missing");
    if failing == "1" {
        let status = if what == "panic" { 101 } else { 1 };
        check(
            stderr.contains(&format!("rank 1 ended with exit status: {status}")),
            "rank 0 did not see rank 1 end",
        );
    } else {
        // Rank 0 ends the group by itself, without a grace period.
        check(
            !stderr.contains("is still running"),
            "rank 0 did not return",
        );
        check(ended.took < Duration::from_secs(45), "rank 0 took too long");
    }
    if wrong.is_empty() {
        eprintln!("{case}: ended after {:.1} s", ended.took.as_secs_f64());
    } else {
        wrong.push(format!("{ended:?}"));
    }
    wrong
}

#[test]
fn a_failed_rank_ends_the_group() {
    if let Some(case) = case() {
        let (what, failing) = case.split_once(' ').unwrap();
        let failing = failing.parse().unwrap();
        run_ranks(DEVICES.len(), &test_args(NAME), |group| {
            fail(group, what, failing)
        })
        .unwrap();
        return;
    }
    // The groups need little memory and mostly wait: all at once.
    let runs: Vec<_> = ["error 0", "error 1", "panic 0", "panic 1"]
        .map(|case| thread::spawn(move || (case, run_case(NAME, case, LIMIT))))
        .into_iter()
        .map(|run| run.join().unwrap())
        .collect();
    let wrong: Vec<String> = runs
        .iter()
        .flat_map(|(case, ended)| {
            problems(case, ended)
                .into_iter()
                .map(move |p| format!("{case}: {p}"))
        })
        .collect();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn lines_of_two_ranks_stay_whole() {
    const NAME: &str = "lines_of_two_ranks_stay_whole";
    const LINES: usize = 2_000;
    let line = |rank: usize, i: usize| format!("rank {rank}: line {i} of {LINES}");
    if case().is_some() {
        run_ranks(2, &test_args(NAME), |group| {
            // Both start together.
            group.all_gather(&[])?;
            for i in 0..LINES {
                log_line(format_args!("rank {}: line {i} of {LINES}", group.rank()));
            }
            Ok(())
        })
        .unwrap();
        return;
    }
    let ended = run_case(NAME, "lines", LIMIT);
    assert!(ended.status.is_some_and(|s| s.success()), "{ended:?}");
    for rank in 0..2 {
        let start = format!("rank {rank}: ");
        let seen: Vec<&str> = ended
            .stderr
            .lines()
            .filter(|l| l.starts_with(&start))
            .collect();
        let expected: Vec<String> = (0..LINES).map(|i| line(rank, i)).collect();
        assert_eq!(seen, expected, "rank {rank}");
    }
}
