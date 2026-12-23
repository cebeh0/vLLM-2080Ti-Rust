// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Runs a test of the calling binary again in a process of its own, for
//! failures that end the process or must not hang the test run.

use std::env;
use std::io::Read;
use std::process::{Command, ExitStatus, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use vllm_sys::dist::test_args;

/// Set in the process of [`run_case`]: what fails there.
const CASE: &str = "RUSTPORT_TEST_CASE";

/// The case this process runs, if [`run_case`] or a rank of it started it.
pub fn case() -> Option<String> {
    env::var(CASE).ok()
}

/// How a process of [`run_case`] ended.
#[derive(Debug)]
pub struct Ended {
    /// `None`: still running at the limit, and killed.
    pub status: Option<ExitStatus>,
    pub stderr: String,
    pub took: Duration,
}

/// Runs the test `name` of this binary with `case` set. The ranks it starts
/// end with it ([`vllm_sys::dist::run_ranks`]).
pub fn run_case(name: &str, case: &str, limit: Duration) -> Ended {
    let start = Instant::now();
    let mut child = Command::new(env::current_exe().unwrap())
        .args(test_args(name))
        .env(CASE, case)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut pipe = child.stderr.take().unwrap();
    let reader = thread::spawn(move || {
        let mut bytes = Vec::new();
        pipe.read_to_end(&mut bytes).unwrap();
        String::from_utf8_lossy(&bytes).into_owned()
    });
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break Some(status);
        }
        if start.elapsed() > limit {
            child.kill().unwrap();
            child.wait().unwrap();
            break None;
        }
        thread::sleep(Duration::from_millis(50));
    };
    let took = start.elapsed();
    Ended {
        status,
        stderr: reader.join().unwrap(),
        took,
    }
}
