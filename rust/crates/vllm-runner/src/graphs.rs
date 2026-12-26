// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The full CUDA graphs of a runner (`ModelCudaGraphManager`,
//! `DFlashCudaGraphManager`): for every number of requests one of the
//! target's forward in a step whose requests all verify their drafts, and one
//! of the draft model's pass. The host then launches each with one call
//! instead of its kernels one by one.
//!
//! Every other step of the target runs without a graph; the draft model
//! drafts for every step with its graph.
//!
//! A graph reads and writes where it was captured. The steps bring their
//! inputs to the places of [`crate::step_metadata`] and the buffers beside
//! them, and the target's graphs leave their output in tensors that live as
//! long as they do.

use vllm_model::model::ModelOutput;
use vllm_sys::{cuda, Error, Graph, GraphPool, Result, Tensor};

/// A graph with what it leaves behind, at the same place after every replay.
#[derive(Debug)]
struct Captured<T> {
    graph: Graph,
    output: T,
}

/// The graphs of a runner, by their number of requests.
#[derive(Debug)]
pub struct FullGraphs {
    /// Of 1, 2, … requests.
    target: Vec<Captured<ModelOutput>>,
    /// The drafts of 1, 2, … requests, views of the draft model's buffer.
    draft: Vec<Captured<Tensor>>,
}

impl FullGraphs {
    /// Runs the target's forward for `num_reqs` requests. The next step
    /// overwrites the output.
    pub(crate) fn run_target(&self, num_reqs: usize) -> Result<ModelOutput> {
        let captured = of(&self.target, num_reqs)?;
        captured.graph.replay()?;
        captured.output.shallow_clone()
    }

    /// Whether the target has graphs ([`FullGraphs::release_target`]).
    pub(crate) fn has_target(&self) -> bool {
        !self.target.is_empty()
    }

    /// Drops the target's graphs. The draft model's keep the pool.
    pub(crate) fn release_target(&mut self) {
        self.target.clear();
    }

    /// Runs the draft model's pass for `num_reqs` requests.
    pub(crate) fn run_draft(&self, num_reqs: usize) -> Result<Tensor> {
        let captured = of(&self.draft, num_reqs)?;
        captured.graph.replay()?;
        captured.output.shallow_clone()
    }
}

/// The graph for `num_reqs` requests among `graphs`.
fn of<T>(graphs: &[Captured<T>], num_reqs: usize) -> Result<&Captured<T>> {
    (num_reqs.checked_sub(1))
        .and_then(|i| graphs.get(i))
        .ok_or_else(|| {
            Error::new(format!(
                "no graph for {num_reqs} requests, but for up to {}",
                graphs.len()
            ))
        })
}

/// Captures a runner's graphs into one pool, the largest first: the smaller
/// ones then use its memory again.
#[derive(Debug)]
pub(crate) struct Capture<'p> {
    pool: &'p GraphPool,
    /// The output of the graphs of the target, with the rows of the largest.
    output: Option<ModelOutput>,
    /// Largest first.
    target: Vec<Captured<ModelOutput>>,
    draft: Vec<Captured<Tensor>>,
}

impl<'p> Capture<'p> {
    pub(crate) fn new(pool: &'p GraphPool) -> Self {
        Self {
            pool,
            output: None,
            target: Vec::new(),
            draft: Vec::new(),
        }
    }

    /// Captures the target's `forward` of a step of `num_tokens` tokens,
    /// whose inputs are in place. It runs once before, as the pool demands
    /// ([`GraphPool::capture`]).
    pub(crate) fn target(
        &mut self,
        num_tokens: i64,
        forward: impl Fn() -> Result<ModelOutput>,
    ) -> Result<()> {
        let warm = self.warm_up(&forward)?;
        if self.output.is_none() {
            self.output = Some(warm.empty_like()?);
        }
        // The capture gives back what the allocator does not need.
        drop(warm);
        let output = (self.output.as_ref())
            .ok_or_else(|| Error::new("no output for the graphs"))?
            .first(num_tokens)?;
        let (graph, ()) = self.pool.capture(&[], || output.copy_from(&forward()?))?;
        self.target.push(Captured { graph, output });
        Ok(())
    }

    /// Captures the draft model's `pass`, whose inputs are in place. Its
    /// drafts lie in a buffer of the draft model.
    pub(crate) fn draft(&mut self, pass: impl Fn() -> Result<Tensor>) -> Result<()> {
        self.warm_up(&pass)?;
        let (graph, output) = self.pool.capture(&[], &pass)?;
        self.draft.push(Captured { graph, output });
        Ok(())
    }

    /// Runs `work` on the stream of the captures, after what the device still
    /// has to do for its inputs.
    fn warm_up<T>(&self, work: impl Fn() -> Result<T>) -> Result<T> {
        let stream = self.pool.stream();
        cuda::synchronize(stream.device())?;
        let _current = stream.guard()?;
        work()
    }

    /// The graphs, once the ranks have exchanged what their all-reduces read.
    /// They keep the pool.
    pub(crate) fn finish(self) -> FullGraphs {
        FullGraphs {
            target: self.target.into_iter().rev().collect(),
            draft: self.draft.into_iter().rev().collect(),
        }
    }
}
