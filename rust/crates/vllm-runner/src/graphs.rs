// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The CUDA graphs of a runner (`ModelCudaGraphManager`,
//! `DFlashCudaGraphManager`): the host launches a graph with one call instead
//! of its kernels one by one.
//!
//! - Full graphs: for every number of requests one of the target's forward in
//!   a step whose requests all verify their drafts, and one of the draft
//!   model's pass, with which it drafts for every step.
//! - Broken graphs (`PIECEWISE` with `BreakableCUDAGraphWrapper`) of the
//!   target's forward in a step of any requests with up to as many tokens as
//!   the graph has rows: a graph of the work between two cores
//!   ([`vllm_model::cores`]), then the core for the requests of the step, and
//!   so on.
//!
//! A graph reads and writes where it was captured. The steps bring their
//! inputs to the places of [`crate::step_metadata`] and the buffers beside
//! them, and the target's graphs leave their output in tensors that live as
//! long as they do.

use std::collections::BTreeMap;

use vllm_model::cores::{Core, CoreRecorder};
use vllm_model::model::ModelOutput;
use vllm_sys::{cuda, Error, Graph, GraphPool, Pieces, Result, Tensor};

/// Which CUDA graph runs a step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum StepGraph {
    /// A full one of so many requests, which all verify their drafts.
    Full(usize),
    /// A broken one of so many rows.
    Broken(i64),
}

/// A graph with what it leaves behind, at the same place after every replay.
#[derive(Debug)]
struct Captured<G, T> {
    graph: G,
    output: T,
}

/// A part of a broken graph.
#[derive(Debug)]
enum Piece {
    Graph(Graph),
    /// The core of layer `layer`, on the memory of the graphs.
    Core {
        layer: usize,
        core: Core,
    },
}

/// The graphs of a runner.
#[derive(Debug)]
pub struct Graphs {
    /// Of the target, by their number of rows.
    broken: BTreeMap<i64, Captured<Vec<Piece>, ModelOutput>>,
    /// Of 1, 2, … requests.
    target: Vec<Captured<Graph, ModelOutput>>,
    /// The drafts of 1, 2, … requests, views of the draft model's buffer.
    draft: Vec<Captured<Graph, Tensor>>,
}

impl Graphs {
    /// Runs the target's forward for `num_reqs` requests. The next step
    /// overwrites the output.
    pub(crate) fn run_target(&self, num_reqs: usize) -> Result<ModelOutput> {
        let captured = of(&self.target, num_reqs)?;
        captured.graph.replay()?;
        captured.output.shallow_clone()
    }

    /// Runs the target's forward in the broken graph of `rows` rows;
    /// `run_core` runs a layer's core. The next step overwrites the output,
    /// which has all the rows.
    pub(crate) fn run_broken(
        &self,
        rows: i64,
        run_core: impl Fn(usize, &Core) -> Result<()>,
    ) -> Result<ModelOutput> {
        let captured = (self.broken.get(&rows))
            .ok_or_else(|| Error::new(format!("no broken graph of {rows} rows")))?;
        for piece in &captured.graph {
            match piece {
                Piece::Graph(graph) => graph.replay()?,
                Piece::Core { layer, core } => run_core(*layer, core)?,
            }
        }
        captured.output.shallow_clone()
    }

    /// Whether the target has full graphs ([`Graphs::release_target`]).
    pub(crate) fn has_target(&self) -> bool {
        !self.target.is_empty()
    }

    /// Drops the target's full graphs. The others keep the pool.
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
fn of<T>(graphs: &[Captured<Graph, T>], num_reqs: usize) -> Result<&Captured<Graph, T>> {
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
    broken: BTreeMap<i64, Captured<Vec<Piece>, ModelOutput>>,
    /// Largest first.
    target: Vec<Captured<Graph, ModelOutput>>,
    draft: Vec<Captured<Graph, Tensor>>,
}

/// Captures the pieces of a broken graph.
struct Recorder<'p> {
    recording: Pieces<'p>,
    pieces: Vec<Piece>,
}

impl CoreRecorder for Recorder<'_> {
    fn core(&mut self, layer: usize, core: Core) -> Result<()> {
        let graph = self.recording.end()?;
        // Not the tensors themselves: the graphs captured next would find
        // their memory taken.
        let core = core.each(|tensor| graph.alias(tensor))?;
        self.pieces.push(Piece::Graph(graph));
        self.pieces.push(Piece::Core { layer, core });
        self.recording.begin()
    }
}

impl<'p> Capture<'p> {
    pub(crate) fn new(pool: &'p GraphPool) -> Self {
        Self {
            pool,
            output: None,
            broken: BTreeMap::new(),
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
        let output = self.warm_target(num_tokens, &forward)?;
        let (graph, ()) = self.pool.capture(&[], || output.copy_from(&forward()?))?;
        self.target.push(Captured { graph, output });
        Ok(())
    }

    /// Captures the target's forward in pieces, for steps of `rows` rows:
    /// `forward` is that of such a step, and `in_pieces` leaves its cores to
    /// the recorder.
    pub(crate) fn broken(
        &mut self,
        rows: i64,
        forward: impl Fn() -> Result<ModelOutput>,
        in_pieces: impl FnOnce(&mut dyn CoreRecorder) -> Result<ModelOutput>,
    ) -> Result<()> {
        let output = self.warm_target(rows, &forward)?;
        let mut recorder = Recorder {
            recording: self.pool.pieces()?,
            pieces: Vec::new(),
        };
        recorder.recording.begin()?;
        output.copy_from(&in_pieces(&mut recorder)?)?;
        let last = recorder.recording.end()?;
        let mut graph = recorder.pieces;
        graph.push(Piece::Graph(last));
        self.broken.insert(rows, Captured { graph, output });
        Ok(())
    }

    /// Runs the target's `forward` once and returns the place for the output
    /// of its graph, `rows` rows.
    fn warm_target(
        &mut self,
        rows: i64,
        forward: impl Fn() -> Result<ModelOutput>,
    ) -> Result<ModelOutput> {
        // The capture gives back what the allocator does not need.
        let warm = self.warm_up(forward)?;
        match &self.output {
            Some(output) => output.first(rows),
            None => {
                let output = warm.empty_like()?;
                let first = output.first(rows);
                self.output = Some(output);
                first
            }
        }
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
    pub(crate) fn finish(self) -> Graphs {
        Graphs {
            broken: self.broken,
            target: self.target.into_iter().rev().collect(),
            draft: self.draft.into_iter().rev().collect(),
        }
    }
}
