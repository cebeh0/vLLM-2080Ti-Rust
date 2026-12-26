// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The parts of a layer that the reference leaves out of a CUDA graph
//! (`eager_break_during_capture`, `vllm/compilation/breakable_cudagraph.py`):
//! the recurrence of a GDN layer (`qwen_gdn_attention_core`), the indexer, the
//! K/V write and the attention of a QSA layer (`_run_qsa`), and the
//! convolution of a PLE layer (`_short_conv`). What they launch depends on
//! the requests of a step, not only on its number of tokens.
//!
//! A core reads and writes tensors that the graph before it leaves for it,
//! besides the caches and the metadata of the step. The graphs around it may
//! have more rows than the step has tokens: a core touches those of the
//! tokens.

use vllm_sys::{Error, Result, Tensor};

use crate::ops;

/// A GDN layer's core: the projections in, `[rows, HV, V]` out.
#[derive(Debug)]
pub struct GdnCore {
    pub mixed_qkv: Tensor,
    pub b: Tensor,
    pub a: Tensor,
    pub output: Tensor,
}

/// A QSA layer's core: the projections in, `[rows, heads, head_dim]` out.
#[derive(Debug)]
pub struct QsaCore {
    pub projected_qk: Tensor,
    pub query: Tensor,
    pub key: Tensor,
    pub value: Tensor,
    pub gate: Tensor,
    pub output: Tensor,
}

/// A PLE layer's core, which adds the convolution of `inputs` and
/// `outer_residual` to `residual`.
#[derive(Debug)]
pub struct PleCore {
    pub inputs: Tensor,
    pub residual: Tensor,
    pub outer_residual: Tensor,
}

/// What the core of a layer reads and writes.
#[derive(Debug)]
pub enum Core {
    Gdn(GdnCore),
    Qsa(QsaCore),
    Ple(PleCore),
}

impl Core {
    /// The core on the tensors that `work` gives for its own.
    pub fn each(&self, work: impl Fn(&Tensor) -> Result<Tensor>) -> Result<Self> {
        Ok(match self {
            Self::Gdn(c) => Self::Gdn(GdnCore {
                mixed_qkv: work(&c.mixed_qkv)?,
                b: work(&c.b)?,
                a: work(&c.a)?,
                output: work(&c.output)?,
            }),
            Self::Qsa(c) => Self::Qsa(QsaCore {
                projected_qk: work(&c.projected_qk)?,
                query: work(&c.query)?,
                key: work(&c.key)?,
                value: work(&c.value)?,
                gate: work(&c.gate)?,
                output: work(&c.output)?,
            }),
            Self::Ple(c) => Self::Ple(PleCore {
                inputs: work(&c.inputs)?,
                residual: work(&c.residual)?,
                outer_residual: work(&c.outer_residual)?,
            }),
        })
    }
}

/// Records the work of a forward around its cores
/// ([`crate::model::TextModel::forward_in_pieces`]).
pub trait CoreRecorder {
    /// The forward has come to a core of layer `layer`, which it leaves out:
    /// the graph of the work before it ends here, that of the work after it
    /// begins. The tensors of `core` lie in the memory of the graphs.
    fn core(&mut self, layer: usize, core: Core) -> Result<()>;
}

/// How the forward of layer `layer` treats its cores: it runs them, or it
/// leaves them to a recorder.
pub(crate) struct Cores<'r> {
    pub layer: usize,
    pub recorder: Option<&'r mut dyn CoreRecorder>,
}

impl Cores<'_> {
    /// Runs `work`, or gives `core` to the recorder. The layer goes on with
    /// what the core wrote.
    pub fn run(
        &mut self,
        core: impl FnOnce() -> Result<Core>,
        work: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        match &mut self.recorder {
            Some(recorder) => recorder.core(self.layer, core()?),
            None => work(),
        }
    }
}

/// The rows of the step's `tokens` in `t`, which may have more of them along
/// `dim`.
pub(crate) fn rows_of_tokens(t: &Tensor, dim: i64, tokens: i64) -> Result<Tensor> {
    let sizes = t.sizes()?;
    let rows = usize::try_from(dim).ok().and_then(|d| sizes.get(d));
    match rows {
        Some(&rows) if rows == tokens => t.shallow_clone(),
        Some(&rows) if rows > tokens => ops::narrow(t, dim, 0, tokens),
        _ => Err(Error::new(format!(
            "a tensor {sizes:?} for {tokens} tokens"
        ))),
    }
}
