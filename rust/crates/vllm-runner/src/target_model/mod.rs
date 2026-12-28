// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The target model of a runner: what a step prepares for the forward and
//! what stays behind it differs between the model families, the rest of the
//! step ([`crate::runner`]) does not.

use vllm_model::input_batch::InputBatch;
use vllm_model::model::{ImageEmbeds, ModelOutput, TextModel};
use vllm_model::muse::{MuseModel, MuseVisionEncoder};
use vllm_model::rope::RequestPositions;
use vllm_model::step_buffer::StepSignature;
use vllm_model::vision::{VisionInput, VisionTower};
use vllm_model::Runtime;
use vllm_sys::dist::TpCommunicator;
use vllm_sys::{Error, Result, Tensor};

use crate::graphs::StepGraph;
use crate::kv_cache::KvCache;
use crate::runner::{RankModel, RunnerConfig};
use crate::step_metadata::StepRequest;

mod muse;
mod qwen4;

use muse::{MuseInputs, MuseTarget};
pub use qwen4::NgramContext;
use qwen4::{Qwen4Inputs, Qwen4Target};

/// The target model of a rank.
#[derive(Debug, Clone, Copy)]
pub enum TargetModel<'m, 'w, 'c> {
    /// With what its n-gram embedding takes of the tokens before a step.
    Qwen4(&'m TextModel<'w, 'c>, NgramContext),
    Muse(&'m MuseModel<'w>),
}

impl TargetModel<'_, '_, '_> {
    /// The width of the hidden states.
    pub fn hidden_size(&self) -> i64 {
        match self {
            Self::Qwen4(model, _) => model.hidden_size(),
            Self::Muse(model) => model.hidden_size(),
        }
    }

    /// The logits `[rows, vocab_size]` of the int64 `logits_indices` rows of
    /// a forward's hidden states.
    pub fn compute_logits(
        &self,
        rt: &Runtime,
        comm: &TpCommunicator,
        hidden_states: &Tensor,
        logits_indices: &Tensor,
    ) -> Result<Tensor> {
        match self {
            Self::Qwen4(model, _) => model.compute_logits(rt, comm, hidden_states, logits_indices),
            Self::Muse(model) => model.compute_logits(rt, comm, hidden_states, logits_indices),
        }
    }

    /// This rank's part of the logits of every row of `hidden_states`.
    pub fn local_logits(&self, rt: &Runtime, hidden_states: &Tensor) -> Result<Tensor> {
        match self {
            Self::Qwen4(model, _) => model.local_logits(rt, hidden_states),
            Self::Muse(model) => model.local_logits(hidden_states),
        }
    }

    /// The logits of rows of [`TargetModel::local_logits`].
    pub fn gather_logits(
        &self,
        rt: &Runtime,
        comm: &TpCommunicator,
        local: &Tensor,
    ) -> Result<Tensor> {
        match self {
            Self::Qwen4(model, _) => model.gather_logits(comm, local),
            Self::Muse(model) => model.gather_logits(rt, comm, local),
        }
    }
}

/// What makes the embeddings of images for the target model of a rank.
#[derive(Debug, Clone, Copy)]
pub enum VisionModel<'m, 'w> {
    Qwen4(&'m VisionTower<'w>),
    Muse(&'m MuseVisionEncoder<'w>),
}

impl VisionModel<'_, '_> {
    /// How many embeddings an image of `grid` patches has.
    pub fn tokens(&self, grid: [i64; 3]) -> i64 {
        match self {
            Self::Qwen4(tower) => tower.tokens(grid),
            Self::Muse(encoder) => encoder.tokens(grid),
        }
    }

    /// The bytes of a patch.
    pub fn patch_bytes(&self) -> i64 {
        match self {
            Self::Qwen4(tower) => tower.config().patch_bytes(),
            Self::Muse(encoder) => encoder.config().patch_bytes(),
        }
    }

    /// How many positions down and across the tokens of an image of `grid`
    /// patches have; none if they count on like those of text.
    pub fn positions(&self, [_, height, width]: [i64; 3]) -> Option<[i64; 2]> {
        match self {
            Self::Qwen4(tower) => {
                let merge = tower.config().spatial_merge_size;
                Some([height / merge, width / merge])
            }
            Self::Muse(_) => None,
        }
    }

    /// The embeddings `[tokens, hidden]` of each of `images`, made in one run.
    pub fn embed(
        &self,
        rt: &Runtime,
        comm: &TpCommunicator,
        images: &[VisionInput<'_>],
    ) -> Result<Vec<Tensor>> {
        match self {
            Self::Qwen4(tower) => tower.embed(rt, comm, images),
            Self::Muse(encoder) => encoder.embed(rt, comm, images),
        }
    }
}

/// What a target model runs on.
#[derive(Debug, Clone, Copy)]
pub(crate) struct On<'a> {
    pub rt: &'a Runtime,
    pub comm: &'a TpCommunicator,
    pub kv: &'a KvCache,
}

/// A new request as the target model's state needs it.
#[derive(Debug)]
pub(crate) struct AddedRequest<'a> {
    /// The tokens of the prefix-cache hit.
    pub num_computed_tokens: i64,
    pub prefill_len: i64,
    /// The positions of the prompt with its images.
    pub positions: RequestPositions,
    /// Each group's blocks.
    pub blocks: &'a [Vec<i32>],
}

/// A request of a step.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TargetRequest<'a> {
    pub slot: usize,
    /// The prompt, then the output tokens.
    pub tokens: &'a [i64],
    pub step: StepRequest<'a>,
}

/// A step whose inputs the target model prepares.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TargetBatch<'a> {
    pub input: &'a InputBatch,
    /// In batch order.
    pub requests: &'a [TargetRequest<'a>],
    /// The embeddings of images among the tokens.
    pub images: &'a [ImageEmbeds],
    /// int32 `[max_num_reqs]`: the computed tokens of each slot.
    pub num_computed_tokens: &'a Tensor,
    pub num_tokens: i64,
    /// The graph that can run the step.
    pub graph: Option<StepGraph>,
}

/// What a step's forward reads.
#[derive(Debug)]
pub(crate) enum TargetInputs {
    Qwen4(Box<Qwen4Inputs>),
    Muse(MuseInputs),
}

impl TargetInputs {
    /// Qwen4's; an error for another model.
    pub fn qwen4(&self) -> Result<&Qwen4Inputs> {
        match self {
            Self::Qwen4(inputs) => Ok(inputs),
            Self::Muse(_) => Err(mixed_up()),
        }
    }
}

/// The target model of a runner, with what the runner keeps for it.
#[derive(Debug)]
pub(crate) enum Target<'m, 'w, 'c> {
    Qwen4(Box<Qwen4Target<'m, 'w, 'c>>),
    Muse(Box<MuseTarget<'m, 'w>>),
}

/// The inputs of one family for the model of another.
fn mixed_up() -> Error {
    Error::new("the step was prepared for another model family")
}

impl<'m, 'w, 'c> Target<'m, 'w, 'c> {
    /// For a runner with `config` on `kv`.
    pub fn new(rank: &RankModel<'m, 'w, 'c>, kv: &KvCache, config: &RunnerConfig) -> Result<Self> {
        Ok(match rank.model {
            TargetModel::Qwen4(model, ngram) => {
                Self::Qwen4(Box::new(Qwen4Target::new(model, ngram, rank, kv, config)?))
            }
            TargetModel::Muse(model) => {
                Self::Muse(Box::new(MuseTarget::new(model, rank.rt, kv, config)?))
            }
        })
    }

    /// Qwen4's; an error for another model.
    pub fn qwen4(&self) -> Result<&Qwen4Target<'m, 'w, 'c>> {
        match self {
            Self::Qwen4(target) => Ok(target),
            Self::Muse(_) => Err(Error::new("the runner's model is not Qwen4")),
        }
    }

    /// A request takes `slot`.
    pub fn add_request(&mut self, slot: usize, request: AddedRequest<'_>) -> Result<()> {
        match self {
            Self::Qwen4(target) => target.add_request(slot, request),
            Self::Muse(_) => Ok(()),
        }
    }

    /// The request in `slot` has other blocks than before.
    pub fn update_blocks(&self, slot: usize, blocks: &[Vec<i32>]) -> Result<()> {
        match self {
            Self::Qwen4(target) => target.update_blocks(slot, blocks),
            Self::Muse(_) => Ok(()),
        }
    }

    /// The slots are as before the first request.
    pub fn forget_requests(&mut self) {
        if let Self::Qwen4(target) = self {
            target.forget_requests();
        }
    }

    /// Everything the forward of `batch` reads.
    pub fn prepare(&self, on: On<'_>, batch: &TargetBatch<'_>) -> Result<TargetInputs> {
        Ok(match self {
            Self::Qwen4(target) => TargetInputs::Qwen4(Box::new(target.prepare(on, batch)?)),
            Self::Muse(target) => TargetInputs::Muse(target.prepare(on, batch)?),
        })
    }

    pub fn forward(&self, on: On<'_>, inputs: &TargetInputs) -> Result<ModelOutput> {
        match (self, inputs) {
            (Self::Qwen4(target), TargetInputs::Qwen4(inputs)) => target.forward(on, inputs),
            (Self::Muse(target), TargetInputs::Muse(inputs)) => target.forward(on, inputs),
            _ => Err(mixed_up()),
        }
    }

    /// What `graph` keeps of the step that it is captured in: every step it
    /// is for must look the same.
    pub fn signature(&self, graph: StepGraph, inputs: &TargetInputs) -> Result<StepSignature> {
        let signature = match (self, inputs) {
            (Self::Qwen4(target), TargetInputs::Qwen4(inputs)) => {
                target.signature(graph, inputs)?
            }
            (Self::Muse(_), TargetInputs::Muse(inputs)) => inputs.signature()?,
            _ => return Err(mixed_up()),
        };
        signature.ok_or_else(|| {
            Error::new(format!(
                "a step for the graph {graph:?} has metadata of its own"
            ))
        })
    }

    /// The requests of `input` go on with `num_sampled` tokens each, int32
    /// `[requests]`; `num_computed_tokens` as in [`TargetBatch`], after the
    /// step.
    pub fn post_update(
        &self,
        rt: &Runtime,
        input: &InputBatch,
        num_sampled: &Tensor,
        num_computed_tokens: &Tensor,
    ) -> Result<()> {
        match self {
            Self::Qwen4(target) => target.post_update(rt, input, num_sampled, num_computed_tokens),
            Self::Muse(_) => Ok(()),
        }
    }
}
