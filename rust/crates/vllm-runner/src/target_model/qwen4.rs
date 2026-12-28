// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Qwen4 as a runner's target model: beside the embeddings and positions of a
//! step it takes the tokens before it (the n-gram embedding's context) and
//! the slots of the GDN and PLE states ([`crate::step_metadata`]), which
//! move on with every request ([`crate::align`]).

use vllm_model::cores::{Core, CoreRecorder};
use vllm_model::input_batch::InputBatch;
use vllm_model::model::{EmbedBuffers, ModelOutput, ModelStep, StepEmbeds, StepTokens, TextModel};
use vllm_model::ngram::{ngram_context, ngram_eos_token_id};
use vllm_model::rope::{RopeBuffer, SlotPositions, StepPositions};
use vllm_model::step_buffer::{StepBuffer, StepSignature};
use vllm_model::{Runtime, TextConfig};
use vllm_sys::dist::GroupCommunicator;
use vllm_sys::{DType, Error, Result, Tensor};

use super::{AddedRequest, On, TargetBatch};
use crate::align::{AcceptedTokens, AlignStates};
use crate::graphs::StepGraph;
use crate::kv_cache::KvCache;
use crate::runner::{RankModel, RunnerConfig, SlotCounters};
use crate::step_metadata::{MetadataBuffers, StepMetadata, StepRequest};

/// The tokens in front of a step that the n-gram embedding reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NgramContext {
    /// How many (`ngram_size - 1`).
    pub len: usize,
    /// What stands in front of the first token (`text_config.eos_token_id`).
    pub eos_token_id: i64,
}

impl NgramContext {
    pub fn new(config: &TextConfig) -> Result<Self> {
        Ok(Self {
            len: usize::try_from(config.ngram_size - 1).map_err(|_| Error::new("ngram_size 0"))?,
            eos_token_id: ngram_eos_token_id(config)?,
        })
    }
}

/// `is_padding`: which of `rows` rows no token of the step takes.
fn padding_mask(num_tokens: i64, rows: i64) -> Vec<u8> {
    (0..rows).map(|row| u8::from(row >= num_tokens)).collect()
}

#[derive(Debug)]
pub(crate) struct Qwen4Target<'m, 'w, 'c> {
    model: &'m TextModel<'w, 'c>,
    dcp: Option<&'m GroupCommunicator>,
    max_num_reqs: usize,
    /// Whether the requests verify drafts.
    drafts: bool,
    ngram: NgramContext,
    /// int32 `[max_num_reqs, ngram_size - 1]`.
    ngram_context: StepBuffer,
    rope: RopeBuffer,
    embeds: EmbedBuffers,
    metadata: MetadataBuffers,
    /// `is_padding` for a step in a broken graph.
    padding: StepBuffer,
    /// The per-slot state of mode `align`.
    align: Option<AlignStates>,
    accepted: AcceptedTokens,
    /// The prompt positions of each slot, also those of requests before.
    positions: Vec<SlotPositions>,
}

/// What a step's forward reads.
#[derive(Debug)]
pub(crate) struct Qwen4Inputs {
    positions: Tensor,
    meta: StepMetadata,
    embeds: StepEmbeds,
    /// `is_padding` of a step for a broken graph.
    padding: Option<Tensor>,
}

impl<'m, 'w, 'c> Qwen4Target<'m, 'w, 'c> {
    pub fn new(
        model: &'m TextModel<'w, 'c>,
        ngram: NgramContext,
        rank: &RankModel<'m, 'w, 'c>,
        kv: &KvCache,
        config: &RunnerConfig,
    ) -> Result<Self> {
        let (rt, device) = (rank.rt, rank.rt.device());
        let (max_num_reqs, max_num_tokens) =
            (config.sampler.max_num_reqs, config.max_num_batched_tokens);
        // compile_or_warm_up_model: the sampler's warm-up runs the model on
        // min(max_num_seqs, max_num_batched_tokens) tokens before the first
        // request; with DCP its correction kernels keep that run's variant.
        if let Some(group) = rank.dcp {
            let max_num_seqs =
                i64::try_from(max_num_reqs).map_err(|_| Error::new("max_num_reqs too large"))?;
            model.prime_dcp_contexts(rt, group, max_num_seqs.min(max_num_tokens))?;
        }
        let align = config
            .prefix_caching
            .then(|| AlignStates::new(kv, config.max_model_len, max_num_reqs, device))
            .transpose()?;
        let int32 = |len: usize| StepBuffer::new(len as i64, DType::I32, device);
        Ok(Self {
            model,
            dcp: rank.dcp,
            max_num_reqs,
            drafts: config.sampler.num_spec_tokens > 0,
            ngram,
            align,
            ngram_context: int32(max_num_reqs * ngram.len)?,
            rope: RopeBuffer::new(max_num_tokens, device)?,
            embeds: model.embed_buffers(max_num_tokens, device)?,
            metadata: MetadataBuffers::new(
                kv.layout(),
                max_num_reqs,
                max_num_tokens,
                config.full_graphs,
                device,
            )?,
            padding: StepBuffer::new(
                config.broken_graph_rows().last().copied().unwrap_or(0),
                DType::Bool,
                device,
            )?,
            accepted: AcceptedTokens::new(max_num_reqs, device)?,
            positions: vec![SlotPositions::default(); max_num_reqs],
        })
    }

    pub fn add_request(&mut self, slot: usize, request: AddedRequest<'_>) -> Result<()> {
        self.accepted.reset(slot)?;
        if let Some(align) = &self.align {
            align.add_request(slot, request.num_computed_tokens)?;
            align.write_tables(slot, request.blocks)?;
        }
        self.positions[slot].write(request.prefill_len, request.positions);
        Ok(())
    }

    pub fn update_blocks(&self, slot: usize, blocks: &[Vec<i32>]) -> Result<()> {
        match &self.align {
            Some(align) => align.write_tables(slot, blocks),
            None => Ok(()),
        }
    }

    pub fn forget_requests(&mut self) {
        self.positions.fill(SlotPositions::default());
    }

    pub fn prepare(&self, on: On<'_>, batch: &TargetBatch<'_>) -> Result<Qwen4Inputs> {
        let (rt, input) = (on.rt, batch.input);
        // The n-gram embedding's context keeps max_num_seqs rows: unused
        // ones are eos.
        let NgramContext {
            len: context_len,
            eos_token_id: eos,
        } = self.ngram;
        let eos_i32 = i32::try_from(eos).map_err(|_| Error::new(format!("eos token id {eos}")))?;
        let mut context = Vec::with_capacity(self.max_num_reqs * context_len);
        let mut positions = StepPositions::default();
        for r in batch.requests {
            let computed = r.step.num_computed_tokens;
            let first = usize::try_from(computed).map_err(|_| Error::new("negative position"))?;
            self.positions[r.slot].extend(computed, r.step.query_len, &mut positions);
            context.extend(ngram_context(r.tokens, first, context_len, eos)?);
        }
        context.resize(self.max_num_reqs * context_len, eos_i32);
        let sizes = [self.max_num_reqs as i64, context_len as i64];
        let ngram_context = self.ngram_context.put(&context, &sizes)?;
        let positions = self.rope.put(&positions)?;

        // preprocess_state: the states that change block move before the
        // forward, and their accepted tokens become 1.
        if let Some(align) = &self.align {
            align.preprocess(
                rt,
                &self.accepted,
                batch.num_computed_tokens,
                &input.idx_mapping,
                &input.query_start_loc,
            )?;
        }

        let requests: Vec<StepRequest<'_>> = batch.requests.iter().map(|r| r.step).collect();
        let num_accepted = (self.drafts)
            .then(|| self.accepted.of_batch(&input.idx_mapping))
            .transpose()?;
        let meta = self.metadata.build(
            on.kv.layout(),
            &requests,
            &input.query_start_loc,
            num_accepted.as_ref(),
        )?;
        let tokens = StepTokens {
            input_ids: &input.input_ids,
            query_start_loc: &input.query_start_loc,
            ngram_context: &ngram_context,
            images: batch.images,
        };
        let embeds = (self.model).embed(rt, on.comm, &tokens, &self.embeds)?;
        let (embeds, positions, padding) = match batch.graph {
            Some(StepGraph::Broken(rows)) => {
                // What earlier steps left behind the tokens stands for no
                // token: the MoE leaves these rows out, and no other row
                // reads them.
                let mask = padding_mask(batch.num_tokens, rows);
                (
                    self.embeds.with_rows(&embeds, rows)?,
                    self.rope.front(rows)?,
                    Some(self.padding.put_bytes(&mask, &[rows])?),
                )
            }
            _ => (embeds, positions, None),
        };
        Ok(Qwen4Inputs {
            positions,
            meta,
            embeds,
            padding,
        })
    }

    fn step<'a>(&'a self, inputs: &'a Qwen4Inputs) -> ModelStep<'a> {
        ModelStep {
            embeds: &inputs.embeds,
            positions: &inputs.positions,
            padding: inputs.padding.as_ref(),
            gdn: &inputs.meta.gdn,
            ple: inputs.meta.ple.as_ref(),
            qsa: inputs.meta.qsa.as_ref(),
            dcp: self.dcp,
        }
    }

    pub fn forward(&self, on: On<'_>, inputs: &Qwen4Inputs) -> Result<ModelOutput> {
        (self.model).forward(on.rt, on.comm, on.kv.qwen4_caches()?, &self.step(inputs))
    }

    /// [`TextModel::forward_in_pieces`]
    pub fn forward_in_pieces(
        &self,
        on: On<'_>,
        inputs: &Qwen4Inputs,
        recorder: &mut dyn CoreRecorder,
    ) -> Result<ModelOutput> {
        let step = self.step(inputs);
        (self.model).forward_in_pieces(on.rt, on.comm, on.kv.qwen4_caches()?, &step, recorder)
    }

    /// [`TextModel::run_core`]
    pub fn run_core(
        &self,
        on: On<'_>,
        inputs: &Qwen4Inputs,
        layer: usize,
        core: &Core,
    ) -> Result<()> {
        let step = self.step(inputs);
        (self.model).run_core(on.rt, on.comm, on.kv.qwen4_caches()?, &step, layer, core)
    }

    pub fn signature(
        &self,
        graph: StepGraph,
        inputs: &Qwen4Inputs,
    ) -> Result<Option<StepSignature>> {
        let step = self.step(inputs);
        match graph {
            StepGraph::Full(_) => step.signature(),
            StepGraph::Broken(_) => step.piece_signature().map(Some),
        }
    }

    /// With speculative decoding the accepted tokens are kept for the next
    /// step, and a state at a block boundary among them for the prefix
    /// cache.
    pub fn post_update(
        &self,
        rt: &Runtime,
        input: &InputBatch,
        num_sampled: &Tensor,
        num_computed_tokens: &Tensor,
    ) -> Result<()> {
        if !self.drafts {
            return Ok(());
        }
        let idx_mapping = &input.idx_mapping;
        self.accepted.store(rt, idx_mapping, num_sampled)?;
        match &self.align {
            None => Ok(()),
            Some(align) => align.postprocess(rt, &self.accepted, num_computed_tokens, idx_mapping),
        }
    }

    /// What is kept per slot on the GPU, read back.
    pub fn slot_counters(&self, num_computed_tokens: &Tensor) -> Result<SlotCounters> {
        let columns = (self.align.as_ref())
            .map(AlignStates::state_columns)
            .transpose()?;
        Ok(SlotCounters {
            computed: num_computed_tokens.to_vec()?,
            accepted: self.accepted.to_vec()?,
            columns,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The outputs of a step do not show a wrong mask: every row is computed
    /// by itself, also by the experts.
    #[test]
    fn rows_behind_the_tokens_are_padding() {
        assert_eq!(padding_mask(5, 8), [0, 0, 0, 0, 0, 1, 1, 1]);
        assert_eq!(padding_mask(8, 8), [0; 8]);
    }
}
