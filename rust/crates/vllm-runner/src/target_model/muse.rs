// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Muse Glimmer as a runner's target model: the embeddings of a step and the
//! plans of its attention, one per KV group of the target's layers. Nothing
//! stays between the steps but the K/V.

use std::cell::RefCell;

use vllm_model::model::ModelOutput;
use vllm_model::muse::attention::{
    AttentionLimits, AttentionPlanner, AttentionRequest, AttentionStep, FloatWorkspace,
};
use vllm_model::muse::{MuseModel, MuseStep};
use vllm_model::step_buffer::{StepBuffer, StepSignature};
use vllm_model::{ops, Runtime};
use vllm_sys::{DType, Error, Result, Tensor};

use super::{On, TargetBatch};
use crate::graphs::StepGraph;
use crate::kv_cache::KvCache;
use crate::runner::RunnerConfig;

#[derive(Debug)]
pub(crate) struct MuseTarget<'m, 'w> {
    model: &'m MuseModel<'w>,
    /// float16 `[max_num_batched_tokens, hidden]`
    /// (`encoder_runner.inputs_embeds`).
    embeds: StepBuffer,
    /// The KV group of each planner.
    groups: Vec<usize>,
    planners: RefCell<Vec<AttentionPlanner>>,
}

/// What a step's forward reads.
#[derive(Debug)]
pub(crate) struct MuseInputs {
    embeds: Tensor,
    positions: Tensor,
    /// The plan of each planner.
    attention: Vec<AttentionStep>,
}

impl MuseInputs {
    /// None for a step with parts of a prompt, which no graph holds.
    pub fn signature(&self) -> Result<Option<StepSignature>> {
        if !self.attention.iter().all(AttentionStep::is_decode) {
            return Ok(None);
        }
        let mut signature = StepSignature::default();
        signature.tensor("embeddings", &self.embeds)?;
        signature.tensor("positions", &self.positions)?;
        for attention in &self.attention {
            attention.sign(&mut signature)?;
        }
        Ok(Some(signature))
    }
}

impl<'m, 'w> MuseTarget<'m, 'w> {
    pub fn new(
        model: &'m MuseModel<'w>,
        rt: &Runtime,
        kv: &KvCache,
        config: &RunnerConfig,
    ) -> Result<Self> {
        let layout = kv.layout();
        let target = layout.muse()?;
        let max_num_tokens = config.max_num_batched_tokens;
        let size = |n: usize| i64::try_from(n).map_err(|_| Error::new(format!("size {n}")));
        let workspace = FloatWorkspace::new(rt, &target.dims, max_num_tokens)?;
        let groups = target.groups();
        let planners = (groups.iter())
            .map(|&g| {
                let limits = AttentionLimits {
                    max_num_reqs: size(config.sampler.max_num_reqs)?,
                    max_num_tokens,
                    max_pages_per_req: size(layout.table_width_of(g))?,
                    num_spec_tokens: size(config.sampler.num_spec_tokens)?,
                };
                AttentionPlanner::new(rt, target.dims, limits, layout.window_of(g), &workspace)
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            model,
            embeds: StepBuffer::new(
                max_num_tokens * model.hidden_size(),
                DType::F16,
                rt.device(),
            )?,
            groups,
            planners: RefCell::new(planners),
        })
    }

    pub fn prepare(&self, on: On<'_>, batch: &TargetBatch<'_>) -> Result<MuseInputs> {
        let own = self.model.embed(on.rt, on.comm, &batch.input.input_ids)?;
        let embeds = self.embeds.put_tensor(&own)?;
        for image in batch.images {
            let len = image.embeds.sizes()?.first().copied().unwrap_or(0);
            let rows = ops::narrow(&embeds, 0, image.start, len)?;
            ops::copy_(&rows, &image.embeds, false)?;
        }
        let graph = matches!(batch.graph, Some(StepGraph::Full(_)));
        let mut planners = self.planners.borrow_mut();
        let attention = (self.groups.iter().zip(planners.iter_mut()))
            .map(|(&g, planner)| {
                let requests = (batch.requests.iter())
                    .map(|r| {
                        Ok(AttentionRequest {
                            query_len: r.step.query_len,
                            num_computed_tokens: r.step.num_computed_tokens,
                            blocks: r.step.group(g)?,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                planner.step(on.rt, &requests, graph)
            })
            .collect::<Result<_>>()?;
        Ok(MuseInputs {
            embeds,
            positions: batch.input.positions.shallow_clone()?,
            attention,
        })
    }

    pub fn forward(&self, on: On<'_>, inputs: &MuseInputs) -> Result<ModelOutput> {
        let step = MuseStep {
            embeds: &inputs.embeds,
            positions: &inputs.positions,
            planners: &self.planners.borrow(),
            attention: &inputs.attention,
        };
        (self.model).forward(on.rt, on.comm, on.kv.muse_caches()?, &step)
    }
}
