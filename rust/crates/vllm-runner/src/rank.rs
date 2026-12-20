// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! One TP rank of the route in its own process (`vllm_sys::dist::run_ranks`):
//! the reference worker's device, communicator, weights, kernels, model and
//! KV cache, handed to a runner.

use std::path::PathBuf;

use vllm_loader::Checkpoint;
use vllm_model::humming::{Fp4WeightRepack, HummingKernels, MoeDispatch, MoeTables};
use vllm_model::model::TextModel;
use vllm_model::ngram::ngram_eos_token_id;
use vllm_model::sampler::{ReasoningMarkers, SamplerConfig};
use vllm_model::{ModelWeights, Runtime, TextConfig, TpRank};
use vllm_sys::dist::{ProcessGroup, TpCommunicator};
use vllm_sys::{cuda, Device, Result};

use crate::kv_cache::{KvCache, KvLayout};
use crate::request::RouteSampling;
use crate::runner::{Runner, RunnerConfig};

/// Where the route's files are.
#[derive(Debug, Clone)]
pub struct RouteFiles {
    pub model_dir: PathBuf,
    /// The kernels-aot outputs of the route.
    pub triton_aot: PathBuf,
    pub humming_aot: PathBuf,
}

/// The settings of one rank; every rank uses the same ones.
#[derive(Debug)]
pub struct RankSetup<'a> {
    pub files: &'a RouteFiles,
    pub ckpt: &'a Checkpoint,
    pub config: &'a TextConfig,
    pub group: &'a ProcessGroup,
    /// The CUDA device of each rank.
    pub devices: &'a [i32],
    pub num_blocks: usize,
    pub max_num_batched_tokens: i64,
    pub max_model_len: i64,
}

/// `ModelConfig.seed`: the route keeps vLLM's default 0 (server log of
/// `p2-ref-a`, "seed=0").
const ENGINE_SEED: u64 = 0;

impl RankSetup<'_> {
    /// The runner settings of the route for this checkpoint.
    pub fn runner_config(&self) -> Result<RunnerConfig> {
        Ok(RunnerConfig {
            max_num_batched_tokens: self.max_num_batched_tokens,
            max_model_len: self.max_model_len,
            ngram_eos_token_id: ngram_eos_token_id(self.config)?,
            ngram_context_len: usize::try_from(self.config.ngram_size - 1)
                .map_err(|_| vllm_sys::Error::new("ngram_size 0"))?,
            // max_num_seqs 1; the FlashInfer sampler is on for the FP8-KV
            // route (docker_runtime.sh turns it off only for NVFP4-KV); the
            // route's reasoning parser is qwen4.
            sampler: SamplerConfig {
                max_num_reqs: 1,
                max_model_len: usize::try_from(self.max_model_len)
                    .map_err(|_| vllm_sys::Error::new("negative max_model_len"))?,
                vocab_size: self.config.vocab_size,
                engine_seed: ENGINE_SEED,
                use_flashinfer: true,
                reasoning: Some(ReasoningMarkers::qwen4(&self.files.model_dir)?),
            },
        })
    }

    /// How the route turns request bodies into sampling parameters.
    pub fn route_sampling(&self) -> Result<RouteSampling> {
        RouteSampling::from_model_dir(
            &self.files.model_dir,
            self.config.vocab_size,
            self.max_model_len,
        )
    }

    /// Builds this process's rank and runs `f` with its runner. Every rank
    /// must run the same requests: the ranks meet in the model's collectives.
    pub fn with_runner<R>(
        &self,
        f: impl FnOnce(&mut Runner<'_, '_, '_>) -> Result<R>,
    ) -> Result<R> {
        let rank = self.group.rank();
        let device_index = *self
            .devices
            .get(rank)
            .ok_or_else(|| vllm_sys::Error::new(format!("no device for rank {rank}")))?;
        // The reference worker's torch.cuda.set_device: the FlashQLA
        // prefill launches on the current device.
        cuda::set_device(device_index)?;
        let comm = TpCommunicator::new(self.group, self.devices)?;
        let device = Device::Cuda(device_index);
        let tp = TpRank::new(rank, self.devices.len())?;
        let kernels = HummingKernels::open(&self.files.humming_aot)?;
        let repack = Fp4WeightRepack::load(&kernels, device_index)?;
        let weights = ModelWeights::load(self.ckpt, self.config, tp, device, &repack)?;
        let rt = Runtime::new(device_index, &self.files.triton_aot)?;
        let tables = MoeTables::open(&self.files.humming_aot)?;
        let dispatch = MoeDispatch::register(&kernels, &tables)?;
        let model = TextModel::new(self.config, tp, &weights, self.ckpt, &dispatch, &rt)?;
        let layout = KvLayout::new(self.config, tp, self.max_model_len)?;
        let needed = layout.blocks_per_request(self.max_model_len) + 1;
        if self.num_blocks < needed {
            return Err(vllm_sys::Error::new(format!(
                "{} blocks cannot hold a request of max_model_len {} ({needed} needed)",
                self.num_blocks, self.max_model_len
            )));
        }
        let kv = KvCache::new(&rt, layout, self.num_blocks)?;
        let mut runner = Runner::new(&model, &rt, &comm, kv, self.runner_config()?)?;
        f(&mut runner)
    }
}
