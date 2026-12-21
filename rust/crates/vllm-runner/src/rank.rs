// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! One TP rank of the route in its own process (`vllm_sys::dist::run_ranks`):
//! the reference worker's device, communicator, weights, kernels, model and
//! KV cache, handed to a runner.

use std::path::PathBuf;

use vllm_loader::Checkpoint;
use vllm_model::humming::{HummingDispatch, HummingKernels, WeightRepack};
use vllm_model::model::TextModel;
use vllm_model::ngram::ngram_eos_token_id;
use vllm_model::sampler::{ReasoningMarkers, SamplerConfig};
use vllm_model::{ModelWeights, Runtime, TextConfig, TpRank};
use vllm_sys::dist::{dcp_group_ranks, GroupCommunicator, ProcessGroup, TpCommunicator};
use vllm_sys::{cuda, Device, Result};

use crate::kv_cache::{KvCache, KvLayout};
use crate::request::RouteSampling;
use crate::route::Route;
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
    pub route: Route,
}

/// The TP communicator of this rank: NCCL, as in the reference. Ranks that
/// share a GPU (simulated TP4 on two GPUs, Phase 4, Baustein 8) get the host
/// collectives of a test build with feature `sim-tp`; NCCL refuses two ranks
/// of one communicator on one GPU.
fn tp_communicator(group: &ProcessGroup, devices: &[i32]) -> Result<TpCommunicator> {
    let shared = devices
        .iter()
        .enumerate()
        .any(|(i, d)| devices[..i].contains(d));
    if shared {
        #[cfg(feature = "sim-tp")]
        return TpCommunicator::new_simulated(group, devices);
        #[cfg(not(feature = "sim-tp"))]
        return Err(vllm_sys::Error::new(format!(
            "devices {devices:?}: ranks share a GPU, which only a test build with feature \
             sim-tp simulates"
        )));
    }
    TpCommunicator::new(group, devices)
}

/// `ModelConfig.seed`: the route keeps vLLM's default 0 (server log of
/// `p2-ref-a`, "seed=0").
const ENGINE_SEED: u64 = 0;

impl RankSetup<'_> {
    /// The runner settings of the route for this checkpoint.
    pub fn runner_config(&self) -> Result<RunnerConfig> {
        Ok(RunnerConfig {
            max_num_batched_tokens: self.route.max_num_batched_tokens,
            max_model_len: self.route.max_model_len,
            ngram_eos_token_id: ngram_eos_token_id(self.config)?,
            ngram_context_len: usize::try_from(self.config.ngram_size - 1)
                .map_err(|_| vllm_sys::Error::new("ngram_size 0"))?,
            mamba_align: self.route.mamba_align,
            // A slot per sequence; the route's sampler; the reasoning parser
            // of the launcher is qwen4.
            sampler: SamplerConfig {
                max_num_reqs: self.route.max_num_seqs,
                max_model_len: usize::try_from(self.route.max_model_len)
                    .map_err(|_| vllm_sys::Error::new("negative max_model_len"))?,
                vocab_size: self.config.vocab_size,
                engine_seed: ENGINE_SEED,
                use_flashinfer: self.route.flashinfer_sampler,
                reasoning: Some(ReasoningMarkers::qwen4(&self.files.model_dir)?),
            },
        })
    }

    /// How the route turns request bodies into sampling parameters.
    pub fn route_sampling(&self) -> Result<RouteSampling> {
        RouteSampling::from_model_dir(
            &self.files.model_dir,
            self.config.vocab_size,
            self.route.max_model_len,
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
        let comm = tp_communicator(self.group, self.devices)?;
        // initialize_model_parallel builds the DCP groups after the TP
        // group; a group of one rank has no communicator.
        let dcp = match self.route.dcp_size {
            1 => None,
            size => Some(GroupCommunicator::new(
                self.group,
                self.devices,
                &dcp_group_ranks(self.devices.len(), size)?,
                "dcp",
            )?),
        };
        let device = Device::Cuda(device_index);
        let tp = TpRank::new(rank, self.devices.len())?;
        let kernels = HummingKernels::open(&self.files.humming_aot)?;
        let repack = WeightRepack::for_checkpoint(&kernels, device_index, self.ckpt.dir())?;
        let weights = ModelWeights::load(self.ckpt, self.config, tp, device, &repack)?;
        let rt = Runtime::new(device_index, &self.files.triton_aot)?;
        let dispatch = HummingDispatch::open(&kernels, &self.files.humming_aot)?;
        let model = TextModel::new(self.config, tp, &weights, self.ckpt, &dispatch, &rt)?;
        let layout = KvLayout::new(
            self.config,
            tp,
            self.route.dcp_size,
            self.route.max_model_len,
            self.route.kv_cache_dtype,
        )?;
        let kv = KvCache::new(&rt, layout, self.route.kv_plan)?;
        let mut runner = Runner::new(&model, &rt, &comm, dcp.as_ref(), kv, self.runner_config()?)?;
        f(&mut runner)
    }
}
