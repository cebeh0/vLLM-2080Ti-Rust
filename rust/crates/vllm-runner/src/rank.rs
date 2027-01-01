// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! One TP rank of the route in its own process (`vllm_sys::dist::run_ranks`):
//! the reference worker's device, communicator, weights, kernels, model and
//! KV cache, handed to a runner.
//!
//! The rank's shared KV pool has the route's block count, a fixed one, or
//! one measured from the rank's own memory as the reference's worker does
//! (`determine_available_memory`, `memory_profiling`): the memory free
//! after the communicators, the memory the weights, kernels and a profile
//! run took, and that run's peak above what it left allocated; the
//! smallest count of all ranks.

use std::panic::{self, AssertUnwindSafe};
use std::path::{Path, PathBuf};

use vllm_loader::Checkpoint;
use vllm_model::dflash::{
    DraftConfig, DraftLimits, DraftModel, DraftShared, DraftWeights, TargetHead,
};
use vllm_model::humming::{
    DenseDispatch, DenseKernels, HummingDispatch, HummingKernels, WeightRepack,
};
use vllm_model::model::TextModel;
use vllm_model::muse::{
    MuseConfig, MuseModel, MuseVisionConfig, MuseVisionEncoder, MuseVisionWeights, MuseWeights,
};
use vllm_model::qsa::KvCacheDtype;
use vllm_model::quant::WeightQuant;
use vllm_model::sampler::{ReasoningMarkers, SamplerConfig};
use vllm_model::vision::{VisionConfig, VisionTower, VisionWeights};
use vllm_model::{
    KvScales, ModelConfig, ModelFamily, ModelWeights, NewKernels, Runtime, TextConfig, TpRank,
};
use vllm_sys::cuda::MemInfo;
use vllm_sys::dist::{
    dcp_group_ranks, GraphInputs, GroupCommunicator, ProcessGroup, TpCommunicator,
};
use vllm_sys::library::load_sm75_muse;
use vllm_sys::{cuda, Device, Error, Result};

use crate::images::ImageSettings;
use crate::kv_cache::{DraftKv, KvCache, KvLayout, KvPlan, KvSettings, SpecKv};
use crate::request::RouteSampling;
use crate::route::Route;
use crate::runner::{profile_run_blocks, RankModel, Runner, RunnerConfig};
use crate::target_model::{NgramContext, TargetModel, VisionModel};

/// The blocks of a rank's KV pool.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum KvBlockCount {
    /// The route's plan (the reference's counts of the parity runs).
    Route,
    /// The same count on every rank, as `--kv-cache-memory-bytes` fixes
    /// it in the reference.
    Fixed(usize),
    /// Measured from each rank's memory with `gpu_memory_utilization`. The
    /// compact plan's counts are fixed: the measure only checks that they
    /// fit.
    Measured { gpu_memory_utilization: f64 },
}

/// What one rank's memory profile found (bytes; `MemoryProfilingResult`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MemoryProfile {
    pub total: i64,
    /// Free after the communicators (`init_snapshot`).
    pub init_free: i64,
    /// `requested_memory`: `ceil(total * gpu_memory_utilization)`.
    pub requested: i64,
    /// `total_consumed`: free memory the weights, kernels and the profile
    /// run took.
    pub consumed: i64,
    /// `transient_peak_headroom`: the profile run's peak above what stayed
    /// allocated, less the profile run's own KV pool.
    pub peak_headroom: i64,
    /// What the CUDA graphs take (`cudagraph_memory_estimate`).
    pub graphs: i64,
    /// `available_kv_cache_memory_bytes`.
    pub available: i64,
    /// Bytes of a block of a shared pool.
    pub page_bytes: i64,
    /// The blocks of a shared pool that `available` holds; the pool gets
    /// the smallest count of all ranks.
    pub num_blocks: usize,
}

/// How the rank's KV pool was sized.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KvSizing {
    pub plan: KvPlan,
    /// The memory profile of a measured count.
    pub profile: Option<MemoryProfile>,
}

/// Where the route's files are.
#[derive(Debug, Clone)]
pub struct RouteFiles {
    pub model_dir: PathBuf,
    /// The kernels-aot outputs of the route.
    pub triton_aot: PathBuf,
    pub humming_aot: PathBuf,
    /// This port's own kernels that take the place of the original's.
    pub new_kernels: NewKernels,
    /// The scales of Qwen4's FP8 KV cache ([`KV_SCALES_VARIABLE`]); without a
    /// file they are 1.0.
    pub kv_scales: Option<PathBuf>,
}

/// The environment variable that names the file of [`RouteFiles::kv_scales`],
/// the fork's.
pub const KV_SCALES_VARIABLE: &str = "VLLM_SM75_KV_SCALE_FILE";

impl RouteFiles {
    /// The cubins of the new kernels (`rust/kernels/build.sh`), next to the
    /// directory of the Triton kernels.
    pub fn own_kernels(&self) -> PathBuf {
        self.triton_aot.with_file_name("own")
    }
}

/// `num_speculative_tokens` of the launcher's routes with DFlash2.
pub const DFLASH_DRAFTS: i64 = 7;

/// The DFlash2 draft model of a route with speculative decoding.
#[derive(Debug)]
pub struct DraftSetup {
    pub ckpt: Checkpoint,
    pub config: DraftConfig,
    /// `num_speculative_tokens`: the drafts of a request in a step.
    pub num_tokens: i64,
}

impl DraftSetup {
    /// The draft model in `dir`, for `num_tokens` drafts per step.
    pub fn open(dir: &Path, num_tokens: i64) -> Result<Self> {
        Ok(Self {
            ckpt: Checkpoint::open(dir)?,
            config: DraftConfig::from_dir(dir)?,
            num_tokens,
        })
    }

    /// What the drafts add to the KV cache on rank `tp`.
    pub fn kv(&self, tp: TpRank) -> Result<SpecKv> {
        Ok(SpecKv {
            num_tokens: self.num_tokens,
            draft: DraftKv::new(&self.config, tp)?,
        })
    }
}

/// The settings of one rank; every rank uses the same ones.
#[derive(Debug)]
pub struct RankSetup<'a> {
    pub files: &'a RouteFiles,
    pub ckpt: &'a Checkpoint,
    pub config: &'a ModelConfig,
    pub group: &'a ProcessGroup,
    /// The CUDA device of each rank.
    pub devices: &'a [i32],
    pub route: Route,
    /// The images the rank takes; without them it does not load the vision
    /// tower, as in the reference with a limit of 0.
    pub images: Option<ImageSettings>,
    /// Speculative decoding, if the rank's requests get drafts.
    pub draft: Option<&'a DraftSetup>,
}

/// The TP communicator of this rank: NCCL, as in the reference. Ranks that
/// share a GPU (simulated TP4 on two GPUs, Phase 4, building block 8) get the host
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
            prefix_caching: self.route.prefix_caching,
            full_graphs: self.route.full_graphs,
            broken_graphs: self.route.broken_graphs,
            // A slot per sequence; the route's sampler.
            sampler: SamplerConfig {
                max_num_reqs: self.route.max_num_seqs,
                max_model_len: usize::try_from(self.route.max_model_len)
                    .map_err(|_| vllm_sys::Error::new("negative max_model_len"))?,
                vocab_size: self.config.vocab_size(),
                engine_seed: ENGINE_SEED,
                use_flashinfer: self.route.flashinfer_sampler,
                // Those of the launcher's reasoning parser. Muse Glimmer's
                // names none (`Auto-initialization of reasoning token IDs
                // failed`), and its thinking has no budget.
                reasoning: match self.config {
                    ModelConfig::Qwen4(_) => Some(ReasoningMarkers::qwen4(&self.files.model_dir)?),
                    ModelConfig::Muse(_) => None,
                },
                num_spec_tokens: usize::try_from(self.draft.map_or(0, |d| d.num_tokens))
                    .map_err(|_| vllm_sys::Error::new("negative number of drafts"))?,
            },
        })
    }

    /// What shapes the KV cache of rank `tp`: the route, and the draft
    /// model.
    pub fn kv_settings(&self, tp: TpRank) -> Result<KvSettings> {
        Ok(KvSettings {
            spec: self.draft.map(|draft| draft.kv(tp)).transpose()?,
            ..self.route.kv_settings()
        })
    }

    /// How the route turns request bodies into sampling parameters.
    pub fn route_sampling(&self) -> Result<RouteSampling> {
        RouteSampling::from_model_dir(
            &self.files.model_dir,
            self.config.vocab_size(),
            self.route.max_model_len,
        )
    }

    /// Builds this process's rank and runs `f` with its runner. Every rank
    /// must run the same requests: the ranks meet in the model's collectives.
    pub fn with_runner<R>(
        &self,
        f: impl FnOnce(&mut Runner<'_, '_, '_>) -> Result<R>,
    ) -> Result<R> {
        self.with_sized_runner(KvBlockCount::Route, |runner, _| f(runner))
    }

    /// [`RankSetup::with_runner`] with a pool of `blocks`; `f` also gets
    /// how the pool was sized.
    pub fn with_sized_runner<R>(
        &self,
        blocks: KvBlockCount,
        f: impl FnOnce(&mut Runner<'_, '_, '_>, &KvSizing) -> Result<R>,
    ) -> Result<R> {
        let rank = self.group.rank();
        let device_index = *self
            .devices
            .get(rank)
            .ok_or_else(|| vllm_sys::Error::new(format!("no device for rank {rank}")))?;
        // The reference worker's torch.cuda.set_device: the FlashQLA
        // prefill launches on the current device.
        cuda::set_device(device_index)?;
        let result = self.run_sized(device_index, blocks, f);
        // The rank's model, KV cache and runner are gone: the caching
        // allocator hands their memory back, so that a rank built later in
        // the same process (the next test) starts from the device's memory
        // as a new worker process of the reference does.
        let released = cuda::synchronize(device_index).and_then(|()| cuda::empty_cache());
        let value = result?;
        released?;
        Ok(value)
    }

    /// Runs `work` while `comm` and `dcp` are open. If it fails or panics,
    /// this rank says so and gives the communicators up at once
    /// ([`ProcessGroup::report_failure`]): another rank may wait for this one
    /// in a collective, and neither dropping the communicators nor the end of
    /// the rank's CUDA modules may wait for that rank in turn.
    fn in_group<R>(
        &self,
        comm: &TpCommunicator,
        dcp: Option<&GroupCommunicator>,
        work: impl FnOnce() -> Result<R>,
    ) -> Result<R> {
        self.in_group_with(comm, dcp, &mut (), |()| work(), |()| ())
    }

    /// [`RankSetup::in_group`] for work on a `state` that outlives it and may
    /// hold CUDA graphs with collectives. A communicator waits for these
    /// before it is given up: `release` drops them after a failure.
    fn in_group_with<S, R>(
        &self,
        comm: &TpCommunicator,
        dcp: Option<&GroupCommunicator>,
        state: &mut S,
        work: impl FnOnce(&mut S) -> Result<R>,
        release: impl FnOnce(&mut S),
    ) -> Result<R> {
        let failure = match panic::catch_unwind(AssertUnwindSafe(|| work(state))) {
            Ok(Ok(value)) => return Ok(value),
            Ok(Err(e)) => Ok(e),
            Err(payload) => Err(payload),
        };
        self.group.report_failure(failure.as_ref().ok());
        release(state);
        comm.abort();
        if let Some(dcp) = dcp {
            dcp.abort();
        }
        match failure {
            Ok(e) => Err(e),
            Err(payload) => panic::resume_unwind(payload),
        }
    }

    /// [`RankSetup::with_sized_runner`] on the current device.
    fn run_sized<R>(
        &self,
        device_index: i32,
        blocks: KvBlockCount,
        f: impl FnOnce(&mut Runner<'_, '_, '_>, &KvSizing) -> Result<R>,
    ) -> Result<R> {
        let comm = tp_communicator(self.group, self.devices)?;
        // initialize_model_parallel builds the DCP groups after the TP
        // group; a group of one rank has no communicator.
        let dcp = match self.route.dcp_size {
            1 => None,
            size => Some(self.in_group(&comm, None, || {
                GroupCommunicator::new(
                    self.group,
                    self.devices,
                    &dcp_group_ranks(self.devices.len(), size)?,
                    "dcp",
                )
            })?),
        };
        self.in_group(&comm, dcp.as_ref(), || {
            self.run_with(&comm, dcp.as_ref(), device_index, blocks, f)
        })
    }

    /// [`RankSetup::run_sized`] with the rank's communicators.
    fn run_with<R>(
        &self,
        comm: &TpCommunicator,
        dcp: Option<&GroupCommunicator>,
        device_index: i32,
        blocks: KvBlockCount,
        f: impl FnOnce(&mut Runner<'_, '_, '_>, &KvSizing) -> Result<R>,
    ) -> Result<R> {
        // init_snapshot: after the communicators, with the cache emptied.
        let init = match blocks {
            KvBlockCount::Measured { .. } => {
                cuda::synchronize(device_index)?;
                cuda::empty_cache()?;
                Some(cuda::mem_get_info(device_index)?)
            }
            _ => None,
        };
        if self.route.family != self.config.family() {
            return Err(Error::new(format!(
                "route {} is for {:?}, the checkpoint is of {:?}",
                self.route.name,
                self.route.family,
                self.config.family()
            )));
        }
        let tp = TpRank::new(self.group.rank(), self.devices.len())?;
        let place = Place {
            comm,
            dcp,
            device_index,
            tp,
            init,
        };
        match self.config {
            ModelConfig::Qwen4(config) => self.run_qwen4(config, place, blocks, f),
            ModelConfig::Muse(config) => self.run_muse(config, place, blocks, f),
        }
    }

    /// What a file of KV scales is refused with on a route that has none.
    fn no_kv_scales(&self) -> Error {
        Error::new(format!(
            "{KV_SCALES_VARIABLE} is set, but route {} has no scales: only Qwen4 with an FP8 KV \
             cache has",
            self.route.name
        ))
    }

    /// [`RankSetup::run_with`] for a Qwen4 checkpoint.
    fn run_qwen4<R>(
        &self,
        config: &TextConfig,
        place: Place<'_>,
        blocks: KvBlockCount,
        f: impl FnOnce(&mut Runner<'_, '_, '_>, &KvSizing) -> Result<R>,
    ) -> Result<R> {
        let Place { comm, tp, .. } = place;
        let device = Device::Cuda(place.device_index);
        let kernels = HummingKernels::open(&self.files.humming_aot)?;
        let repack = WeightRepack::for_checkpoint(&kernels, place.device_index, self.ckpt.dir())?;
        let mut weights = ModelWeights::load(self.ckpt, config, tp, device, &repack)?;
        if let Some(file) = &self.files.kv_scales {
            if self.route.kv_cache_dtype != KvCacheDtype::Fp8 {
                return Err(self.no_kv_scales());
            }
            weights = weights.with_kv_scales(&KvScales::read(file)?)?;
        }
        let new_kernels = self.files.new_kernels.of(ModelFamily::Qwen4);
        let rt = Runtime::new(place.device_index, &self.files.triton_aot)?
            .with_new_kernels(new_kernels, &self.files.own_kernels())?;
        let dispatch = HummingDispatch::open(&kernels, &self.files.humming_aot)?;
        let aux_layers = self.aux_layers();
        let mut model = TextModel::new(config, tp, &weights, self.ckpt, &dispatch, &rt)?
            .with_aux_layers(&aux_layers)?;
        if self.route.sm75_tuning {
            model = model.with_sm75_tuning(self.route.kv_cache_dtype, tp.world, device)?;
        }
        model = model.with_ngram_rows(comm, self.route.ngram_rows)?;
        let draft = self.draft_parts(place, model.target_head(), None)?;
        let vision = match self.images {
            None => None,
            Some(_) => {
                let vision =
                    VisionConfig::from_checkpoint(&self.files.model_dir, config.rms_norm_eps)?;
                let weights = VisionWeights::load(self.ckpt, &vision, tp, device)?;
                Some((vision, weights))
            }
        };
        let vision = (vision.as_ref())
            .map(|(config, weights)| VisionTower::new(config, tp, weights))
            .transpose()?;
        let on = RankModel {
            model: TargetModel::Qwen4(&model, NgramContext::new(config)?),
            vision: vision.as_ref().map(VisionModel::Qwen4),
            rt: &rt,
            comm,
            dcp: place.dcp,
        };
        self.run_model(on, draft.as_ref(), place, blocks, f)
    }

    /// [`RankSetup::run_with`] for a Muse Glimmer checkpoint.
    fn run_muse<R>(
        &self,
        config: &MuseConfig,
        place: Place<'_>,
        blocks: KvBlockCount,
        f: impl FnOnce(&mut Runner<'_, '_, '_>, &KvSizing) -> Result<R>,
    ) -> Result<R> {
        if self.files.kv_scales.is_some() {
            return Err(self.no_kv_scales());
        }
        load_sm75_muse()?;
        let Place { comm, tp, .. } = place;
        let device = Device::Cuda(place.device_index);
        // INT4 weights have kernels of their own, which exchange the products
        // of two ranks.
        let humming = match WeightQuant::from_checkpoint(self.ckpt.dir())? {
            WeightQuant::FractionalInt4 => {
                if tp.world == 2 {
                    comm.set_up_exchange(self.group, self.devices, config.hidden_size)?;
                }
                None
            }
            _ => Some(DenseKernels::open(
                &self.files.humming_aot,
                place.device_index,
                self.ckpt.dir(),
            )?),
        };
        let humming = humming.as_ref();
        let repack = humming.map(|h| &h.repack);
        let weights = MuseWeights::load(self.ckpt, config, tp, device, repack)?;
        let new_kernels = self.files.new_kernels.of(ModelFamily::Muse);
        let rt = Runtime::new(place.device_index, &self.files.triton_aot)?
            .with_new_kernels(new_kernels, &self.files.own_kernels())?;
        let dense = humming.map(|h| &h.dispatch);
        let model = MuseModel::new(config, tp, &weights, dense, &rt)?
            .with_aux_layers(&self.aux_layers())?;
        let draft = self.draft_parts(place, model.target_head(), humming)?;
        let vision = match self.images {
            None => None,
            Some(_) => {
                let vision = MuseVisionConfig::from_checkpoint(&self.files.model_dir, config)?;
                let weights = MuseVisionWeights::load(self.ckpt, &vision, tp, device)?;
                Some((vision, weights))
            }
        };
        let vision = (vision.as_ref())
            .map(|(config, weights)| MuseVisionEncoder::new(config, tp, weights, device))
            .transpose()?;
        let on = RankModel {
            model: TargetModel::Muse(&model),
            vision: vision.as_ref().map(VisionModel::Muse),
            rt: &rt,
            comm,
            dcp: place.dcp,
        };
        self.run_model(on, draft.as_ref(), place, blocks, f)
    }

    /// The target's layers whose states the draft model reads.
    fn aux_layers(&self) -> Vec<usize> {
        (self.draft).map_or_else(Vec::new, |draft| draft.config.aux_hidden_state_ids())
    }

    /// The draft model for the target with `head`. One with NVFP4 weights
    /// needs the Humming kernels: the one that repacks them and the GEMMs.
    fn draft_parts<'a>(
        &'a self,
        place: Place<'_>,
        head: TargetHead<'a>,
        humming: Option<&'a DenseKernels>,
    ) -> Result<Option<DraftParts<'a>>> {
        let Some(draft) = self.draft else {
            return Ok(None);
        };
        let device = Device::Cuda(place.device_index);
        let repack = humming.map(|h| &h.repack);
        Ok(Some(DraftParts {
            config: &draft.config,
            weights: DraftWeights::load(&draft.ckpt, &draft.config, place.tp, device, repack)?,
            head,
            dense: humming.map(|h| &h.dispatch),
            tp: place.tp,
            limits: DraftLimits {
                max_num_reqs: i64::try_from(self.route.max_num_seqs)
                    .map_err(|_| Error::new("max_num_seqs too large"))?,
                max_num_tokens: self.route.max_num_batched_tokens,
                max_model_len: self.route.max_model_len,
                num_drafts: draft.num_tokens,
            },
        }))
    }

    /// Runs `f` with a runner of the loaded models `on` and `draft`.
    fn run_model<R>(
        &self,
        on: RankModel<'_, '_, '_>,
        draft: Option<&DraftParts<'_>>,
        place: Place<'_>,
        blocks: KvBlockCount,
        f: impl FnOnce(&mut Runner<'_, '_, '_>, &KvSizing) -> Result<R>,
    ) -> Result<R> {
        let Place {
            comm,
            dcp,
            device_index,
            tp,
            init,
        } = place;
        let layout = KvLayout::new(self.config, tp, &self.kv_settings(tp)?)?;
        let config = self.runner_config()?;
        let (plan, profile) = match (self.route.kv_plan, blocks, init) {
            (plan, KvBlockCount::Route, _) => (plan, None),
            (KvPlan::Shared { .. }, KvBlockCount::Fixed(num_blocks), _) => {
                (KvPlan::Shared { num_blocks }, None)
            }
            (
                plan,
                KvBlockCount::Measured {
                    gpu_memory_utilization,
                },
                Some(init),
            ) => {
                let inputs = MeasureInputs {
                    group: self.group,
                    rank: on,
                    draft,
                    layout: &layout,
                    plan,
                    config: &config,
                    images: &match &self.images {
                        None => Vec::new(),
                        Some(images) => images.profile(&self.route)?,
                    },
                    device: device_index,
                };
                let profile = self.in_group(comm, dcp, || {
                    measure_kv_blocks(inputs, init, gpu_memory_utilization)
                })?;
                let least = |own: u64| -> Result<u64> {
                    let all = self.group.all_gather_u64(own)?;
                    Ok(all.into_iter().min().unwrap_or(0))
                };
                let plan = match plan {
                    KvPlan::Shared { .. } => KvPlan::Shared {
                        num_blocks: aot_block_count(least(profile.num_blocks as u64)? as usize),
                    },
                    KvPlan::Compact { .. } => {
                        let budget = least(profile.available.max(0).unsigned_abs())?;
                        layout.compact_plan(i64::try_from(budget).unwrap_or(i64::MAX))?
                    }
                };
                (plan, Some(profile))
            }
            (plan, blocks, _) => {
                return Err(Error::new(format!(
                    "a KV pool of {blocks:?} for the plan {plan:?}"
                )))
            }
        };
        let kv = KvCache::new(on.rt, layout, plan)?;
        let sizing = KvSizing { plan, profile };
        let draft = draft.map(|d| d.model(on.rt, &kv)).transpose()?;
        let graphs = config.has_graphs();
        let mut runner = Runner::new(on, kv, draft, config)?;
        let work = |runner: &mut Runner<'_, '_, '_>| {
            if graphs {
                // As in the reference, only now: the KV cache has its size.
                if self.route.sm75_tuning {
                    runner.set_up_pcie_ipc(self.group)?;
                }
                runner.capture_graphs(self.group, GraphInputs::Registered)?;
            }
            f(runner, &sizing)
        };
        self.in_group_with(comm, dcp, &mut runner, work, Runner::release_graphs)
    }
}

/// Where a rank's models are loaded.
#[derive(Clone, Copy)]
struct Place<'a> {
    comm: &'a TpCommunicator,
    dcp: Option<&'a GroupCommunicator>,
    device_index: i32,
    tp: TpRank,
    /// The device's memory before, for a KV pool that is measured.
    init: Option<MemInfo>,
}

/// The draft model of a rank without the K/V views each runner's KV cache
/// gives it.
struct DraftParts<'a> {
    config: &'a DraftConfig,
    weights: DraftWeights,
    head: TargetHead<'a>,
    dense: Option<&'a DenseDispatch>,
    tp: TpRank,
    limits: DraftLimits,
}

impl DraftParts<'_> {
    /// The draft model with its keys and values in `kv`.
    fn model(&self, rt: &Runtime, kv: &KvCache) -> Result<DraftModel<'_>> {
        DraftModel::new(
            rt,
            self.config,
            DraftShared {
                weights: &self.weights,
                head: self.head,
                dense: self.dense,
            },
            self.tp,
            self.limits,
            kv.draft_caches()?,
        )
    }
}

/// The block count a measured pool gets: one less for a multiple of 16.
/// The precompiled Triton kernels take the pool's block count as an
/// argument (`_compress_qsa_groups_kernel`, the QSA ring's pages) and are
/// specialized on it like Triton's JIT (`tt.divisibility` 16); the routes'
/// recipes hold the variants of their counts (667, 668), and a multiple of
/// 16 is another variant. A fixed count is taken as it is: a missing
/// variant then fails with the kernel's name.
pub fn aot_block_count(measured: usize) -> usize {
    if measured > 0 && measured % 16 == 0 {
        measured - 1
    } else {
        measured
    }
}

/// What the memory profile runs on.
struct MeasureInputs<'a, 'm, 'w, 'c> {
    group: &'a ProcessGroup,
    rank: RankModel<'m, 'w, 'c>,
    draft: Option<&'w DraftParts<'w>>,
    layout: &'a KvLayout,
    plan: KvPlan,
    config: &'a RunnerConfig,
    /// The patches of the images of the profile run.
    images: &'a [[usize; 3]],
    device: i32,
}

/// `determine_available_memory` of one rank: a runner on a pool just large
/// enough for [`Runner::profile_run`] (with the compact plan on its own
/// pools, whose sizes are fixed) runs it, and the blocks are what
/// the requested memory leaves after the memory taken since `init` and the
/// run's peak above what stayed allocated (`memory_profiling`). With a draft
/// model the run also drafts. The
/// profile pool's own bytes come off the peak: the pool the rank then gets
/// takes their place. In a mode with CUDA graphs their memory comes off
/// as well ([`Runner::measure_graphs`]).
fn measure_kv_blocks(
    inputs: MeasureInputs<'_, '_, '_, '_>,
    init: MemInfo,
    gpu_memory_utilization: f64,
) -> Result<MemoryProfile> {
    let valid = gpu_memory_utilization > 0.0 && gpu_memory_utilization <= 1.0;
    if !valid {
        return Err(Error::new(format!(
            "gpu_memory_utilization {gpu_memory_utilization}"
        )));
    }
    let device = inputs.device;
    let rt = inputs.rank.rt;
    cuda::synchronize(device)?;
    cuda::empty_cache()?;
    cuda::reset_peak_memory_stats(device)?;
    let layout = inputs.layout.clone();
    let kv = match inputs.plan {
        KvPlan::Shared { .. } => {
            let blocks = profile_run_blocks(inputs.config, inputs.layout)?;
            KvCache::for_profile_run(rt, layout, blocks)?
        }
        KvPlan::Compact { .. } => KvCache::new(rt, layout, inputs.plan)?,
    };
    let profile_kv = kv.bytes();
    let (peak, graphs, captured) = {
        let draft = inputs.draft.map(|d| d.model(rt, &kv)).transpose()?;
        let mut runner = Runner::new(inputs.rank, kv, draft, inputs.config.clone())?;
        runner.profile_run(inputs.images)?;
        let peak = cuda::memory_stats(device)?.allocated_peak_bytes;
        let (mut graphs, mut captured) = (0, 0);
        if inputs.config.has_graphs() {
            let before = runner.free_memory()?;
            graphs = runner.measure_graphs(inputs.group)?;
            captured = before - runner.free_memory()?;
        }
        (peak, graphs, captured)
    };
    cuda::synchronize(device)?;
    cuda::empty_cache()?;
    let stats = cuda::memory_stats(device)?;
    let after = cuda::mem_get_info(device)?;
    let requested = (init.total_bytes as f64 * gpu_memory_utilization).ceil() as i64;
    // As in the reference what the profile run left, not what the capture
    // keeps beyond its graphs.
    let consumed = init.free_bytes - after.free_bytes - captured;
    let peak_headroom = peak - stats.allocated_bytes - profile_kv;
    let available = requested - consumed - peak_headroom - graphs;
    let page_bytes = inputs.layout.page_bytes;
    let num_blocks = if available > 0 {
        usize::try_from(available / page_bytes)
            .map_err(|_| Error::new(format!("{available} bytes for the KV cache")))?
    } else {
        0
    };
    Ok(MemoryProfile {
        total: init.total_bytes,
        init_free: init.free_bytes,
        requested,
        consumed,
        peak_headroom,
        graphs,
        available,
        page_bytes,
        num_blocks,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn measured_pools_avoid_multiples_of_16() {
        assert_eq!(aot_block_count(660), 660);
        assert_eq!(aot_block_count(667), 667);
        assert_eq!(aot_block_count(656), 655);
        assert_eq!(aot_block_count(672), 671);
        assert_eq!(aot_block_count(0), 0);
    }
}
