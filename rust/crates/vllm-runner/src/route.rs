// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The routes the port runs, with the parameters of their parity reference
//! (`rust/parity/routes.sh`: the route's profile in mode `safe` without
//! speculative decoding; the routes of Phases 2 to 4 also without prefix
//! caching, of which `fp8kv1x` and `int4align` are the launcher's
//! versions). [`Route::in_mode`] makes them those of another mode. The
//! values come from the profiles, from what the launcher and
//! `tools/docker_runtime.sh` of the reference make of them, and from the
//! reference's server logs.

use vllm_model::ngram::NgramRows;
use vllm_model::qsa::KvCacheDtype;
use vllm_model::ModelFamily;
use vllm_sys::{Error, Result};

use crate::kv_cache::{KvPlan, KvSettings};

/// `MODE` of the reference's launcher.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Mode {
    /// No CUDA graphs.
    #[default]
    Safe,
    /// Full CUDA graphs for the steps that verify drafts, and the ways of
    /// `QWEN4_SM75_TUNING=1` for the prefill and the all-reduce.
    Fast,
    /// Broken CUDA graphs for the steps with few tokens; the draft model runs
    /// without.
    Normal,
    /// Full CUDA graphs for the steps that verify drafts, broken ones for the
    /// others with few tokens.
    Aggressive,
}

impl Mode {
    pub const ALL: [Self; 4] = [Self::Safe, Self::Fast, Self::Normal, Self::Aggressive];

    pub fn name(self) -> &'static str {
        match self {
            Self::Safe => "safe",
            Self::Fast => "fast",
            Self::Normal => "normal",
            Self::Aggressive => "aggressive",
        }
    }

    pub fn named(name: &str) -> Result<Self> {
        let found = Self::ALL.into_iter().find(|mode| mode.name() == name);
        found.ok_or_else(|| {
            let names = Self::ALL.map(Self::name).join(", ");
            Error::new(format!("unknown mode {name:?}, known: {names}"))
        })
    }
}

/// How much of a prompt a step computes next to other requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillPace {
    /// `LONG_PREFILL_TOKEN_THRESHOLD`: next to other requests, waiting ones
    /// as well, a prefill gets at most this many tokens per step; 0 is off.
    pub token_threshold: usize,
    /// `PREFILL_SCHEDULE_INTERVAL`: while another request decodes, only every
    /// so many steps compute prompts; 1 is off.
    pub schedule_interval: usize,
}

impl PrefillPace {
    pub const OFF: Self = Self {
        token_threshold: 0,
        schedule_interval: 1,
    };
    /// What the launcher of v0.3.8 sets for every model.
    pub const V0_3_8: Self = Self {
        token_threshold: 128,
        schedule_interval: 4,
    };
}

/// The parameters of one route.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Route {
    /// `RUSTPORT_ROUTE` of the parity scripts.
    pub name: &'static str,
    /// Of the checkpoints it runs.
    pub family: ModelFamily,
    pub kv_cache_dtype: KvCacheDtype,
    pub kv_plan: KvPlan,
    pub max_model_len: i64,
    pub max_num_batched_tokens: i64,
    /// `DECODE_CONTEXT_PARALLEL_SIZE` of the profile (1: none).
    pub dcp_size: usize,
    /// `VLLM_USE_FLASHINFER_SAMPLER`: on unless `docker_runtime.sh` turns
    /// it off.
    pub flashinfer_sampler: bool,
    /// `MAX_NUM_SEQS` of the profile (1 if it has none).
    pub max_num_seqs: usize,
    /// Prefix caching, as the launcher sets it; with Qwen4 with
    /// `mamba_cache_mode=align`.
    pub prefix_caching: bool,
    /// Whether the reference of the route is v0.3.8, whose launcher paces the
    /// prefills of every model ([`PrefillPace::V0_3_8`]).
    pub paced_prefills: bool,
    /// Whether the mode runs full CUDA graphs (`fast` and `aggressive`,
    /// [`crate::runner::RunnerConfig::full_graphs`]). Off here: the routes
    /// are those of mode `safe`.
    pub full_graphs: bool,
    /// Whether the mode runs broken CUDA graphs (`normal` and `aggressive`,
    /// [`crate::runner::RunnerConfig::broken_graphs`]). Off here, too.
    pub broken_graphs: bool,
    /// Whether prefills take the ways of mode `fast` (`QWEN4_SM75_TUNING=1`
    /// and `--enable-hc-sp`, [`TextModel::with_sm75_tuning`]). Off here for
    /// the same reason.
    ///
    /// [`TextModel::with_sm75_tuning`]: vllm_model::model::TextModel::with_sm75_tuning
    pub sm75_tuning: bool,
    /// Where the rows of the n-gram tables come from (`PLE_PLACEMENT` of the
    /// launcher). From the files here, as in all recordings of the reference.
    /// Only Qwen4 has such tables.
    pub ngram_rows: NgramRows,
}

/// `qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-1x1M-text-image`: fp8 KV,
/// all groups in one pool of the 668 blocks the reference measured
/// (server log of `p2-ref-a`).
pub const FP8_KV: Route = Route {
    name: "fp8kv",
    family: ModelFamily::Qwen4,
    kv_cache_dtype: KvCacheDtype::Fp8,
    kv_plan: KvPlan::Shared { num_blocks: 668 },
    max_model_len: 1_048_576,
    max_num_batched_tokens: 4096,
    dcp_size: 1,
    flashinfer_sampler: true,
    max_num_seqs: 1,
    prefix_caching: false,
    paced_prefills: false,
    full_graphs: false,
    broken_graphs: false,
    sm75_tuning: false,
    ngram_rows: NgramRows::File,
};

/// The profile of [`FP8_KV`] with prefix caching in mode `align`, as the
/// launcher sets it (decision 4 of `PLAN-PHASE5.md`): what a server on this
/// profile runs. The block count is the same: the pool does not depend on
/// how the groups fill their blocks.
pub const FP8_KV_1X: Route = Route {
    name: "fp8kv1x",
    prefix_caching: true,
    ..FP8_KV
};

/// `qwen4-35b-a3b/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x208K-text-image` on
/// 2 x 2080 Ti: `KV_CACHE_DTYPE=nvfp4`, for which `docker_runtime.sh` sets
/// `VLLM_QWEN4_NVFP4_KV=1`, `VLLM_QWEN_AUDIT_COMPACT_KV=1` and
/// `VLLM_USE_FLASHINFER_SAMPLER=0`. The launcher of the reference admits
/// this route only in mode `fast` with DFlash2; the parity copy lifts that
/// for mode `safe` (`rust/parity/allow_nvfp4kv_safe.sh`).
pub const NVFP4_KV: Route = Route {
    name: "nvfp4kv",
    family: ModelFamily::Qwen4,
    kv_cache_dtype: KvCacheDtype::Nvfp4,
    kv_plan: KvPlan::Compact {
        spare_states: false,
    },
    max_model_len: 208_896,
    max_num_batched_tokens: 2048,
    dcp_size: 1,
    flashinfer_sampler: false,
    max_num_seqs: 1,
    prefix_caching: false,
    paced_prefills: false,
    full_graphs: false,
    broken_graphs: false,
    sm75_tuning: false,
    ngram_rows: NgramRows::File,
};

/// `qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-nvfp4kv-1x1M-text-image`: NVFP4
/// KV over the whole context, with the settings of [`NVFP4_KV`] but larger
/// steps and prefix caching in mode `align`, which weicj's launcher turns on
/// with NVFP4 KV since v0.3.8 (the release the profile came with).
pub const NVFP4_KV_1X: Route = Route {
    name: "nvfp4kv1x",
    kv_plan: KvPlan::Compact { spare_states: true },
    max_model_len: 1_048_576,
    max_num_batched_tokens: 4096,
    prefix_caching: true,
    paced_prefills: true,
    ..NVFP4_KV
};

/// `qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-nvfp4kv-2x524K-text-image`: as
/// [`NVFP4_KV_1X`] with up to two requests of 524,288 tokens.
pub const NVFP4_KV_2X: Route = Route {
    name: "nvfp4kv2x",
    max_model_len: 524_288,
    max_num_seqs: 2,
    ..NVFP4_KV_1X
};

/// `qwen4-35b-a3b/int4_w4a16/2x16G/tp2/dflash2-fp8kv-1x420K-text-image` on
/// 2 x 2080 Ti with the INT4 W4A16 checkpoint (`compressed-tensors`):
/// fp8 KV, all groups in one pool of the 819 blocks the reference measured
/// (tape run `p3-tape-int4`). The parity reference runs with `GPU_UTIL=0.95`
/// instead of the profile's 0.9685 (`rust/parity/routes.sh`: with 0.9685
/// the first prefill of a few thousand tokens runs out of memory on the
/// 2080 Ti), which sets the block count.
pub const INT4: Route = Route {
    name: "int4",
    family: ModelFamily::Qwen4,
    kv_cache_dtype: KvCacheDtype::Fp8,
    kv_plan: KvPlan::Shared { num_blocks: 819 },
    max_model_len: 420_000,
    max_num_batched_tokens: 4096,
    dcp_size: 1,
    flashinfer_sampler: true,
    max_num_seqs: 1,
    prefix_caching: false,
    paced_prefills: false,
    full_graphs: false,
    broken_graphs: false,
    sm75_tuning: false,
    ngram_rows: NgramRows::File,
};

/// [`INT4`] with prefix caching in mode `align`, as the launcher sets it.
pub const INT4_ALIGN: Route = Route {
    name: "int4align",
    prefix_caching: true,
    ..INT4
};

/// `4xT10/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-1x1M-text-image`, TP4 with DCP2,
/// as the parity reference runs it simulated on two GPUs (route `simtp4` of
/// `rust/parity/routes.sh`, Phase 4, building block 8): two ranks per GPU, the TP
/// group's collectives on the host in rank order. Two ranks per GPU cannot
/// hold the profile's 1,048,576 tokens, so the reference runs with
/// `MAX_MODEL_LEN=262144` and a fixed KV cache of 1 GiB per rank
/// (`--kv-cache-memory-bytes`): 1,073,741,824 // 6,963,200 bytes per block
/// = 154 blocks (server log of `p4-simtp4-ref`: "GPU KV cache size:
/// 320,398 tokens", 154 / 126 blocks per request x 262,144). A test route,
/// not a validated one; the port needs feature `sim-tp` for it.
pub const SIM_TP4: Route = Route {
    name: "simtp4",
    family: ModelFamily::Qwen4,
    kv_cache_dtype: KvCacheDtype::Fp8,
    kv_plan: KvPlan::Shared { num_blocks: 154 },
    max_model_len: 262_144,
    max_num_batched_tokens: 4096,
    dcp_size: 2,
    flashinfer_sampler: true,
    max_num_seqs: 1,
    prefix_caching: false,
    paced_prefills: false,
    full_graphs: false,
    broken_graphs: false,
    sm75_tuning: false,
    ngram_rows: NgramRows::File,
};

/// `qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-4x262K-text-image`: up to
/// four requests at a time with fp8 KV, and prefix caching in mode `align`
/// as the launcher sets it (decision 4 of `PLAN-PHASE5.md`). The reference
/// measured 667 blocks at the profile's `GPU_UTIL=0.95` (server log of the
/// tape run `p5-b2-tape4x`: "GPU KV cache size: 1,304,851 tokens", 667 /
/// 134 blocks per request in mode `align` x 262,144).
pub const FP8_KV_4X: Route = Route {
    name: "fp8kv4x",
    family: ModelFamily::Qwen4,
    kv_cache_dtype: KvCacheDtype::Fp8,
    kv_plan: KvPlan::Shared { num_blocks: 667 },
    max_model_len: 262_144,
    max_num_batched_tokens: 4096,
    dcp_size: 1,
    flashinfer_sampler: true,
    max_num_seqs: 4,
    prefix_caching: true,
    paced_prefills: false,
    full_graphs: false,
    broken_graphs: false,
    sm75_tuning: false,
    ngram_rows: NgramRows::File,
};

/// `qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-3x300K-text-image`: as
/// [`FP8_KV_4X`] with up to three requests of 300,000 tokens. The reference
/// measured 668 blocks (server log of the capture run `c8-multi3`: "GPU KV
/// cache size: 1,318,421 tokens", 668 / 152 blocks per request x 300,000).
pub const FP8_KV_3X: Route = Route {
    name: "fp8kv3x",
    family: ModelFamily::Qwen4,
    kv_cache_dtype: KvCacheDtype::Fp8,
    kv_plan: KvPlan::Shared { num_blocks: 668 },
    max_model_len: 300_000,
    max_num_batched_tokens: 4096,
    dcp_size: 1,
    flashinfer_sampler: true,
    max_num_seqs: 3,
    prefix_caching: true,
    paced_prefills: false,
    full_graphs: false,
    broken_graphs: false,
    sm75_tuning: false,
    ngram_rows: NgramRows::File,
};

/// `qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-2x524K-text-image`: as
/// [`FP8_KV_4X`] with up to two requests of 524,288 tokens. The reference
/// measured 668 blocks (server log of the capture run `c9b-multi2`: "GPU KV
/// cache size: 1,357,458 tokens", 668 / 258 blocks per request x 524,288).
pub const FP8_KV_2X: Route = Route {
    name: "fp8kv2x",
    family: ModelFamily::Qwen4,
    kv_cache_dtype: KvCacheDtype::Fp8,
    kv_plan: KvPlan::Shared { num_blocks: 668 },
    max_model_len: 524_288,
    max_num_batched_tokens: 4096,
    dcp_size: 1,
    flashinfer_sampler: true,
    max_num_seqs: 2,
    prefix_caching: true,
    paced_prefills: false,
    full_graphs: false,
    broken_graphs: false,
    sm75_tuning: false,
    ngram_rows: NgramRows::File,
};

/// `2x2080Ti/muse15-30b/nvfp4_w4a16/dflash2-fp8kv-1x1M-text-image`: Muse
/// Glimmer 1.5 30B with fp8 KV and prefix caching. `docker_runtime.sh` turns
/// the FlashInfer sampler off. Without drafts the reference has 9.5 GiB for
/// the KV cache ("GPU KV cache size: 3,012,101 tokens", 47,900 blocks / 16,675
/// per request x 1,048,576).
pub const MUSE: Route = Route {
    name: "muse",
    family: ModelFamily::Muse,
    kv_cache_dtype: KvCacheDtype::Fp8,
    kv_plan: KvPlan::Shared { num_blocks: 47_900 },
    max_model_len: 1_048_576,
    max_num_batched_tokens: 2048,
    dcp_size: 1,
    flashinfer_sampler: false,
    max_num_seqs: 1,
    prefix_caching: true,
    paced_prefills: true,
    full_graphs: false,
    broken_graphs: false,
    sm75_tuning: false,
    ngram_rows: NgramRows::File,
};

/// `muse15-30b/int4_w4a8/2x22G/tp2/dflash2-fp8kv-1x1M-text-image` of
/// `rust/profiles`: [`MUSE`] with Meta's INT4 weights. Without drafts the
/// reference has 9.71 GiB for the KV cache ("GPU KV cache size: 3,078,002
/// tokens"), and `muse_runtime_options` leaves its FlashInfer sampler on.
pub const MUSE_INT4: Route = Route {
    name: "museint4",
    kv_plan: KvPlan::Shared { num_blocks: 48_948 },
    flashinfer_sampler: true,
    ..MUSE
};

pub const ROUTES: [Route; 13] = [
    FP8_KV,
    NVFP4_KV,
    INT4,
    SIM_TP4,
    FP8_KV_4X,
    FP8_KV_3X,
    FP8_KV_2X,
    FP8_KV_1X,
    INT4_ALIGN,
    NVFP4_KV_1X,
    NVFP4_KV_2X,
    MUSE,
    MUSE_INT4,
];

/// The steps the engine has in flight at once (`max_concurrent_batches` with
/// asynchronous scheduling); a sliding window of the KV cache holds their
/// tokens beside its own.
pub const STEPS_IN_FLIGHT: i64 = 2;

impl Route {
    /// The pace the route's launcher sets, unless the profile has one:
    /// v0.3.5-post8 limits the prefills only of routes with drafts and more
    /// than one request.
    pub fn prefill_pace(&self, drafts: bool, tp_size: usize) -> PrefillPace {
        let token_threshold = match (drafts, self.max_num_seqs, tp_size) {
            _ if self.paced_prefills => return PrefillPace::V0_3_8,
            (false, ..) | (_, 0 | 1, _) => 0,
            (_, _, 0..=3) => 2560,
            _ => 512,
        };
        PrefillPace {
            token_threshold,
            ..PrefillPace::OFF
        }
    }

    /// What the route sets of the KV cache's shape; the routes run without
    /// speculative decoding.
    pub fn kv_settings(&self) -> KvSettings {
        KvSettings {
            max_model_len: self.max_model_len,
            kv_dtype: self.kv_cache_dtype,
            dcp_size: self.dcp_size,
            prefix_caching: self.prefix_caching,
            max_num_seqs: self.max_num_seqs,
            max_in_flight_tokens: STEPS_IN_FLIGHT * self.max_num_batched_tokens,
            spec: None,
        }
    }

    /// The route in `mode`, with a draft model or without. The launcher runs
    /// the modes with graphs without one too, with other graphs and in `fast`
    /// without its tuning, which is not ported.
    pub fn in_mode(self, mode: Mode, drafts: bool) -> Result<Self> {
        if mode != Mode::Safe && !drafts {
            return Err(Error::new(format!(
                "mode {} needs a draft model",
                mode.name()
            )));
        }
        if mode != Mode::Safe && self.dcp_size > 1 {
            return Err(Error::new(format!(
                "route {}: mode {} with decode context parallelism is not ported",
                self.name,
                mode.name()
            )));
        }
        if self.family == ModelFamily::Muse {
            // The launcher runs its three other modes with one command line:
            // full graphs and nothing else.
            return Ok(Self {
                full_graphs: mode != Mode::Safe,
                ..self
            });
        }
        // The launcher runs NVFP4 KV in `fast` only, so no capture of the
        // modes with broken graphs exists and their kernels are not built.
        let broken_graphs = matches!(mode, Mode::Normal | Mode::Aggressive);
        if broken_graphs && self.kv_cache_dtype == KvCacheDtype::Nvfp4 {
            return Err(Error::new(format!(
                "route {}: no kernels for mode {}; with NVFP4 KV the reference runs in fast only",
                self.name,
                mode.name()
            )));
        }
        Ok(Self {
            full_graphs: matches!(mode, Mode::Fast | Mode::Aggressive),
            broken_graphs,
            sm75_tuning: mode == Mode::Fast,
            ..self
        })
    }

    /// Whether the mode has CUDA graphs at all.
    pub const fn has_graphs(&self) -> bool {
        self.full_graphs || self.broken_graphs
    }

    /// The mode [`Route::in_mode`] gave the route.
    pub fn mode(&self) -> Mode {
        match (self.full_graphs, self.broken_graphs) {
            (false, false) => Mode::Safe,
            (true, false) => Mode::Fast,
            (false, true) => Mode::Normal,
            (true, true) => Mode::Aggressive,
        }
    }

    /// The route of a `RUSTPORT_ROUTE` name.
    pub fn named(name: &str) -> Result<Self> {
        ROUTES.into_iter().find(|r| r.name == name).ok_or_else(|| {
            let names: Vec<&str> = ROUTES.iter().map(|r| r.name).collect();
            Error::new(format!(
                "unknown route {name:?}, known: {}",
                names.join(", ")
            ))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routes_are_found_by_their_parity_name() {
        assert_eq!(Route::named("fp8kv").unwrap(), FP8_KV);
        assert_eq!(Route::named("nvfp4kv").unwrap(), NVFP4_KV);
        assert_eq!(Route::named("nvfp4kv1x").unwrap(), NVFP4_KV_1X);
        assert_eq!(Route::named("nvfp4kv2x").unwrap(), NVFP4_KV_2X);
        assert_eq!(Route::named("fp8kv1x").unwrap(), FP8_KV_1X);
        assert_eq!(Route::named("int4align").unwrap(), INT4_ALIGN);
        assert_eq!(Route::named("int4").unwrap(), INT4);
        assert_eq!(Route::named("simtp4").unwrap(), SIM_TP4);
        assert_eq!(Route::named("fp8kv4x").unwrap(), FP8_KV_4X);
        assert_eq!(Route::named("fp8kv3x").unwrap(), FP8_KV_3X);
        assert_eq!(Route::named("fp8kv2x").unwrap(), FP8_KV_2X);
        assert_eq!(Route::named("muse").unwrap(), MUSE);
        assert_eq!(Route::named("museint4").unwrap(), MUSE_INT4);
        assert!(Route::named("fp8").is_err());
    }

    #[test]
    fn modes_set_the_graphs_and_the_tuning() {
        for mode in Mode::ALL {
            assert_eq!(Mode::named(mode.name()).unwrap(), mode);
        }
        assert!(Mode::named("turbo").is_err());
        for route in ROUTES {
            for drafts in [false, true] {
                assert_eq!(route.in_mode(Mode::Safe, drafts).unwrap(), route);
            }
        }
        // (full graphs, broken graphs, tuning)
        for (mode, expected) in [
            (Mode::Fast, (true, false, true)),
            (Mode::Normal, (false, true, false)),
            (Mode::Aggressive, (true, true, false)),
        ] {
            let route = FP8_KV_4X.in_mode(mode, true).unwrap();
            let sets = (route.full_graphs, route.broken_graphs, route.sm75_tuning);
            assert_eq!(sets, expected, "{mode:?}");
            assert_eq!(route.mode(), mode);
            assert_eq!(route.in_mode(Mode::Safe, true).unwrap(), FP8_KV_4X);
            assert!(FP8_KV_4X.in_mode(mode, false).is_err());
            assert!(SIM_TP4.in_mode(mode, true).is_err());
            // The combinations with a recipe: every mode with FP8 KV, `safe`
            // and `fast` with NVFP4 KV.
            assert!(INT4_ALIGN.in_mode(mode, true).is_ok());
            for route in [NVFP4_KV, NVFP4_KV_1X, NVFP4_KV_2X] {
                assert_eq!(route.in_mode(mode, true).is_ok(), mode == Mode::Fast);
            }
            // The reference's launcher starts Muse alike in these modes.
            let muse = MUSE.in_mode(mode, true).unwrap();
            let sets = (muse.full_graphs, muse.broken_graphs, muse.sm75_tuning);
            assert_eq!(sets, (true, false, false), "{mode:?}");
            assert!(MUSE.in_mode(mode, false).is_err());
        }
    }

    #[test]
    fn long_prefills_are_limited_next_to_other_requests() {
        for tp_size in [1, 2, 4] {
            assert_eq!(FP8_KV_1X.prefill_pace(true, tp_size), PrefillPace::OFF);
            assert_eq!(FP8_KV_4X.prefill_pace(false, tp_size), PrefillPace::OFF);
            for route in [MUSE, NVFP4_KV_1X, NVFP4_KV_2X] {
                for drafts in [false, true] {
                    let pace = route.prefill_pace(drafts, tp_size);
                    assert_eq!((pace.token_threshold, pace.schedule_interval), (128, 4));
                }
            }
        }
        for (route, tp_size, threshold) in [
            (FP8_KV_2X, 2, 2560),
            (FP8_KV_4X, 3, 2560),
            (FP8_KV_4X, 4, 512),
        ] {
            let pace = route.prefill_pace(true, tp_size);
            assert_eq!(
                (pace.token_threshold, pace.schedule_interval),
                (threshold, 1)
            );
        }
    }
}
