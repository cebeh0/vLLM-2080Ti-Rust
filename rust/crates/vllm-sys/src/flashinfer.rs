// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! FlashInfer 0.7.3 modules of the reference route, built ahead of time.
//!
//! In the reference, FlashInfer JIT-compiles these modules on first use into
//! `<cache>/flashinfer/0.7.3/75/cached_ops/<module>/<module>.so`; the reference
//! run maps `norm`, `sampling`, `topk` and `pcie_ipc_comm` (`trtllm_utils` is
//! built but not loaded). `cpp/CMakeLists.txt` compiles the same sources of
//! the image with the flags of those `build.ninja` files; the machine code is
//! compared in `tests/flashinfer_ops.rs`.
//!
//! What the route calls (Phase-0 traces, worker processes):
//! - `norm.gemma_rmsnorm`: QSA indexer (`qwen4_exp/nvidia/qsa_indexer.py`);
//! - `topk.radix_topk`: `flashinfer.top_k(sorted=True, deterministic=True)` in
//!   vLLM's logits processor, captured in the decode CUDA graphs;
//! - `sampling.*`: vLLM's FlashInfer sampler (top-k/top-p), warmed up at start;
//! - `pcie_ipc_comm.*`: the TP2 all-reduce (`flashinfer.comm.pcie_ipc_ar`);
//! - `batch_prefill_fp8.*`, `batch_prefill_fp8_window.*`: the attention of Muse
//!   Glimmer with FP8 KV, prefill and decode, over the whole context and with
//!   the sliding window (reference v0.3.8, vLLM's FlashInfer backend). Both
//!   carry the fork's change to the scheduler,
//!   `docker/sm75/patches/muse/flashinfer-fp8-verify-tile-q.patch`.
//!
//! Each module function takes the arguments of its C++ binding in
//! `flashinfer/data/csrc/flashinfer_*_binding.cu`; the Python wrappers around
//! them (buffer caching, RNG offsets) are ported with their callers.

use std::path::{Path, PathBuf};

use crate::error::{Error, Result};
use crate::library::{built_library, sha256_file};
use crate::tvm::TvmModule;

/// One FlashInfer module built by this crate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FlashInferModule {
    Norm,
    Sampling,
    Topk,
    PcieIpcComm,
    /// Attention over paged FP8 KV, FP16 query, 128-dim heads.
    BatchPrefillFp8,
    /// The same with a sliding window (`use_swa`).
    BatchPrefillFp8Window,
}

impl FlashInferModule {
    pub const ALL: [Self; 6] = [
        Self::Norm,
        Self::Sampling,
        Self::Topk,
        Self::PcieIpcComm,
        Self::BatchPrefillFp8,
        Self::BatchPrefillFp8Window,
    ];

    /// Module name, as in FlashInfer's `cached_ops/<name>/<name>.so`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Norm => "norm",
            Self::Sampling => "sampling",
            Self::Topk => "topk",
            Self::PcieIpcComm => "pcie_ipc_comm",
            Self::BatchPrefillFp8 => concat!(
                "batch_prefill_with_kv_cache_dtype_q_f16_dtype_kv_e4m3_dtype_o_f16_",
                "dtype_idx_i32_head_dim_qk_128_head_dim_vo_128_posenc_0_use_swa_False_",
                "use_logits_cap_False_f16qk_False_kv_stride_equal"
            ),
            Self::BatchPrefillFp8Window => concat!(
                "batch_prefill_with_kv_cache_dtype_q_f16_dtype_kv_e4m3_dtype_o_f16_",
                "dtype_idx_i32_head_dim_qk_128_head_dim_vo_128_posenc_0_use_swa_True_",
                "use_logits_cap_False_f16qk_False_kv_stride_equal"
            ),
        }
    }

    /// Path of the library built by `build.rs`, or of its copy in
    /// [`crate::library::LIBRARIES_VARIABLE`].
    pub fn library(self) -> PathBuf {
        built_library(match self {
            Self::Norm => env!("VLLM_FLASHINFER_NORM_LIBRARY"),
            Self::Sampling => env!("VLLM_FLASHINFER_SAMPLING_LIBRARY"),
            Self::Topk => env!("VLLM_FLASHINFER_TOPK_LIBRARY"),
            Self::PcieIpcComm => env!("VLLM_FLASHINFER_PCIE_IPC_COMM_LIBRARY"),
            Self::BatchPrefillFp8 => env!("VLLM_FLASHINFER_BATCH_PREFILL_FP8_LIBRARY"),
            Self::BatchPrefillFp8Window => {
                env!("VLLM_FLASHINFER_BATCH_PREFILL_FP8_WINDOW_LIBRARY")
            }
        })
    }

    /// SHA-256 of [`Self::library`], taken when it was built.
    pub fn sha256(self) -> &'static str {
        match self {
            Self::Norm => env!("VLLM_FLASHINFER_NORM_SHA256"),
            Self::Sampling => env!("VLLM_FLASHINFER_SAMPLING_SHA256"),
            Self::Topk => env!("VLLM_FLASHINFER_TOPK_SHA256"),
            Self::PcieIpcComm => env!("VLLM_FLASHINFER_PCIE_IPC_COMM_SHA256"),
            Self::BatchPrefillFp8 => env!("VLLM_FLASHINFER_BATCH_PREFILL_FP8_SHA256"),
            Self::BatchPrefillFp8Window => {
                env!("VLLM_FLASHINFER_BATCH_PREFILL_FP8_WINDOW_SHA256")
            }
        }
    }

    /// Where the reference keeps the JIT build of this module, below a
    /// FlashInfer cache directory (`.../flashinfer/0.7.3/75/cached_ops`).
    pub fn reference_library(self, cached_ops: &Path) -> PathBuf {
        cached_ops
            .join(self.name())
            .join(format!("{}.so", self.name()))
    }
}

/// Loads `module` after checking its SHA-256 against the build.
pub fn load(module: FlashInferModule) -> Result<TvmModule> {
    let path = module.library();
    let actual = sha256_file(&path)?;
    if actual != module.sha256() {
        return Err(Error::new(format!(
            "{}: SHA-256 {actual} differs from the build's {}",
            path.display(),
            module.sha256()
        )));
    }
    TvmModule::load(&path)
}

/// `enable_pdl` for FlashInfer kernels on SM75. FlashInfer's Python wrappers
/// pass `device_support_pdl(device)`, which needs compute capability 9.0 or
/// newer; programmatic dependent launch does not exist on Turing.
pub const SM75_ENABLE_PDL: bool = false;
