// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Gated DeltaNet linear attention of one layer (`QwenGatedDeltaNetAttention`
//! in `model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`) as the
//! parity reference runs it on SM75 with FP16 parameters:
//!
//! - `forward_cuda` without the fused spec-decode and fused gated-norm paths
//!   (both need BF16): `in_proj_qkvz`, `in_proj_ba`, the split into
//!   `mixed_qkv`, `z`, `b`, `a`, the core, `RMSNormGated`, `out_proj` with
//!   the all-reduce.
//! - Core of a step with prefills (`_forward_core`, no spec decode,
//!   `gdn_prefill_backend` `flashqla_legacy`): `causal_conv1d_fn` over all
//!   tokens; for the prefill requests `fused_post_conv_prep`,
//!   `gather_initial_states`, the fork's legacy FlashQLA `gdn_forward` (one
//!   prefill) or `gdn_forward_varlen` (in mode `fast` those of its tuned
//!   kernel), `scatter_states`; for the leading decode requests of a mixed
//!   batch `rearrange_mixed_qkv` and
//!   `fused_sigmoid_gating_delta_rule_update`.
//! - Core of a decode-only step (`_forward_core_decode_non_spec`, packed
//!   recurrent decode): `causal_conv1d_update` in place, then
//!   `fused_recurrent_gated_delta_rule_packed_decode`.
//! - Core of a step that verifies drafts (`_forward_core` with
//!   `spec_sequence_masks`): `causal_conv1d_update` over the tokens of each
//!   such request, then `fused_sigmoid_gating_delta_rule_update`, both from
//!   the state after the accepted tokens and with a state per token
//!   (`drafts.rs`). Other requests of the step all run as prefills, one-token
//!   chunks included; both groups' tokens are gathered from the batch and
//!   their outputs put back.
//!
//! The conv and SSM states live in the KV-cache pages (`GdnState`); a step's
//! metadata (`GdnMetadata`) follows `GDNAttentionMetadataBuilder.build`.

use vllm_sys::cubin::KernelArg;
use vllm_sys::dist::TpCommunicator;
use vllm_sys::triton::{TritonArg, TritonOptions};
use vllm_sys::{library, Arg, DType, Device, Error, Result, Tensor};

use crate::config::TextConfig;
use crate::cores::{rows_of_tokens, Core, Cores, GdnCore};
use crate::drafts::{gather_rows, query_starts, rows_of, tokens_of, DraftStep};
use crate::humming::DenseDispatch;
use crate::linear::Linear;
use crate::ops;
use crate::own::{self, OwnKernels};
use crate::pages::Pages;
use crate::runtime::{
    cdiv, grid_dim, load_once, load_sm75_fork, next_power_of_2, LoadOnce, Runtime,
};
use crate::step_buffer::StepSignature;
use crate::weights::{GdnWeights, TpRank, PARAM_DTYPE};

const CAUSAL_CONV1D_FWD: &str =
    "vllm.model_executor.layers.mamba.ops.causal_conv1d._causal_conv1d_fwd_kernel";
const CAUSAL_CONV1D_UPDATE: &str =
    "vllm.model_executor.layers.mamba.ops.causal_conv1d._causal_conv1d_update_kernel";
const GATHER_INITIAL_STATES: &str =
    "vllm.model_executor.layers.mamba.ops.gather_initial_states._gather_initial_states_kernel";
const SCATTER_STATES: &str =
    "vllm.model_executor.layers.mamba.ops.scatter_states._scatter_states_kernel";
const FUSED_POST_CONV: &str =
    "vllm.third_party.flash_linear_attention.ops.fused_gdn_prefill_post_conv._fused_post_conv_kernel";
const PACKED_DECODE: &str = "vllm.third_party.flash_linear_attention.ops.fused_recurrent.\
                             fused_recurrent_gated_delta_rule_packed_decode_kernel";
const FUSED_SIGMOID_GATING: &str = "vllm.third_party.flash_linear_attention.ops.\
                                    fused_sigmoid_gating.fused_sigmoid_gating_delta_rule_update_kernel";
const LAYER_NORM_FWD: &str =
    "vllm.third_party.flash_linear_attention.ops.layernorm_guard.layer_norm_fwd_kernel";

/// The legacy FlashQLA prefill of one request
/// (`chunk_gated_delta_rule_fwd_legacy`) and of several
/// (`chunk_gated_delta_rule_fwd_legacy_varlen`), with the extension that
/// `_load_ext` of `vllm_sm75_flashqla` picks for them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PrefillOps {
    one: &'static str,
    several: &'static str,
}

/// `flash_qla_legacy_gdn`: the kernel with four state columns per half warp.
const FLASHQLA_GDN: PrefillOps = PrefillOps {
    one: "sm75_flashqla::gdn_forward",
    several: "sm75_flashqla::gdn_forward_varlen",
};
/// `qwen4_sm75_gdn`: the one with a single column, for
/// `VLLM_QWEN4_SM75_TUNING=1` (mode `fast`). It computes the same sums in the
/// same order, faster.
const TUNED_GDN: PrefillOps = PrefillOps {
    one: "sm75_fork::gdn_forward",
    several: "sm75_fork::gdn_forward_varlen",
};

/// What an observer of the [`Runtime`] sees when a layer prefilled by the
/// kernel of `fast`.
pub const TUNED_GDN_PREFILL: &str = "gdn.tuned_prefill";

/// `PAD_SLOT_ID` and `NULL_BLOCK_ID` (`v1/attention/backends/utils.py`):
/// padded conv programs and the null block of the block tables.
const PAD_SLOT_ID: i64 = -1;
const NULL_BLOCK_ID: i64 = 0;

/// `current_platform.is_arch_support_pdl()`: SM90 and newer only.
const LAUNCH_PDL: bool = false;

/// `BLOCK_M` of `causal_conv1d_fn`, the only one
/// `compute_causal_conv1d_metadata` prepares.
const CONV_BLOCK_M: i64 = 8;
/// `BLOCK_N` of both conv kernels.
const CONV_BLOCK_N: i64 = 256;
/// `BLOCK_T` of `fused_post_conv_prep`.
const POST_CONV_BLOCK_T: i64 = 16;
/// `L2NORM_EPS` of `fused_post_conv_prep`.
const L2NORM_EPS: f64 = 1e-6;
/// `SOFTPLUS_THRESHOLD` of the post-conv and packed-decode kernels, and
/// `threshold` of `fused_sigmoid_gating_delta_rule_update`.
const SOFTPLUS_THRESHOLD: f64 = 20.0;
/// `beta` of `fused_sigmoid_gating_delta_rule_update` (the softplus beta).
const SOFTPLUS_BETA: f64 = 1.0;
/// `BV` cap of `fused_sigmoid_gating_delta_rule_update`.
const GATING_MAX_BV: i64 = 32;
/// The cap on `BLOCK_SIZE` of `gather_initial_states` and `scatter_states`.
const STATE_COPY_MAX_BLOCK: i64 = 1024;
/// `max_fused_size = 65536 // x.element_size()` of the FLA layer norm.
const LAYER_NORM_MAX_FUSED_BYTES: i64 = 65536;
/// What `gdn_in` and `gdn_out` of `rust/kernels/qwen4.cu` are made for: the
/// width of the convolution and the length of a head's values.
const OWN_CONV_WIDTH: i64 = 4;
const OWN_HEAD_DIM: i64 = 128;
/// Their warps per thread block, the fastest of those tried
/// (`docs/rust-port/FINDINGS-KERNELS.md`).
const GDN_IN_WARPS: u32 = 2;
const GDN_OUT_WARPS: u32 = 4;

fn sizes_of<const N: usize>(x: &Tensor, what: &str) -> Result<[i64; N]> {
    let sizes = x.sizes()?;
    <[i64; N]>::try_from(sizes.as_slice())
        .map_err(|_| Error::new(format!("{what}: expected {N} dimensions, got {sizes:?}")))
}

fn stride(x: &Tensor, dim: usize) -> Result<i64> {
    x.strides()?
        .get(dim)
        .copied()
        .ok_or_else(|| Error::new(format!("tensor has no dimension {dim}")))
}

fn require_dtype(x: &Tensor, dtype: DType, what: &str) -> Result<()> {
    let actual = x.dtype()?;
    if actual != dtype {
        return Err(Error::new(format!(
            "{what}: dtype {actual:?}, expected {dtype:?}"
        )));
    }
    Ok(())
}

/// Loads the fork's legacy FlashQLA library once per process.
fn load_flashqla() -> Result<()> {
    static LOADED: LoadOnce = LoadOnce::new();
    load_once(&LOADED, library::load_sm75_flashqla)
}

/// The sizes of one rank's GDN layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdnDims {
    /// Key heads of this rank (`num_k_heads // tp_size`).
    pub num_k_heads: i64,
    /// Value heads of this rank (`num_v_heads // tp_size`).
    pub num_v_heads: i64,
    pub head_k_dim: i64,
    pub head_v_dim: i64,
    /// Width of the causal conv (`linear_conv_kernel_dim`).
    pub conv_kernel: i64,
    /// Tokens of a step that may be taken back (`num_speculative_tokens`,
    /// 0 without speculative decoding): the conv state keeps them too.
    pub num_spec_tokens: i64,
}

impl GdnDims {
    pub fn new(config: &TextConfig, tp: TpRank) -> Result<Self> {
        let heads = |n: i64| -> Result<i64> {
            let n = usize::try_from(n).map_err(|_| Error::new(format!("{n} heads")))?;
            Ok(tp.shard(n)?.1 as i64)
        };
        let dims = Self {
            num_k_heads: heads(config.linear_num_key_heads)?,
            num_v_heads: heads(config.linear_num_value_heads)?,
            head_k_dim: config.linear_key_head_dim,
            head_v_dim: config.linear_value_head_dim,
            conv_kernel: config.linear_conv_kernel_dim,
            num_spec_tokens: 0,
        };
        if dims.num_k_heads <= 0 || dims.num_v_heads % dims.num_k_heads != 0 {
            return Err(Error::new(format!(
                "GDN heads: {} value heads over {} key heads",
                dims.num_v_heads, dims.num_k_heads
            )));
        }
        // causal_conv1d_fn and causal_conv1d_update support widths 2 to 7.
        if !(2..=7).contains(&dims.conv_kernel) {
            return Err(Error::new(format!(
                "causal conv width {} outside 2..=7",
                dims.conv_kernel
            )));
        }
        Ok(dims)
    }

    /// The sizes with a conv state for `num_spec_tokens` drafts per step.
    pub fn with_spec_tokens(self, num_spec_tokens: i64) -> Self {
        Self {
            num_spec_tokens,
            ..self
        }
    }

    /// q (and k) channels of this rank.
    pub fn key_dim(&self) -> i64 {
        self.num_k_heads * self.head_k_dim
    }

    /// v (and z) channels of this rank.
    pub fn value_dim(&self) -> i64 {
        self.num_v_heads * self.head_v_dim
    }

    /// Channels of `mixed_qkv` and of the conv.
    pub fn conv_dim(&self) -> i64 {
        2 * self.key_dim() + self.value_dim()
    }

    /// Earlier tokens the conv reads (`width - 1`).
    pub fn conv_history_len(&self) -> i64 {
        self.conv_kernel - 1
    }

    /// Tokens the conv state keeps (`width - 1 + num_spec`): the history
    /// of the conv wherever a step with drafts ends.
    pub fn conv_state_len(&self) -> i64 {
        self.conv_history_len() + self.num_spec_tokens
    }

    /// Bytes of one request's conv state (float16
    /// `[conv_state_len, conv_dim]`).
    pub fn conv_state_bytes(&self) -> i64 {
        self.conv_state_len() * self.conv_dim() * 2
    }

    /// Elements of one request's SSM state (`[HV, V, K]`).
    pub fn ssm_state_numel(&self) -> i64 {
        self.num_v_heads * self.head_v_dim * self.head_k_dim
    }

    /// Bytes of one request's SSM state (float32).
    pub fn ssm_state_bytes(&self) -> i64 {
        self.ssm_state_numel() * 4
    }
}

/// The two state tensors of one GDN layer, as `self.kv_cache` holds them.
#[derive(Debug)]
pub struct GdnState {
    /// `kv_cache[0].transpose(-1, -2)` (conv state not dim-first): float16
    /// `[blocks, conv_dim, conv_state_len]` with unit stride along the
    /// channels.
    pub conv: Tensor,
    /// `kv_cache[1]`: float32 `[blocks, HV, V, K]`, each block's state
    /// contiguous.
    pub ssm: Tensor,
}

impl GdnState {
    /// The states of one layer inside its group's KV-cache pages: in every
    /// block the layer's conv state (float16 `[conv_state_len, conv_dim]`)
    /// starts at `offset` bytes and its SSM state follows right after it.
    pub fn in_pages(pages: &Pages<'_>, offset: i64, dims: &GdnDims) -> Result<Self> {
        let len_bytes = dims.conv_state_bytes() + dims.ssm_state_bytes();
        let at = pages.region("GDN state", offset, len_bytes, 4)?;
        let (blocks, page) = (pages.blocks(), pages.page_bytes());
        let (len, dim) = (dims.conv_state_len(), dims.conv_dim());
        let conv = ops::as_strided(
            &pages.elements(PARAM_DTYPE)?,
            &[blocks, len, dim],
            &[page / 2, dim, 1],
            at / 2,
        )?;
        let (hv, v, k) = (dims.num_v_heads, dims.head_v_dim, dims.head_k_dim);
        let ssm = ops::as_strided(
            &pages.elements(DType::F32)?,
            &[blocks, hv, v, k],
            &[page / 4, v * k, k, 1],
            (at + dims.conv_state_bytes()) / 4,
        )?;
        Ok(Self {
            conv: ops::transpose(&conv, -1, -2)?,
            ssm,
        })
    }

    /// `num_cache_lines` of the conv kernels.
    pub fn num_blocks(&self) -> Result<i64> {
        Ok(sizes_of::<3>(&self.conv, "conv state")?[0])
    }
}

/// One request of a forward step as the GDN metadata builder sees it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdnRequest {
    /// Tokens of this step.
    pub query_len: i64,
    /// Tokens already folded into the request's state.
    pub num_computed_tokens: i64,
    /// Whether the request is still in its prompt (`is_prefilling`).
    pub is_prefilling: bool,
}

impl GdnRequest {
    /// `split_decodes_and_prefills(decode_threshold=1,
    /// treat_short_extends_as_decodes=False)` with `is_prefilling` replaced
    /// by "no prior state": more than one token, or a first chunk of one
    /// token.
    fn is_prefill(&self) -> bool {
        let no_prior_state =
            self.query_len > 0 && self.num_computed_tokens <= 0 && self.is_prefilling;
        self.query_len > 1 || no_prior_state
    }
}

/// `split_decodes_and_prefills(decode_threshold=1,
/// treat_short_extends_as_decodes=False)` of the GDN builder over the
/// requests in batch order: the requests before the first prefill
/// ([`GdnRequest::is_prefill`]) are decodes, none if the first request has
/// more than one token.
fn leading_decodes(requests: &[GdnRequest]) -> usize {
    match requests.first() {
        Some(first) if first.query_len <= 1 => requests
            .iter()
            .position(GdnRequest::is_prefill)
            .unwrap_or(requests.len()),
        _ => 0,
    }
}

/// `compute_causal_conv1d_metadata` for `BLOCK_M` 8 over the query lengths:
/// one program per 8-token chunk of each request, `mlist` (`batch_ptr`)
/// the request of each program, `offsetlist` the chunk within it; both
/// padded with `PAD_SLOT_ID` to `max(1024, programs) * 2` entries. Returns
/// (batch_ptr, token_chunk_offset_ptr, programs).
fn conv_programs(query_lens: &[i64]) -> Result<(Vec<i32>, Vec<i32>, i64)> {
    let programs: i64 = query_lens.iter().map(|&l| cdiv(l, CONV_BLOCK_M)).sum();
    let len = usize::try_from(programs.max(1024) * 2)
        .map_err(|_| Error::new("conv program count out of range"))?;
    let pad = PAD_SLOT_ID as i32;
    let mut batch_ptr = vec![pad; len];
    let mut offsets = vec![pad; len];
    let mut program = 0usize;
    for (request, &l) in query_lens.iter().enumerate() {
        let request =
            i32::try_from(request).map_err(|_| Error::new("request index out of range"))?;
        for chunk in 0..cdiv(l, CONV_BLOCK_M) {
            batch_ptr[program] = request;
            offsets[program] =
                i32::try_from(chunk).map_err(|_| Error::new("conv chunk out of range"))?;
            program += 1;
        }
    }
    Ok((batch_ptr, offsets, programs))
}

/// The metadata of the requests that verify no drafts, with prefills among
/// them. "All requests" are these alone.
#[derive(Debug)]
struct PrefillMetadata {
    /// The leading decode requests; each has one token.
    num_decodes: i64,
    /// `non_spec_state_indices_tensor` of all requests.
    state_indices: Tensor,
    /// `non_spec_query_start_loc` of all requests, int32 on the device.
    query_start_loc: Tensor,
    /// `has_initial_state` (`num_computed_tokens > 0`) of all requests, bool
    /// on the device.
    has_initial_state: Tensor,
    /// `batch_ptr` and `token_chunk_offset_ptr` of
    /// `compute_causal_conv1d_metadata` over all requests.
    batch_ptr: Tensor,
    token_chunk_offset_ptr: Tensor,
    /// `nums_dict[BLOCK_M]["tot"]`: programs along the conv grid's x.
    conv_programs: i64,
    /// The prefill requests (from the first prefill on).
    num_prefills: i64,
    /// `prefill_query_start_loc`: `query_start_loc[num_decodes:] -
    /// num_decode_tokens`, a new tensor, with leading decodes; else
    /// `query_start_loc`.
    prefill_query_start_loc: Tensor,
    /// `state_indices[num_decodes:]` and `has_initial_state[num_decodes:]`:
    /// views, whose offset the kernels' specialization sees.
    prefill_state_indices: Tensor,
    prefill_has_initial_state: Tensor,
}

/// The metadata of the requests that verify drafts.
#[derive(Debug)]
struct VerifyMetadata {
    /// `spec_state_indices_tensor`: int32 `[requests, 1 + num_spec]`, the
    /// state slots.
    state_slots: Tensor,
    /// `spec_query_start_loc`: int32 `[requests + 1]`.
    query_start_loc: Tensor,
    /// `num_accepted_tokens`: int32 `[requests]`.
    num_accepted: Tensor,
}

/// The other requests of a step that verifies drafts, and which tokens of
/// the batch belong to which.
#[derive(Debug)]
struct VerifyBeside {
    /// `spec_token_indx` and `non_spec_token_indx`, int64.
    verify_tokens: Tensor,
    prefill_tokens: Tensor,
    prefill: PrefillMetadata,
}

#[derive(Debug)]
enum GdnBatch {
    /// Prefill requests, after leading decodes.
    Prefill(PrefillMetadata),
    /// Decode requests only, with `non_spec_state_indices_tensor`.
    Decode { state_indices: Tensor },
    /// Requests that verify drafts, alone or beside prefills.
    Verify {
        verify: VerifyMetadata,
        beside: Option<VerifyBeside>,
    },
}

impl PrefillMetadata {
    /// The metadata of `requests`, of which the first `num_decodes` decode,
    /// with their state slots `state_indices`.
    fn new(
        requests: &[GdnRequest],
        num_decodes: usize,
        state_indices: Tensor,
        device: Device,
    ) -> Result<Self> {
        let num_reqs = requests.len() as i64;
        let qsl = query_starts(requests.iter().map(|r| r.query_len))?;
        let query_start_loc = Tensor::from_slice_async(&qsl, &[num_reqs + 1], device)?;
        let has_initial: Vec<u8> = requests
            .iter()
            .map(|r| u8::from(r.num_computed_tokens > 0))
            .collect();
        let has_initial_state =
            Tensor::from_bytes_async(&has_initial, &[num_reqs], DType::Bool, device)?;
        let query_lens: Vec<i64> = requests.iter().map(|r| r.query_len).collect();
        let (batch_ptr, offsets, programs) = conv_programs(&query_lens)?;
        let len = batch_ptr.len() as i64;
        let (prefill_query_start_loc, prefill_state_indices, prefill_has_initial_state) =
            if num_decodes > 0 {
                let first = qsl[num_decodes];
                let rebased: Vec<i32> = qsl[num_decodes..].iter().map(|&q| q - first).collect();
                let from = Some(num_decodes as i64);
                (
                    Tensor::from_slice_async(&rebased, &[rebased.len() as i64], device)?,
                    ops::slice(&state_indices, 0, from, None)?,
                    ops::slice(&has_initial_state, 0, from, None)?,
                )
            } else {
                (
                    query_start_loc.shallow_clone()?,
                    state_indices.shallow_clone()?,
                    has_initial_state.shallow_clone()?,
                )
            };
        Ok(Self {
            num_decodes: num_decodes as i64,
            state_indices,
            query_start_loc,
            has_initial_state,
            batch_ptr: Tensor::from_slice_async(&batch_ptr, &[len], device)?,
            token_chunk_offset_ptr: Tensor::from_slice_async(&offsets, &[len], device)?,
            conv_programs: programs,
            num_prefills: num_reqs - num_decodes as i64,
            prefill_query_start_loc,
            prefill_state_indices,
            prefill_has_initial_state,
        })
    }
}

/// `GDNAttentionMetadata` of one step for one KV-cache group.
#[derive(Debug)]
pub struct GdnMetadata {
    num_tokens: i64,
    batch: GdnBatch,
}

fn check_requests(requests: &[GdnRequest]) -> Result<()> {
    if requests.is_empty() {
        return Err(Error::new("GDN step without requests"));
    }
    match requests
        .iter()
        .find(|r| r.query_len <= 0 || r.num_computed_tokens < 0)
    {
        Some(request) => Err(Error::new(format!("invalid GDN request {request:?}"))),
        None => Ok(()),
    }
}

impl GdnMetadata {
    /// The metadata of a step without drafts. `state_indices` is int32
    /// `[requests]`: each request's state slot in this layer's KV-cache
    /// group, the first entry of its block table there; in align mode a view
    /// of the aligned state-index buffer (`mamba_aligned_state_indices`),
    /// whose offset is part of the kernels' specialization.
    pub fn new(requests: &[GdnRequest], state_indices: Tensor, device: Device) -> Result<Self> {
        check_requests(requests)?;
        let num_reqs = requests.len() as i64;
        if state_indices.sizes()? != [num_reqs] || state_indices.dtype()? != DType::I32 {
            return Err(Error::new(format!(
                "GDN state indices {:?} {:?} for {num_reqs} requests",
                state_indices.sizes()?,
                state_indices.dtype()?
            )));
        }
        let num_decodes = leading_decodes(requests);
        let batch = if num_decodes == requests.len() {
            GdnBatch::Decode { state_indices }
        } else {
            GdnBatch::Prefill(PrefillMetadata::new(
                requests,
                num_decodes,
                state_indices,
                device,
            )?)
        };
        Ok(Self {
            num_tokens: requests.iter().map(|r| r.query_len).sum(),
            batch,
        })
    }

    /// The metadata of a step with speculative decoding.
    pub fn with_drafts(
        requests: &[GdnRequest],
        step: &DraftStep<'_>,
        device: Device,
    ) -> Result<Self> {
        check_requests(requests)?;
        step.check("GDN", requests.len())?;
        let verify_rows = rows_of(step.verifies, true);
        if verify_rows.is_empty() {
            return Self::new(requests, step.first_slots()?, device);
        }
        let query_lens: Vec<i64> = requests.iter().map(|r| r.query_len).collect();
        let slots = step.state_slots.sizes()?[1];
        if let Some(&r) = verify_rows.iter().find(|&&r| query_lens[r] > slots) {
            return Err(Error::new(format!(
                "{} tokens to verify with {slots} state slots",
                query_lens[r]
            )));
        }
        let num_tokens = query_lens.iter().sum();
        if verify_rows.len() == requests.len() {
            // Nothing here is a new tensor: a graph of the step finds its
            // metadata where the caller keeps it.
            return Ok(Self {
                num_tokens,
                batch: GdnBatch::Verify {
                    verify: VerifyMetadata {
                        state_slots: step.state_slots.shallow_clone()?,
                        query_start_loc: step.all_starts()?,
                        num_accepted: step.num_accepted.shallow_clone()?,
                    },
                    beside: None,
                },
            });
        }
        let starts = query_starts(verify_rows.iter().map(|&r| query_lens[r]))?;
        let query_start_loc = Tensor::from_slice_async(&starts, &[starts.len() as i64], device)?;
        let other_rows = rows_of(step.verifies, false);
        let others: Vec<GdnRequest> = other_rows.iter().map(|&r| requests[r]).collect();
        // One tensor: the other requests' tokens, then those to verify
        // (argsort of the mask, stable).
        let mut order = tokens_of(&other_rows, &query_lens);
        let split = order.len() as i64;
        order.extend(tokens_of(&verify_rows, &query_lens));
        let order = Tensor::from_slice_async(&order, &[order.len() as i64], device)?;
        let other_slots = gather_rows(&step.first_slots()?, &other_rows, device)?;
        Ok(Self {
            num_tokens,
            batch: GdnBatch::Verify {
                verify: VerifyMetadata {
                    state_slots: gather_rows(step.state_slots, &verify_rows, device)?,
                    query_start_loc,
                    num_accepted: gather_rows(step.num_accepted, &verify_rows, device)?,
                },
                beside: Some(VerifyBeside {
                    verify_tokens: ops::slice(&order, 0, Some(split), None)?,
                    prefill_tokens: ops::slice(&order, 0, None, Some(split))?,
                    // Decodes beside verifying requests run as prefills.
                    prefill: PrefillMetadata::new(&others, 0, other_slots, device)?,
                }),
            },
        })
    }

    pub fn num_tokens(&self) -> i64 {
        self.num_tokens
    }

    /// Adds the metadata to the step's signature. False for a step with a
    /// request that verifies no drafts: no graph runs it.
    pub(crate) fn sign(&self, signature: &mut StepSignature) -> Result<bool> {
        let GdnBatch::Verify {
            verify,
            beside: None,
        } = &self.batch
        else {
            return Ok(false);
        };
        signature.number("GDN tokens", self.num_tokens);
        signature.tensor("GDN state slots", &verify.state_slots)?;
        signature.tensor("GDN query starts", &verify.query_start_loc)?;
        signature.tensor("GDN accepted tokens", &verify.num_accepted)?;
        Ok(true)
    }

    /// Whether the step has prefill requests (the core's prefill path).
    pub fn is_prefill(&self) -> bool {
        matches!(
            self.batch,
            GdnBatch::Prefill(_)
                | GdnBatch::Verify {
                    beside: Some(_),
                    ..
                }
        )
    }

    /// The leading decode requests of the batch, those that verify drafts
    /// aside.
    pub fn num_decodes(&self) -> i64 {
        match &self.batch {
            GdnBatch::Prefill(p) => p.num_decodes,
            GdnBatch::Decode { .. } => self.num_tokens,
            GdnBatch::Verify { .. } => 0,
        }
    }
}

/// `QwenGatedDeltaNetAttention` of one layer on one rank.
#[derive(Debug)]
pub struct GdnLayer<'w> {
    /// Module path in the reference (`language_model.model.layers.0.linear_attn`).
    name: String,
    w: &'w GdnWeights,
    in_proj_qkvz: Linear<'w>,
    out_proj: Linear<'w>,
    dims: GdnDims,
    /// `rms_norm_eps` (`layer_norm_epsilon`).
    eps: f64,
    /// `hidden_act` is SiLU (the conv activation).
    conv_silu: bool,
    /// Activation of the gated norm (`output_gate_type`).
    gate_activation: String,
    /// `head_k_dim ** -0.5`.
    scale: f64,
    /// Whether the forward sums its output over the ranks.
    reduce_results: bool,
    prefill_ops: PrefillOps,
}

impl<'w> GdnLayer<'w> {
    pub fn new(
        name: String,
        config: &TextConfig,
        tp: TpRank,
        w: &'w GdnWeights,
        dense: &'w DenseDispatch,
        rt: &Runtime,
    ) -> Result<Self> {
        load_flashqla()?;
        let dims = GdnDims::new(config, tp)?;
        let conv_silu = match config.hidden_act.as_str() {
            "silu" | "swish" => true,
            _ => {
                return Err(Error::new(format!(
                    "GDN conv activation {} is not SiLU",
                    config.hidden_act
                )))
            }
        };
        // getattr(config, "output_gate_type", "silu"), "swish" read as "silu".
        let gate_activation = match config.output_gate_activation() {
            "swish" | "silu" => "silu",
            "sigmoid" => "sigmoid",
            other => return Err(Error::new(format!("unsupported output_gate_type {other}"))),
        };
        // The route keeps the SSM state in float32 (mamba_ssm_dtype).
        if config.mamba_ssm_dtype.as_deref() != Some("float32") {
            return Err(Error::new(format!(
                "mamba_ssm_dtype {:?}: the route's SSM state is float32",
                config.mamba_ssm_dtype
            )));
        }
        Ok(Self {
            reduce_results: true,
            prefill_ops: FLASHQLA_GDN,
            name,
            w,
            in_proj_qkvz: Linear::new(&w.in_proj_qkvz, Some(dense), rt)?,
            out_proj: Linear::new(&w.out_proj, Some(dense), rt)?,
            dims,
            eps: config.rms_norm_eps,
            conv_silu,
            gate_activation: gate_activation.to_owned(),
            scale: gdn_scale(dims.head_k_dim),
        })
    }

    pub fn dims(&self) -> &GdnDims {
        &self.dims
    }

    fn observe(&self, rt: &Runtime, part: &str, outputs: &[&Tensor]) -> Result<()> {
        if !rt.observing() {
            return Ok(());
        }
        if part.is_empty() {
            rt.observe(&self.name, outputs)
        } else {
            rt.observe(&format!("{}.{part}", self.name), outputs)
        }
    }

    /// `reduce_results=False`: the forward returns this rank's part of the
    /// output and leaves the sum over the ranks to its caller.
    pub(crate) fn leave_partial(&mut self) {
        self.reduce_results = false;
    }

    /// Mode `fast`: prefills by the kernel of `VLLM_QWEN4_SM75_TUNING=1`.
    pub(crate) fn tune_sm75(&mut self) -> Result<()> {
        load_sm75_fork()?;
        self.prefill_ops = TUNED_GDN;
        Ok(())
    }

    /// `forward_cuda(hidden_states)`: `[rows, hidden]` in, the all-reduced
    /// `[rows, hidden]` out, both with the step's tokens first. Updates the
    /// requests' states in `state`.
    pub(crate) fn forward(
        &self,
        rt: &Runtime,
        comm: &TpCommunicator,
        hidden: &Tensor,
        state: &GdnState,
        meta: &GdnMetadata,
        cores: &mut Cores<'_>,
    ) -> Result<Tensor> {
        let partial = self.partial(rt, hidden, state, meta, cores)?;
        let out = if self.reduce_results {
            comm.all_reduce(&partial)?
        } else {
            partial
        };
        self.observe(rt, "out_proj", &[&out])?;
        self.observe(rt, "", &[&out])?;
        Ok(out)
    }

    /// This rank's part of [`Self::forward`]'s output.
    pub fn partial_output(
        &self,
        rt: &Runtime,
        hidden: &Tensor,
        state: &GdnState,
        meta: &GdnMetadata,
    ) -> Result<Tensor> {
        let mut cores = Cores {
            layer: 0,
            recorder: None,
        };
        self.partial(rt, hidden, state, meta, &mut cores)
    }

    fn partial(
        &self,
        rt: &Runtime,
        hidden: &Tensor,
        state: &GdnState,
        meta: &GdnMetadata,
        cores: &mut Cores<'_>,
    ) -> Result<Tensor> {
        let [n, _] = sizes_of::<2>(hidden, "GDN input")?;
        if n < meta.num_tokens {
            return Err(Error::new(format!(
                "GDN input of {n} tokens, metadata of {}",
                meta.num_tokens
            )));
        }
        if let Some((own, verify)) = self.own_kernels(rt, hidden, state, meta, cores)? {
            return self.own_partial(rt, own, hidden, state, verify);
        }
        let d = &self.dims;
        let mixed_qkvz = self.in_proj_qkvz.forward(hidden)?;
        self.observe(rt, "in_proj_qkvz", &[&mixed_qkvz])?;
        let ba = ops::linear(hidden, &self.w.in_proj_ba)?;
        self.observe(rt, "in_proj_ba", &[&ba])?;

        // Not gqa_interleaved_layout: [q, k, v | z] split along the last dim.
        let qkv_z = ops::split_with_sizes(&mixed_qkvz, &[d.conv_dim(), d.value_dim()], -1)?;
        let [mixed_qkv, z] = qkv_z.as_slice() else {
            return Err(Error::new("split of in_proj_qkvz did not give two parts"));
        };
        let z = ops::reshape(z, &[n, -1, d.head_v_dim])?;
        let b_a = ops::chunk(&ba, 2, -1)?;
        let [b, a] = b_a.as_slice() else {
            return Err(Error::new("chunk of in_proj_ba did not give two parts"));
        };

        let core = ops::empty(
            &[n, d.num_v_heads, d.head_v_dim],
            hidden.dtype()?,
            rt.device(),
        )?;
        let inputs = || {
            Ok(GdnCore {
                mixed_qkv: mixed_qkv.shallow_clone()?,
                b: b.shallow_clone()?,
                a: a.shallow_clone()?,
                output: core.shallow_clone()?,
            })
        };
        cores.run(
            || inputs().map(Core::Gdn),
            || self.run_core(rt, &inputs()?, state, meta),
        )?;

        let normed = self.gated_norm(rt, &core, &z)?;
        self.observe(rt, "norm", &[&normed])?;
        self.out_proj.forward(&ops::flatten(&normed, -2, -1)?)
    }

    /// The kernels of this port, if they are in use and can compute this step:
    /// up to [`own::MAX_ROWS`] tokens of requests that all verify drafts, in
    /// one piece with the recurrence.
    fn own_kernels<'a>(
        &self,
        rt: &'a Runtime,
        hidden: &Tensor,
        state: &GdnState,
        meta: &'a GdnMetadata,
        cores: &Cores<'_>,
    ) -> Result<Option<(&'a OwnKernels, &'a VerifyMetadata)>> {
        let (
            Some(own),
            GdnBatch::Verify {
                verify,
                beside: None,
            },
        ) = (rt.qwen4_kernels(), &meta.batch)
        else {
            return Ok(None);
        };
        if !rt.new_kernels().gated_delta_net || cores.recorder.is_some() {
            return Ok(None);
        }
        let (Linear::Half(qkvz), Linear::Half(out)) = (&self.in_proj_qkvz, &self.out_proj) else {
            return Ok(None);
        };
        let d = &self.dims;
        let (rows, dim) = (meta.num_tokens, hidden.sizes()?[1]);
        let (value, conv) = (d.value_dim(), d.conv_dim());
        let fits = (1..=own::MAX_ROWS).contains(&rows)
            && dim % 128 == 0
            && [d.key_dim(), value, 2 * d.num_v_heads]
                .iter()
                .all(|n| n % 16 == 0)
            && d.conv_kernel == OWN_CONV_WIDTH
            && d.head_v_dim == OWN_HEAD_DIM
            && self.conv_silu
            && self.gate_activation == "sigmoid"
            && own::is_plain(hidden, &[rows, dim])?
            && own::is_plain(qkvz, &[conv + value, dim])?
            && own::is_plain(&self.w.in_proj_ba, &[2 * d.num_v_heads, dim])?
            && own::is_plain(&self.conv_weights()?, &[conv, d.conv_kernel])?
            && own::is_plain(&self.w.norm, &[d.head_v_dim])?
            && own::is_plain(out, &[dim, value])?
            && state.conv.dtype()? == DType::F16
            && state.conv.strides()?[1..] == [1, conv];
        Ok(fits.then_some((own, verify)))
    }

    /// [`Self::partial`] for requests that verify drafts: one kernel up to the
    /// recurrence, one after it.
    fn own_partial(
        &self,
        rt: &Runtime,
        own: &OwnKernels,
        hidden: &Tensor,
        state: &GdnState,
        verify: &VerifyMetadata,
    ) -> Result<Tensor> {
        let d = &self.dims;
        let (rows, dim, device) = (hidden.sizes()?[0], hidden.sizes()?[1], rt.device());
        let (key, value, heads) = (d.key_dim(), d.value_dim(), d.num_v_heads);
        let [requests, _] = sizes_of::<2>(&verify.state_slots, "GDN state slots")?;
        let half = |sizes: &[i64]| ops::empty(sizes, DType::F16, device);
        let packed = half(&[rows * d.conv_dim()])?;
        let (z, gates) = (half(&[rows, value])?, half(&[2, rows, heads])?);
        own.launch(
            "gdn_in",
            rows,
            GDN_IN_WARPS,
            (d.conv_dim() + value + 2 * heads) / 16,
            &[
                KernelArg::Tensor(self.w.in_proj_qkvz.half()?),
                KernelArg::Tensor(&self.w.in_proj_ba),
                KernelArg::Tensor(hidden),
                KernelArg::Tensor(&self.conv_weights()?),
                KernelArg::Tensor(&state.conv),
                KernelArg::Tensor(&verify.state_slots),
                KernelArg::Tensor(&verify.query_start_loc),
                KernelArg::Tensor(&verify.num_accepted),
                KernelArg::Tensor(&packed),
                KernelArg::Tensor(&z),
                KernelArg::Tensor(&gates),
                KernelArg::I64(stride(&state.conv, 0)?),
                own::int(stride(&verify.state_slots, 0)?)?,
                own::int(requests)?,
                own::int(dim)?,
                own::int(key)?,
                own::int(value)?,
                own::int(heads)?,
                own::int(rows)?,
            ],
        )?;
        let (q, k, v) = self.packed_qkv(&packed, rows)?;
        let core = self.sigmoid_gating_decode(
            rt,
            &ops::select(&gates, 0, 1)?,
            &ops::select(&gates, 0, 0)?,
            [&q, &k, &v],
            &state.ssm,
            &verify.query_start_loc,
            &verify.state_slots,
            Some(&verify.num_accepted),
            None,
        )?;
        let out = half(&[rows, dim])?;
        own.launch(
            "gdn_out",
            rows,
            GDN_OUT_WARPS,
            dim / 16,
            &[
                KernelArg::Tensor(self.w.out_proj.half()?),
                KernelArg::Tensor(&self.w.norm),
                KernelArg::Tensor(&core),
                KernelArg::Tensor(&z),
                KernelArg::Tensor(&out),
                own::int(heads)?,
                own::int(dim)?,
                own::int(rows)?,
                KernelArg::F32(self.eps as f32),
            ],
        )?;
        Ok(out)
    }

    /// `qwen_gdn_attention_core(mixed_qkv, b, a, core_attn_out)`: the
    /// convolution and the recurrence of the step's tokens.
    pub(crate) fn run_core(
        &self,
        rt: &Runtime,
        core: &GdnCore,
        state: &GdnState,
        meta: &GdnMetadata,
    ) -> Result<()> {
        let rows = |t: &Tensor| rows_of_tokens(t, 0, meta.num_tokens);
        let (mixed_qkv, b, a) = (&rows(&core.mixed_qkv)?, &rows(&core.b)?, &rows(&core.a)?);
        let core = rows(&core.output)?;
        match &meta.batch {
            GdnBatch::Prefill(p) => {
                let out = self.prefill_core(rt, mixed_qkv, b, a, state, p)?;
                ops::copy_(&core, &ops::squeeze_dim(&out, 0)?, false)?;
            }
            GdnBatch::Decode { state_indices } => {
                self.decode_core(rt, mixed_qkv, b, a, &core, state, state_indices)?
            }
            GdnBatch::Verify {
                verify,
                beside: None,
            } => {
                self.verify_core(rt, mixed_qkv, b, a, state, verify, Some(&core))?;
            }
            GdnBatch::Verify {
                verify,
                beside: Some(beside),
            } => {
                // The two groups' states lie in different slots.
                let tokens = &beside.verify_tokens;
                let part = |t: &Tensor| ops::index_select(t, 0, tokens);
                let (qkv, b_part, a_part) = (part(mixed_qkv)?, part(b)?, part(a)?);
                let verified = self.verify_core(rt, &qkv, &b_part, &a_part, state, verify, None)?;
                let tokens = &beside.prefill_tokens;
                let part = |t: &Tensor| ops::index_select(t, 0, tokens);
                let prefilled = self.prefill_core(
                    rt,
                    &part(mixed_qkv)?,
                    &part(b)?,
                    &part(a)?,
                    state,
                    &beside.prefill,
                )?;
                for (tokens, out) in [
                    (&beside.verify_tokens, &verified),
                    (&beside.prefill_tokens, &prefilled),
                ] {
                    ops::index_copy_(&core, 0, tokens, &ops::squeeze_dim(out, 0)?)?;
                }
            }
        }
        Ok(())
    }

    /// `conv1d.weight.view(channels, width)`.
    fn conv_weights(&self) -> Result<Tensor> {
        ops::view(
            &self.w.conv1d,
            &[self.dims.conv_dim(), self.dims.conv_kernel],
        )
    }

    /// `_forward_core` with prefills: the conv over all tokens, then the
    /// leading decode requests through the fused gating recurrence and the
    /// prefill requests through FlashQLA, their outputs concatenated:
    /// `[1, tokens, HV, V]`.
    fn prefill_core(
        &self,
        rt: &Runtime,
        mixed_qkv: &Tensor,
        b: &Tensor,
        a: &Tensor,
        state: &GdnState,
        p: &PrefillMetadata,
    ) -> Result<Tensor> {
        // Each leading decode has one token.
        let decode_tokens = p.num_decodes;
        let conv_out = self.causal_conv1d_fn(rt, mixed_qkv, state, p)?;
        let tail = |t: &Tensor| -> Result<Tensor> {
            if decode_tokens > 0 {
                ops::slice(t, 0, Some(decode_tokens), None)
            } else {
                t.shallow_clone()
            }
        };
        let head = |t: &Tensor| ops::slice(t, 0, None, Some(decode_tokens));
        let [q, k, v, g, beta] =
            self.fused_post_conv_prep(rt, &tail(&conv_out)?, &tail(a)?, &tail(b)?)?;
        let unsqueezed = [&q, &k, &v, &g, &beta].map(|t| ops::unsqueeze(t, 0));
        let [q, k, v, g, beta] = unsqueezed;
        let (q, k, v, g, beta) = (q?, k?, v?, g?, beta?);

        let decode_out = if decode_tokens > 0 {
            let (dq, dk, dv) = self.rearrange_mixed_qkv(&head(&conv_out)?)?;
            Some(self.sigmoid_gating_decode(
                rt,
                &head(a)?,
                &head(b)?,
                [&dq, &dk, &dv],
                &state.ssm,
                &ops::slice(&p.query_start_loc, 0, None, Some(p.num_decodes + 1))?,
                &p.state_indices,
                None,
                None,
            )?)
        } else {
            None
        };

        let initial_state = gather_initial_states(
            rt,
            &state.ssm,
            &p.prefill_state_indices,
            &p.prefill_has_initial_state,
        )?;
        // flashqla_legacy_chunk_gated_delta_rule with
        // use_qk_l2norm_in_kernel=False (the post-conv kernel normalized q
        // and k): the .to(...).contiguous() casts are no-ops on these
        // tensors, which the operator checks.
        for (t, dtype, what) in [
            (&q, PARAM_DTYPE, "q"),
            (&k, PARAM_DTYPE, "k"),
            (&v, PARAM_DTYPE, "v"),
            (&g, DType::F32, "g"),
            (&beta, DType::F32, "beta"),
            (&initial_state, DType::F32, "initial_state"),
        ] {
            require_dtype(t, dtype, what)?;
            if !t.is_contiguous()? {
                return Err(Error::new(format!(
                    "FlashQLA input {what} is not contiguous"
                )));
            }
        }
        let common = [
            Arg::Tensor(&q),
            Arg::Tensor(&k),
            Arg::Tensor(&v),
            Arg::Tensor(&g),
            Arg::Tensor(&beta),
            Arg::Tensor(&initial_state),
            Arg::Double(self.scale),
        ];
        // One prefill (cu_seqlens of two entries): the dense kernel.
        let results = if p.num_prefills == 1 {
            ops::call_tensors(self.prefill_ops.one, "", &common)?
        } else {
            let mut args = common.to_vec();
            args.push(Arg::Tensor(&p.prefill_query_start_loc));
            ops::call_tensors(self.prefill_ops.several, "", &args)?
        };
        let [output, final_state] = results.as_slice() else {
            return Err(Error::new(
                "gdn_forward did not return output and final state",
            ));
        };
        self.observe(rt, "chunk_gated_delta_rule", &[output, final_state])?;
        if rt.observing() && self.prefill_ops == TUNED_GDN {
            rt.observe(TUNED_GDN_PREFILL, &[])?;
        }

        scatter_states(rt, &state.ssm, final_state, &p.prefill_state_indices)?;
        // torch.cat([decode_out, prefill_out], dim=1) with leading decodes
        match &decode_out {
            Some(decode_out) => ops::cat(&[decode_out, output], 1),
            None => output.shallow_clone(),
        }
    }

    /// `_forward_core` for the requests that verify drafts: the conv update
    /// in place on `mixed_qkv` and the fused gating recurrence, both from
    /// the state after the accepted tokens and with a state per token.
    /// Returns `[1, tokens, HV, V]`, in the memory of `output` if there is
    /// one, `[tokens, HV, V]`.
    #[allow(clippy::too_many_arguments)]
    fn verify_core(
        &self,
        rt: &Runtime,
        mixed_qkv: &Tensor,
        b: &Tensor,
        a: &Tensor,
        state: &GdnState,
        v: &VerifyMetadata,
        output: Option<&Tensor>,
    ) -> Result<Tensor> {
        self.causal_conv1d_update_tokens(rt, mixed_qkv, state, v)?;
        let (q, k, value) = self.rearrange_mixed_qkv(mixed_qkv)?;
        self.sigmoid_gating_decode(
            rt,
            a,
            b,
            [&q, &k, &value],
            &state.ssm,
            &v.query_start_loc,
            &v.state_slots,
            Some(&v.num_accepted),
            output,
        )
    }

    /// `rearrange_mixed_qkv` without the fused SM75 split: q, k and v of
    /// `[tokens, conv_dim]` packed into one buffer (`torch.cat` of their
    /// flattened splits) and viewed as `[1, tokens, heads, dim]`.
    fn rearrange_mixed_qkv(&self, mixed_qkv: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
        let d = &self.dims;
        let [tokens, _] = sizes_of::<2>(mixed_qkv, "decode qkv")?;
        let parts =
            ops::split_with_sizes(mixed_qkv, &[d.key_dim(), d.key_dim(), d.value_dim()], -1)?;
        let [q, k, v] = parts.as_slice() else {
            return Err(Error::new("split of mixed_qkv did not give three parts"));
        };
        let flat = [q, k, v].map(|t| ops::reshape(t, &[-1]));
        let [q, k, v] = flat;
        self.packed_qkv(&ops::cat(&[&q?, &k?, &v?], 0)?, tokens)
    }

    /// q, k and v in the buffer that has them one after the other.
    fn packed_qkv(&self, fused: &Tensor, tokens: i64) -> Result<(Tensor, Tensor, Tensor)> {
        let d = &self.dims;
        let (q_size, k_size) = (tokens * d.key_dim(), tokens * d.key_dim());
        let view = |start: i64, end: Option<i64>, head: i64| -> Result<Tensor> {
            ops::view(
                &ops::slice(fused, 0, Some(start), end)?,
                &[1, tokens, -1, head],
            )
        };
        Ok((
            view(0, Some(q_size), d.head_k_dim)?,
            view(q_size, Some(q_size + k_size), d.head_k_dim)?,
            view(q_size + k_size, None, d.head_v_dim)?,
        ))
    }

    /// `fused_sigmoid_gating_delta_rule_update(A_log, a, b, dt_bias, q, k,
    /// v, initial_state=ssm, inplace_final_state=True, cu_seqlens=...,
    /// ssm_state_indices=..., use_qk_l2norm_in_kernel=True)` for the leading
    /// decodes, or with `num_accepted_tokens` for the requests that verify
    /// drafts, `state_indices` then their slots `[requests, 1 + num_spec]`:
    /// returns `o.squeeze(0)`, `[1, tokens, HV, V]`, in the memory of `output`
    /// if there is one.
    #[allow(clippy::too_many_arguments)]
    fn sigmoid_gating_decode(
        &self,
        rt: &Runtime,
        a: &Tensor,
        b: &Tensor,
        [q, k, v]: [&Tensor; 3],
        ssm: &Tensor,
        cu_seqlens: &Tensor,
        state_indices: &Tensor,
        num_accepted: Option<&Tensor>,
        output: Option<&Tensor>,
    ) -> Result<Tensor> {
        let [batch, tokens, h, k_dim] = sizes_of::<4>(k, "gating k")?;
        let [_, _, hv, v_dim] = sizes_of::<4>(v, "gating v")?;
        let n = cu_seqlens.numel()? - 1;
        let bk = next_power_of_2(k_dim);
        let bv = next_power_of_2(v_dim).min(GATING_MAX_BV);
        if cdiv(k_dim, bk) != 1 || batch != 1 {
            return Err(Error::new(format!(
                "sigmoid gating decode of k {:?}: needs NK = 1 and batch 1",
                k.sizes()?
            )));
        }
        // The VLLM_QWEN4_SM75_TUNING branch applies to four key heads, which
        // a rank of two does not have.
        let nv = cdiv(v_dim, bv);
        let (q, k, v) = (
            ops::contiguous(q)?,
            ops::contiguous(k)?,
            ops::contiguous(v)?,
        );
        let (a, b) = (ops::contiguous(a)?, ops::contiguous(b)?);
        // o = q.new_empty(NK, *v.shape), which the caller copies to its output.
        let o = match output {
            Some(output) if output.dtype()? == q.dtype()? && output.is_contiguous()? => {
                ops::view(output, &v.sizes()?)?
            }
            Some(_) => return Err(Error::new("sigmoid gating decode: output")),
            None => ops::new_empty(&q, &v.sizes()?)?,
        };
        let (indices_seq_stride, indices_tok_stride) = match num_accepted {
            Some(_) => (stride(state_indices, 0)?, stride(state_indices, 1)?),
            None => (stride(state_indices, 0)?, 1),
        };
        rt.triton_with(
            FUSED_SIGMOID_GATING,
            [1, grid_dim(nv)?, grid_dim(n * hv)?],
            &[
                TritonArg::Tensor(&self.w.a_log),
                TritonArg::Tensor(&a),
                TritonArg::Tensor(&b),
                TritonArg::Tensor(&self.w.dt_bias),
                TritonArg::Float(SOFTPLUS_BETA),
                TritonArg::Float(SOFTPLUS_THRESHOLD),
                TritonArg::Tensor(&q),
                TritonArg::Tensor(&k),
                TritonArg::Tensor(&v),
                TritonArg::Tensor(&o),
                TritonArg::Tensor(ssm),
                TritonArg::Tensor(ssm),
                TritonArg::Tensor(cu_seqlens),
                TritonArg::Tensor(state_indices),
                num_accepted.map_or(TritonArg::None, TritonArg::Tensor),
                TritonArg::Float(self.scale),
                TritonArg::Int(n),
                TritonArg::Int(tokens),
                TritonArg::Int(batch),
                TritonArg::Int(h),
                TritonArg::Int(hv),
                TritonArg::Int(k_dim),
                TritonArg::Int(v_dim),
                TritonArg::Int(bk),
                TritonArg::Int(bv),
                TritonArg::Int(h * k_dim),
                TritonArg::Int(h * k_dim),
                TritonArg::Int(hv * v_dim),
                TritonArg::Int(hv),
                TritonArg::Int(hv),
                TritonArg::Int(stride(ssm, 0)?),
                TritonArg::Int(stride(ssm, 0)?),
                TritonArg::Int(indices_seq_stride),
                TritonArg::Int(indices_tok_stride),
                // USE_INITIAL_STATE, INPLACE_FINAL_STATE,
                // USE_QK_L2NORM_IN_KERNEL, IS_VARLEN, IS_CONTINUOUS_BATCHING,
                // IS_SPEC_DECODING, IS_KDA
                TritonArg::Bool(true),
                TritonArg::Bool(true),
                TritonArg::Bool(true),
                TritonArg::Bool(true),
                TritonArg::Bool(true),
                TritonArg::Bool(num_accepted.is_some()),
                TritonArg::Bool(false),
            ],
            TritonOptions {
                num_warps: 4,
                num_stages: 3,
            },
        )?;
        Ok(o)
    }

    /// `causal_conv1d_fn(mixed_qkv.T, ...)` with the step's metadata; returns
    /// the conv output transposed back to `[tokens, channels]`.
    fn causal_conv1d_fn(
        &self,
        rt: &Runtime,
        mixed_qkv: &Tensor,
        state: &GdnState,
        p: &PrefillMetadata,
    ) -> Result<Tensor> {
        let d = &self.dims;
        let weight = self.conv_weights()?;
        let x = ops::transpose(mixed_qkv, 0, 1)?;
        // x.to(conv_states.dtype) is a no-op: both are the model dtype.
        require_dtype(&x, PARAM_DTYPE, "conv input")?;
        require_dtype(&state.conv, PARAM_DTYPE, "conv state")?;
        let out = ops::empty_like(&x)?;
        let [dim, _] = sizes_of::<2>(&x, "conv input")?;
        let [num_cache_lines, state_dim, state_len] = sizes_of::<3>(&state.conv, "conv state")?;
        if dim != d.conv_dim() || state_dim != dim || state_len < d.conv_history_len() {
            return Err(Error::new(format!(
                "conv of {dim} channels with a state of [{state_dim}, {state_len}]"
            )));
        }
        rt.triton_with(
            CAUSAL_CONV1D_FWD,
            [
                grid_dim(p.conv_programs)?,
                grid_dim(cdiv(dim, CONV_BLOCK_N))?,
                1,
            ],
            &[
                TritonArg::Tensor(&x),
                TritonArg::Tensor(&weight),
                TritonArg::None,
                TritonArg::Tensor(&state.conv),
                TritonArg::Tensor(&p.state_indices),
                TritonArg::Tensor(&p.has_initial_state),
                TritonArg::Tensor(&p.query_start_loc),
                TritonArg::Tensor(&p.batch_ptr),
                TritonArg::Tensor(&p.token_chunk_offset_ptr),
                TritonArg::Tensor(&out),
                TritonArg::Int(dim),
                TritonArg::Int(num_cache_lines),
                TritonArg::Int(stride(&x, 0)?),
                TritonArg::Int(stride(&x, 1)?),
                TritonArg::Int(stride(&weight, 0)?),
                TritonArg::Int(stride(&weight, 1)?),
                TritonArg::Int(stride(&state.conv, 0)?),
                TritonArg::Int(stride(&state.conv, 1)?),
                TritonArg::Int(stride(&state.conv, 2)?),
                TritonArg::Int(stride(&p.state_indices, 0)?),
                TritonArg::Int(stride(&out, 0)?),
                TritonArg::Int(stride(&out, 1)?),
                TritonArg::Int(PAD_SLOT_ID),
                TritonArg::Int(NULL_BLOCK_ID),
                TritonArg::Bool(false),
                TritonArg::Int(d.conv_kernel),
                TritonArg::Bool(self.conv_silu),
                TritonArg::Bool(true),
                TritonArg::Int(next_power_of_2(d.conv_history_len())),
                TritonArg::Int(CONV_BLOCK_M),
                TritonArg::Int(CONV_BLOCK_N),
                TritonArg::Bool(LAUNCH_PDL),
            ],
            TritonOptions {
                num_stages: 2,
                ..TritonOptions::default()
            },
        )?;
        ops::transpose(&out, 0, 1)
    }

    /// `fused_post_conv_prep(..., apply_l2norm=True, output_g_exp=False)`:
    /// q, k, v split from the conv output with q and k L2-normalized, the
    /// decay `g` and `beta = sigmoid(b)` in float32.
    fn fused_post_conv_prep(
        &self,
        rt: &Runtime,
        conv_out: &Tensor,
        a: &Tensor,
        b: &Tensor,
    ) -> Result<[Tensor; 5]> {
        let d = &self.dims;
        let [l, qkv_dim] = sizes_of::<2>(conv_out, "conv output")?;
        let (h, hv, k_dim, v_dim) = (d.num_k_heads, d.num_v_heads, d.head_k_dim, d.head_v_dim);
        if qkv_dim != 2 * h * k_dim + hv * v_dim {
            return Err(Error::new(format!("post-conv input of {qkv_dim} channels")));
        }
        let dtype = conv_out.dtype()?;
        let device = rt.device();
        let q = ops::empty(&[l, h, k_dim], dtype, device)?;
        let k = ops::empty(&[l, h, k_dim], dtype, device)?;
        let v = ops::empty(&[l, hv, v_dim], dtype, device)?;
        let g = ops::empty(&[l, hv], DType::F32, device)?;
        let beta = ops::empty(&[l, hv], DType::F32, device)?;
        if l == 0 {
            return Ok([q, k, v, g, beta]);
        }
        rt.triton_with(
            FUSED_POST_CONV,
            [grid_dim(cdiv(l, POST_CONV_BLOCK_T))?, grid_dim(h + hv)?, 1],
            &[
                TritonArg::Tensor(conv_out),
                TritonArg::Tensor(a),
                TritonArg::Tensor(b),
                TritonArg::Tensor(&self.w.a_log),
                TritonArg::Tensor(&self.w.dt_bias),
                TritonArg::Tensor(&q),
                TritonArg::Tensor(&k),
                TritonArg::Tensor(&v),
                TritonArg::Tensor(&g),
                TritonArg::Tensor(&beta),
                TritonArg::Int(stride(conv_out, 0)?),
                TritonArg::Int(stride(a, 0)?),
                TritonArg::Int(stride(b, 0)?),
                TritonArg::Int(stride(&q, 0)?),
                TritonArg::Int(stride(&k, 0)?),
                TritonArg::Int(stride(&v, 0)?),
                TritonArg::Int(l),
                TritonArg::Int(h),
                TritonArg::Int(hv),
                TritonArg::Int(k_dim),
                TritonArg::Int(v_dim),
                TritonArg::Bool(true),
                TritonArg::Float(L2NORM_EPS),
                TritonArg::Bool(false),
                TritonArg::Float(SOFTPLUS_THRESHOLD),
                TritonArg::Int(POST_CONV_BLOCK_T),
                TritonArg::Int(next_power_of_2(k_dim)),
                TritonArg::Int(next_power_of_2(v_dim)),
            ],
            TritonOptions {
                num_warps: 4,
                num_stages: 2,
            },
        )?;
        Ok([q, k, v, g, beta])
    }

    /// `_forward_core_decode_non_spec`: the conv update in place on
    /// `mixed_qkv`, then the packed recurrent decode into `core`.
    #[allow(clippy::too_many_arguments)]
    fn decode_core(
        &self,
        rt: &Runtime,
        mixed_qkv: &Tensor,
        b: &Tensor,
        a: &Tensor,
        core: &Tensor,
        state: &GdnState,
        state_indices: &Tensor,
    ) -> Result<()> {
        self.causal_conv1d_update(rt, mixed_qkv, state, state_indices)?;
        let out = ops::unsqueeze(core, 1)?;
        self.packed_decode(rt, mixed_qkv, a, b, &state.ssm, &out, state_indices)
    }

    /// `causal_conv1d_update(x, conv_state, weight, None, activation,
    /// conv_state_indices=...)`: no `out`, so the result overwrites `x`.
    fn causal_conv1d_update(
        &self,
        rt: &Runtime,
        mixed_qkv: &Tensor,
        state: &GdnState,
        indices: &Tensor,
    ) -> Result<()> {
        // query_start_loc is None and x is 2-D: unsqueeze(-1), out = x.
        let x = ops::unsqueeze(mixed_qkv, -1)?;
        let [batch, _, seqlen] = sizes_of::<3>(&x, "conv input")?;
        let strides = [stride(&x, 0)?, stride(&x, 1)?, stride(&x, 2)?];
        self.conv_update_kernel(rt, &x, strides, batch, seqlen, state, indices, None)
    }

    /// `causal_conv1d_update(..., num_accepted_tokens=, query_start_loc=,
    /// max_query_len=1 + num_spec)`: the tokens of each request, from its
    /// conv history after the accepted tokens; overwrites `mixed_qkv`.
    fn causal_conv1d_update_tokens(
        &self,
        rt: &Runtime,
        mixed_qkv: &Tensor,
        state: &GdnState,
        v: &VerifyMetadata,
    ) -> Result<()> {
        let [batch, max_query_len] = sizes_of::<2>(&v.state_slots, "GDN state slots")?;
        // x is [tokens, dim]: stride_x_token, stride_x_dim = x.stride().
        let strides = [0, stride(mixed_qkv, 1)?, stride(mixed_qkv, 0)?];
        self.conv_update_kernel(
            rt,
            mixed_qkv,
            strides,
            batch,
            max_query_len,
            state,
            &ops::select(&v.state_slots, 1, 0)?,
            Some(v),
        )
    }

    /// `_causal_conv1d_update_kernel` in place on `x`, whose strides along
    /// sequences, channels and tokens are `strides`.
    #[allow(clippy::too_many_arguments)]
    fn conv_update_kernel(
        &self,
        rt: &Runtime,
        x: &Tensor,
        [stride_seq, stride_dim, stride_token]: [i64; 3],
        batch: i64,
        seqlen: i64,
        state: &GdnState,
        indices: &Tensor,
        verify: Option<&VerifyMetadata>,
    ) -> Result<()> {
        let d = &self.dims;
        let weight = self.conv_weights()?;
        require_dtype(x, PARAM_DTYPE, "conv input")?;
        require_dtype(&state.conv, PARAM_DTYPE, "conv state")?;
        let dim = x.sizes()?.get(1).copied().unwrap_or(0);
        let [num_cache_lines, state_dim, state_cols] = sizes_of::<3>(&state.conv, "conv state")?;
        // The rows of the state the kernel uses: the history and, with
        // drafts, one more per token after the first.
        let state_len = match verify {
            Some(_) => d.conv_history_len() + (seqlen - 1),
            None => d.conv_history_len(),
        };
        if dim != d.conv_dim() || state_dim != dim || state_cols < state_len {
            return Err(Error::new(format!(
                "conv update of {dim} channels and {seqlen} tokens with a state of \
                 [{state_dim}, {state_cols}]"
            )));
        }
        rt.triton(
            CAUSAL_CONV1D_UPDATE,
            [grid_dim(batch)?, grid_dim(cdiv(dim, CONV_BLOCK_N))?, 1],
            &[
                TritonArg::Tensor(x),
                TritonArg::Tensor(&weight),
                TritonArg::None,
                TritonArg::Tensor(&state.conv),
                TritonArg::Tensor(indices),
                verify.map_or(TritonArg::None, |v| TritonArg::Tensor(&v.num_accepted)),
                verify.map_or(TritonArg::None, |v| TritonArg::Tensor(&v.query_start_loc)),
                TritonArg::Tensor(x),
                TritonArg::Int(batch),
                TritonArg::Int(dim),
                TritonArg::Int(seqlen),
                TritonArg::Int(state_len),
                TritonArg::Int(num_cache_lines),
                TritonArg::Int(stride_seq),
                TritonArg::Int(stride_dim),
                TritonArg::Int(stride_token),
                TritonArg::Int(stride(&weight, 0)?),
                TritonArg::Int(stride(&weight, 1)?),
                TritonArg::Int(stride(&state.conv, 0)?),
                TritonArg::Int(stride(&state.conv, 1)?),
                TritonArg::Int(stride(&state.conv, 2)?),
                TritonArg::Int(stride(indices, 0)?),
                TritonArg::Int(stride_seq),
                TritonArg::Int(stride_dim),
                TritonArg::Int(stride_token),
                TritonArg::Int(NULL_BLOCK_ID),
                // HAS_BIAS, KERNEL_WIDTH, SILU_ACTIVATION, IS_VARLEN,
                // IS_SPEC_DECODING, NP2_STATELEN, HAS_NULL_BLOCK
                TritonArg::Bool(false),
                TritonArg::Int(d.conv_kernel),
                TritonArg::Bool(self.conv_silu),
                TritonArg::Bool(verify.is_some()),
                TritonArg::Bool(verify.is_some()),
                TritonArg::Int(next_power_of_2(state_len)),
                TritonArg::Bool(true),
                TritonArg::Int(CONV_BLOCK_N),
                TritonArg::Bool(LAUNCH_PDL),
            ],
        )
    }

    /// `fused_recurrent_gated_delta_rule_packed_decode(...,
    /// use_qk_l2norm_in_kernel=True)` with `initial_state` as both `h0` and
    /// `ht`.
    #[allow(clippy::too_many_arguments)]
    fn packed_decode(
        &self,
        rt: &Runtime,
        mixed_qkv: &Tensor,
        a: &Tensor,
        b: &Tensor,
        ssm: &Tensor,
        out: &Tensor,
        indices: &Tensor,
    ) -> Result<()> {
        let [batch, _] = sizes_of::<2>(mixed_qkv, "decode input")?;
        let [_, hv, v_dim, k_dim] = sizes_of::<4>(ssm, "SSM state")?;
        if out.sizes()? != [batch, 1, hv, v_dim] || !out.is_contiguous()? {
            return Err(Error::new(
                "packed decode output must be a contiguous [B, 1, HV, V]",
            ));
        }
        let bk = next_power_of_2(k_dim);
        if cdiv(k_dim, bk) != 1 {
            return Err(Error::new(format!(
                "packed decode needs NK = 1, K = {k_dim}"
            )));
        }
        // The BV overrides of the wrapper apply to SM100 and SM90 only.
        let bv = next_power_of_2(v_dim).min(32);
        let split_batch_head_grid = batch * hv > 65535;
        let nv = cdiv(v_dim, bv);
        let grid = if split_batch_head_grid {
            [grid_dim(nv)?, grid_dim(hv)?, grid_dim(batch)?]
        } else {
            [grid_dim(nv)?, grid_dim(batch * hv)?, 1]
        };
        rt.triton_with(
            PACKED_DECODE,
            grid,
            &[
                TritonArg::Tensor(mixed_qkv),
                TritonArg::Tensor(a),
                TritonArg::Tensor(b),
                TritonArg::Tensor(&self.w.a_log),
                TritonArg::Tensor(&self.w.dt_bias),
                TritonArg::Tensor(out),
                TritonArg::Tensor(ssm),
                TritonArg::Tensor(ssm),
                TritonArg::Tensor(indices),
                TritonArg::Float(self.scale),
                TritonArg::Int(stride(mixed_qkv, 0)?),
                TritonArg::Int(stride(a, 0)?),
                TritonArg::Int(stride(b, 0)?),
                TritonArg::Int(stride(ssm, 0)?),
                TritonArg::Int(stride(ssm, 0)?),
                TritonArg::Int(stride(indices, 0)?),
                TritonArg::Int(self.dims.num_k_heads),
                TritonArg::Int(hv),
                TritonArg::Int(k_dim),
                TritonArg::Int(v_dim),
                TritonArg::Int(bk),
                TritonArg::Int(bv),
                TritonArg::Float(SOFTPLUS_THRESHOLD),
                TritonArg::Bool(true),
                TritonArg::Bool(split_batch_head_grid),
            ],
            TritonOptions {
                num_warps: 1,
                num_stages: 3,
            },
        )
    }

    /// `RMSNormGated(head_v_dim, group_size=None, norm_before_gate=True)`
    /// through `fla_rms_norm_gated` -> `rmsnorm_fn` (`input_guard` makes the
    /// inputs contiguous) -> `layer_norm_fwd`.
    fn gated_norm(&self, rt: &Runtime, x: &Tensor, z: &Tensor) -> Result<Tensor> {
        let x = ops::contiguous(x)?;
        let z = ops::contiguous(z)?;
        let weight = ops::contiguous(&self.w.norm)?;
        let shape = x.sizes()?;
        let n = *shape
            .last()
            .ok_or_else(|| Error::new("gated norm of a 0-d tensor"))?;
        let x2 = ops::reshape(&x, &[-1, n])?;
        let z2 = ops::reshape(&z, &[-1, n])?;
        if z2.sizes()? != x2.sizes()? {
            return Err(Error::new("gated norm: z and x differ in shape"));
        }
        let [m, _] = sizes_of::<2>(&x2, "gated norm input")?;
        let out = ops::empty_like(&x2)?;
        let rstd = ops::empty(&[m], DType::F32, rt.device())?;
        let element_size = i64::try_from(x2.dtype()?.size_in_bytes())
            .map_err(|_| Error::new("element size out of range"))?;
        let block_n = (LAYER_NORM_MAX_FUSED_BYTES / element_size).min(next_power_of_2(n));
        if n > block_n {
            return Err(Error::new(
                "This layer norm doesn't support feature dim >= 64KB.",
            ));
        }
        let rows_per_block = layer_norm_rows_per_block(m, rt.num_compute_units());
        rt.triton_with(
            LAYER_NORM_FWD,
            [grid_dim(cdiv(m, rows_per_block))?, 1, 1],
            &[
                TritonArg::Tensor(&x2),
                TritonArg::Tensor(&out),
                TritonArg::Tensor(&weight),
                TritonArg::None,
                TritonArg::Tensor(&z2),
                TritonArg::None,
                TritonArg::Tensor(&rstd),
                TritonArg::Int(stride(&x2, 0)?),
                TritonArg::Int(stride(&out, 0)?),
                TritonArg::Int(stride(&z2, 0)?),
                TritonArg::Int(m),
                TritonArg::Int(n),
                TritonArg::Float(self.eps),
                TritonArg::Int(block_n),
                TritonArg::Int(rows_per_block),
                TritonArg::Bool(false),
                TritonArg::Bool(true),
                TritonArg::Bool(true),
                TritonArg::Bool(true),
                TritonArg::Str(&self.gate_activation),
            ],
            TritonOptions {
                num_warps: u32::try_from((block_n / 256).clamp(1, 8))
                    .map_err(|_| Error::new("warp count out of range"))?,
                ..TritonOptions::default()
            },
        )?;
        ops::reshape(&out, &shape)
    }
}

/// `head_k_dim ** -0.5` as Python computes it (C `pow`), the `scale` of
/// both GDN kernels.
pub fn gdn_scale(head_k_dim: i64) -> f64 {
    (head_k_dim as f64).powf(-0.5)
}

/// `calc_rows_per_block(M, device)` of the FLA layer norm.
pub fn layer_norm_rows_per_block(m: i64, sm_count: i64) -> i64 {
    next_power_of_2(cdiv(m, 2 * sm_count)).min(4)
}

/// `gather_initial_states(state, indices, has_initial_state)`: each request's
/// state row, zeros where it has none.
fn gather_initial_states(
    rt: &Runtime,
    state: &Tensor,
    indices: &Tensor,
    has_initial_state: &Tensor,
) -> Result<Tensor> {
    let sizes = state.sizes()?;
    let row_size = state_row_size(state)?;
    let [rows] = sizes_of::<1>(indices, "state indices")?;
    let mut out_sizes = sizes.clone();
    out_sizes[0] = rows;
    let output = ops::empty(&out_sizes, state.dtype()?, rt.device())?;
    let block = next_power_of_2(row_size).min(STATE_COPY_MAX_BLOCK);
    rt.triton_with(
        GATHER_INITIAL_STATES,
        [grid_dim(cdiv(row_size, block))?, grid_dim(rows)?, 1],
        &[
            TritonArg::Tensor(state),
            TritonArg::Tensor(indices),
            TritonArg::Tensor(has_initial_state),
            TritonArg::Tensor(&output),
            TritonArg::Int(stride(state, 0)?),
            TritonArg::Int(stride(indices, 0)?),
            TritonArg::Int(stride(has_initial_state, 0)?),
            TritonArg::Int(row_size),
            TritonArg::Int(block),
            TritonArg::Bool(LAUNCH_PDL),
        ],
        TritonOptions {
            num_warps: 8,
            ..TritonOptions::default()
        },
    )?;
    Ok(output)
}

/// `scatter_states(state, src, indices)`: `state[indices] = src`.
fn scatter_states(rt: &Runtime, state: &Tensor, src: &Tensor, indices: &Tensor) -> Result<()> {
    let row_size = state_row_size(state)?;
    if src.sizes()?[1..] != state.sizes()?[1..] || state_row_size(src)? != row_size {
        return Err(Error::new(
            "scatter_states: source rows differ from the state rows",
        ));
    }
    let [rows] = sizes_of::<1>(indices, "state indices")?;
    let block = next_power_of_2(row_size).min(STATE_COPY_MAX_BLOCK);
    rt.triton_with(
        SCATTER_STATES,
        [grid_dim(cdiv(row_size, block))?, grid_dim(rows)?, 1],
        &[
            TritonArg::Tensor(state),
            TritonArg::Tensor(src),
            TritonArg::Tensor(indices),
            TritonArg::Int(stride(state, 0)?),
            TritonArg::Int(stride(src, 0)?),
            TritonArg::Int(stride(indices, 0)?),
            TritonArg::Int(row_size),
            TritonArg::Int(block),
            TritonArg::Bool(LAUNCH_PDL),
        ],
        TritonOptions {
            num_warps: 8,
            ..TritonOptions::default()
        },
    )
}

/// `state[0].numel()`, requiring `state[0]` to be contiguous as both state
/// copies assert.
fn state_row_size(state: &Tensor) -> Result<i64> {
    let row = ops::select(state, 0, 0)?;
    if !row.is_contiguous()? {
        return Err(Error::new("a state row is not contiguous"));
    }
    row.numel()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scale_is_the_reference_float() {
        // The tape records scale=0.08838834764831845 for head_k_dim 128.
        assert_eq!(gdn_scale(128), 0.088_388_347_648_318_45);
    }

    #[test]
    fn layer_norm_rows_follow_the_tape() {
        // 2080 Ti: 68 SMs. Prefill of 28 tokens x 16 heads: 448 rows, 4 per
        // block (grid 112); decode: 16 rows, 1 per block (grid 16).
        assert_eq!(layer_norm_rows_per_block(448, 68), 4);
        assert_eq!(layer_norm_rows_per_block(16, 68), 1);
        assert_eq!(layer_norm_rows_per_block(1 << 20, 68), 4);
    }

    #[test]
    fn prefill_and_decode_split_like_the_builder() {
        let r = |query_len, num_computed_tokens, is_prefilling| GdnRequest {
            query_len,
            num_computed_tokens,
            is_prefilling,
        };
        assert!(r(28, 0, true).is_prefill());
        assert!(r(4096, 4096, true).is_prefill());
        assert!(r(1, 0, true).is_prefill());
        assert!(!r(1, 28, false).is_prefill());
        // The last prompt chunk of one token, with state: a decode.
        assert!(!r(1, 4096, true).is_prefill());
    }

    #[test]
    fn leading_decodes_follow_the_split() {
        let r = |query_len, num_computed_tokens, is_prefilling| GdnRequest {
            query_len,
            num_computed_tokens,
            is_prefilling,
        };
        // multi-short step 2: one decode, two prompts.
        assert_eq!(
            leading_decodes(&[r(1, 34, false), r(28, 0, true), r(35, 0, true)]),
            1
        );
        // step 6: three decodes, one prompt.
        let step6 = [
            r(1, 40, false),
            r(1, 33, false),
            r(1, 39, false),
            r(47, 0, true),
        ];
        assert_eq!(leading_decodes(&step6), 3);
        assert_eq!(leading_decodes(&step6[..3]), 3);
        // A first request of more than one token: no decodes.
        assert_eq!(leading_decodes(&[r(28, 0, true), r(1, 34, false)]), 0);
        // A whole one-token prompt is a prefill.
        assert_eq!(leading_decodes(&[r(1, 34, false), r(1, 0, true)]), 1);
    }

    #[test]
    fn conv_programs_follow_the_tape() {
        // multi-short step 2: query lengths 1, 28, 35.
        let (batch, offsets, programs) = conv_programs(&[1, 28, 35]).unwrap();
        assert_eq!(programs, 10);
        assert_eq!(batch.len(), 2048);
        assert_eq!(&batch[..11], &[0, 1, 1, 1, 1, 2, 2, 2, 2, 2, -1]);
        assert_eq!(&offsets[..11], &[0, 0, 1, 2, 3, 0, 1, 2, 3, 4, -1]);
    }
}
