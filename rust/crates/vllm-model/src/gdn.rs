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
//! - Prefill core (`_forward_core`, no spec decode, `gdn_prefill_backend`
//!   `flashqla_legacy`): `causal_conv1d_fn`, `fused_post_conv_prep`,
//!   `gather_initial_states`, the fork's legacy FlashQLA `gdn_forward`,
//!   `scatter_states`.
//! - Decode core (`_forward_core_decode_non_spec`, packed recurrent decode):
//!   `causal_conv1d_update` in place, then
//!   `fused_recurrent_gated_delta_rule_packed_decode`.
//!
//! The conv and SSM states live in the KV-cache pages (`GdnState`); a step's
//! metadata (`GdnMetadata`) follows `GDNAttentionMetadataBuilder.build` for
//! the batches the parity route forms: one request per step.

use std::sync::OnceLock;

use vllm_sys::dist::TpCommunicator;
use vllm_sys::triton::{TritonArg, TritonOptions};
use vllm_sys::{library, Arg, DType, Device, Error, Result, Tensor};

use crate::config::TextConfig;
use crate::ops;
use crate::runtime::{cdiv, grid_dim, next_power_of_2, Runtime};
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
const LAYER_NORM_FWD: &str =
    "vllm.third_party.flash_linear_attention.ops.layernorm_guard.layer_norm_fwd_kernel";

/// The legacy FlashQLA prefill (`flash_qla_legacy_gdn.gdn_forward`).
const FLASHQLA_GDN_FORWARD: &str = "sm75_flashqla::gdn_forward";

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
/// `SOFTPLUS_THRESHOLD` of the post-conv and packed-decode kernels.
const SOFTPLUS_THRESHOLD: f64 = 20.0;
/// The cap on `BLOCK_SIZE` of `gather_initial_states` and `scatter_states`.
const STATE_COPY_MAX_BLOCK: i64 = 1024;
/// `max_fused_size = 65536 // x.element_size()` of the FLA layer norm.
const LAYER_NORM_MAX_FUSED_BYTES: i64 = 65536;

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
    static LOADED: OnceLock<std::result::Result<(), String>> = OnceLock::new();
    LOADED
        .get_or_init(|| {
            library::load_sm75_flashqla()
                .map(drop)
                .map_err(|e| e.message().to_owned())
        })
        .clone()
        .map_err(Error::new)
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

    /// Tokens the conv state keeps (`width - 1`).
    pub fn conv_state_len(&self) -> i64 {
        self.conv_kernel - 1
    }

    /// Bytes of one request's conv state (float16 `[width - 1, conv_dim]`).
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
    /// `[blocks, conv_dim, width - 1]` with unit stride along the channels.
    pub conv: Tensor,
    /// `kv_cache[1]`: float32 `[blocks, HV, V, K]`, each block's state
    /// contiguous.
    pub ssm: Tensor,
}

impl GdnState {
    /// The states of one layer inside KV-cache pages: `pages` is the raw
    /// uint8 cache of `num_blocks * page_bytes` bytes; in every page the
    /// layer's conv state (float16 `[width - 1, conv_dim]`) starts at
    /// `offset` bytes and its SSM state follows right after it.
    pub fn in_pages(pages: &Tensor, page_bytes: i64, offset: i64, dims: &GdnDims) -> Result<Self> {
        require_dtype(pages, DType::U8, "KV-cache pages")?;
        let [bytes] = sizes_of::<1>(pages, "KV-cache pages")?;
        if page_bytes <= 0 || bytes % page_bytes != 0 || page_bytes % 4 != 0 {
            return Err(Error::new(format!(
                "{bytes} cache bytes in pages of {page_bytes}"
            )));
        }
        let end = offset + dims.conv_state_bytes() + dims.ssm_state_bytes();
        if offset < 0 || offset % 4 != 0 || end > page_bytes {
            return Err(Error::new(format!(
                "GDN state [{offset}, {end}) outside a page of {page_bytes} bytes"
            )));
        }
        let blocks = bytes / page_bytes;
        let (len, dim) = (dims.conv_state_len(), dims.conv_dim());
        let conv = ops::as_strided(
            &ops::view_dtype(pages, PARAM_DTYPE)?,
            &[blocks, len, dim],
            &[page_bytes / 2, dim, 1],
            offset / 2,
        )?;
        let (hv, v, k) = (dims.num_v_heads, dims.head_v_dim, dims.head_k_dim);
        let ssm = ops::as_strided(
            &ops::view_dtype(pages, DType::F32)?,
            &[blocks, hv, v, k],
            &[page_bytes / 4, v * k, k, 1],
            (offset + dims.conv_state_bytes()) / 4,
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
    /// The request's state slot in this layer's KV-cache group: the first
    /// entry of its block table there.
    pub state_index: i32,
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

#[derive(Debug)]
struct PrefillMetadata {
    /// `non_spec_query_start_loc`, int32 on the device.
    query_start_loc: Tensor,
    /// `has_initial_state` (`num_computed_tokens > 0`), bool on the device.
    has_initial_state: Tensor,
    /// `batch_ptr` and `token_chunk_offset_ptr` of
    /// `compute_causal_conv1d_metadata`.
    batch_ptr: Tensor,
    token_chunk_offset_ptr: Tensor,
    /// `nums_dict[BLOCK_M]["tot"]`: programs along the conv grid's x.
    conv_programs: i64,
}

#[derive(Debug)]
enum GdnBatch {
    Prefill(PrefillMetadata),
    Decode,
}

/// `GDNAttentionMetadata` of one step for one KV-cache group.
#[derive(Debug)]
pub struct GdnMetadata {
    num_tokens: i64,
    /// `non_spec_state_indices_tensor`, int32 on the device.
    state_indices: Tensor,
    batch: GdnBatch,
}

impl GdnMetadata {
    /// The metadata of a step. The parity route schedules one request per
    /// step (`max_num_seqs` 1), so batches have exactly one request; mixed
    /// decode and prefill batches and the varlen FlashQLA path are not
    /// reached and not ported.
    pub fn new(requests: &[GdnRequest], device: Device) -> Result<Self> {
        let [request] = requests else {
            return Err(Error::new(format!(
                "GDN step with {} requests: the parity route runs one request per step",
                requests.len()
            )));
        };
        if request.query_len <= 0 || request.num_computed_tokens < 0 {
            return Err(Error::new(format!("invalid GDN request {request:?}")));
        }
        let query_len = i32::try_from(request.query_len)
            .map_err(|_| Error::new(format!("{} tokens in one step", request.query_len)))?;
        let state_indices = Tensor::from_slice(&[request.state_index], &[1], device)?;
        let batch = if request.is_prefill() {
            let query_start_loc = Tensor::from_slice(&[0, query_len], &[2], device)?;
            let has_initial_state = Tensor::from_bytes(
                &[u8::from(request.num_computed_tokens > 0)],
                &[1],
                DType::Bool,
                device,
            )?;
            // compute_causal_conv1d_metadata for BLOCK_M 8: one program per
            // 8-token chunk, mlist = the request of each program, offsetlist
            // = the chunk within it; both padded with PAD_SLOT_ID to
            // max(1024, len) * 2 entries.
            let programs = cdiv(request.query_len, CONV_BLOCK_M);
            let len = usize::try_from(programs.max(1024) * 2)
                .map_err(|_| Error::new("conv program count out of range"))?;
            let pad = PAD_SLOT_ID as i32;
            let mut batch_ptr = vec![pad; len];
            let mut offsets = vec![pad; len];
            for chunk in 0..programs as usize {
                batch_ptr[chunk] = 0;
                offsets[chunk] = chunk as i32;
            }
            GdnBatch::Prefill(PrefillMetadata {
                query_start_loc,
                has_initial_state,
                batch_ptr: Tensor::from_slice(&batch_ptr, &[len as i64], device)?,
                token_chunk_offset_ptr: Tensor::from_slice(&offsets, &[len as i64], device)?,
                conv_programs: programs,
            })
        } else {
            GdnBatch::Decode
        };
        Ok(Self {
            num_tokens: request.query_len,
            state_indices,
            batch,
        })
    }

    pub fn num_tokens(&self) -> i64 {
        self.num_tokens
    }

    pub fn is_prefill(&self) -> bool {
        matches!(self.batch, GdnBatch::Prefill(_))
    }
}

/// `QwenGatedDeltaNetAttention` of one layer on one rank.
#[derive(Debug)]
pub struct GdnLayer<'w> {
    /// Module path in the reference (`language_model.model.layers.0.linear_attn`).
    name: String,
    w: &'w GdnWeights,
    dims: GdnDims,
    /// `rms_norm_eps` (`layer_norm_epsilon`).
    eps: f64,
    /// `hidden_act` is SiLU (the conv activation).
    conv_silu: bool,
    /// Activation of the gated norm (`output_gate_type`).
    gate_activation: String,
    /// `head_k_dim ** -0.5`.
    scale: f64,
}

impl<'w> GdnLayer<'w> {
    pub fn new(name: String, config: &TextConfig, tp: TpRank, w: &'w GdnWeights) -> Result<Self> {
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
            name,
            w,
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

    /// `forward_cuda(hidden_states)`: `[tokens, hidden]` in, the all-reduced
    /// `[tokens, hidden]` out. Updates the requests' states in `state`.
    pub fn forward(
        &self,
        rt: &Runtime,
        comm: &TpCommunicator,
        hidden: &Tensor,
        state: &GdnState,
        meta: &GdnMetadata,
    ) -> Result<Tensor> {
        let [n, _] = sizes_of::<2>(hidden, "GDN input")?;
        if n != meta.num_tokens {
            return Err(Error::new(format!(
                "GDN input of {n} tokens, metadata of {}",
                meta.num_tokens
            )));
        }
        let d = &self.dims;
        let mixed_qkvz = ops::linear(hidden, &self.w.in_proj_qkvz)?;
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
        match &meta.batch {
            GdnBatch::Prefill(p) => {
                self.prefill_core(rt, mixed_qkv, b, a, &core, state, meta, p)?
            }
            GdnBatch::Decode => self.decode_core(rt, mixed_qkv, b, a, &core, state, meta)?,
        }

        let normed = self.gated_norm(rt, &core, &z)?;
        self.observe(rt, "norm", &[&normed])?;
        let partial = ops::linear(&ops::flatten(&normed, -2, -1)?, &self.w.out_proj)?;
        let out = comm.all_reduce(&partial)?;
        self.observe(rt, "out_proj", &[&out])?;
        self.observe(rt, "", &[&out])?;
        Ok(out)
    }

    /// `conv1d.weight.view(channels, width)`.
    fn conv_weights(&self) -> Result<Tensor> {
        ops::view(
            &self.w.conv1d,
            &[self.dims.conv_dim(), self.dims.conv_kernel],
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_core(
        &self,
        rt: &Runtime,
        mixed_qkv: &Tensor,
        b: &Tensor,
        a: &Tensor,
        core: &Tensor,
        state: &GdnState,
        meta: &GdnMetadata,
        p: &PrefillMetadata,
    ) -> Result<()> {
        let n = meta.num_tokens;
        let conv_out = self.causal_conv1d_fn(rt, mixed_qkv, state, meta, p)?;
        let [q, k, v, g, beta] = self.fused_post_conv_prep(rt, &conv_out, a, b)?;
        let unsqueezed = [&q, &k, &v, &g, &beta].map(|t| ops::unsqueeze(t, 0));
        let [q, k, v, g, beta] = unsqueezed;
        let (q, k, v, g, beta) = (q?, k?, v?, g?, beta?);

        let initial_state =
            gather_initial_states(rt, &state.ssm, &meta.state_indices, &p.has_initial_state)?;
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
        let results = ops::call_tensors(
            FLASHQLA_GDN_FORWARD,
            "",
            &[
                Arg::Tensor(&q),
                Arg::Tensor(&k),
                Arg::Tensor(&v),
                Arg::Tensor(&g),
                Arg::Tensor(&beta),
                Arg::Tensor(&initial_state),
                Arg::Double(self.scale),
            ],
        )?;
        let [output, final_state] = results.as_slice() else {
            return Err(Error::new(
                "gdn_forward did not return output and final state",
            ));
        };
        self.observe(rt, "chunk_gated_delta_rule", &[output, final_state])?;

        scatter_states(rt, &state.ssm, final_state, &meta.state_indices)?;
        // core_attn_out[:num_actual_tokens] = core_attn_out_non_spec.squeeze(0)
        ops::copy_(
            &ops::slice(core, 0, None, Some(n))?,
            &ops::squeeze_dim(output, 0)?,
            false,
        )
    }

    /// `causal_conv1d_fn(mixed_qkv.T, ...)` with the step's metadata; returns
    /// the conv output transposed back to `[tokens, channels]`.
    fn causal_conv1d_fn(
        &self,
        rt: &Runtime,
        mixed_qkv: &Tensor,
        state: &GdnState,
        meta: &GdnMetadata,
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
        if dim != d.conv_dim() || state_dim != dim || state_len < d.conv_state_len() {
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
                TritonArg::Tensor(&meta.state_indices),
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
                TritonArg::Int(stride(&meta.state_indices, 0)?),
                TritonArg::Int(stride(&out, 0)?),
                TritonArg::Int(stride(&out, 1)?),
                TritonArg::Int(PAD_SLOT_ID),
                TritonArg::Int(NULL_BLOCK_ID),
                TritonArg::Bool(false),
                TritonArg::Int(d.conv_kernel),
                TritonArg::Bool(self.conv_silu),
                TritonArg::Bool(true),
                TritonArg::Int(next_power_of_2(d.conv_state_len())),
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
        meta: &GdnMetadata,
    ) -> Result<()> {
        let n = meta.num_tokens;
        let indices = ops::slice(&meta.state_indices, 0, None, Some(n))?;
        self.causal_conv1d_update(rt, mixed_qkv, state, &indices)?;
        let out = ops::unsqueeze(&ops::slice(core, 0, None, Some(n))?, 1)?;
        self.packed_decode(rt, mixed_qkv, a, b, &state.ssm, &out, &indices)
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
        let d = &self.dims;
        let weight = self.conv_weights()?;
        require_dtype(mixed_qkv, PARAM_DTYPE, "conv input")?;
        require_dtype(&state.conv, PARAM_DTYPE, "conv state")?;
        // query_start_loc is None and x is 2-D: unsqueeze(-1), out = x.
        let x = ops::unsqueeze(mixed_qkv, -1)?;
        let [batch, dim, seqlen] = sizes_of::<3>(&x, "conv input")?;
        let [num_cache_lines, state_dim, state_cols] = sizes_of::<3>(&state.conv, "conv state")?;
        if dim != d.conv_dim() || state_dim != dim || state_cols < d.conv_state_len() {
            return Err(Error::new(format!(
                "conv update of {dim} channels with a state of [{state_dim}, {state_cols}]"
            )));
        }
        // No num_accepted_tokens: state_len = width - 1.
        let state_len = d.conv_state_len();
        rt.triton(
            CAUSAL_CONV1D_UPDATE,
            [grid_dim(batch)?, grid_dim(cdiv(dim, CONV_BLOCK_N))?, 1],
            &[
                TritonArg::Tensor(&x),
                TritonArg::Tensor(&weight),
                TritonArg::None,
                TritonArg::Tensor(&state.conv),
                TritonArg::Tensor(indices),
                TritonArg::None,
                TritonArg::None,
                TritonArg::Tensor(&x),
                TritonArg::Int(batch),
                TritonArg::Int(dim),
                TritonArg::Int(seqlen),
                TritonArg::Int(state_len),
                TritonArg::Int(num_cache_lines),
                TritonArg::Int(stride(&x, 0)?),
                TritonArg::Int(stride(&x, 1)?),
                TritonArg::Int(stride(&x, 2)?),
                TritonArg::Int(stride(&weight, 0)?),
                TritonArg::Int(stride(&weight, 1)?),
                TritonArg::Int(stride(&state.conv, 0)?),
                TritonArg::Int(stride(&state.conv, 1)?),
                TritonArg::Int(stride(&state.conv, 2)?),
                TritonArg::Int(stride(indices, 0)?),
                TritonArg::Int(stride(&x, 0)?),
                TritonArg::Int(stride(&x, 1)?),
                TritonArg::Int(stride(&x, 2)?),
                TritonArg::Int(NULL_BLOCK_ID),
                TritonArg::Bool(false),
                TritonArg::Int(d.conv_kernel),
                TritonArg::Bool(self.conv_silu),
                TritonArg::Bool(false),
                TritonArg::Bool(false),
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
            state_index: 1,
        };
        assert!(r(28, 0, true).is_prefill());
        assert!(r(4096, 4096, true).is_prefill());
        assert!(r(1, 0, true).is_prefill());
        assert!(!r(1, 28, false).is_prefill());
        // The last prompt chunk of one token, with state: a decode.
        assert!(!r(1, 4096, true).is_prefill());
    }
}
