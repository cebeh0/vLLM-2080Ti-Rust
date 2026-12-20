// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The PLE layer of the route (`Qwen4ExpPLELayer`, `ple_layer.py`, and the
//! Triton ops of `qwen4_exp/common/ops/ple.py`): from the looked-up FP8
//! n-gram embeddings of the tokens, the dequantization, `kv_proj`, the gate
//! with its three grouped norms, and the dilated short convolution whose
//! state lives in the KV-cache pages, with both residual additions fused.
//! The layer adds its output to the multi-stream state before the
//! attention hyper-connection's mix.

use vllm_sys::triton::{TritonArg, TritonOptions};
use vllm_sys::{DType, Device, Error, Result, Tensor};

use crate::ops;
use crate::runtime::{cdiv, grid_dim, next_power_of_2, Runtime};
use crate::weights::{PleWeights, PARAM_DTYPE};
use crate::TextConfig;

const PLE_GATE: &str = "vllm.models.qwen4_exp.common.ops.ple._ple_gate_kernel";
const PLE_CONV: &str = "vllm.models.qwen4_exp.common.ops.ple._ple_conv_kernel";
const PLE_CONV_WRITEBACK: &str = "vllm.models.qwen4_exp.common.ops.ple._ple_conv_writeback_kernel";
/// `ple_conv`'s channel block.
const CONV_BLOCK_C: i64 = 512;
/// `NULL_BLOCK_ID` of the attention backends.
const NULL_BLOCK_ID: i64 = 0;
/// `current_platform.is_arch_support_pdl()` is false on SM75.
const LAUNCH_PDL: bool = false;

/// Sizes of the PLE layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PleDims {
    pub hidden: i64,
    pub hc_count: i64,
    /// `ple_embed_dim`: width of the looked-up embedding row of a token.
    pub embed_dim: i64,
    /// `ple_conv_kernel_size`.
    pub kernel_size: i64,
    /// `ngram_size`: the dilation of the short convolution.
    pub dilation: i64,
}

impl PleDims {
    pub fn new(config: &TextConfig) -> Result<Self> {
        if config.ple_conv_kernel_size < 2 || config.ngram_size < 1 {
            return Err(Error::new(format!(
                "PLE conv kernel {} with dilation {}",
                config.ple_conv_kernel_size, config.ngram_size
            )));
        }
        Ok(Self {
            hidden: config.hidden_size,
            hc_count: config.hc_count,
            embed_dim: config.ple_embed_dim,
            kernel_size: config.ple_conv_kernel_size,
            dilation: config.ngram_size,
        })
    }

    /// `hc_hidden_size`: the channels of the multi-stream state.
    pub fn channels(&self) -> i64 {
        self.hidden * self.hc_count
    }

    /// `conv_state_len = (kernel_size - 1) * dilation`; without speculative
    /// tokens also the window the state keeps.
    pub fn state_len(&self) -> i64 {
        (self.kernel_size - 1) * self.dilation
    }

    /// Bytes of one slot's conv state (float16 `[state_len, channels]`).
    pub fn state_bytes(&self) -> i64 {
        self.state_len() * self.channels() * 2
    }
}

/// The conv state of the PLE layer in the KV-cache pages:
/// `[slots, channels, window]` (the cache stores `[slots, window,
/// channels]`, canonicalized by a transpose).
#[derive(Debug)]
pub struct PleState {
    pub conv: Tensor,
}

impl PleState {
    /// Views the state of the layer at `offset` bytes into every page of
    /// `pages` (uint8, `page_bytes` per block).
    pub fn in_pages(pages: &Tensor, page_bytes: i64, offset: i64, dims: &PleDims) -> Result<Self> {
        if pages.dtype()? != DType::U8 || pages.sizes()?.len() != 1 {
            return Err(Error::new("KV-cache pages must be 1-D uint8"));
        }
        let bytes = pages.numel()?;
        if page_bytes <= 0 || bytes % page_bytes != 0 || page_bytes % 2 != 0 {
            return Err(Error::new(format!(
                "{bytes} cache bytes in pages of {page_bytes}"
            )));
        }
        let end = offset + dims.state_bytes();
        if offset < 0 || offset % 2 != 0 || end > page_bytes {
            return Err(Error::new(format!(
                "PLE state [{offset}, {end}) outside a page of {page_bytes} bytes"
            )));
        }
        let (window, channels) = (dims.state_len(), dims.channels());
        let stored = ops::as_strided(
            &ops::view_dtype(pages, PARAM_DTYPE)?,
            &[bytes / page_bytes, window, channels],
            &[page_bytes / 2, channels, 1],
            offset / 2,
        )?;
        // conv_state.transpose(-1, -2), then conv_state[..., -state_capacity:]
        // with state_capacity = conv_state_len (no speculative tokens).
        let conv = ops::slice(&ops::transpose(&stored, -1, -2)?, 2, Some(-window), None)?;
        Ok(Self { conv })
    }
}

/// `split_decodes_and_prefills` of the short-conv builder with the
/// runner's `is_prefilling` (`num_computed_tokens < prefill_len`), which
/// `prefill_to_decode` clears for a last prompt chunk of one token after
/// earlier ones: prefill when more than one token or still prefilling. A
/// one-token step is a decode unless it is a whole one-token prompt (no
/// computed tokens; such a request is always prefilling).
fn is_decode(query_len: i64, num_computed_tokens: i64) -> bool {
    query_len == 1 && num_computed_tokens > 0
}

/// The PLE layer's part of one request in a step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PleRequest {
    pub query_len: i64,
    pub num_computed_tokens: i64,
    /// The request's conv-state slot (its block in the PLE layer's group).
    pub state_index: i32,
}

/// `PleShortConvAttentionMetadata` of a step with one request.
#[derive(Debug)]
pub struct PleMetadata {
    num_tokens: i64,
    /// Decode ([`is_decode`]).
    decode: bool,
    state_indices: Tensor,
    /// `query_start_loc_p`, prefill only.
    query_start_loc: Option<Tensor>,
    /// `num_computed_tokens > 0`, bool.
    has_initial_states: Tensor,
}

impl PleMetadata {
    /// The metadata of a step. The parity route schedules one request per
    /// step; batches of several requests and speculative tokens are not
    /// reached and not ported.
    pub fn new(requests: &[PleRequest], device: Device) -> Result<Self> {
        let [request] = requests else {
            return Err(Error::new(format!(
                "PLE step with {} requests: the parity route runs one request per step",
                requests.len()
            )));
        };
        if request.query_len <= 0 || request.num_computed_tokens < 0 {
            return Err(Error::new(format!("invalid PLE request {request:?}")));
        }
        let query_len = i32::try_from(request.query_len)
            .map_err(|_| Error::new(format!("{} tokens in one step", request.query_len)))?;
        let decode = is_decode(request.query_len, request.num_computed_tokens);
        Ok(Self {
            num_tokens: request.query_len,
            decode,
            state_indices: Tensor::from_slice(&[request.state_index], &[1], device)?,
            query_start_loc: if decode {
                None
            } else {
                Some(Tensor::from_slice(&[0, query_len], &[2], device)?)
            },
            has_initial_states: Tensor::from_bytes(
                &[u8::from(request.num_computed_tokens > 0)],
                &[1],
                DType::Bool,
                device,
            )?,
        })
    }

    pub fn is_decode(&self) -> bool {
        self.decode
    }
}

/// `Qwen4ExpPLELayer` on one rank (its weights are replicated).
#[derive(Debug)]
pub struct PleLayer<'w> {
    /// The reference's module path, e.g. `language_model.model.layers.1.ple`.
    name: String,
    dims: PleDims,
    eps: f64,
    w: &'w PleWeights,
}

impl<'w> PleLayer<'w> {
    pub fn new(name: String, config: &TextConfig, w: &'w PleWeights) -> Result<Self> {
        Ok(Self {
            name,
            dims: PleDims::new(config)?,
            eps: config.rms_norm_eps,
            w,
        })
    }

    pub fn dims(&self) -> &PleDims {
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

    /// `forward(hidden_states, ...)` from the looked-up FP8 embeddings
    /// `[tokens, ple_embed_dim]`: returns the new multi-stream state
    /// `[tokens, hc_count * hidden]` and updates the request's conv state.
    pub fn forward(
        &self,
        rt: &Runtime,
        hidden_states: &Tensor,
        embeddings: &Tensor,
        state: &PleState,
        meta: &PleMetadata,
    ) -> Result<Tensor> {
        let channels = self.dims.channels();
        let sizes = hidden_states.sizes()?;
        if sizes != [meta.num_tokens, channels] || !hidden_states.is_contiguous()? {
            return Err(Error::new(format!(
                "{}: state {sizes:?}, expected contiguous [{}, {channels}]",
                self.name, meta.num_tokens
            )));
        }
        if embeddings.sizes()? != [meta.num_tokens, self.dims.embed_dim]
            || embeddings.dtype()? != DType::F8E4M3
        {
            return Err(Error::new(format!(
                "{}: embeddings {:?} {:?}",
                self.name,
                embeddings.sizes()?,
                embeddings.dtype()?
            )));
        }
        // Qwen4ExpPLEFp8EmbeddingMethod.dequantize:
        // embeddings.to(dtype) * weight_scale.to(dtype)
        let dequantized = ops::mul(
            &ops::to_dtype(embeddings, PARAM_DTYPE)?,
            &ops::to_dtype(&self.w.ngram_weight_scale, PARAM_DTYPE)?,
        )?;
        let kv = ops::linear(&dequantized, &self.w.kv_proj)?;
        self.observe(rt, "kv_proj", &[&kv])?;
        let parts = ops::split_with_sizes(&kv, &[channels, self.dims.hidden], -1)?;
        let [key, value] = parts.as_slice() else {
            return Err(Error::new(
                "kv_proj split returned the wrong number of parts",
            ));
        };
        let (gated, conv_input) = self.gate(rt, key, value, hidden_states)?;
        self.short_conv(rt, &conv_input, &gated, hidden_states, state, meta)?;
        self.observe(rt, "", &[&gated])?;
        Ok(gated)
    }

    /// `ple_gate`: per HC stream, the gate from the normed key and query
    /// times the value, and its conv-normed copy. Returns (gated, normed).
    fn gate(
        &self,
        rt: &Runtime,
        key: &Tensor,
        value: &Tensor,
        hidden: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let tokens = hidden.sizes()?[0];
        let h = self.dims.hidden;
        let gated = ops::empty_like(hidden)?;
        let normed = ops::empty_like(hidden)?;
        rt.triton_with(
            PLE_GATE,
            [grid_dim(tokens)?, grid_dim(self.dims.hc_count)?, 1],
            &[
                TritonArg::Tensor(key),
                TritonArg::Tensor(value),
                TritonArg::Tensor(hidden),
                TritonArg::Tensor(&self.w.norm_key),
                TritonArg::Tensor(&self.w.norm_query),
                TritonArg::Tensor(&self.w.norm_conv),
                TritonArg::Tensor(&gated),
                TritonArg::Tensor(&normed),
                TritonArg::Int(key.strides()?[0]),
                TritonArg::Int(value.strides()?[0]),
                TritonArg::Float(self.eps),
                TritonArg::Int(h),
                TritonArg::Int(self.dims.hc_count),
                TritonArg::Int(next_power_of_2(h)),
                TritonArg::Bool(LAUNCH_PDL),
            ],
            TritonOptions {
                num_warps: 4,
                num_stages: 3,
            },
        )?;
        Ok((gated, normed))
    }

    /// `_short_conv` → `ple_conv` with both residual additions fused:
    /// `residual += silu(conv(inputs)) + outer_residual`, the state updated
    /// (by the conv kernel in decode, by the writeback kernel in prefill).
    fn short_conv(
        &self,
        rt: &Runtime,
        inputs: &Tensor,
        residual: &Tensor,
        outer_residual: &Tensor,
        state: &PleState,
        meta: &PleMetadata,
    ) -> Result<()> {
        // conv1d.weight.squeeze(1).to(dtype)
        let weights = ops::to_dtype(&ops::squeeze_dim(&self.w.conv1d, 1)?, PARAM_DTYPE)?;
        let channels = self.dims.channels();
        let state_len = self.dims.state_len();
        let state_width = state_len;
        let conv_sizes = state.conv.sizes()?;
        if conv_sizes.len() != 3 || conv_sizes[1] != channels || conv_sizes[2] < state_width {
            return Err(Error::new(format!(
                "conv_state {conv_sizes:?}: expected [slots, {channels}, >= {state_width}]"
            )));
        }
        let strides = state.conv.strides()?;
        let (state_bs, state_cs, state_ws) = (strides[0], strides[1], strides[2]);
        let tokens = meta.num_tokens;
        let (mode, num_reqs, num_warps) = if meta.decode {
            ("decode", tokens, 8)
        } else {
            ("prefill", meta.state_indices.numel()?, 4)
        };
        // max(num_reqs, 1).bit_length() in prefill, 1 in decode.
        let bs_iters = if meta.decode {
            1
        } else {
            i64::from(64 - (num_reqs.max(1) as u64).leading_zeros())
        };
        let state_idx_stride = meta.state_indices.strides()?[0];
        let qsl = meta
            .query_start_loc
            .as_ref()
            .map_or(TritonArg::None, TritonArg::Tensor);
        let c_blocks = grid_dim(cdiv(channels, CONV_BLOCK_C))?;
        let options = TritonOptions {
            num_warps,
            num_stages: 3,
        };
        rt.triton_with(
            PLE_CONV,
            [grid_dim(tokens)?, c_blocks, 1],
            &[
                TritonArg::Tensor(inputs),
                TritonArg::Tensor(&state.conv),
                TritonArg::Tensor(&weights),
                TritonArg::Tensor(residual),
                TritonArg::Tensor(outer_residual),
                TritonArg::Tensor(&meta.state_indices),
                qsl,
                TritonArg::None,
                TritonArg::Tensor(&meta.has_initial_states),
                // Without a token map, state_indices is the placeholder.
                TritonArg::Tensor(&meta.state_indices),
                TritonArg::Bool(false),
                TritonArg::Int(num_reqs),
                TritonArg::Int(bs_iters),
                TritonArg::Int(state_idx_stride),
                TritonArg::Int(state_bs),
                TritonArg::Int(state_ws),
                TritonArg::Int(state_cs),
                TritonArg::Int(channels),
                TritonArg::Int(CONV_BLOCK_C),
                TritonArg::Int(state_len),
                TritonArg::Int(self.dims.dilation),
                TritonArg::Int(self.dims.kernel_size),
                TritonArg::Int(1),
                TritonArg::Str(mode),
                TritonArg::Bool(true),
                TritonArg::Int(NULL_BLOCK_ID),
                TritonArg::Bool(true),
                TritonArg::Bool(LAUNCH_PDL),
            ],
            options,
        )?;
        if meta.decode {
            return Ok(());
        }
        rt.triton_with(
            PLE_CONV_WRITEBACK,
            [grid_dim(num_reqs)?, c_blocks, 1],
            &[
                TritonArg::Tensor(inputs),
                TritonArg::Tensor(&state.conv),
                TritonArg::Tensor(&meta.state_indices),
                qsl,
                TritonArg::None,
                TritonArg::Tensor(&meta.has_initial_states),
                TritonArg::Tensor(&meta.state_indices),
                TritonArg::Bool(false),
                TritonArg::Int(state_idx_stride),
                TritonArg::Int(state_bs),
                TritonArg::Int(state_ws),
                TritonArg::Int(state_cs),
                TritonArg::Int(channels),
                TritonArg::Int(CONV_BLOCK_C),
                TritonArg::Int(state_len),
                TritonArg::Int(1),
                TritonArg::Int(state_width),
                TritonArg::Str(mode),
                TritonArg::Bool(true),
                TritonArg::Int(NULL_BLOCK_ID),
            ],
            options,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_token_steps_after_computed_tokens_are_decodes() {
        // Prefill chunks, a whole one-token prompt (raw-single), a last
        // prompt chunk of one token after a 4096-token chunk, and decode.
        assert!(!is_decode(28, 0));
        assert!(!is_decode(1088, 8192));
        assert!(!is_decode(1, 0));
        assert!(is_decode(1, 4096));
        assert!(is_decode(1, 28));
    }

    #[test]
    fn state_len_follows_the_dilated_kernel() {
        let dims = PleDims {
            hidden: 2048,
            hc_count: 4,
            embed_dim: 2048,
            kernel_size: 4,
            dilation: 3,
        };
        // The tape's conv state: float16 [668, 9, 8192].
        assert_eq!(dims.state_len(), 9);
        assert_eq!(dims.channels(), 8192);
        assert_eq!(dims.state_bytes(), 9 * 8192 * 2);
    }
}
