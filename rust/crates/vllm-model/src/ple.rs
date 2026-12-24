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
use crate::pages::Pages;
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
    /// Tokens of a step that may be taken back (`num_speculative_tokens`,
    /// 0 without speculative decoding): the conv state keeps them too.
    pub num_spec_tokens: i64,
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
            num_spec_tokens: 0,
        })
    }

    /// The sizes with a conv state for `num_spec_tokens` drafts per step.
    pub fn with_spec_tokens(self, num_spec_tokens: i64) -> Self {
        Self {
            num_spec_tokens,
            ..self
        }
    }

    /// `hc_hidden_size`: the channels of the multi-stream state.
    pub fn channels(&self) -> i64 {
        self.hidden * self.hc_count
    }

    /// Earlier tokens the conv reads: `conv_state_len = (kernel_size - 1) *
    /// dilation`.
    pub fn state_len(&self) -> i64 {
        (self.kernel_size - 1) * self.dilation
    }

    /// Tokens the conv state keeps (`state_capacity = conv_state_len +
    /// num_spec_tokens`).
    pub fn state_capacity(&self) -> i64 {
        self.state_len() + self.num_spec_tokens
    }

    /// Bytes of one slot's conv state (float16 `[state_capacity,
    /// channels]`).
    pub fn state_bytes(&self) -> i64 {
        self.state_capacity() * self.channels() * 2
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
    /// Views the state of the layer at `offset` bytes into every block of
    /// its group's pages.
    pub fn in_pages(pages: &Pages<'_>, offset: i64, dims: &PleDims) -> Result<Self> {
        let at = pages.region("PLE state", offset, dims.state_bytes(), 2)?;
        let (window, channels) = (dims.state_capacity(), dims.channels());
        let stored = ops::as_strided(
            &pages.elements(PARAM_DTYPE)?,
            &[pages.blocks(), window, channels],
            &[pages.page_bytes() / 2, channels, 1],
            at / 2,
        )?;
        // conv_state.transpose(-1, -2), then conv_state[..., -state_capacity:]
        // of a state that keeps just state_capacity tokens.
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

/// The leading decodes of a batch in the short-conv builder's split
/// (`decode_threshold=1`, `treat_short_extends_as_decodes=False`): none if
/// the first request has more than one token, else the requests before the
/// first one that is not a decode ([`is_decode`]).
fn leading_decodes(requests: &[PleRequest]) -> usize {
    match requests.first() {
        Some(first) if first.query_len <= 1 => requests
            .iter()
            .position(|r| !is_decode(r.query_len, r.num_computed_tokens))
            .unwrap_or(requests.len()),
        _ => 0,
    }
}

/// The prefill requests of a step.
#[derive(Debug)]
struct PlePrefill {
    /// Prefill tokens (after the decode tokens).
    num_tokens: i64,
    /// `state_indices[num_decodes:]`: a view, whose offset the kernels'
    /// specialization sees.
    state_indices: Tensor,
    /// `query_start_loc_p`: the prefills' `query_start_loc` from 0.
    query_start_loc: Tensor,
    /// `has_initial_states_p` (`num_computed_tokens > 0`), bool.
    has_initial_states: Tensor,
}

/// `PleShortConvAttentionMetadata` of a step without speculative tokens.
#[derive(Debug)]
pub struct PleMetadata {
    num_tokens: i64,
    /// The leading decode requests, one token each.
    num_decodes: i64,
    /// `state_indices_tensor`: the decodes' slots, then the prefills', in a
    /// new tensor.
    state_indices: Tensor,
    /// `has_initial_states_d`, bool, with decodes.
    has_initial_states_d: Option<Tensor>,
    prefill: Option<PlePrefill>,
}

impl PleMetadata {
    /// The metadata of a step over its requests in batch order.
    pub fn new(requests: &[PleRequest], device: Device) -> Result<Self> {
        if requests.is_empty() {
            return Err(Error::new("PLE step without requests"));
        }
        if let Some(request) = requests
            .iter()
            .find(|r| r.query_len <= 0 || r.num_computed_tokens < 0)
        {
            return Err(Error::new(format!("invalid PLE request {request:?}")));
        }
        let num_reqs = requests.len() as i64;
        let num_tokens: i64 = requests.iter().map(|r| r.query_len).sum();
        let num_decodes = leading_decodes(requests);
        let indices: Vec<i32> = requests.iter().map(|r| r.state_index).collect();
        let state_indices = Tensor::from_slice(&indices, &[num_reqs], device)?;
        let has_initial = |rs: &[PleRequest]| -> Result<Tensor> {
            let flags: Vec<u8> = rs
                .iter()
                .map(|r| u8::from(r.num_computed_tokens > 0))
                .collect();
            Tensor::from_bytes(&flags, &[flags.len() as i64], DType::Bool, device)
        };
        let decodes = &requests[..num_decodes];
        let prefills = &requests[num_decodes..];
        let has_initial_states_d = if decodes.is_empty() {
            None
        } else {
            Some(has_initial(decodes)?)
        };
        let prefill = if prefills.is_empty() {
            None
        } else {
            let mut qsl = vec![0i32];
            for r in prefills {
                let next = i64::from(*qsl.last().unwrap_or(&0)) + r.query_len;
                qsl.push(
                    i32::try_from(next)
                        .map_err(|_| Error::new(format!("{next} tokens in one step")))?,
                );
            }
            Some(PlePrefill {
                num_tokens: i64::from(*qsl.last().unwrap_or(&0)),
                state_indices: ops::slice(&state_indices, 0, Some(num_decodes as i64), None)?,
                query_start_loc: Tensor::from_slice(&qsl, &[qsl.len() as i64], device)?,
                has_initial_states: has_initial(prefills)?,
            })
        };
        Ok(Self {
            num_tokens,
            num_decodes: num_decodes as i64,
            state_indices,
            has_initial_states_d,
            prefill,
        })
    }

    /// Whether the step has no prefills.
    pub fn is_decode(&self) -> bool {
        self.prefill.is_none()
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

    /// `_short_conv` → `_short_conv_dilated_dispatch` → `ple_conv` with
    /// both residual additions fused: `residual += silu(conv(inputs)) +
    /// outer_residual`, first for the leading decode rows (the conv kernel
    /// updates their state), then for the prefill rows (the writeback
    /// kernel updates theirs).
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
        let state_width = self.dims.state_len();
        let conv_sizes = state.conv.sizes()?;
        if conv_sizes.len() != 3 || conv_sizes[1] != channels || conv_sizes[2] < state_width {
            return Err(Error::new(format!(
                "conv_state {conv_sizes:?}: expected [slots, {channels}, >= {state_width}]"
            )));
        }
        let rows = |t: &Tensor, start: i64, end: i64| -> Result<Tensor> {
            if start == 0 && end == meta.num_tokens {
                t.shallow_clone()
            } else {
                ops::slice(t, 0, Some(start), Some(end))
            }
        };
        let decode_tokens = meta.num_decodes;
        if let Some(has_initial_states) = &meta.has_initial_states_d {
            let state_indices = if meta.prefill.is_some() {
                ops::slice(&meta.state_indices, 0, None, Some(decode_tokens))?
            } else {
                meta.state_indices.shallow_clone()?
            };
            self.conv_rows(
                rt,
                ConvRows {
                    mode: "decode",
                    inputs: &rows(inputs, 0, decode_tokens)?,
                    residual: &rows(residual, 0, decode_tokens)?,
                    outer_residual: &rows(outer_residual, 0, decode_tokens)?,
                    state_indices: &state_indices,
                    query_start_loc: None,
                    has_initial_states,
                },
                &weights,
                state,
            )?;
        }
        let Some(prefill) = &meta.prefill else {
            return Ok(());
        };
        let end = decode_tokens + prefill.num_tokens;
        self.conv_rows(
            rt,
            ConvRows {
                mode: "prefill",
                inputs: &rows(inputs, decode_tokens, end)?,
                residual: &rows(residual, decode_tokens, end)?,
                outer_residual: &rows(outer_residual, decode_tokens, end)?,
                state_indices: &prefill.state_indices,
                query_start_loc: Some(&prefill.query_start_loc),
                has_initial_states: &prefill.has_initial_states,
            },
            &weights,
            state,
        )
    }

    /// One `ple_conv` call: the conv kernel, and in prefill mode the state
    /// writeback.
    fn conv_rows(
        &self,
        rt: &Runtime,
        part: ConvRows<'_>,
        weights: &Tensor,
        state: &PleState,
    ) -> Result<()> {
        let channels = self.dims.channels();
        let state_len = self.dims.state_len();
        let state_width = state_len;
        let strides = state.conv.strides()?;
        let (state_bs, state_cs, state_ws) = (strides[0], strides[1], strides[2]);
        let tokens = part.inputs.sizes()?[0];
        let decode = part.mode == "decode";
        let (num_reqs, num_warps) = if decode {
            (tokens, 8)
        } else {
            (part.state_indices.numel()?, 4)
        };
        // max(num_reqs, 1).bit_length() in prefill, 1 in decode.
        let bs_iters = if decode {
            1
        } else {
            i64::from(64 - (num_reqs.max(1) as u64).leading_zeros())
        };
        let state_idx_stride = part.state_indices.strides()?[0];
        let qsl = part
            .query_start_loc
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
                TritonArg::Tensor(part.inputs),
                TritonArg::Tensor(&state.conv),
                TritonArg::Tensor(weights),
                TritonArg::Tensor(part.residual),
                TritonArg::Tensor(part.outer_residual),
                TritonArg::Tensor(part.state_indices),
                qsl,
                TritonArg::None,
                TritonArg::Tensor(part.has_initial_states),
                // Without a token map, state_indices is the placeholder.
                TritonArg::Tensor(part.state_indices),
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
                TritonArg::Str(part.mode),
                TritonArg::Bool(true),
                TritonArg::Int(NULL_BLOCK_ID),
                TritonArg::Bool(true),
                TritonArg::Bool(LAUNCH_PDL),
            ],
            options,
        )?;
        if decode {
            return Ok(());
        }
        rt.triton_with(
            PLE_CONV_WRITEBACK,
            [grid_dim(num_reqs)?, c_blocks, 1],
            &[
                TritonArg::Tensor(part.inputs),
                TritonArg::Tensor(&state.conv),
                TritonArg::Tensor(part.state_indices),
                qsl,
                TritonArg::None,
                TritonArg::Tensor(part.has_initial_states),
                TritonArg::Tensor(part.state_indices),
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
                TritonArg::Str(part.mode),
                TritonArg::Bool(true),
                TritonArg::Int(NULL_BLOCK_ID),
            ],
            options,
        )
    }
}

/// The rows and metadata of one `ple_conv` call.
struct ConvRows<'a> {
    /// `"decode"` or `"prefill"`.
    mode: &'static str,
    inputs: &'a Tensor,
    residual: &'a Tensor,
    outer_residual: &'a Tensor,
    state_indices: &'a Tensor,
    /// `query_start_loc_p` in prefill mode.
    query_start_loc: Option<&'a Tensor>,
    has_initial_states: &'a Tensor,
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
    fn leading_decodes_follow_the_split() {
        let r = |query_len, num_computed_tokens| PleRequest {
            query_len,
            num_computed_tokens,
            state_index: 4,
        };
        assert_eq!(leading_decodes(&[r(1, 34), r(28, 0), r(35, 0)]), 1);
        assert_eq!(
            leading_decodes(&[r(1, 40), r(1, 33), r(1, 39), r(47, 0)]),
            3
        );
        assert_eq!(leading_decodes(&[r(1, 40), r(1, 33)]), 2);
        assert_eq!(leading_decodes(&[r(34, 0)]), 0);
        assert_eq!(leading_decodes(&[r(1, 0), r(1, 33)]), 0);
    }

    #[test]
    fn state_len_follows_the_dilated_kernel() {
        let dims = PleDims {
            hidden: 2048,
            hc_count: 4,
            embed_dim: 2048,
            kernel_size: 4,
            dilation: 3,
            num_spec_tokens: 0,
        };
        // The tape's conv state: float16 [668, 9, 8192].
        assert_eq!(dims.state_len(), 9);
        assert_eq!(dims.channels(), 8192);
        assert_eq!(dims.state_bytes(), 9 * 8192 * 2);
        // With DFlash2 the state keeps the seven drafts of a step too.
        let spec = dims.with_spec_tokens(7);
        assert_eq!((spec.state_len(), spec.state_capacity()), (9, 16));
        assert_eq!(spec.state_bytes(), 262_144);
    }
}
