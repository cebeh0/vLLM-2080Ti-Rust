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
//!
//! The convolution runs once per kind of request in the step: those that
//! verify drafts (they read the history after their accepted tokens and
//! leave one row more per token, `drafts.rs`), then one-token requests, then
//! prefills.

use vllm_sys::triton::{TritonArg, TritonOptions};
use vllm_sys::{DType, Device, Error, Result, Tensor};

use crate::cores::{rows_of_tokens, Core, Cores, PleCore};
use crate::drafts::{gather_rows, query_starts, rows_of, tokens_of, DraftStep};
use crate::ops;
use crate::pages::Pages;
use crate::runtime::{cdiv, grid_dim, next_power_of_2, Runtime};
use crate::step_buffer::StepSignature;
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

/// `mode` of `ple_conv`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConvMode {
    /// Requests that verify drafts.
    Spec,
    /// One token each.
    Decode,
    Prefill,
}

impl ConvMode {
    fn name(self) -> &'static str {
        match self {
            Self::Spec => "spec",
            Self::Decode => "decode",
            Self::Prefill => "prefill",
        }
    }
}

/// The requests of one `ple_conv` call.
#[derive(Debug)]
struct ConvPart {
    mode: ConvMode,
    num_tokens: i64,
    tokens: PartTokens,
    /// The requests' conv-state slots, int32. Offset and stride are part of
    /// the kernels' specialization.
    state_indices: Tensor,
    /// The part's `query_start_loc` from 0; not in decode mode.
    query_start_loc: Option<Tensor>,
    /// `num_accepted_tokens`, in spec mode.
    num_accepted: Option<Tensor>,
    /// `num_computed_tokens > 0`, bool; not in spec mode.
    has_initial_states: Option<Tensor>,
}

/// Where a part's tokens lie in the batch.
#[derive(Debug)]
enum PartTokens {
    /// In one run from this token on: the kernels get its rows.
    From(i64),
    /// At these int64 positions (`token_indices`): the kernels get the
    /// whole batch and the map.
    At(Tensor),
}

/// `PleShortConvAttentionMetadata` of a step.
#[derive(Debug)]
pub struct PleMetadata {
    num_tokens: i64,
    /// In the order of the `ple_conv` calls.
    parts: Vec<ConvPart>,
}

fn check_requests(requests: &[PleRequest]) -> Result<()> {
    if requests.is_empty() {
        return Err(Error::new("PLE step without requests"));
    }
    match requests
        .iter()
        .find(|r| r.query_len <= 0 || r.num_computed_tokens < 0)
    {
        Some(request) => Err(Error::new(format!("invalid PLE request {request:?}"))),
        None => Ok(()),
    }
}

/// `num_computed_tokens > 0` of each request.
fn has_initial(requests: &[PleRequest], device: Device) -> Result<Tensor> {
    let flags: Vec<u8> = requests
        .iter()
        .map(|r| u8::from(r.num_computed_tokens > 0))
        .collect();
    Tensor::from_bytes_async(&flags, &[flags.len() as i64], DType::Bool, device)
}

/// The parts of the one-token requests `decodes` and the prefills
/// `prefills` that follow them, with the slots of both in `state_indices`.
/// `tokens(start, end)` places the tokens `start..end` of the two.
fn unverified_parts(
    decodes: &[PleRequest],
    prefills: &[PleRequest],
    state_indices: &Tensor,
    tokens: &dyn Fn(i64, i64) -> Result<PartTokens>,
    device: Device,
) -> Result<Vec<ConvPart>> {
    let num_decodes = decodes.len() as i64;
    let mut parts = Vec::new();
    if !decodes.is_empty() {
        parts.push(ConvPart {
            mode: ConvMode::Decode,
            num_tokens: num_decodes,
            tokens: tokens(0, num_decodes)?,
            state_indices: if prefills.is_empty() {
                state_indices.shallow_clone()?
            } else {
                ops::slice(state_indices, 0, None, Some(num_decodes))?
            },
            query_start_loc: None,
            num_accepted: None,
            has_initial_states: Some(has_initial(decodes, device)?),
        });
    }
    if !prefills.is_empty() {
        let starts = query_starts(prefills.iter().map(|r| r.query_len))?;
        let num_tokens: i64 = prefills.iter().map(|r| r.query_len).sum();
        parts.push(ConvPart {
            mode: ConvMode::Prefill,
            num_tokens,
            tokens: tokens(num_decodes, num_decodes + num_tokens)?,
            state_indices: ops::slice(state_indices, 0, Some(num_decodes), None)?,
            query_start_loc: Some(Tensor::from_slice_async(
                &starts,
                &[starts.len() as i64],
                device,
            )?),
            num_accepted: None,
            has_initial_states: Some(has_initial(prefills, device)?),
        });
    }
    Ok(parts)
}

impl PleMetadata {
    /// The metadata of a step without speculative decoding over its
    /// requests in batch order, whose conv-state slots (their blocks in the
    /// PLE layer's group) are `state_indices`, int32 `[requests]`.
    pub fn new(requests: &[PleRequest], state_indices: &Tensor, device: Device) -> Result<Self> {
        check_requests(requests)?;
        if state_indices.sizes()? != [requests.len() as i64] || state_indices.dtype()? != DType::I32
        {
            return Err(Error::new(format!(
                "PLE state indices {:?} {:?} for {} requests",
                state_indices.sizes()?,
                state_indices.dtype()?,
                requests.len()
            )));
        }
        Self::unverified(requests, state_indices, device)
    }

    /// `_build_non_spec_metadata`: the leading decodes, then the prefills.
    fn unverified(requests: &[PleRequest], state_indices: &Tensor, device: Device) -> Result<Self> {
        let (decodes, prefills) = requests.split_at(leading_decodes(requests));
        Ok(Self {
            num_tokens: requests.iter().map(|r| r.query_len).sum(),
            parts: unverified_parts(
                decodes,
                prefills,
                state_indices,
                &|start, _| Ok(PartTokens::From(start)),
                device,
            )?,
        })
    }

    /// The metadata of a step with speculative decoding.
    pub fn with_drafts(
        requests: &[PleRequest],
        step: &DraftStep<'_>,
        device: Device,
    ) -> Result<Self> {
        check_requests(requests)?;
        step.check("PLE", requests.len())?;
        let slots = step.first_slots()?;
        let verify_rows = rows_of(step.verifies, true);
        if verify_rows.is_empty() {
            // Decodes and prefills together: torch.cat of their slots.
            let decodes = leading_decodes(requests);
            let slots = if decodes > 0 && decodes < requests.len() {
                ops::contiguous(&slots)?
            } else {
                slots
            };
            return Self::unverified(requests, &slots, device);
        }
        let query_lens: Vec<i64> = requests.iter().map(|r| r.query_len).collect();
        let num_tokens = query_lens.iter().sum();
        let starts = query_starts(verify_rows.iter().map(|&r| query_lens[r]))?;
        let verified = i64::from(*starts.last().unwrap_or(&0));
        let spec = |tokens, state_indices, query_start_loc, num_accepted| ConvPart {
            mode: ConvMode::Spec,
            num_tokens: verified,
            tokens,
            state_indices,
            query_start_loc: Some(query_start_loc),
            num_accepted: Some(num_accepted),
            has_initial_states: None,
        };
        if verify_rows.len() == requests.len() {
            // Nothing here is a new tensor: a graph of the step finds its
            // metadata where the caller keeps it.
            let (starts, num_accepted) = (step.all_starts()?, step.num_accepted.shallow_clone()?);
            return Ok(Self {
                num_tokens,
                parts: vec![spec(PartTokens::From(0), slots, starts, num_accepted)],
            });
        }
        // The other requests by length alone: a whole prompt of one token
        // is a decode here, without an initial state.
        let (decode_rows, prefill_rows): (Vec<usize>, Vec<usize>) = rows_of(step.verifies, false)
            .into_iter()
            .partition(|&r| query_lens[r] == 1);
        // token_perm: the tokens to verify, the decodes', the prefills'.
        let mut order = tokens_of(&verify_rows, &query_lens);
        order.extend(tokens_of(&decode_rows, &query_lens));
        order.extend(tokens_of(&prefill_rows, &query_lens));
        let order = Tensor::from_slice_async(&order, &[order.len() as i64], device)?;
        let others = ops::slice(&order, 0, Some(verified), None)?;
        let mut parts = vec![spec(
            PartTokens::At(ops::slice(&order, 0, None, Some(verified))?),
            gather_rows(&slots, &verify_rows, device)?,
            Tensor::from_slice_async(&starts, &[starts.len() as i64], device)?,
            gather_rows(step.num_accepted, &verify_rows, device)?,
        )];
        let of =
            |rows: &[usize]| -> Vec<PleRequest> { rows.iter().map(|&r| requests[r]).collect() };
        let other_rows: Vec<usize> = decode_rows.iter().chain(&prefill_rows).copied().collect();
        parts.extend(unverified_parts(
            &of(&decode_rows),
            &of(&prefill_rows),
            &gather_rows(&slots, &other_rows, device)?,
            &|start, end| {
                Ok(PartTokens::At(ops::slice(
                    &others,
                    0,
                    Some(start),
                    Some(end),
                )?))
            },
            device,
        )?);
        Ok(Self { num_tokens, parts })
    }

    /// Adds the metadata to the step's signature. False for a step with a
    /// request that verifies no drafts: no graph runs it.
    pub(crate) fn sign(&self, signature: &mut StepSignature) -> Result<bool> {
        let [ConvPart {
            mode: ConvMode::Spec,
            tokens: PartTokens::From(0),
            state_indices,
            query_start_loc: Some(query_start_loc),
            num_accepted: Some(num_accepted),
            ..
        }] = &self.parts[..]
        else {
            return Ok(false);
        };
        signature.number("PLE tokens", self.num_tokens);
        signature.tensor("PLE state slots", state_indices)?;
        signature.tensor("PLE query starts", query_start_loc)?;
        signature.tensor("PLE accepted tokens", num_accepted)?;
        Ok(true)
    }

    /// Whether the step has no prefills.
    pub fn is_decode(&self) -> bool {
        self.parts.iter().all(|p| p.mode != ConvMode::Prefill)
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
    /// `[rows, ple_embed_dim]`: returns the new multi-stream state
    /// `[rows, hc_count * hidden]`, with the step's tokens first, and updates
    /// the requests' conv state.
    pub(crate) fn forward(
        &self,
        rt: &Runtime,
        hidden_states: &Tensor,
        embeddings: &Tensor,
        state: &PleState,
        meta: &PleMetadata,
        cores: &mut Cores<'_>,
    ) -> Result<Tensor> {
        let channels = self.dims.channels();
        let sizes = hidden_states.sizes()?;
        let rows = sizes.first().copied().unwrap_or(0);
        if rows < meta.num_tokens || sizes != [rows, channels] || !hidden_states.is_contiguous()? {
            return Err(Error::new(format!(
                "{}: state {sizes:?}, expected contiguous [>= {}, {channels}]",
                self.name, meta.num_tokens
            )));
        }
        if embeddings.sizes()? != [rows, self.dims.embed_dim]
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
        let inputs = || {
            Ok(PleCore {
                inputs: conv_input.shallow_clone()?,
                residual: gated.shallow_clone()?,
                outer_residual: hidden_states.shallow_clone()?,
            })
        };
        cores.run(
            || inputs().map(Core::Ple),
            || self.run_core(rt, &inputs()?, state, meta),
        )?;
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
    /// outer_residual`, once per part of the step. In decode mode the conv
    /// kernel updates the state too, else the writeback kernel does.
    pub(crate) fn run_core(
        &self,
        rt: &Runtime,
        core: &PleCore,
        state: &PleState,
        meta: &PleMetadata,
    ) -> Result<()> {
        let of_tokens = |t: &Tensor| rows_of_tokens(t, 0, meta.num_tokens);
        let inputs = &of_tokens(&core.inputs)?;
        let residual = &of_tokens(&core.residual)?;
        let outer_residual = &of_tokens(&core.outer_residual)?;
        // conv1d.weight.squeeze(1).to(dtype)
        let weights = ops::to_dtype(&ops::squeeze_dim(&self.w.conv1d, 1)?, PARAM_DTYPE)?;
        for part in &meta.parts {
            let rows = |t: &Tensor| -> Result<Tensor> {
                match part.tokens {
                    PartTokens::From(start) if part.num_tokens < meta.num_tokens => {
                        ops::slice(t, 0, Some(start), Some(start + part.num_tokens))
                    }
                    _ => t.shallow_clone(),
                }
            };
            self.conv_rows(
                rt,
                part,
                [&rows(inputs)?, &rows(residual)?, &rows(outer_residual)?],
                &weights,
                state,
            )?;
        }
        Ok(())
    }

    /// One `ple_conv` call: the conv kernel, and except in decode mode the
    /// state writeback.
    fn conv_rows(
        &self,
        rt: &Runtime,
        part: &ConvPart,
        [inputs, residual, outer_residual]: [&Tensor; 3],
        weights: &Tensor,
        state: &PleState,
    ) -> Result<()> {
        let channels = self.dims.channels();
        let state_len = self.dims.state_len();
        let sizes = state.conv.sizes()?;
        let [_, state_channels, window] = sizes[..] else {
            return Err(Error::new(format!("conv_state of sizes {sizes:?}")));
        };
        // spec_query_len = num_spec + 1: the state keeps num_spec rows
        // more than the conv reads.
        let spec_query_len = match part.mode {
            ConvMode::Spec => window - state_len + 1,
            ConvMode::Decode | ConvMode::Prefill => 1,
        };
        let state_width = state_len + spec_query_len - 1;
        if state_channels != channels || window < state_width || spec_query_len < 1 {
            return Err(Error::new(format!(
                "conv_state {sizes:?}: expected [slots, {channels}, >= {state_width}]"
            )));
        }
        let strides = state.conv.strides()?;
        let (state_bs, state_cs, state_ws) = (strides[0], strides[1], strides[2]);
        let decode = part.mode == ConvMode::Decode;
        let num_reqs = if decode {
            part.num_tokens
        } else {
            part.state_indices.numel()?
        };
        let num_warps = match part.mode {
            ConvMode::Prefill => 4,
            ConvMode::Spec | ConvMode::Decode => 8,
        };
        // max(num_reqs, 1).bit_length(), and 1 in decode mode.
        let bs_iters = if decode {
            1
        } else {
            i64::from(64 - (num_reqs.max(1) as u64).leading_zeros())
        };
        let state_idx_stride = part.state_indices.strides()?[0];
        let qsl = part
            .query_start_loc
            .as_ref()
            .map_or(TritonArg::None, TritonArg::Tensor);
        let num_accepted = part
            .num_accepted
            .as_ref()
            .map_or(TritonArg::None, TritonArg::Tensor);
        let has_initial = part
            .has_initial_states
            .as_ref()
            .map_or(TritonArg::None, TritonArg::Tensor);
        // Without a token map, state_indices is the placeholder.
        let (token_map, has_token_map) = match &part.tokens {
            PartTokens::From(_) => (&part.state_indices, false),
            PartTokens::At(tokens) => (tokens, true),
        };
        let c_blocks = grid_dim(cdiv(channels, CONV_BLOCK_C))?;
        let options = TritonOptions {
            num_warps,
            num_stages: 3,
        };
        rt.triton_with(
            PLE_CONV,
            [grid_dim(part.num_tokens)?, c_blocks, 1],
            &[
                TritonArg::Tensor(inputs),
                TritonArg::Tensor(&state.conv),
                TritonArg::Tensor(weights),
                TritonArg::Tensor(residual),
                TritonArg::Tensor(outer_residual),
                TritonArg::Tensor(&part.state_indices),
                qsl,
                num_accepted,
                has_initial,
                TritonArg::Tensor(token_map),
                TritonArg::Bool(has_token_map),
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
                TritonArg::Int(spec_query_len),
                TritonArg::Str(part.mode.name()),
                // HAS_INIT, NULL_STATE_ID, FUSE_RESIDUAL
                TritonArg::Bool(part.has_initial_states.is_some()),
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
                TritonArg::Tensor(inputs),
                TritonArg::Tensor(&state.conv),
                TritonArg::Tensor(&part.state_indices),
                qsl,
                num_accepted,
                has_initial,
                TritonArg::Tensor(token_map),
                TritonArg::Bool(has_token_map),
                TritonArg::Int(state_idx_stride),
                TritonArg::Int(state_bs),
                TritonArg::Int(state_ws),
                TritonArg::Int(state_cs),
                TritonArg::Int(channels),
                TritonArg::Int(CONV_BLOCK_C),
                TritonArg::Int(state_len),
                TritonArg::Int(spec_query_len),
                TritonArg::Int(state_width),
                TritonArg::Str(part.mode.name()),
                TritonArg::Bool(part.has_initial_states.is_some()),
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
    fn leading_decodes_follow_the_split() {
        let r = |query_len, num_computed_tokens| PleRequest {
            query_len,
            num_computed_tokens,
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
