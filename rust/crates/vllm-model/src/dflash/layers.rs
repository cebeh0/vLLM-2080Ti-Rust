// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The decoder layers of the DFlash2 draft (`models/qwen3_dflash2.py`,
//! `models/qwen3_dflash.py`): attention with a sliding window over the
//! draft's own K/V and an MLP, each between the two sides of a causal
//! convolution over the block of a request (anchor and mask tokens) whose
//! kernel is predicted per token.
//!
//! The attention is vLLM's Triton backend (`TRITON_ATTN`) in its split-K
//! form: every query head's window is cut into 16 segments whose partial
//! softmax sums a second kernel combines.

use vllm_sys::dist::TpCommunicator;
use vllm_sys::triton::{TritonArg, TritonOptions};
use vllm_sys::{Arg, DType, Error, Result, Tensor};

use super::config::DraftConfig;
use super::sm75::{Mlp, ResidualNorm, RESIDUAL_GAIN};
use super::weights::{ConvWeights, DraftLayerWeights};
use crate::ops;
use crate::pages::Pages;
use crate::runtime::{cdiv, grid_dim, next_power_of_2, Runtime};
use crate::weights::TpRank;

const GROUPED_CONV: &str = "vllm.model_executor.models.qwen3_dflash2._dflash2_grouped_conv_kernel";
const RESHAPE_AND_CACHE: &str =
    "vllm.v1.attention.ops.triton_reshape_and_cache_flash.reshape_and_cache_kernel_flash";
const UNIFIED_ATTENTION: &str =
    "vllm.v1.attention.ops.triton_unified_attention.kernel_unified_attention";
const REDUCE_SEGMENTS: &str = "vllm.v1.attention.ops.triton_unified_attention.reduce_segments";

/// `NUM_PAR_SOFTMAX_SEGMENTS`.
const SEGMENTS: i64 = 16;
/// `TILE_SIZE_DECODE`: K/V rows a split-K tile loads.
const TILE_SIZE: i64 = 16;
/// `BLOCK_M`: rows of (query token, head) pairs a program computes.
const BLOCK_M: i64 = 16;
/// The query blocks up to which the backend splits K
/// (`seq_threshold_3D = 128 // num_heads_kv`).
const SPLIT_K_BLOCKS: i64 = 128;
/// `MAX_3D_QUERY_LEN`-independent bounds of FP8 the kernels take as
/// constants although no FP8 is computed.
const FP8_RANGE: (f64, f64) = (-448.0, 448.0);
/// `TILE_SIZE` limit of the K/V write below compute capability 9.0.
const MAX_WRITE_TILE: i64 = 512;

fn err(msg: impl Into<String>) -> Error {
    Error::new(format!("DFlash2: {}", msg.into()))
}

/// The K/V of one draft layer in its KV-cache group's blocks, float16:
/// `[blocks, block_size, kv_heads, head_dim]` views of rows that hold a
/// head's key and, behind it, its value.
#[derive(Debug)]
pub struct DraftCache {
    pub key: Tensor,
    pub value: Tensor,
    pub block_size: i64,
}

impl DraftCache {
    /// The layer whose rows begin at byte `offset` of each page.
    pub fn in_pages(
        pages: &Pages<'_>,
        offset: i64,
        block_size: i64,
        kv_heads: i64,
        head_dim: i64,
    ) -> Result<Self> {
        let element = 2;
        let head = 2 * head_dim;
        let row = kv_heads * head;
        let start = pages.region("draft K/V", offset, block_size * row * element, element)?;
        let elements = pages.elements(DType::F16)?;
        let sizes = [pages.blocks(), block_size, kv_heads, head_dim];
        let strides = [pages.page_bytes() / element, row, head, 1];
        let start = start / element;
        Ok(Self {
            key: ops::as_strided(&elements, &sizes, &strides, start)?,
            value: ops::as_strided(&elements, &sizes, &strides, start + head_dim)?,
            block_size,
        })
    }

    /// `triton_reshape_and_cache_flash` of K and V `[rows, heads, dim]` at
    /// `slots` (int64); a row with slot -1 is not written.
    pub fn write(
        &self,
        rt: &Runtime,
        key: &Tensor,
        value: &Tensor,
        slots: &Tensor,
        scales: &KvScales,
    ) -> Result<()> {
        let sizes = key.sizes()?;
        let [rows, heads, head_dim] = sizes[..] else {
            return Err(err(format!("keys of shape {sizes:?}")));
        };
        if value.sizes()? != sizes || slots.sizes()? != [rows] {
            return Err(err(format!(
                "{rows} keys, values {:?} at slots {:?}",
                value.sizes()?,
                slots.sizes()?
            )));
        }
        let n = heads * head_dim;
        let tile = MAX_WRITE_TILE.min(next_power_of_2(n));
        let strides = self.key.strides()?;
        rt.triton_with(
            RESHAPE_AND_CACHE,
            [grid_dim(rows)?, grid_dim(cdiv(n, tile))?, 1],
            &[
                TritonArg::Tensor(key),
                TritonArg::Tensor(value),
                TritonArg::Tensor(&self.key),
                TritonArg::Tensor(&self.value),
                TritonArg::Tensor(slots),
                TritonArg::Tensor(&scales.key),
                TritonArg::Tensor(&scales.value),
                TritonArg::Int(key.strides()?[0]),
                TritonArg::Int(value.strides()?[0]),
                TritonArg::Int(strides[0]),
                TritonArg::Int(strides[2]),
                TritonArg::Int(0),
                TritonArg::Int(0),
                TritonArg::Int(strides[1]),
                TritonArg::Int(heads),
                TritonArg::Int(head_dim),
                TritonArg::Int(self.block_size),
                TritonArg::Int(1),
                TritonArg::Bool(false),
                TritonArg::Int(0),
                TritonArg::Bool(false),
                TritonArg::Int(tile),
            ],
            TritonOptions {
                num_warps: 16,
                num_stages: 10,
            },
        )
    }
}

/// The attention's `_k_scale` and `_v_scale` buffers: 1.0, since the
/// checkpoint has none and the cache is not quantized.
#[derive(Debug)]
pub struct KvScales {
    pub key: Tensor,
    pub value: Tensor,
}

impl KvScales {
    pub fn unit(rt: &Runtime) -> Result<Self> {
        let one = || ops::full(&[], 1.0, DType::F32, rt.device());
        Ok(Self {
            key: one()?,
            value: one()?,
        })
    }
}

/// `TritonAttentionMetadataBuilder`'s buffers for the split-K segments,
/// shared by all layers.
#[derive(Debug)]
pub struct SplitKScratch {
    output: Tensor,
    max: Tensor,
    exp_sum: Tensor,
}

impl SplitKScratch {
    /// Room for `rows` query tokens of `heads` heads.
    pub fn new(rt: &Runtime, rows: i64, heads: i64, head_dim: i64) -> Result<Self> {
        let empty = |sizes: &[i64]| ops::empty(sizes, DType::F32, rt.device());
        Ok(Self {
            output: empty(&[rows, heads, SEGMENTS, next_power_of_2(head_dim)])?,
            max: empty(&[rows, heads, SEGMENTS])?,
            exp_sum: empty(&[rows, heads, SEGMENTS])?,
        })
    }
}

/// What the attention of a pass needs besides the tokens.
#[derive(Debug, Clone, Copy)]
pub struct AttentionBatch<'a> {
    pub num_reqs: i64,
    /// int64 `[tokens]`: the query tokens' positions.
    pub positions: &'a Tensor,
    /// int64 `[tokens]`: where their K/V go, -1 for nowhere.
    pub slots: &'a Tensor,
    /// int32 `[requests, width]`: the draft group's blocks.
    pub block_table: &'a Tensor,
    /// int32 `[requests]`: tokens before and in the pass.
    pub seq_lens: &'a Tensor,
    /// int32 `[requests + 1]`.
    pub query_start_loc: &'a Tensor,
    pub scales: &'a KvScales,
    pub scratch: &'a SplitKScratch,
}

/// `_C::rms_norm` over the last dimension; with a 2-D weight, one row per
/// index of the first.
pub(super) fn rms_norm(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let out = ops::empty_like(x)?;
    ops::call_void(
        "_C::rms_norm",
        "",
        &[
            Arg::Tensor(&out),
            Arg::Tensor(x),
            Arg::Tensor(weight),
            Arg::Double(eps),
        ],
    )?;
    Ok(out)
}

/// `_C::rotary_embedding` in place, on `[tokens, heads * head_dim]` rows of
/// `query` and, if given, `key`.
pub(super) fn rotary_embedding(
    positions: &Tensor,
    query: &Tensor,
    key: Option<&Tensor>,
    head_dim: i64,
    cos_sin: &Tensor,
) -> Result<()> {
    ops::call_void(
        "_C::rotary_embedding",
        "",
        &[
            Arg::Tensor(positions),
            Arg::Tensor(query),
            key.map_or(Arg::None, Arg::Tensor),
            Arg::Int(head_dim),
            Arg::Tensor(cos_sin),
            Arg::Bool(true),  // NeoX style
            Arg::Int(0),      // rope_dim_offset
            Arg::Bool(false), // inverse
        ],
    )
}

/// `DFlashGroupedConv`.
#[derive(Debug)]
pub struct GroupedConv<'w> {
    name: String,
    /// The base kernel of each side, `[taps, hidden]`.
    base: [Tensor; 2],
    kernel_projection: &'w Tensor,
    taps: i64,
    groups: i64,
    group_size: i64,
    /// Tokens of one request in the pass; the convolution does not reach
    /// over their first.
    block_size: i64,
}

impl<'w> GroupedConv<'w> {
    fn new(name: String, w: &'w ConvWeights, c: &DraftConfig, block_size: i64) -> Result<Self> {
        Ok(Self {
            name,
            base: [
                ops::select(&w.base_kernel, 0, 0)?,
                ops::select(&w.base_kernel, 0, 1)?,
            ],
            kernel_projection: &w.kernel_projection,
            taps: c.conv_kernel_size,
            groups: c.conv_groups(),
            group_size: c.conv_group_size,
            block_size,
        })
    }

    /// `prepare`: the module's input, convolved, and the correction of the
    /// kernel its output will be convolved with.
    fn prepare(&self, rt: &Runtime, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let rows = x.sizes()?[0];
        let projected = ops::linear(x, self.kernel_projection)?;
        rt.observe(&format!("{}.kernel_projection", self.name), &[&projected])?;
        let coefficients = ops::reshape(&projected, &[rows, 2, self.taps, self.groups])?;
        let before = ops::select(&coefficients, 1, 0)?;
        let after = ops::select(&coefficients, 1, 1)?;
        let out = self.convolve(rt, x, &before, 0, x.dtype()?)?;
        rt.observe(&format!("{}.prepare", self.name), &[&out, &after])?;
        Ok((out, after))
    }

    /// `finish`: the module's output, convolved, in float32 (the dtype of
    /// the residual stream).
    fn finish(&self, rt: &Runtime, x: &Tensor, coefficients: &Tensor) -> Result<Tensor> {
        let out = self.convolve(rt, x, coefficients, 1, DType::F32)?;
        rt.observe(&format!("{}.finish", self.name), &[&out])?;
        Ok(out)
    }

    /// `dflash2_grouped_conv_impl`.
    fn convolve(
        &self,
        rt: &Runtime,
        x: &Tensor,
        delta: &Tensor,
        side: usize,
        dtype: DType,
    ) -> Result<Tensor> {
        let base = &self.base[side];
        let sizes = x.sizes()?;
        let [rows, channels] = sizes[..] else {
            return Err(err(format!("convolution over {sizes:?}")));
        };
        let output = ops::empty_like_dtype(x, dtype)?;
        let element_block = if rows >= 128 && channels % 1024 == 0 {
            1024
        } else {
            512
        };
        let delta_strides = delta.strides()?;
        rt.triton(
            GROUPED_CONV,
            [grid_dim(rows * cdiv(channels, element_block))?, 1, 1],
            &[
                TritonArg::Tensor(x),
                TritonArg::Tensor(delta),
                TritonArg::Tensor(base),
                TritonArg::Tensor(&output),
                TritonArg::Int(x.strides()?[0]),
                TritonArg::Int(delta_strides[0]),
                TritonArg::Int(delta_strides[1]),
                TritonArg::Int(base.strides()?[0]),
                TritonArg::Int(output.strides()?[0]),
                TritonArg::Int(channels),
                TritonArg::Int(self.block_size),
                TritonArg::Int(self.group_size),
                TritonArg::Int(self.taps),
                TritonArg::Int(element_block),
            ],
        )?;
        Ok(output)
    }
}

/// `DFlashQwen3Attention` of one layer: the query tokens of a pass over the
/// draft's K/V, which hold the context's already.
#[derive(Debug)]
pub struct DraftAttention<'w> {
    name: String,
    qkv_proj: &'w Tensor,
    o_proj: &'w Tensor,
    q_norm: &'w Tensor,
    k_norm: &'w Tensor,
    cos_sin: &'w Tensor,
    heads: i64,
    kv_heads: i64,
    head_dim: i64,
    window: i64,
    eps: f64,
    cache: DraftCache,
}

impl DraftAttention<'_> {
    pub fn cache(&self) -> &DraftCache {
        &self.cache
    }

    fn forward(
        &self,
        rt: &Runtime,
        comm: &TpCommunicator,
        batch: &AttentionBatch<'_>,
        x: &Tensor,
    ) -> Result<Tensor> {
        let name = &self.name;
        let (q_size, kv_size) = (self.heads * self.head_dim, self.kv_heads * self.head_dim);
        let qkv = ops::linear(x, self.qkv_proj)?;
        rt.observe(&format!("{name}.qkv_proj"), &[&qkv])?;
        let parts = ops::split_with_sizes(&qkv, &[q_size, kv_size, kv_size], -1)?;
        let [q, k, v] = &parts[..] else {
            return Err(err(format!("q, k and v in {} parts", parts.len())));
        };
        let rows = x.sizes()?[0];
        let by_head = |t: &Tensor, heads| ops::view(t, &[rows, heads, self.head_dim]);
        let q = rms_norm(&by_head(q, self.heads)?, self.q_norm, self.eps)?;
        rt.observe(&format!("{name}.q_norm"), &[&q])?;
        let k = rms_norm(&by_head(k, self.kv_heads)?, self.k_norm, self.eps)?;
        rt.observe(&format!("{name}.k_norm"), &[&k])?;
        let q_flat = ops::view(&q, &[rows, q_size])?;
        let k_flat = ops::view(&k, &[rows, kv_size])?;
        rotary_embedding(
            batch.positions,
            &q_flat,
            Some(&k_flat),
            self.head_dim,
            self.cos_sin,
        )?;
        rt.observe(&format!("{name}.rotary_emb"), &[&q_flat, &k_flat])?;

        let attended = ops::new_empty(&q, &[rows, q_size])?;
        self.cache.write(
            rt,
            &k,
            &by_head(v, self.kv_heads)?,
            batch.slots,
            batch.scales,
        )?;
        self.attend(rt, batch, &q, &by_head(&attended, self.heads)?)?;
        rt.observe(&format!("{name}.attn"), &[&attended])?;
        // `output_input_scale`: into the range of FP16's residual parts.
        let scaled = ops::div_scalar(&attended, RESIDUAL_GAIN)?;
        let out = comm.all_reduce(&ops::linear(&scaled, self.o_proj)?)?;
        rt.observe(&format!("{name}.o_proj"), &[&out])?;
        rt.observe(name, &[&out])?;
        Ok(out)
    }

    /// `unified_attention`: `kernel_unified_attention` in its split-K form,
    /// then `reduce_segments`.
    fn attend(
        &self,
        rt: &Runtime,
        batch: &AttentionBatch<'_>,
        q: &Tensor,
        out: &Tensor,
    ) -> Result<()> {
        let rows = q.sizes()?[0];
        let n = batch.num_reqs;
        let queries_per_kv = self.heads / self.kv_heads;
        let block_q = BLOCK_M / queries_per_kv;
        if BLOCK_M % queries_per_kv != 0 {
            return Err(err(format!("{queries_per_kv} query heads per K/V head")));
        }
        // Every request has as many query tokens. More query blocks than
        // the threshold, or than the scratch has rows, and the reference
        // takes the kernel's 2-D form, which no route is built with.
        let blocks = n * cdiv(rows / n, block_q);
        if blocks > SPLIT_K_BLOCKS / self.kv_heads
            || batch.scratch.max.sizes()?[0] < rows
            || batch.block_table.sizes()?[0] != n
        {
            return Err(err(format!(
                "attention of {n} requests with {rows} query tokens, block table {:?}",
                batch.block_table.sizes()?
            )));
        }
        let descale = [n, self.kv_heads];
        let k_descale = ops::expand(&batch.scales.key, &descale)?;
        let v_descale = ops::expand(&batch.scales.value, &descale)?;
        let head_padded = next_power_of_2(self.head_dim);
        let block_table_stride = batch.block_table.strides()?[0];
        let (qs, os) = (q.strides()?, out.strides()?);
        let (ks, vs) = (self.cache.key.strides()?, self.cache.value.strides()?);
        let no = TritonArg::Bool(false);
        let int = TritonArg::Int;
        let scratch = batch.scratch;

        let mut args = vec![
            TritonArg::Tensor(out),
            TritonArg::Tensor(q),
            TritonArg::Tensor(&self.cache.key),
            TritonArg::Tensor(&self.cache.value),
            TritonArg::None, // sinks
            TritonArg::Tensor(batch.block_table),
            TritonArg::Tensor(batch.seq_lens),
            TritonArg::None, // ALiBi slopes
            TritonArg::None, // relative position bias
            TritonArg::Float((self.head_dim as f64).powf(-0.5)),
            TritonArg::None, // q descale
            TritonArg::Tensor(&k_descale),
            TritonArg::Tensor(&v_descale),
            TritonArg::Float(1.0),
            int(0), // softcap
            int(self.heads),
            int(queries_per_kv),
            int(block_table_stride),
            int(qs[0]),
            int(qs[1]),
            int(os[0]),
            int(os[1]),
            int(0), // bias stride
            int(self.cache.block_size),
            int(TILE_SIZE),
            int(self.head_dim),
            int(head_padded),
            // ALiBi slopes, their square root, bias, softcap, sinks.
            no,
            no,
            no,
            no,
            no,
            int(self.window),
            TritonArg::Bool(true), // causal
            no,                    // causal per request
            TritonArg::None,
            no, // multimodal prefix
            int(0),
            TritonArg::None,
            // Prefix lengths of R-SWA, which is off.
            TritonArg::Tensor(batch.seq_lens),
            int(0),
            no,
        ];
        args.extend(ks.iter().chain(&vs).map(|&s| int(s)));
        args.extend([
            TritonArg::Tensor(batch.query_start_loc),
            int(block_q),
            int(n),
            int(BLOCK_M),
            int(SEGMENTS),
            no,                    // FP8 output
            TritonArg::Bool(true), // split-K
            TritonArg::Tensor(&scratch.output),
            TritonArg::Tensor(&scratch.max),
            TritonArg::Tensor(&scratch.exp_sum),
        ]);
        // Scale caches of a quantized cache and their strides.
        args.extend([TritonArg::None; 8]);
        args.extend([
            int(0), // KVQuantMode.NONE
            TritonArg::Float(FP8_RANGE.0),
            TritonArg::Float(FP8_RANGE.1),
            int(-1), // chunked attention
            int(-1),
            // Tensor descriptors (2), FP8 queries, multimodal prefix clamp.
            no,
            no,
            no,
            no,
        ]);
        rt.triton(
            UNIFIED_ATTENTION,
            [
                grid_dim(rows / block_q + n)?,
                grid_dim(self.kv_heads)?,
                grid_dim(SEGMENTS)?,
            ],
            &args,
        )?;
        rt.triton(
            REDUCE_SEGMENTS,
            [grid_dim(rows)?, grid_dim(self.heads)?, 1],
            &[
                TritonArg::Tensor(out),
                TritonArg::Tensor(&scratch.output),
                TritonArg::Tensor(&scratch.max),
                TritonArg::Tensor(&scratch.exp_sum),
                TritonArg::Tensor(batch.seq_lens),
                int(n),
                int(self.heads),
                TritonArg::Float(1.0),
                int(os[0]),
                int(os[1]),
                int(block_table_stride),
                int(TILE_SIZE),
                int(self.head_dim),
                int(head_padded),
                TritonArg::Tensor(batch.query_start_loc),
                int(block_q),
                int(SEGMENTS),
                no,
                TritonArg::Float(FP8_RANGE.0),
                TritonArg::Float(FP8_RANGE.1),
                int(self.window),
            ],
        )
    }
}

/// `DFlash2Qwen3DecoderLayer` with the SM75 transport.
#[derive(Debug)]
pub struct DraftLayer<'w> {
    name: String,
    input_layernorm: ResidualNorm<'w>,
    attention_conv: GroupedConv<'w>,
    self_attn: DraftAttention<'w>,
    post_attention_layernorm: ResidualNorm<'w>,
    mlp_conv: GroupedConv<'w>,
    mlp: Mlp<'w>,
}

impl<'w> DraftLayer<'w> {
    /// Layer `l`; `block_size` tokens per request and pass.
    pub(super) fn new(
        l: usize,
        w: &'w DraftLayerWeights,
        cos_sin: &'w Tensor,
        c: &DraftConfig,
        tp: TpRank,
        block_size: i64,
        cache: DraftCache,
    ) -> Result<Self> {
        let name = format!("draft.layers.{l}");
        let world = i64::try_from(tp.world).map_err(|_| err("TP size"))?;
        let heads = c.num_attention_heads / world;
        let kv_heads = c.kv_heads_per_rank(tp)?;
        let expected = [
            (&cache.key, [cache.block_size, kv_heads, c.head_dim]),
            (&cache.value, [cache.block_size, kv_heads, c.head_dim]),
        ];
        for (t, sizes) in expected {
            if t.sizes()?[1..] != sizes || t.dtype()? != DType::F16 {
                return Err(err(format!(
                    "layer {l}: a cache of {:?} {:?} for blocks of {sizes:?}",
                    t.sizes()?,
                    t.dtype()?
                )));
            }
        }
        Ok(Self {
            input_layernorm: ResidualNorm::new(&w.input_layernorm, c.rms_norm_eps),
            attention_conv: GroupedConv::new(
                format!("{name}.attention_conv"),
                &w.attention_conv,
                c,
                block_size,
            )?,
            self_attn: DraftAttention {
                name: format!("{name}.self_attn"),
                qkv_proj: &w.qkv_proj,
                o_proj: &w.o_proj,
                q_norm: &w.q_norm,
                k_norm: &w.k_norm,
                cos_sin,
                heads,
                kv_heads,
                head_dim: c.head_dim,
                window: c.sliding_window,
                eps: c.rms_norm_eps,
                cache,
            },
            post_attention_layernorm: ResidualNorm::new(
                &w.post_attention_layernorm,
                c.rms_norm_eps,
            ),
            mlp_conv: GroupedConv::new(format!("{name}.mlp_conv"), &w.mlp_conv, c, block_size)?,
            mlp: Mlp::new(
                format!("{name}.mlp"),
                &w.gate_up_proj,
                &w.down_proj,
                w.down_proj_l2_bound,
                tp.world,
            ),
            name,
        })
    }

    pub fn self_attn(&self) -> &DraftAttention<'w> {
        &self.self_attn
    }

    pub fn mlp(&self) -> &Mlp<'w> {
        &self.mlp
    }

    /// The layer on `hidden` and, behind the first layer, the residual
    /// stream; returns both for the next.
    pub(super) fn forward(
        &self,
        rt: &Runtime,
        comm: &TpCommunicator,
        batch: &AttentionBatch<'_>,
        hidden: &Tensor,
        residual: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        let name = &self.name;
        let norm = format!("{name}.input_layernorm");
        let (x, residual) = match residual {
            None => {
                let x = self.input_layernorm.forward(rt, hidden)?;
                rt.observe(&norm, &[&x])?;
                (x, hidden.shallow_clone()?)
            }
            Some(r) => {
                let (x, r) = self.input_layernorm.with_residual(rt, hidden, r)?;
                rt.observe(&norm, &[&x, &r])?;
                (x, r)
            }
        };
        let (x, after) = self.attention_conv.prepare(rt, &x)?;
        let x = self.self_attn.forward(rt, comm, batch, &x)?;
        let x = self.attention_conv.finish(rt, &x, &after)?;
        let (x, residual) = self
            .post_attention_layernorm
            .with_residual(rt, &x, &residual)?;
        rt.observe(
            &format!("{name}.post_attention_layernorm"),
            &[&x, &residual],
        )?;
        let (x, after) = self.mlp_conv.prepare(rt, &x)?;
        let x = self.mlp.forward(rt, comm, &x)?;
        let x = self.mlp_conv.finish(rt, &x, &after)?;
        rt.observe(name, &[&x, &residual])?;
        Ok((x, residual))
    }
}
