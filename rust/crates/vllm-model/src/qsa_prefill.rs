// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The attention of a QSA prefill in mode `fast` (`VLLM_QWEN4_SM75_TUNING`
//! and `VLLM_SM75_QSA_ATTN_CUDA`), in place of the Triton split-k kernel:
//!
//! - [`short_prefill`] for one request with a context of up to 4,096 tokens
//!   (`qsa_short_prefill`, `nvidia/qsa_sm75_prefill.py`): dense score
//!   matrices from `torch.mm`, masked to the selected tokens;
//! - [`launch_paged_wmma`] for the other prefills (`nvidia/ops/
//!   qsa_sm75_paged.py`): the fork's CUDA kernel, which reads the paged cache
//!   like the Triton kernel does and leaves the same partial results.

use vllm_sys::triton::{TritonArg, TritonOptions};
use vllm_sys::{library, Arg, DType, Device, Error, Result, Stream, Tensor};

use crate::ops;
use crate::qsa::{KvCacheDtype, SparseAttention};
use crate::runtime::{cdiv, grid_dim, load_once, next_power_of_2, LoadOnce, Runtime};

const MASKED_SOFTMAX: &str = "vllm.models.qwen4_exp.nvidia.qsa_sm75_prefill._masked_softmax";
const FILL_SELECTION_MASK: &str =
    "vllm.models.qwen4_exp.nvidia.qsa_sm75_prefill._fill_selection_mask";
const UNPACK_NVFP4_ROWS: &str = "vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4._unpack_rows";

/// What an observer of the [`Runtime`] sees when a layer took a way of
/// `fast`: the attention of [`short_prefill`], that of the fork's CUDA
/// kernel, or the scores of cuBLAS.
pub const SHORT_PREFILL: &str = "qsa.short_prefill";
pub const PAGED_WMMA: &str = "qsa.paged_wmma";
pub const CUBLAS_INDEXER: &str = "qsa.cublas_indexer";

/// The longest context of the short prefill.
const SHORT_CONTEXT: i64 = 4096;
/// It runs with more query rows than this.
const SHORT_MIN_ROWS: i64 = 32;
/// The query rows of one score matrix, and the bytes it may take.
const TILE_ROWS: i64 = 256;
const TILE_BYTES: i64 = 8 << 20;

/// What the prefills of mode `fast` keep.
#[derive(Debug)]
pub struct FastPrefill {
    /// `_fp8_lut`: float16 `[256]`, the value of each cache byte.
    lut: Tensor,
}

impl FastPrefill {
    pub fn new(kv_dtype: KvCacheDtype, device: Device) -> Result<Self> {
        // The kernel of `launch_paged_wmma`.
        static LOADED: LoadOnce = LoadOnce::new();
        load_once(&LOADED, library::load_sm75_fork)?;
        Ok(Self {
            lut: byte_values(kv_dtype, device)?,
        })
    }

    pub fn shallow_clone(&self) -> Result<Self> {
        Ok(Self {
            lut: self.lut.shallow_clone()?,
        })
    }
}

/// `_fp8_lut(device, nvfp4)`: what a byte of an fp8 cache decodes to, times
/// 2^-8 like the byte decode of the Triton kernels, and of an NVFP4 cache
/// the scale it stands for.
pub fn byte_values(kv_dtype: KvCacheDtype, device: Device) -> Result<Tensor> {
    let codes = 0..=u8::MAX;
    match kv_dtype {
        KvCacheDtype::Nvfp4 => {
            // Converted on the CPU, as there: a GPU gives other bits for NaN.
            let codes = Tensor::from_slice(&codes.collect::<Vec<u8>>(), &[256], Device::Cpu)?;
            let values = ops::to_dtype(&ops::view_dtype(&codes, DType::F8E4M3)?, DType::F16)?;
            Tensor::from_bytes(&values.to_bytes()?, &[256], DType::F16, device)
        }
        KvCacheDtype::Fp8 => {
            // Sign, exponent and mantissa where float16 has them.
            let bits: Vec<i16> = (codes.map(u16::from))
                .map(|c| ((c & 0x80) << 8) | ((c & 0x78) << 7) | ((c & 7) << 7))
                .map(|bits| i16::from_ne_bytes(bits.to_ne_bytes()))
                .collect();
            let bits = Tensor::from_slice(&bits, &[256], device)?;
            ops::view_dtype(&bits, DType::F16)
        }
    }
}

/// Whether the attention of a prefill step runs as [`short_prefill`]
/// (`Qwen4ExpQSAImpl.forward`). `context_length` is the longest request of
/// the step as the scheduler counts it (`prefill_max_seq_len`).
pub fn is_short_prefill(a: &SparseAttention<'_>, context_length: i64) -> Result<bool> {
    Ok(a.use_prefill_config
        && (1..=SHORT_CONTEXT).contains(&context_length)
        && a.q.sizes()?[0] > SHORT_MIN_ROWS
        && a.block_table.sizes()?[0] == 1
        && a.k_cache.sizes()?[2] == 1)
}

/// `qsa_short_prefill(..., output=out, output_gate=gate)`: the gated
/// attention of one request's rows, in `out` (`[rows, heads, head_dim]`).
/// The K/V of the first `context_length` tokens are gathered from their
/// pages, a tile of queries is scored against all of them, and the selection
/// masks the scores.
pub fn short_prefill(
    rt: &Runtime,
    a: &SparseAttention<'_>,
    context_length: i64,
    out: &Tensor,
    gate: &Tensor,
) -> Result<()> {
    let device = rt.device();
    let sizes = a.q.sizes()?;
    let ([rows, heads, dim], [blocks, page_size, ..]) = (&sizes[..], &a.k_cache.sizes()?[..])
    else {
        return Err(Error::new(format!(
            "QSA short prefill of queries {sizes:?}"
        )));
    };
    let (rows, heads, dim) = (*rows, *heads, *dim);

    let slots = ops::arange(context_length, DType::I64, device)?;
    let page_of_slot = ops::floor_divide(&slots, *page_size)?;
    let table = ops::select(a.block_table, 0, 0)?;
    let pages = ops::to_dtype(&ops::index(&table, &[Some(&page_of_slot)])?, DType::I64)?;
    let valid_pages = ops::logical_and(&ops::ge(&pages, 0)?, &ops::lt(&pages, *blocks)?)?;
    let pages = ops::clamp(&pages, 0, *blocks - 1)?;
    let page_slots = ops::remainder(&slots, *page_size)?;
    // Invalid pages must not contribute NaNs even where nothing selects them.
    let no_page = ops::unsqueeze(&ops::logical_not(&valid_pages)?, 1)?;
    let rows_of = |cache: &Tensor| -> Result<Tensor> {
        let of_head = ops::select(cache, 2, 0)?;
        let rows = ops::index(&of_head, &[Some(&pages), Some(&page_slots)])?;
        ops::masked_fill_(&rows, &no_page, 0)?;
        match a.kv_dtype {
            KvCacheDtype::Nvfp4 => unpack_nvfp4_rows(rt, &rows, dim),
            KvCacheDtype::Fp8 => {
                let half = ops::to_dtype(&ops::view_dtype(&rows, DType::F8E4M3)?, DType::F16)?;
                // The exponent rebias of the sparse kernel's byte decode.
                ops::mul_scalar_(&half, 2f64.powi(-8))?;
                Ok(half)
            }
        }
    };
    let (key, value) = (rows_of(a.k_cache)?, rows_of(a.v_cache)?);
    let log2_e = std::f64::consts::LOG2_E;
    // In the reference's order: the product rounds.
    let (score_scale, value_scale) = match a.kv_dtype {
        KvCacheDtype::Nvfp4 => (log2_e / (dim as f64).sqrt(), 1.0),
        KvCacheDtype::Fp8 => (
            a.k_scale * 256.0 * (1.0 / (dim as f64).sqrt()) * log2_e,
            a.v_scale * 256.0,
        ),
    };

    let lse = ops::empty(&[rows, heads], DType::F32, device)?;
    let gate = ops::view(gate, &sizes)?;
    let entries = a.logical_indices.sizes()?[1] - 1;
    let keys = ops::transpose(&key, 0, 1)?;
    let tile_rows = TILE_ROWS.min((TILE_BYTES / (4 * heads * context_length)).max(1));
    let mut start = 0;
    while start < rows {
        let len = tile_rows.min(rows - start);
        let tile = |t: &Tensor| ops::narrow(t, 0, start, len);
        let selection = tile(a.logical_indices)?;
        let mask = ops::zeros(&[len, context_length], DType::Bool, device)?;
        rt.triton_with(
            FILL_SELECTION_MASK,
            [grid_dim(len)?, 1, 1],
            &[
                TritonArg::Tensor(&selection),
                TritonArg::Tensor(&valid_pages),
                TritonArg::Tensor(&mask),
                TritonArg::Int(selection.strides()?[0]),
                TritonArg::Int(entries),
                TritonArg::Int(context_length),
                TritonArg::Int(next_power_of_2(entries)),
            ],
            TritonOptions {
                num_warps: 8,
                ..TritonOptions::default()
            },
        )?;
        let queries = ops::reshape(&tile(a.q)?, &[-1, dim])?;
        let scores = ops::mm_out_dtype(&queries, &keys, DType::F32)?;
        let probs = ops::empty_like_dtype(&scores, a.q.dtype()?)?;
        let scale = ops::empty(&[len, heads, 1], DType::F32, device)?;
        rt.triton_with(
            MASKED_SOFTMAX,
            [grid_dim(len * heads)?, 1, 1],
            &[
                TritonArg::Tensor(&scores),
                TritonArg::Tensor(&mask),
                TritonArg::Tensor(&probs),
                TritonArg::Tensor(&scale),
                TritonArg::Tensor(&tile(&lse)?),
                TritonArg::Float(score_scale),
                TritonArg::Float(value_scale),
                TritonArg::Int(heads),
                TritonArg::Int(context_length),
                TritonArg::Int(mask.strides()?[0]),
                TritonArg::Int(next_power_of_2(context_length)),
            ],
            TritonOptions {
                num_warps: 4,
                ..TritonOptions::default()
            },
        )?;
        let answers = ops::mm_out_dtype(&probs, &value, DType::F32)?;
        let answers = ops::reshape(&answers, &[len, heads, dim])?;
        ops::mul_(&answers, &scale)?;
        let gates = ops::sigmoid(&ops::to_dtype(&tile(&gate)?, DType::F32)?)?;
        ops::mul_(&answers, &gates)?;
        ops::copy_(&tile(out)?, &answers, false)?;
        start += len;
    }
    if rt.observing() {
        rt.observe(SHORT_PREFILL, &[out])?;
    }
    Ok(())
}

/// `unpack_nvfp4_rows(packed, head_dim)`: the NVFP4 cache rows
/// `[rows, bytes]` as float16 `[rows, head_dim]`.
fn unpack_nvfp4_rows(rt: &Runtime, packed: &Tensor, head_dim: i64) -> Result<Tensor> {
    let rows = packed.sizes()?[0];
    let output = ops::empty(&[rows, head_dim], DType::F16, rt.device())?;
    rt.triton_with(
        UNPACK_NVFP4_ROWS,
        [grid_dim(cdiv(rows, 16))?, 1, 1],
        &[
            TritonArg::Tensor(packed),
            TritonArg::Tensor(&output),
            TritonArg::Int(rows),
            TritonArg::Int(head_dim),
        ],
        TritonOptions {
            num_warps: 4,
            ..TritonOptions::default()
        },
    )?;
    Ok(output)
}

/// Where the split-k attention leaves its results, and its scales.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Splits<'a> {
    pub partial_output: &'a Tensor,
    pub partial_lse: &'a Tensor,
    pub out: &'a Tensor,
    pub gate: &'a Tensor,
    pub softmax_scale: f64,
    pub output_scale: f64,
    pub num_splits: i64,
    pub return_lse: bool,
}

/// `launch_paged_wmma`: the split-k attention with the fork's CUDA kernel.
/// False, with nothing launched, for a step or a cache it does not take: the
/// Triton kernel then runs.
pub(crate) fn launch_paged_wmma(
    rt: &Runtime,
    fast: &FastPrefill,
    a: &SparseAttention<'_>,
    splits: &Splits<'_>,
) -> Result<bool> {
    let (q, cache) = (a.q.sizes()?, a.k_cache.sizes()?);
    let selection_width = a.logical_indices.sizes()?[1] - 1;
    let takes = a.use_prefill_config
        && a.q.dtype()? == DType::F16
        && q[2] == 256
        && q[1] / cache[2] <= 8
        && splits.num_splits <= cdiv(selection_width, 32)
        && !Stream::current(rt.device_index())?.is_capturing()?;
    if !takes {
        return Ok(false);
    }
    for cache in [a.k_cache, a.v_cache] {
        // Bytes: the caches are uint8.
        if cache.data_ptr()? % 16 != 0 || cache.strides()?[..3].iter().any(|s| s % 16 != 0) {
            return Ok(false);
        }
    }
    ops::call_void(
        "sm75_fork::qsa_attn_wmma_launch",
        "",
        &[
            Arg::Tensor(a.q),
            Arg::Tensor(a.k_cache),
            Arg::Tensor(a.v_cache),
            Arg::Tensor(a.logical_indices),
            Arg::Tensor(a.block_table),
            Arg::Tensor(a.token_to_req),
            Arg::Tensor(splits.partial_output),
            Arg::Tensor(splits.partial_lse),
            Arg::Tensor(splits.out),
            Arg::Tensor(splits.gate),
            Arg::Double(splits.softmax_scale),
            Arg::Double(splits.output_scale),
            Arg::Int(splits.num_splits),
            Arg::Bool(splits.return_lse),
            Arg::Tensor(&fast.lut),
        ],
    )?;
    if rt.observing() {
        rt.observe(PAGED_WMMA, &[splits.partial_output, splits.partial_lse])?;
    }
    Ok(true)
}
