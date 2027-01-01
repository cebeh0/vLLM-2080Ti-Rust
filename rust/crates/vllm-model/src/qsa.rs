// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! `Qwen4ExpQSAAttention`, the indexed sparse attention of the QSA layers
//! (`models/qwen4_exp/nvidia/qsa.py`), on the path the reference takes on
//! SM75 with fp16 activations and the fp8 or NVFP4 KV cache:
//!
//! - `qkv_proj` with the indexer projection fused in, then
//!   `fused_qk_rmsnorm_rope_gate` (Gemma RMSNorm of q and k, partial NeoX
//!   M-RoPE, the raw output gate);
//! - the unfused indexer (`QSAIndexer.forward`, `nvidia/qsa_indexer.py`):
//!   FlashInfer `gemma_rmsnorm` and `triton_mrope` on its queries, the
//!   4-token compression of its keys through the raw-key ring, the cache
//!   stores, the block scores (`_qsa_mqa_paged_{prefill,uniform}_kernel`),
//!   `persistent_topk` and the expansion to token indices;
//! - the K/V write, `reshape_and_cache_flash` into the e4m3 cache or
//!   `store_nvfp4` (`nvidia/ops/qsa_nvfp4.py`), and the split-k sparse
//!   attention over the selected tokens with the sigmoid gate
//!   (`qsa_sparse_paged_attention`, `nvidia/ops/qsa.py`);
//! - `o_proj` and the all-reduce.
//!
//! The kernel configurations are those the reference selects on SM75
//! (`_select_config`, `_prefill_logits`, `_decode_kernel_launch`). Not part
//! of this path: the fused prepare (`use_fused_qsa_prepare`, bf16 only on
//! SM75).
//!
//! The environment switches of mode `fast` (`VLLM_QWEN4_SM75_TUNING`,
//! `VLLM_SM75_QSA_ATTN_CUDA`, `VLLM_SM75_QSA_INDEXER_CUBLAS`) come with
//! [`QsaLayer::tune_sm75`]: a prefill then takes the ways of
//! [`crate::qsa_prefill`], and with long contexts cuBLAS scores its queries
//! ([`prefill_logits_cublas`]).
//!
//! With decode context parallelism a block of the main group spans
//! `block_size * dcp_size` tokens. Every rank writes its share of their K/V
//! ([`main_slot`], the DCP branch of `_compute_slot_mappings_kernel`) and
//! the attention runs as [`forward_qsa_dcp`] (`_forward_qsa_dcp`, mode
//! `safe`). The indexer is the same on every rank: its compressed keys are
//! not split over the DCP group, so a block holds the compressed keys of
//! all the tokens it spans ([`QsaCacheLayout::dcp_size`]), and every rank
//! selects for itself.

use std::cell::OnceCell;
use std::f64::consts::LOG2_E;

use vllm_sys::cubin::KernelArg;
use vllm_sys::dist::{GroupCommunicator, TpCommunicator};
use vllm_sys::flashinfer::{self, FlashInferModule, SM75_ENABLE_PDL};
use vllm_sys::triton::{TritonArg, TritonOptions};
use vllm_sys::tvm::{TvmArg, TvmFunction};
use vllm_sys::{Arg, DType, Device, Error, Result, Stream, Tensor};

use crate::config::TextConfig;
use crate::cores::{rows_of_tokens, Core, Cores, QsaCore};
use crate::dcp;
use crate::humming::DenseDispatch;
use crate::linear::{Linear, LinearWeight};
use crate::ops;
use crate::own::{self, OwnKernels};
use crate::pages::Pages;
use crate::qsa_prefill::{self, FastPrefill, Splits, CUBLAS_INDEXER};
use crate::runtime::{cdiv, grid_dim, load_sm75_fork, next_power_of_2, Runtime};
use crate::step_buffer::{StepBuffer, StepSignature};
use crate::weights::{QsaWeights, TpRank, PARAM_DTYPE};

const FUSED_QK_NORM_ROPE_GATE: &str =
    "vllm.model_executor.layers.fused_qk_norm_rope._fused_qk_rmsnorm_rope_gate_kernel";
const MROPE: &str = "vllm.model_executor.layers.rotary_embedding.mrope._triton_mrope_forward";
const COMPRESS_GROUPS: &str = "vllm.models.qwen4_exp.nvidia.ops.qsa._compress_qsa_groups_kernel";
const STORE_ROWS: &str = "vllm.models.qwen4_exp.nvidia.ops.qsa._store_qsa_rows_kernel";
const SPARSE_SPLITK: &str =
    "vllm.models.qwen4_exp.nvidia.ops.qsa._qsa_sparse_paged_gqa_splitk_kernel";
const MERGE_SPLITK: &str = "vllm.models.qwen4_exp.nvidia.ops.qsa._qsa_merge_splitk_kernel";
const STORE_NVFP4: &str = "vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4._store_nvfp4";
const PREFILL_LOGITS: &str =
    "vllm.models.qwen4_exp.nvidia.ops.qsa_indexer._qsa_mqa_paged_prefill_kernel";
const DECODE_LOGITS: &str =
    "vllm.models.qwen4_exp.nvidia.ops.qsa_indexer._qsa_mqa_paged_uniform_kernel";
const EXPAND_INDICES: &str =
    "vllm.models.qwen4_exp.nvidia.ops.qsa_indexer._expand_qsa_indices_kernel";

/// The cache dtype string `reshape_and_cache_flash` gets: the route's
/// `--kv-cache-dtype fp8`, e4m3 bytes in uint8 storage.
const FP8_CACHE_DTYPE: &str = "fp8";
/// `_TOPK_WORKSPACE_BYTES`.
const TOPK_WORKSPACE_BYTES: i64 = 1024 * 1024;
/// `_DECODE_BLOCK_N`.
const DECODE_BLOCK_N: i64 = 64;
/// `expand_qsa_block_indices`'s column block.
const EXPAND_COLUMN_BLOCK: i64 = 256;
/// The rope positions a raw-ring row keeps after its key: three int64
/// (t, h, w), stored as twelve fp16 elements.
const RING_POSITION_AXES: i64 = 3;
const RING_POSITION_HALVES: i64 = RING_POSITION_AXES * 4;
/// The indexer's `tune_sm75`: set on SM75, the only target of the port.
const TUNE_SM75: bool = true;
/// The scores' workspace budget with `QWEN4_SM75_TUNING`.
const TUNED_MAX_LOGITS_BYTES: i64 = 32 * 1024 * 1024;
/// From this context on, the TP ranks share out a prefill's query rows, and
/// cuBLAS scores them in mode `fast`.
const LONG_CONTEXT: i64 = 16384;
/// `_prefill_logits_cublas`: the query rows and compressed columns of a tile.
const CUBLAS_ROWS: i64 = 256;
const CUBLAS_COLUMNS: i64 = 4096;

/// What `rust/kernels/sparse_attention.cuh` is made for: the queries that
/// share a key, and the length of each.
const OWN_HEADS: i64 = 8;
const OWN_HEAD_DIM: i64 = 256;
/// What `rust/kernels/sparse_rows.cuh` is made for besides: the indexer's
/// queries, the tokens of a compressed key, and its thread blocks per row.
const OWN_INDEX_HEADS: i64 = 4;
const OWN_INDEX_HEAD_DIM: i64 = 128;
const OWN_COMPRESS_RATIO: i64 = 4;
const OWN_BLOCKS_PER_ROW: i64 = OWN_HEADS + 1 + OWN_INDEX_HEADS / 2 + 1;
/// The tokens a warp of the attention's first kernel scores, and its warps.
const OWN_TOKENS_PER_WARP: i64 = 16;
const OWN_WARPS: u32 = 8;

/// The storage of the QSA main K/V cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvCacheDtype {
    /// e4m3 bytes in uint8 storage, one per element, with the layer's
    /// per-tensor scales (`--kv-cache-dtype fp8`).
    Fp8,
    /// `VLLM_QWEN4_NVFP4_KV=1` (the NVFP4-KV routes): the launcher still
    /// passes `--kv-cache-dtype fp8`, the QSA layer switches its main cache
    /// to nvfp4. Per K or V of a head: `head_dim / 2` bytes of E2M1 pairs,
    /// then one E4M3 scale per 16 elements.
    Nvfp4,
}

impl KvCacheDtype {
    /// Bytes of K or V of one head in a token row.
    pub fn half_row_bytes(self, head_dim: i64) -> i64 {
        match self {
            Self::Fp8 => head_dim,
            Self::Nvfp4 => head_dim / 2 + head_dim / 16,
        }
    }

    /// Bytes of one head's token row (K then V): `state_content_bytes`.
    pub fn row_bytes(self, head_dim: i64) -> i64 {
        2 * self.half_row_bytes(head_dim)
    }
}

/// The sizes of one rank's QSA layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QsaDims {
    pub hidden: i64,
    /// Query heads of this rank.
    pub heads: i64,
    /// Key/value heads of this rank.
    pub kv_heads: i64,
    pub head_dim: i64,
    pub rotary_dim: i64,
    /// `mrope_section` (t, h, w), interleaved or not.
    pub mrope_section: [i64; 3],
    pub mrope_interleaved: bool,
    pub eps: f64,
    /// The indexer's query heads and head size (replicated on all ranks).
    pub index_heads: i64,
    pub index_head_dim: i64,
    /// Tokens the indexer selects per query (`indexer_budget`).
    pub token_topk: i64,
    /// Raw keys pooled into one compressed key.
    pub compress_ratio: i64,
    /// The prefill scores' workspace budget
    /// ([`sparse_indexer_max_logits_bytes`]).
    pub max_logits_bytes: i64,
}

impl QsaDims {
    pub fn new(config: &TextConfig, tp: TpRank) -> Result<Self> {
        let need = |value: Option<i64>, what: &str| {
            value.ok_or_else(|| Error::new(format!("QSA needs {what} in the config")))
        };
        let world = tp.world as i64;
        if config.num_attention_heads % world != 0 {
            return Err(Error::new(format!(
                "{} attention heads over {world} ranks",
                config.num_attention_heads
            )));
        }
        let kv = config.num_key_value_heads;
        let kv_heads = if world >= kv {
            if world % kv != 0 {
                return Err(Error::new(format!("{kv} kv heads over {world} ranks")));
            }
            1
        } else {
            if kv % world != 0 {
                return Err(Error::new(format!("{kv} kv heads over {world} ranks")));
            }
            kv / world
        };
        // The cache layout below stores one kv head per token row.
        if kv_heads != 1 {
            return Err(Error::new(format!(
                "QSA with {kv_heads} kv heads per rank is not supported"
            )));
        }
        let rope = config
            .rope_parameters
            .as_ref()
            .ok_or_else(|| Error::new("QSA needs rope_parameters"))?;
        let [t, h, w] = rope.mrope_section[..] else {
            return Err(Error::new("QSA needs a three-part mrope_section"));
        };
        let rotary_dim = config.rotary_dim();
        if rotary_dim <= 0 || rotary_dim % 2 != 0 || rotary_dim > config.head_dim {
            return Err(Error::new(format!("rotary_dim {rotary_dim}")));
        }
        if t + h + w != rotary_dim / 2 {
            return Err(Error::new(format!(
                "mrope_section {:?} does not sum to rotary_dim / 2",
                rope.mrope_section
            )));
        }
        if config.output_gate_activation() != "sigmoid" {
            return Err(Error::new(format!(
                "QSA applies a sigmoid output gate, not {}",
                config.output_gate_activation()
            )));
        }
        // raw_keys.reshape(-1, 1, index_head_dim): one indexer key head.
        let index_kv_heads = need(config.indexer_kv_heads, "indexer_kv_heads")?;
        if index_kv_heads != 1 {
            return Err(Error::new(format!(
                "{index_kv_heads} indexer key heads (the indexer pools one)"
            )));
        }
        let token_topk = need(config.indexer_budget, "indexer_budget")?;
        let compress_ratio = need(config.indexer_compress_ratio, "indexer_compress_ratio")?;
        if compress_ratio <= 0 || token_topk % compress_ratio != 0 {
            return Err(Error::new(format!(
                "indexer budget {token_topk} with compress ratio {compress_ratio}"
            )));
        }
        Ok(Self {
            hidden: config.hidden_size,
            heads: config.num_attention_heads / world,
            kv_heads,
            head_dim: config.head_dim,
            rotary_dim,
            mrope_section: [t, h, w],
            mrope_interleaved: rope.mrope_interleaved,
            eps: config.rms_norm_eps,
            index_heads: need(config.indexer_n_heads, "indexer_n_heads")?,
            index_head_dim: need(config.indexer_head_dim, "indexer_head_dim")?,
            token_topk,
            compress_ratio,
            max_logits_bytes: sparse_indexer_max_logits_bytes(tp.world),
        })
    }

    pub fn q_size(&self) -> i64 {
        self.heads * self.head_dim
    }

    pub fn kv_size(&self) -> i64 {
        self.kv_heads * self.head_dim
    }

    /// The indexer columns of `qkv_proj`: its queries, then its key.
    pub fn index_qk_size(&self) -> i64 {
        (self.index_heads + 1) * self.index_head_dim
    }

    /// Compressed keys selected per query.
    pub fn block_topk(&self) -> i64 {
        self.token_topk / self.compress_ratio
    }

    /// Token indices per selection row: the expanded blocks and the causal
    /// tail of the open group (`token_topk + compress_ratio - 1`).
    pub fn selection_width(&self) -> i64 {
        self.token_topk + self.compress_ratio - 1
    }

    /// Bytes of one token row of the main cache in `dtype`: K and V of the
    /// rank's kv head.
    pub fn kv_row_bytes(&self, dtype: KvCacheDtype) -> i64 {
        dtype.row_bytes(self.head_dim) * self.kv_heads
    }

    /// Bytes of one compressed key (float16).
    pub fn compressed_row_bytes(&self) -> i64 {
        self.index_head_dim * 2
    }

    /// Compressed keys per block (`QSACompressedKeyCache`: its spec's block
    /// size is `block_size * dcp_size`, not split over the DCP ranks, and
    /// `num_states` divides it by the compress ratio).
    pub fn compressed_rows(&self, block_size: i64, dcp_size: i64) -> i64 {
        block_size * dcp_size / self.compress_ratio
    }

    /// Bytes of one raw-key ring row: the float16 key and its three int64
    /// rope positions (`round_up(index_head_dim, 4) + 3 * 4` halves; the
    /// position view needs `index_head_dim % 4 == 0`).
    pub fn ring_row_bytes(&self) -> i64 {
        (self.index_head_dim + RING_POSITION_HALVES) * 2
    }
}

/// Where one QSA layer's caches sit in the KV-cache pages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QsaCacheLayout {
    /// Tokens per block of the main KV cache on this rank; the compressed
    /// keys of a block are [`QsaCacheLayout::compressed_rows`] rows of the
    /// same block.
    pub block_size: i64,
    /// `decode_context_parallel_size`. With DCP a block spans
    /// `block_size * dcp_size` tokens: the rank keeps its share of their
    /// main K/V and the compressed keys of all of them.
    pub dcp_size: i64,
    /// This rank's place in its DCP group (`tp_rank % dcp_size`).
    pub dcp_rank: i64,
    /// Rows of the raw-key ring per block.
    pub ring_size: i64,
    pub kv_dtype: KvCacheDtype,
    /// Byte offsets of the layer's main K/V rows and compressed keys inside
    /// the pages of the main group, and of its ring rows inside the pages
    /// of the ring group.
    pub kv_offset: i64,
    pub compressed_offset: i64,
    pub ring_offset: i64,
}

/// One QSA layer's caches, views of the KV-cache pages.
#[derive(Debug)]
pub struct QsaCache {
    kv_dtype: KvCacheDtype,
    /// uint8 `[blocks, block_size, 1, half_row]`: K and V halves of one
    /// token row (`kv_cache.transpose(1, 2)` split, or for nvfp4 chunked,
    /// in two along the last dimension). K is also the base of the whole
    /// row the nvfp4 store writes.
    key: Tensor,
    value: Tensor,
    /// fp16 `[pages, rows, 1, index_head_dim]` in the indexer's pages
    /// ([`QsaCacheLayout::compressed_pages`]; without DCP a page is a
    /// block of [`QsaCacheLayout::compressed_rows`] rows).
    compressed: Tensor,
    /// fp16 `[blocks, ring_size, 1, index_head_dim]` and int64
    /// `[blocks, ring_size, 1, 3]` (`QSARawKeyCache.key_cache` and
    /// `.rope_position_cache`).
    ring_keys: Tensor,
    ring_positions: Tensor,
}

impl QsaCacheLayout {
    /// Compressed keys per block: `block_size * dcp_size / compress_ratio`.
    pub fn compressed_rows(&self, dims: &QsaDims) -> i64 {
        dims.compressed_rows(self.block_size, self.dcp_size)
    }

    /// How the indexer addresses the compressed keys in blocks of
    /// `block_bytes` (the stride of the main group's pages).
    ///
    /// The keys' spec spans `block_size * dcp_size` tokens
    /// (`QSACompressedKeyCache.get_kv_cache_spec`), while the main group's
    /// kernel blocks keep the group's `block_size`
    /// (`prepare_kernel_block_sizes`: a block-outermost packed cache is not
    /// split group-wide). With DCP, `AttentionGroup.create_metadata_builders`
    /// therefore gives the compressed keys kernel pages of
    /// `block_size / compress_ratio` rows, `dcp_size` per block, and
    /// `map_kv_cache_to_kernel_blocks` views the cache in them: page `j` of
    /// block `b` is `b * stride + j`, `stride` the block's bytes over a
    /// page's (`kernel_block_stride`). Without DCP the sizes agree and
    /// nothing is split.
    pub fn compressed_pages(&self, dims: &QsaDims, block_bytes: i64) -> Result<CompressedPages> {
        let rows = self.compressed_rows(dims);
        if self.dcp_size == 1 {
            return Ok(CompressedPages {
                rows,
                per_block: 1,
                stride: 0,
            });
        }
        let page_rows = self.block_size / dims.compress_ratio;
        let page_bytes = page_rows * dims.compressed_row_bytes();
        // packed_kernel_blocks_are_mappable, and "Packed KV blocks must
        // contain whole kernel pages".
        if page_rows <= 0
            || rows != self.dcp_size * page_rows
            || block_bytes <= 0
            || block_bytes % page_bytes != 0
        {
            return Err(Error::new(format!(
                "compressed keys of {rows} rows in kernel pages of {page_rows} rows \
                 within blocks of {block_bytes} bytes"
            )));
        }
        Ok(CompressedPages {
            rows: page_rows,
            per_block: self.dcp_size,
            stride: block_bytes / page_bytes,
        })
    }
}

/// The pages the indexer addresses the compressed keys in
/// ([`QsaCacheLayout::compressed_pages`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompressedPages {
    /// Rows of one page (`storage_block_size`, the cache view's
    /// `PAGE_SIZE`).
    pub rows: i64,
    /// Pages per block.
    pub per_block: i64,
    /// The first page of block 1 (`kernel_block_stride`); 0 when every
    /// block is one page.
    pub stride: i64,
}

impl CompressedPages {
    /// The pages of a block-table row (`map_to_kernel_block_table`): each
    /// block `b` becomes `b * stride + j` for `j < per_block`, the null
    /// block and the padding included.
    pub fn table(&self, row: &[i32]) -> Result<Vec<i32>> {
        if self.stride == 0 {
            return Ok(row.to_vec());
        }
        row.iter()
            .flat_map(|&b| (0..self.per_block).map(move |j| i64::from(b) * self.stride + j))
            .map(|page| {
                i32::try_from(page).map_err(|_| Error::new(format!("compressed page {page}")))
            })
            .collect()
    }

    /// The pages a view of `blocks` blocks spans
    /// (`map_kv_cache_to_kernel_blocks`).
    pub fn num_pages(&self, blocks: i64) -> i64 {
        if self.stride == 0 {
            blocks
        } else {
            (blocks - 1) * self.stride + self.per_block
        }
    }
}

impl QsaCache {
    /// The layer's views: the main K/V rows and compressed keys in the
    /// `main` group's pages, the ring in the `ring` group's (the same pages
    /// when all groups share the blocks).
    pub fn in_pages(
        ring: &Pages<'_>,
        main: &Pages<'_>,
        layout: &QsaCacheLayout,
        dims: &QsaDims,
    ) -> Result<Self> {
        let QsaCacheLayout {
            block_size,
            dcp_size,
            dcp_rank,
            ring_size,
            kv_dtype,
            kv_offset,
            compressed_offset,
            ring_offset,
        } = *layout;
        if block_size <= 0 || block_size % dims.compress_ratio != 0 {
            return Err(Error::new(format!(
                "QSA block size {block_size} with compress ratio {}",
                dims.compress_ratio
            )));
        }
        if dcp_size <= 0 || !(0..dcp_size).contains(&dcp_rank) {
            return Err(Error::new(format!(
                "QSA with DCP rank {dcp_rank} of {dcp_size}"
            )));
        }
        if dcp_size > 1 && kv_dtype != KvCacheDtype::Fp8 {
            // Qwen4ExpQSAImpl: NVFP4 KV requires DCP1.
            return Err(Error::new("QSA with DCP needs the fp8 KV cache"));
        }
        if block_size % dcp::CP_KV_CACHE_INTERLEAVE_SIZE != 0 {
            return Err(Error::new(format!(
                "QSA DCP needs a block size divisible by the interleave, not {block_size}"
            )));
        }
        if ring_size < dims.compress_ratio {
            return Err(Error::new(format!(
                "a raw-key ring of {ring_size} rows cannot hold a group of {}",
                dims.compress_ratio
            )));
        }
        let (hd, ihd) = (dims.head_dim, dims.index_head_dim);
        let half = kv_dtype.half_row_bytes(hd);
        let row = dims.kv_row_bytes(kv_dtype);
        let compressed_rows = layout.compressed_rows(dims);
        let ring_row = ihd + RING_POSITION_HALVES;
        let kv_at = main.region("QSA main K/V", kv_offset, block_size * row, 1)?;
        let compressed_at = main.region(
            "QSA compressed keys",
            compressed_offset,
            compressed_rows * ihd * 2,
            2,
        )?;
        let ring_at = ring.region("QSA raw-key ring", ring_offset, ring_size * ring_row * 2, 8)?;
        if (2 * ihd) % 8 != 0 {
            return Err(Error::new(format!("indexer head size {ihd}")));
        }
        let bytes = main.elements(DType::U8)?;
        let (blocks, page) = (main.blocks(), main.page_bytes());
        // [B, H, N, C] in BLNHC with one head: token and head strides are
        // both the row.
        let kv = |at| {
            ops::as_strided(
                &bytes,
                &[blocks, block_size, 1, half],
                &[page, row, row, 1],
                at,
            )
        };
        let pages = layout.compressed_pages(dims, page)?;
        let page_stride = if pages.stride == 0 {
            page / 2
        } else {
            pages.rows * ihd
        };
        let compressed = ops::as_strided(
            &main.elements(PARAM_DTYPE)?,
            &[pages.num_pages(blocks), pages.rows, 1, ihd],
            &[page_stride, ihd, ihd, 1],
            compressed_at / 2,
        )?;
        let (ring_blocks, ring_page) = (ring.blocks(), ring.page_bytes());
        let ring_keys = ops::as_strided(
            &ring.elements(PARAM_DTYPE)?,
            &[ring_blocks, ring_size, 1, ihd],
            &[ring_page / 2, ring_row, ring_row, 1],
            ring_at / 2,
        )?;
        // rope_position_cache: the row's tail after the key, viewed as int64.
        let ring_positions = ops::as_strided(
            &ring.elements(DType::I64)?,
            &[ring_blocks, ring_size, 1, RING_POSITION_AXES],
            &[ring_page / 8, ring_row / 4, ring_row / 4, 1],
            (ring_at + 2 * ihd) / 8,
        )?;
        Ok(Self {
            kv_dtype,
            key: kv(kv_at)?,
            value: kv(kv_at + half)?,
            compressed,
            ring_keys,
            ring_positions,
        })
    }
}

/// The slot of the token at `position` in this rank's main K/V pages, as
/// `_compute_slot_mappings_kernel` gives it for a DCP-sharded group, or -1
/// (`PAD_SLOT_ID`) when another rank of the DCP group keeps the token. A
/// block of the request (`blocks`, in table order) spans `block_size *
/// dcp_size` tokens; the ranks take turns every `interleave` tokens, and a
/// rank's tokens fill its page of the block in order. Without DCP this is
/// `block * block_size + position % block_size`.
pub fn main_slot(
    blocks: &[i32],
    position: i64,
    block_size: i64,
    dcp_size: i64,
    dcp_rank: i64,
    interleave: i64,
) -> Result<i64> {
    if position < 0 || block_size <= 0 || dcp_size <= 0 || interleave <= 0 {
        return Err(Error::new(format!(
            "slot of position {position} with block size {block_size}, DCP {dcp_size}, \
             interleave {interleave}"
        )));
    }
    let span = block_size * dcp_size;
    let (logical, offset) = (position / span, position % span);
    if (offset / interleave) % dcp_size != dcp_rank {
        return Ok(-1);
    }
    let local = (offset / (interleave * dcp_size)) * interleave + offset % interleave;
    let block = usize::try_from(logical)
        .ok()
        .and_then(|b| blocks.get(b))
        .ok_or_else(|| Error::new(format!("no block {logical} in the request's table")))?;
    Ok(i64::from(*block) * block_size + local)
}

/// The compressed slot of the token at `position` of a request with the
/// page-table row `table`, as `_build_qsa_metadata_kernel` gives it for the
/// compressed cache in pages of `compressed_rows` rows
/// (`storage_block_size`, [`CompressedPages`]): a token ending a group
/// stores its compressed key, unless its page is past the table or the
/// null page; else -1.
pub fn compressed_slot(table: &[i32], position: i64, compressed_rows: i64, ratio: i64) -> i64 {
    let group = position.max(0) / ratio;
    let block = usize::try_from(group / compressed_rows)
        .ok()
        .and_then(|b| table.get(b))
        .map_or(0, |&b| i64::from(b));
    if position >= 0 && (position + 1) % ratio == 0 && block > 0 {
        block * compressed_rows + group % compressed_rows
    } else {
        -1
    }
}

/// One request's part of a step, for the QSA metadata.
#[derive(Debug, Clone, Copy)]
pub struct QsaRequest<'a> {
    pub query_len: i64,
    pub num_computed_tokens: i64,
    /// The request's blocks of the main KV group, in order.
    pub blocks: &'a [i32],
    /// The request's block of the raw-key ring.
    pub ring_block: i32,
}

/// `split_decodes_and_prefills(decode_threshold, require_uniform=True)` of
/// the attention metadata builders over the query lengths in batch order, with the
/// threshold `1 + num_speculative_tokens`: none when the first request has
/// more tokens than that, else the requests before the first whose length
/// differs from the first's (and is not 0). Without speculative decoding
/// also all requests when none has more than one token. The split goes by
/// length alone: with drafts a prompt of up to eight tokens counts as a
/// decode here.
pub(crate) fn leading_decodes(query_lens: &[i64], decode_threshold: i64) -> usize {
    let Some(&first) = query_lens.first() else {
        return 0;
    };
    if decode_threshold <= 1 && query_lens.iter().all(|&l| l <= decode_threshold) {
        return query_lens.len();
    }
    if first > decode_threshold {
        return 0;
    }
    query_lens
        .iter()
        .position(|&l| l != first && l != 0)
        .unwrap_or(query_lens.len())
}

/// The attention metadata a QSA layer reads, for the requests of a step in
/// batch order: the main (`Qwen4ExpQSAMetadata`), raw-ring and compressed
/// (`QSAIndexerMetadata`) entries, with the values
/// `_compute_slot_mappings_kernel` and `_build_qsa_metadata_kernel` give
/// them.
#[derive(Debug)]
pub struct QsaMetadata {
    num_tokens: i64,
    /// `_max_decode_query_len`.
    max_decode_query_len: i64,
    max_query_len: i64,
    max_seq_len: i64,
    /// The leading decode requests ([`leading_decodes`]), their tokens
    /// and their common query length (`decode_query_len`).
    num_decodes: i64,
    num_decode_tokens: i64,
    decode_query_len: i64,
    /// int32 `[requests, width]`: the main group's block table.
    block_table: Tensor,
    /// int32 `[requests, width * per_block]`: the rows in the compressed
    /// keys' pages ([`CompressedPages::table`]), the indexer's page table.
    compressed_table: Tensor,
    /// int64 `[n]`: the main K/V slots of this rank ([`main_slot`]).
    slot_mapping: Tensor,
    /// The DCP group's size and this rank's place in it.
    dcp_size: i64,
    dcp_rank: i64,
    /// int32 `[n]` and `[requests + 1]`.
    token_to_req: Tensor,
    query_start_loc: Tensor,
    /// int64 `[n]`.
    logical_positions: Tensor,
    /// int32 `[requests, 1]`: the ring blocks.
    ring_block_table: Tensor,
    /// int64 `[n]`: the ring slots of each request's last `ring_size`
    /// tokens, else -1.
    ring_slots: Tensor,
    /// int64 `[n]`: the compressed slot of each token ending a group, else -1.
    compressed_slots: Tensor,
    /// int32 `[n]`: compressed keys a token's query may see.
    visible_blocks: Tensor,
    /// `query_start_loc` and `visible_blocks` on the host, which cuts the
    /// cuBLAS tiles by them.
    query_starts: Vec<i32>,
    visible: Vec<i32>,
}

/// The buffers of the QSA metadata: the runner's block tables and slot
/// mappings (`InputBuffers.block_tables`, `slot_mappings`) and those of
/// `Qwen4ExpQSAMetadataBuilder`, which hold a step of
/// `max_num_batched_tokens`.
#[derive(Debug)]
pub struct QsaBuffers {
    /// Columns of the main group's block table, and of the indexer's page
    /// table.
    table_width: i64,
    compressed_width: i64,
    block_table: StepBuffer,
    compressed_table: StepBuffer,
    ring_block_table: StepBuffer,
    query_start_loc: StepBuffer,
    slot_mapping: StepBuffer,
    token_to_req: StepBuffer,
    logical_positions: StepBuffer,
    ring_slots: StepBuffer,
    compressed_slots: StepBuffer,
    visible_blocks: StepBuffer,
}

impl QsaBuffers {
    /// Room for steps of `max_num_reqs` requests and `max_num_tokens` tokens
    /// with block tables of `block_table_width` columns.
    pub fn new(
        max_num_reqs: i64,
        max_num_tokens: i64,
        block_table_width: i64,
        compressed: &CompressedPages,
        device: Device,
    ) -> Result<Self> {
        let compressed_width = block_table_width * compressed.per_block;
        let buffer = |len, dtype| StepBuffer::new(len, dtype, device);
        let of_tokens = |dtype| buffer(max_num_tokens, dtype);
        Ok(Self {
            table_width: block_table_width,
            compressed_width,
            block_table: buffer(max_num_reqs * block_table_width, DType::I32)?,
            compressed_table: buffer(max_num_reqs * compressed_width, DType::I32)?,
            ring_block_table: buffer(max_num_reqs, DType::I32)?,
            query_start_loc: buffer(max_num_reqs + 1, DType::I32)?,
            slot_mapping: of_tokens(DType::I64)?,
            token_to_req: of_tokens(DType::I32)?,
            logical_positions: of_tokens(DType::I64)?,
            ring_slots: of_tokens(DType::I64)?,
            compressed_slots: of_tokens(DType::I64)?,
            visible_blocks: of_tokens(DType::I32)?,
        })
    }
}

/// What speculative decoding changes in the QSA metadata of a step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QsaDrafts {
    /// `num_speculative_tokens`: a decode has up to one token more.
    pub num_spec_tokens: i64,
    /// The longest request after the step as the scheduler counts it
    /// (`seq_lens_cpu_upper_bound`), which takes the drafts of the step
    /// before for accepted. It bounds the columns the prefill scores span.
    pub max_seq_len: i64,
}

impl QsaMetadata {
    /// The metadata of a step without speculative decoding. Its tensors are
    /// views of `buffers`.
    pub fn new(
        requests: &[QsaRequest<'_>],
        layout: &QsaCacheLayout,
        dims: &QsaDims,
        compressed: &CompressedPages,
        buffers: &QsaBuffers,
    ) -> Result<Self> {
        Self::build(requests, layout, dims, compressed, None, buffers)
    }

    /// The metadata of a step with speculative decoding.
    pub fn with_drafts(
        requests: &[QsaRequest<'_>],
        layout: &QsaCacheLayout,
        dims: &QsaDims,
        compressed: &CompressedPages,
        drafts: QsaDrafts,
        buffers: &QsaBuffers,
    ) -> Result<Self> {
        Self::build(requests, layout, dims, compressed, Some(drafts), buffers)
    }

    fn build(
        requests: &[QsaRequest<'_>],
        layout: &QsaCacheLayout,
        dims: &QsaDims,
        compressed: &CompressedPages,
        drafts: Option<QsaDrafts>,
        buffers: &QsaBuffers,
    ) -> Result<Self> {
        if requests.is_empty() {
            return Err(Error::new("QSA step without requests"));
        }
        let width = usize::try_from(buffers.table_width)
            .map_err(|_| Error::new(format!("block table width {}", buffers.table_width)))?;
        let (block_size, ring, ratio) = (layout.block_size, layout.ring_size, dims.compress_ratio);
        let num_reqs = requests.len() as i64;
        let mut tables = Vec::with_capacity(requests.len() * width);
        let mut compressed_tables = Vec::new();
        let mut ring_blocks = Vec::with_capacity(requests.len());
        let mut query_start_loc = vec![0i32];
        let mut slots = Vec::new();
        let mut token_to_req = Vec::new();
        let mut logical = Vec::new();
        let mut ring_slots = Vec::new();
        let mut compressed_slots = Vec::new();
        let mut visible = Vec::new();
        let (mut max_query_len, mut max_seq_len) = (0, 0);
        for (index, request) in requests.iter().enumerate() {
            let QsaRequest {
                query_len,
                num_computed_tokens,
                blocks,
                ring_block,
            } = *request;
            if query_len <= 0 || num_computed_tokens < 0 {
                return Err(Error::new(format!(
                    "QSA request of {query_len} tokens after {num_computed_tokens}"
                )));
            }
            if blocks.len() > width {
                return Err(Error::new(format!(
                    "{} blocks in a block table of {width}",
                    blocks.len()
                )));
            }
            let seq_len = num_computed_tokens + query_len;
            max_query_len = max_query_len.max(query_len);
            max_seq_len = max_seq_len.max(seq_len);
            // The block table row; columns past the request's blocks hold
            // the null block.
            let mut table = vec![0i32; width];
            table[..blocks.len()].copy_from_slice(blocks);
            let compressed_table = compressed.table(&table)?;
            let req = i32::try_from(index).map_err(|_| Error::new("request index"))?;
            for i in 0..query_len {
                let p = num_computed_tokens + i;
                slots.push(main_slot(
                    blocks,
                    p,
                    block_size,
                    layout.dcp_size,
                    layout.dcp_rank,
                    dcp::CP_KV_CACHE_INTERLEAVE_SIZE,
                )?);
                token_to_req.push(req);
                logical.push(p);
                let in_ring = i + ring >= query_len && ring_block > 0;
                ring_slots.push(if in_ring {
                    i64::from(ring_block) * ring + p % ring
                } else {
                    -1
                });
                compressed_slots.push(compressed_slot(
                    &compressed_table,
                    p,
                    compressed.rows,
                    ratio,
                ));
                let seen = ((p + 1) / ratio).min(seq_len / ratio).max(0);
                visible.push(i32::try_from(seen).map_err(|_| Error::new("visible blocks"))?);
            }
            let end = i64::from(*query_start_loc.last().unwrap_or(&0)) + query_len;
            query_start_loc
                .push(i32::try_from(end).map_err(|_| Error::new(format!("{end} tokens")))?);
            tables.extend_from_slice(&table);
            compressed_tables.extend(compressed_table);
            ring_blocks.push(ring_block);
        }
        let n = slots.len() as i64;
        let query_lens: Vec<i64> = requests.iter().map(|r| r.query_len).collect();
        let max_decode_query_len = 1 + drafts.map_or(0, |d| d.num_spec_tokens);
        if let Some(drafts) = drafts {
            if drafts.num_spec_tokens <= 0 || drafts.max_seq_len < max_seq_len {
                return Err(Error::new(format!(
                    "QSA step of {max_seq_len} tokens with {drafts:?}"
                )));
            }
            max_seq_len = drafts.max_seq_len;
        }
        let num_decodes = leading_decodes(&query_lens, max_decode_query_len);
        let num_decode_tokens: i64 = query_lens[..num_decodes].iter().sum();
        let decode_query_len = if num_decodes > 0 { query_lens[0] } else { 0 };
        Ok(Self {
            num_tokens: n,
            max_decode_query_len,
            max_query_len,
            max_seq_len,
            num_decodes: num_decodes as i64,
            num_decode_tokens,
            decode_query_len,
            block_table: (buffers.block_table).put(&tables, &[num_reqs, buffers.table_width])?,
            compressed_table: (buffers.compressed_table)
                .put(&compressed_tables, &[num_reqs, buffers.compressed_width])?,
            slot_mapping: buffers.slot_mapping.put(&slots, &[n])?,
            dcp_size: layout.dcp_size,
            dcp_rank: layout.dcp_rank,
            token_to_req: buffers.token_to_req.put(&token_to_req, &[n])?,
            query_start_loc: (buffers.query_start_loc).put(&query_start_loc, &[num_reqs + 1])?,
            logical_positions: buffers.logical_positions.put(&logical, &[n])?,
            ring_block_table: (buffers.ring_block_table).put(&ring_blocks, &[num_reqs, 1])?,
            ring_slots: buffers.ring_slots.put(&ring_slots, &[n])?,
            compressed_slots: buffers.compressed_slots.put(&compressed_slots, &[n])?,
            visible_blocks: buffers.visible_blocks.put(&visible, &[n])?,
            query_starts: query_start_loc,
            visible,
        })
    }

    /// Adds the metadata to the step's signature. False for a step that is
    /// not all decodes: no graph runs it. The longest request
    /// (`max_seq_len`) is no part of it, since only the scores of a prefill
    /// depend on it.
    pub(crate) fn sign(&self, signature: &mut StepSignature) -> Result<bool> {
        if !self.is_decode() {
            return Ok(false);
        }
        signature.number("QSA tokens", self.num_tokens);
        signature.number("QSA requests", self.num_decodes);
        signature.number("QSA tokens per request", self.decode_query_len);
        signature.number("QSA longest query", self.max_query_len);
        signature.number("QSA longest decode", self.max_decode_query_len);
        for (name, tensor) in [
            ("QSA block table", &self.block_table),
            ("QSA page table", &self.compressed_table),
            ("QSA slots", &self.slot_mapping),
            ("QSA requests of the tokens", &self.token_to_req),
            ("QSA query starts", &self.query_start_loc),
            ("QSA positions", &self.logical_positions),
            ("QSA ring blocks", &self.ring_block_table),
            ("QSA ring slots", &self.ring_slots),
            ("QSA compressed slots", &self.compressed_slots),
            ("QSA visible blocks", &self.visible_blocks),
        ] {
            signature.tensor(name, tensor)?;
        }
        Ok(true)
    }

    pub fn num_tokens(&self) -> i64 {
        self.num_tokens
    }

    /// The prefill requests' rows on the host; they follow the decodes.
    fn prefill_tiles(&self) -> PrefillTiles<'_> {
        let of =
            |all: &'_ [i32], start: i64| usize::try_from(start).map_or(0, |s| s.min(all.len()));
        PrefillTiles {
            query_starts: &self.query_starts[of(&self.query_starts, self.num_decodes)..],
            visible: &self.visible[of(&self.visible, self.num_decode_tokens)..],
        }
    }

    /// Whether all requests of the step are decodes.
    pub fn is_decode(&self) -> bool {
        self.num_decode_tokens == self.num_tokens
    }

    /// int64 `[n]`: the main K/V slots of this rank.
    pub fn slot_mapping(&self) -> &Tensor {
        &self.slot_mapping
    }

    /// int32 `[requests, width]`: the main group's block table.
    pub fn block_table(&self) -> &Tensor {
        &self.block_table
    }

    /// int32 `[requests, width * per_block]`: the indexer's page table of
    /// the compressed keys.
    pub fn compressed_table(&self) -> &Tensor {
        &self.compressed_table
    }

    /// int64 `[n]`: the compressed slot of each token ending a group, else
    /// -1.
    pub fn compressed_slots(&self) -> &Tensor {
        &self.compressed_slots
    }

    /// The DCP group's size and this rank's place in it.
    pub fn dcp(&self) -> (i64, i64) {
        (self.dcp_size, self.dcp_rank)
    }
}

/// `_select_config(num_rows, num_kv_heads, use_prefill_config, num_columns,
/// is_fp8)` on SM75: (BLOCK_N, num_warps, num_tiles, num_splits).
pub fn sparse_attention_config(
    num_rows: i64,
    num_kv_heads: i64,
    use_prefill_config: bool,
    num_columns: i64,
    is_fp8: bool,
) -> (i64, u32, i64, i64) {
    let base_programs = num_rows * num_kv_heads;
    let (_, target_splits, mut num_warps) = match base_programs {
        b if b > 2048 => {
            if use_prefill_config {
                (32, 1, 1)
            } else {
                (64, 1, 2)
            }
        }
        b if b <= 24 => (32, 64, 4),
        b if b <= 32 => (32, 16, 1),
        b if b <= 64 => (32, 8, 1),
        b if b <= 128 => (32, 4, 1),
        b if b <= 256 => (32, 8, 1),
        b if b <= 512 => (64, 4, 2),
        _ => (64, 1, 2),
    };
    // Head dimension 256 with N64 needs more than 64 KiB per CTA on Turing.
    let mut block_n = 32;
    if use_prefill_config && base_programs > 2048 {
        num_warps = 2;
        if is_fp8 {
            block_n = 16;
        }
    }
    let num_tiles = cdiv(num_columns, block_n);
    (block_n, num_warps, num_tiles, target_splits.min(num_tiles))
}

/// `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` in bytes, as `tools/docker_runtime.sh`
/// sets it for the model in mode `safe`: 32 MB with TP2
/// (`MODEL_FAMILY=qwen4_moe` and `TP_SIZE=2`), else unset, which leaves the
/// default of `envs.py`, 512 MB (TP4). Mode `fast` sets
/// [`TUNED_MAX_LOGITS_BYTES`] on every TP size.
pub fn sparse_indexer_max_logits_bytes(tp_world: usize) -> i64 {
    if tp_world == 2 {
        TUNED_MAX_LOGITS_BYTES
    } else {
        512 * 1024 * 1024
    }
}

/// `_decode_tiles_per_program(num_requests, columns)`.
pub fn decode_tiles_per_program(num_requests: i64, columns: i64) -> i64 {
    match num_requests * cdiv(columns, DECODE_BLOCK_N) {
        p if p < 16384 => 1,
        p if p < 32768 => 2,
        p if p < 131072 => 4,
        _ => 8,
    }
}

/// `_decode_kernel_launch` for fp16 queries on SM75: (BLOCK_N, num_warps).
pub fn decode_kernel_launch(num_heads: i64, head_dim: i64, query_len: i64) -> (i64, u32) {
    if TUNE_SM75 && (num_heads, head_dim) == (4, 128) && matches!(query_len, 4 | 8) {
        (32, 4)
    } else {
        (DECODE_BLOCK_N, 2)
    }
}

/// `qsa_select_paged_prefill`'s logits width: the compressed columns of the
/// longest context, rounded up to 64, at least 64, at most all columns.
pub fn prefill_logits_width(max_seq_len: i64, compress_ratio: i64, columns: i64) -> i64 {
    let width = cdiv(cdiv(max_seq_len, compress_ratio), 64) * 64;
    width.max(64).min(columns)
}

/// The indexer's compressed keys and what its queries see of them: the
/// inputs `qsa_select_paged_decode` and `qsa_select_paged_prefill` share.
#[derive(Debug, Clone, Copy)]
pub struct IndexerKeys<'a> {
    /// fp16 `[rows, index_heads, index_head_dim]`: the indexer queries.
    pub q: &'a Tensor,
    /// fp16 `[pages, page_size, 1, index_head_dim]`: the compressed keys in
    /// the indexer's pages ([`QsaCacheLayout::compressed_pages`]).
    pub k_cache: &'a Tensor,
    /// int32 `[requests, width]`: the page table of `k_cache`.
    pub page_table: &'a Tensor,
    /// int32 `[rows]`: the compressed keys each query may see.
    pub visible_blocks: &'a Tensor,
}

impl IndexerKeys<'_> {
    /// The compressed columns of a block-table row.
    pub fn columns(&self) -> Result<i64> {
        Ok(size(self.page_table, 1)? * size(self.k_cache, 1)?)
    }
}

/// `qsa_select_paged_decode`'s scores: fp32 `[rows, columns]` from
/// `_qsa_mqa_paged_uniform_kernel`, for requests of `decode_query_len`
/// rows each.
pub fn decode_logits(
    rt: &Runtime,
    dims: &QsaDims,
    keys: &IndexerKeys<'_>,
    decode_query_len: i64,
) -> Result<Tensor> {
    let IndexerKeys {
        q,
        k_cache,
        page_table,
        visible_blocks,
    } = *keys;
    let rows = size(q, 0)?;
    if decode_query_len <= 0 || rows % decode_query_len != 0 {
        return Err(Error::new(format!(
            "{rows} indexer decode rows of {decode_query_len} per request"
        )));
    }
    let num_requests = rows / decode_query_len;
    let page_size = size(k_cache, 1)?;
    let page_table_width = size(page_table, 1)?;
    let columns = keys.columns()?;
    let logits = ops::empty(&[rows, columns], DType::F32, rt.device())?;
    let tiles_per_program = decode_tiles_per_program(num_requests, columns);
    let (block_n, num_warps) =
        decode_kernel_launch(dims.index_heads, dims.index_head_dim, decode_query_len);
    rt.triton_with(
        DECODE_LOGITS,
        [
            grid_dim(num_requests)?,
            grid_dim(cdiv(columns, block_n * tiles_per_program))?,
            1,
        ],
        &[
            TritonArg::Tensor(q),
            TritonArg::Tensor(k_cache),
            TritonArg::Tensor(page_table),
            TritonArg::Tensor(visible_blocks),
            TritonArg::Tensor(&logits),
            TritonArg::Int(stride(q, 0)?),
            TritonArg::Int(stride(q, 1)?),
            TritonArg::Int(stride(k_cache, 0)?),
            TritonArg::Int(stride(k_cache, 1)?),
            TritonArg::Int(stride(page_table, 0)?),
            TritonArg::Int(stride(&logits, 0)?),
            TritonArg::Int(page_size),
            TritonArg::Int(page_table_width),
            TritonArg::Int(dims.index_heads),
            TritonArg::Int(dims.index_head_dim),
            TritonArg::Int(decode_query_len),
            TritonArg::Int(block_n),
            TritonArg::Int(tiles_per_program),
            // STAGES
            TritonArg::Int(2),
        ],
        TritonOptions {
            num_warps,
            ..TritonOptions::default()
        },
    )?;
    Ok(logits)
}

/// `qsa_select_paged_decode`: the scores of all columns, then
/// `persistent_topk`. The reference splits the rows over the DCP pair only
/// with a decode length of 8 (speculative decoding, Phase 6).
pub fn select_paged_decode(
    rt: &Runtime,
    dims: &QsaDims,
    keys: &IndexerKeys<'_>,
    decode_query_len: i64,
    block_indices: &Tensor,
) -> Result<()> {
    let logits = decode_logits(rt, dims, keys, decode_query_len)?;
    let workspace = ops::empty(&[TOPK_WORKSPACE_BYTES], DType::U8, rt.device())?;
    select_top_blocks(
        rt,
        &logits,
        keys.visible_blocks,
        block_indices,
        &workspace,
        dims.block_topk(),
        keys.columns()?,
    )
}

/// The query rows of a prefill.
#[derive(Debug, Clone, Copy)]
pub struct PrefillRows<'a> {
    /// int32 `[requests + 1]`.
    pub query_start_loc: &'a Tensor,
    pub max_query_len: i64,
    pub max_seq_len: i64,
    /// Mode `fast`: what [`prefill_logits_cublas`] cuts its tiles by. It
    /// scores long contexts then, else the Triton kernel does.
    pub tiles: Option<PrefillTiles<'a>>,
}

/// The query rows of a prefill as the host knows them.
#[derive(Debug, Clone, Copy)]
pub struct PrefillTiles<'a> {
    /// `query_start_loc`, not rebased.
    pub query_starts: &'a [i32],
    /// `visible_blocks` of the prefill's rows.
    pub visible: &'a [i32],
}

/// `_prefill_logits` (Triton): the scores of the query rows
/// `start..start + logits.size(0)` into `logits`, fp32
/// `[num_queries, logits_width]` ([`prefill_logits_width`]).
pub fn prefill_logits(
    rt: &Runtime,
    dims: &QsaDims,
    keys: &IndexerKeys<'_>,
    rows: &PrefillRows<'_>,
    start: i64,
    logits: &Tensor,
) -> Result<()> {
    let IndexerKeys {
        q,
        k_cache,
        page_table,
        visible_blocks,
    } = *keys;
    let (num_queries, logits_width) = (size(logits, 0)?, size(logits, 1)?);
    // SM75: bounded shared memory for fp16 indexer queries and keys.
    let tile_r = if TUNE_SM75 && (dims.index_heads, dims.index_head_dim) == (4, 128) {
        8
    } else {
        16
    };
    let (block_n, k_tiles, stages) = (32, 8, 1);
    rt.triton(
        PREFILL_LOGITS,
        [
            grid_dim(size(page_table, 0)?)?,
            grid_dim(cdiv(num_queries.min(rows.max_query_len), tile_r))?,
            grid_dim(cdiv(logits_width, block_n * k_tiles))?,
        ],
        &[
            TritonArg::Tensor(q),
            TritonArg::Tensor(k_cache),
            TritonArg::Tensor(page_table),
            TritonArg::Tensor(rows.query_start_loc),
            TritonArg::Tensor(visible_blocks),
            TritonArg::Tensor(logits),
            TritonArg::Int(stride(q, 0)?),
            TritonArg::Int(stride(q, 1)?),
            TritonArg::Int(stride(k_cache, 0)?),
            TritonArg::Int(stride(k_cache, 1)?),
            TritonArg::Int(stride(page_table, 0)?),
            TritonArg::Int(stride(logits, 0)?),
            TritonArg::Int(num_queries),
            TritonArg::Int(start),
            TritonArg::Int(size(page_table, 1)?),
            TritonArg::Int(size(k_cache, 1)?),
            TritonArg::Int(dims.index_heads),
            TritonArg::Int(dims.index_head_dim),
            TritonArg::Int(tile_r),
            TritonArg::Int(block_n),
            TritonArg::Int(k_tiles),
            TritonArg::Int(stages),
        ],
    )
}

/// `_prefill_logits_cublas`: the scores of [`prefill_logits`] from
/// `torch.mm` over tiles of the compressed keys, which are gathered from
/// their pages. Columns no row of a tile sees are left as they are.
pub fn prefill_logits_cublas(
    rt: &Runtime,
    keys: &IndexerKeys<'_>,
    tiles: &PrefillTiles<'_>,
    start: i64,
    logits: &Tensor,
) -> Result<()> {
    let q = keys.q;
    let (heads, head_dim) = (size(q, 1)?, size(q, 2)?);
    let page_size = size(keys.k_cache, 1)?;
    let (num_queries, logits_width) = (size(logits, 0)?, size(logits, 1)?);
    let compressed = ops::select(keys.k_cache, 2, 0)?;
    let base = i64::from(tiles.query_starts.first().copied().unwrap_or(0));
    for (request, bounds) in (0i64..).zip(tiles.query_starts.windows(2)) {
        let first_row = (i64::from(bounds[0]) - base).max(start);
        let end_row = (i64::from(bounds[1]) - base).min(start + num_queries);
        if first_row >= end_row {
            continue;
        }
        let mut row_tiles = Vec::new();
        let mut first = first_row;
        while first < end_row {
            let last = (first + CUBLAS_ROWS).min(end_row);
            let limit = usize::try_from(first)
                .ok()
                .zip(usize::try_from(last).ok())
                .and_then(|(first, last)| tiles.visible.get(first..last))
                .and_then(|visible| visible.iter().max())
                .ok_or_else(|| Error::new(format!("no visible blocks of rows {first}..{last}")))?;
            row_tiles.push((first, last, i64::from(*limit)));
            first = last;
        }
        let seen = row_tiles.iter().map(|&(_, _, limit)| limit).max();
        let max_columns = logits_width.min(seen.unwrap_or(0));
        let table = ops::select(keys.page_table, 0, request)?;
        let mut first_col = 0;
        while first_col < max_columns {
            let last_col = (first_col + CUBLAS_COLUMNS).min(max_columns);
            let columns = ops::arange_start_step(first_col, last_col, 1, DType::I64, rt.device())?;
            let pages = ops::index(&table, &[Some(&ops::floor_divide(&columns, page_size)?)])?;
            let in_page = ops::remainder(&columns, page_size)?;
            let tile_keys = ops::index(&compressed, &[Some(&pages), Some(&in_page)])?;
            let tile_keys = ops::transpose(&tile_keys, 0, 1)?;
            for &(first, last, limit) in &row_tiles {
                if limit <= first_col {
                    continue;
                }
                let rows = last - first;
                let queries = ops::reshape(&ops::narrow(q, 0, first, rows)?, &[-1, head_dim])?;
                // fp32 through the ReLU, as in the Triton indexer.
                let scores = ops::mm_out_dtype(&queries, &tile_keys, DType::F32)?;
                ops::clamp_min_(&scores, 0)?;
                let reduced = ops::sum(&ops::view(&scores, &[rows, heads, -1])?, 1)?;
                let to = ops::narrow(logits, 0, first - start, rows)?;
                let to = ops::narrow(&to, 1, first_col, last_col - first_col)?;
                ops::copy_(&to, &reduced, false)?;
            }
            first_col = last_col;
        }
    }
    if rt.observing() {
        rt.observe(CUBLAS_INDEXER, &[logits])?;
    }
    Ok(())
}

/// The query rows `qsa_select_paged_prefill` scores on this rank: with long
/// contexts (`tune_sm75`, at least 1 024 rows in multiples of 64, a context
/// of at least 16 384) each of 2 or 4 TP ranks scores its share of the rows
/// against the replicated keys, else every rank scores all rows.
pub fn prefill_shard(
    dims: &QsaDims,
    rows: i64,
    max_seq_len: i64,
    rank: usize,
    world: usize,
) -> (i64, i64, bool) {
    let world = world as i64;
    let sharded = TUNE_SM75
        && (dims.index_heads, dims.index_head_dim) == (4, 128)
        && rows >= 1024
        && rows % 64 == 0
        && max_seq_len >= LONG_CONTEXT
        && matches!(world, 2 | 4);
    if sharded {
        let shard_rows = rows / world;
        let start = rank as i64 * shard_rows;
        (start, start + shard_rows, true)
    } else {
        (0, rows, false)
    }
}

/// `qsa_select_paged_prefill`: scores in row chunks that keep the logits
/// under the workspace budget ([`QsaDims::max_logits_bytes`]); with long
/// contexts each rank scores its share of the rows ([`prefill_shard`]) and
/// the ranks gather the selections.
pub fn select_paged_prefill(
    rt: &Runtime,
    comm: &TpCommunicator,
    dims: &QsaDims,
    keys: &IndexerKeys<'_>,
    rows: &PrefillRows<'_>,
    block_indices: &Tensor,
) -> Result<()> {
    let num_rows = size(keys.q, 0)?;
    let columns = keys.columns()?;
    let logits_width = prefill_logits_width(rows.max_seq_len, dims.compress_ratio, columns);
    let rows_per_chunk = (dims.max_logits_bytes / (logits_width * 4)).max(1);
    let budget_bytes = dims.max_logits_bytes.max(columns * 4);
    let device = rt.device();
    let workspace = ops::empty(&[budget_bytes / 4], DType::F32, device)?;
    let topk_workspace = ops::empty(&[TOPK_WORKSPACE_BYTES], DType::U8, device)?;
    let (shard_start, shard_end, sharded) = prefill_shard(
        dims,
        num_rows,
        rows.max_seq_len,
        comm.rank(),
        comm.world_size(),
    );
    let tiles = match rows.tiles {
        Some(tiles)
            if (dims.index_heads, dims.index_head_dim) == (4, 128)
                && rows.max_seq_len >= LONG_CONTEXT
                && !Stream::current(rt.device_index())?.is_capturing()? =>
        {
            Some(tiles)
        }
        _ => None,
    };
    let mut start = shard_start;
    while start < shard_end {
        let end = (start + rows_per_chunk).min(shard_end);
        let logits = ops::view(
            &ops::slice(&workspace, 0, Some(0), Some((end - start) * logits_width))?,
            &[end - start, logits_width],
        )?;
        match &tiles {
            Some(tiles) => prefill_logits_cublas(rt, keys, tiles, start, &logits)?,
            None => prefill_logits(rt, dims, keys, rows, start, &logits)?,
        }
        select_top_blocks(
            rt,
            &logits,
            &ops::slice(keys.visible_blocks, 0, Some(start), Some(end))?,
            &ops::slice(block_indices, 0, Some(start), Some(end))?,
            &topk_workspace,
            dims.block_topk(),
            logits_width,
        )?;
        start = end;
    }
    if sharded {
        let local = ops::slice(block_indices, 0, Some(shard_start), Some(shard_end))?;
        let gathered = comm.all_gather(&local, 0)?;
        ops::copy_(block_indices, &gathered, false)?;
    }
    Ok(())
}

/// `expand_qsa_block_indices`: the selected blocks as token indices, then
/// the causal tail of the open group, into `out` (int32
/// `[rows, selection_width + 1]`, the last column the count).
pub fn expand_block_indices(
    rt: &Runtime,
    dims: &QsaDims,
    block_indices: &Tensor,
    positions: &Tensor,
    visible_blocks: &Tensor,
    out: &Tensor,
) -> Result<()> {
    rt.triton(
        EXPAND_INDICES,
        [
            grid_dim(size(block_indices, 0)?)?,
            grid_dim(cdiv(dims.selection_width(), EXPAND_COLUMN_BLOCK))?,
            1,
        ],
        &[
            TritonArg::Tensor(block_indices),
            TritonArg::Tensor(positions),
            TritonArg::Tensor(visible_blocks),
            TritonArg::Tensor(out),
            TritonArg::Int(stride(block_indices, 0)?),
            TritonArg::Int(stride(block_indices, 1)?),
            TritonArg::Int(stride(out, 0)?),
            TritonArg::Int(stride(out, 1)?),
            TritonArg::Int(dims.block_topk()),
            TritonArg::Int(dims.compress_ratio),
            TritonArg::Int(EXPAND_COLUMN_BLOCK),
        ],
    )
}

thread_local! {
    /// FlashInfer's `norm.gemma_rmsnorm`, loaded once per thread (TVM
    /// modules stay on the thread that loaded them).
    static GEMMA_RMSNORM: OnceCell<TvmFunction> = const { OnceCell::new() };
}

/// `flashinfer.norm.gemma_rmsnorm(x, weight, eps)`: a new tensor like `x`.
pub fn gemma_rmsnorm(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let out = ops::empty_like(x)?;
    GEMMA_RMSNORM.with(|cell| -> Result<()> {
        if cell.get().is_none() {
            let function = flashinfer::load(FlashInferModule::Norm)?.function("gemma_rmsnorm")?;
            // Unset just above, on this thread.
            let _ = cell.set(function);
        }
        let function = cell
            .get()
            .ok_or_else(|| Error::new("gemma_rmsnorm did not load"))?;
        function.call(&[
            TvmArg::Tensor(&out),
            TvmArg::Tensor(x),
            TvmArg::Tensor(weight),
            TvmArg::Float(eps),
            TvmArg::Bool(SM75_ENABLE_PDL),
        ])?;
        Ok(())
    })?;
    Ok(out)
}

fn two(mut parts: Vec<Tensor>, what: &str) -> Result<(Tensor, Tensor)> {
    match (parts.pop(), parts.pop(), parts.pop()) {
        (Some(b), Some(a), None) => Ok((a, b)),
        _ => Err(Error::new(format!("{what}: expected two parts"))),
    }
}

fn three(mut parts: Vec<Tensor>, what: &str) -> Result<(Tensor, Tensor, Tensor)> {
    match (parts.pop(), parts.pop(), parts.pop(), parts.pop()) {
        (Some(c), Some(b), Some(a), None) => Ok((a, b, c)),
        _ => Err(Error::new(format!("{what}: expected three parts"))),
    }
}

fn size(t: &Tensor, dim: usize) -> Result<i64> {
    t.sizes()?
        .get(dim)
        .copied()
        .ok_or_else(|| Error::new(format!("no dimension {dim}")))
}

fn stride(t: &Tensor, dim: usize) -> Result<i64> {
    t.strides()?
        .get(dim)
        .copied()
        .ok_or_else(|| Error::new(format!("no dimension {dim}")))
}

/// `torch.ops._C.persistent_topk(logits, lengths, output, workspace, k,
/// max_seq_len)` (`cooperative_topk` needs SM90).
fn persistent_topk(
    logits: &Tensor,
    lengths: &Tensor,
    output: &Tensor,
    workspace: &Tensor,
    k: i64,
    max_seq_len: i64,
) -> Result<()> {
    ops::call_void(
        "_C::persistent_topk",
        "",
        &[
            Arg::Tensor(logits),
            Arg::Tensor(lengths),
            Arg::Tensor(output),
            Arg::Tensor(workspace),
            Arg::Int(k),
            Arg::Int(max_seq_len),
        ],
    )
}

/// `canonicalize_topk` of the fork's `qsa_det_topk.cu`, since v0.3.9:
/// `persistent_topk` fills the rows that see more than `k` blocks in the order
/// in which its threads finish, and picks among equal scores the same way.
/// Afterwards such a row holds its blocks in ascending order, and of those with
/// the lowest score that still fits the ones with the lowest numbers.
fn canonicalize_topk(
    logits: &Tensor,
    visible_blocks: &Tensor,
    block_indices: &Tensor,
    k: i64,
) -> Result<()> {
    load_sm75_fork()?;
    ops::call_void(
        "sm75_fork::canonicalize_topk",
        "",
        &[
            Arg::Tensor(logits),
            Arg::Tensor(visible_blocks),
            Arg::Tensor(block_indices),
            Arg::Int(k),
        ],
    )
}

/// `qsa_indexer._topk`: `persistent_topk` and [`canonicalize_topk`], unless the
/// runtime replays a recorded selection (the A6 replay test).
fn select_top_blocks(
    rt: &Runtime,
    logits: &Tensor,
    visible_blocks: &Tensor,
    block_indices: &Tensor,
    workspace: &Tensor,
    k: i64,
    max_seq_len: i64,
) -> Result<()> {
    if rt.replay_topk(visible_blocks, block_indices)? {
        return Ok(());
    }
    persistent_topk(
        logits,
        visible_blocks,
        block_indices,
        workspace,
        k,
        max_seq_len,
    )?;
    canonicalize_topk(logits, visible_blocks, block_indices, k)
}

/// One rank's `Qwen4ExpQSAAttention` of a layer.
#[derive(Debug)]
pub struct QsaLayer<'w> {
    /// The reference's module path, e.g. `language_model.model.layers.3.self_attn`.
    name: String,
    dims: QsaDims,
    w: &'w QsaWeights,
    /// `qkv_proj`, with the indexer rows when they are fused into it.
    qkv_proj: Linear<'w>,
    /// The separate `indexer.index_qk_proj` when not fused.
    index_qk_proj: Option<Linear<'w>>,
    o_proj: Linear<'w>,
    /// The shared `rotary_emb.cos_sin_cache` (fp16 `[max_position, rotary_dim]`).
    cos_sin_cache: &'w Tensor,
    /// `_k_scale_float` and `_v_scale_float`.
    k_scale: f64,
    v_scale: f64,
    /// `_dcp_combine_ctx`: the DCP correction's kept kernel variant.
    dcp_ctx: dcp::CpTritonContext,
    /// Mode `fast` ([`QsaLayer::tune_sm75`]).
    fast: Option<FastPrefill>,
    /// Whether the forward sums its output over the ranks.
    reduce_results: bool,
}

impl<'w> QsaLayer<'w> {
    pub fn new(
        name: String,
        config: &TextConfig,
        tp: TpRank,
        w: &'w QsaWeights,
        cos_sin_cache: &'w Tensor,
        dense: &'w DenseDispatch,
        rt: &Runtime,
    ) -> Result<Self> {
        let dims = QsaDims::new(config, tp)?;
        let host_scale = |t: &Tensor, what: &str| -> Result<f64> {
            match t.to_vec::<f32>()?[..] {
                [s] => Ok(f64::from(s)),
                _ => Err(Error::new(format!("{name}: {what} is not a scalar"))),
            }
        };
        let main_rows = 2 * dims.q_size() + 2 * dims.kv_size();
        let (qkv_rows, index_rows) = match &w.index_qk_proj {
            None => (main_rows + dims.index_qk_size(), None),
            Some(index) => (main_rows, Some(index.sizes()?)),
        };
        let qkv_shape = match &w.qkv_proj {
            LinearWeight::Half(t) => t.sizes()?,
            LinearWeight::Int4(q) => vec![q.shape_n, q.shape_k],
            LinearWeight::Nvfp4(q) => vec![q.outputs, q.shape_k],
            LinearWeight::W4a8(q) => vec![q.outputs, q.inputs],
        };
        if qkv_shape != [qkv_rows, dims.hidden] {
            return Err(Error::new(format!(
                "{name}: qkv_proj {qkv_shape:?}, expected [{qkv_rows}, {}]",
                dims.hidden
            )));
        }
        if let Some(index) = index_rows {
            if index != [dims.index_qk_size(), dims.hidden] {
                return Err(Error::new(format!("{name}: index_qk_proj {index:?}")));
            }
        }
        let cache_sizes = cos_sin_cache.sizes()?;
        if cache_sizes.len() != 2 || cache_sizes[1] != dims.rotary_dim {
            return Err(Error::new(format!("{name}: cos_sin_cache {cache_sizes:?}")));
        }
        Ok(Self {
            k_scale: host_scale(&w.k_scale, "k_scale")?,
            v_scale: host_scale(&w.v_scale, "v_scale")?,
            qkv_proj: Linear::new(&w.qkv_proj, Some(dense), rt)?,
            index_qk_proj: w.index_qk_proj.as_ref().map(Linear::Half),
            o_proj: Linear::new(&w.o_proj, Some(dense), rt)?,
            name,
            dims,
            w,
            cos_sin_cache,
            dcp_ctx: dcp::CpTritonContext::default(),
            fast: None,
            reduce_results: true,
        })
    }

    /// `VLLM_QWEN4_SM75_TUNING`, `VLLM_SM75_QSA_ATTN_CUDA` and
    /// `VLLM_SM75_QSA_INDEXER_CUBLAS`: prefills run the ways of mode `fast`.
    pub(crate) fn tune_sm75(&mut self, prefill: FastPrefill) {
        self.dims.max_logits_bytes = TUNED_MAX_LOGITS_BYTES;
        self.fast = Some(prefill);
    }

    /// `reduce_results=False`: the forward returns this rank's part of the
    /// output and leaves the sum over the ranks to its caller.
    pub(crate) fn leave_partial(&mut self) {
        self.reduce_results = false;
    }

    pub fn dims(&self) -> &QsaDims {
        &self.dims
    }

    /// The DCP correction's kept kernel variant.
    pub fn dcp_context(&self) -> &dcp::CpTritonContext {
        &self.dcp_ctx
    }

    /// [`dcp::CpTritonContext::prime`] for a startup run of `num_tokens`
    /// tokens on rank `rank` of a DCP group of `world`: the correction sees
    /// the query heads gathered over the group.
    pub fn prime_dcp_context(
        &self,
        rt: &Runtime,
        num_tokens: i64,
        world: i64,
        rank: i64,
    ) -> Result<()> {
        self.dcp_ctx.prime(
            rt,
            num_tokens,
            self.dims.heads * world,
            self.dims.head_dim,
            world,
            rank,
        )
    }

    fn observe(&self, rt: &Runtime, part: &str, outputs: &[&Tensor]) -> Result<()> {
        if !rt.observing() {
            Ok(())
        } else if part.is_empty() {
            rt.observe(&self.name, outputs)
        } else {
            rt.observe(&format!("{}.{part}", self.name), outputs)
        }
    }

    /// `Qwen4ExpQSAAttention.forward(positions, hidden_states)`: fp16
    /// `[n, hidden]`, reduced over the ranks, with the step's tokens in the
    /// first rows. `positions` is the int64 `[3, n]` view of the rope
    /// position buffer. With DCP (`meta.dcp()`) `dcp` is this rank's DCP
    /// group.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward(
        &self,
        rt: &Runtime,
        comm: &TpCommunicator,
        dcp: Option<&GroupCommunicator>,
        hidden: &Tensor,
        positions: &Tensor,
        cache: &QsaCache,
        meta: &QsaMetadata,
        cores: &mut Cores<'_>,
    ) -> Result<Tensor> {
        let d = &self.dims;
        let n = size(hidden, 0)?;
        if n < meta.num_tokens || hidden.sizes()? != [n, d.hidden] || positions.sizes()? != [3, n] {
            return Err(Error::new(format!(
                "{}: hidden {:?} and positions {:?} for {} tokens",
                self.name,
                hidden.sizes()?,
                positions.sizes()?,
                meta.num_tokens
            )));
        }
        let qkv = self.qkv_proj.forward(hidden)?;
        self.observe(rt, "qkv_proj", &[&qkv])?;
        if cores.recorder.is_none() {
            if let Some(own) = self.own_kernels(rt, &qkv, positions, cache, meta)? {
                let prepared = self.own_rows(own, &qkv, positions, cache, meta)?;
                let selected = self.choose_tokens(rt, comm, &prepared.index_query, cache, meta)?;
                self.observe(rt, "indexer", &[&selected])?;
                let output = ops::new_empty(&qkv, &[n, d.heads, d.head_dim])?;
                if n > meta.num_tokens {
                    ops::zero_(&ops::slice(&output, 0, Some(meta.num_tokens), None)?)?;
                }
                let attention = self.attention(&prepared.query, cache, &selected, meta);
                let rows = rows_of_tokens(&output, 0, meta.num_tokens)?;
                own_sparse_attention(own, &attention, &rows, &prepared.gate)?;
                return self.project_output(rt, comm, &output);
            }
        }
        let (qkv_main, projected_qk) = match &self.index_qk_proj {
            None => two(
                ops::split_with_sizes(
                    &qkv,
                    &[2 * d.q_size() + 2 * d.kv_size(), d.index_qk_size()],
                    -1,
                )?,
                "qkv",
            )?,
            // Qwen4ExpQSAIndexer.forward without a fused projection:
            // index_qk_proj(hidden_states).
            Some(index) => {
                let projected = index.forward(hidden)?;
                self.observe(rt, "indexer.index_qk_proj", &[&projected])?;
                (qkv.shallow_clone()?, projected)
            }
        };
        let (query, key, value, gate) = self.project_qkv_gate(rt, &qkv_main, positions)?;
        let attn_output = ops::new_empty(&qkv, &[n, d.heads, d.head_dim])?;

        let inputs = || {
            Ok(QsaCore {
                projected_qk: projected_qk.shallow_clone()?,
                query: query.shallow_clone()?,
                key: key.shallow_clone()?,
                value: value.shallow_clone()?,
                gate: gate.shallow_clone()?,
                output: attn_output.shallow_clone()?,
            })
        };
        cores.run(
            || inputs().map(Core::Qsa),
            || self.run_core(rt, comm, dcp, &inputs()?, positions, cache, meta),
        )?;

        self.project_output(rt, comm, &attn_output)
    }

    /// The layer's output from the gated output of the attention
    /// `[n, heads, head_dim]`.
    fn project_output(
        &self,
        rt: &Runtime,
        comm: &TpCommunicator,
        attn_output: &Tensor,
    ) -> Result<Tensor> {
        let flat = ops::flatten(attn_output, -2, -1)?;
        let partial = self.o_proj.forward(&flat)?;
        let out = if self.reduce_results {
            comm.all_reduce(&partial)?
        } else {
            partial
        };
        self.observe(rt, "o_proj", &[&out])?;
        self.observe(rt, "", &[&out])?;
        Ok(out)
    }

    /// `_run_qsa`: the indexer, the K/V write and the sparse attention of the
    /// step's tokens.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_core(
        &self,
        rt: &Runtime,
        comm: &TpCommunicator,
        dcp: Option<&GroupCommunicator>,
        core: &QsaCore,
        positions: &Tensor,
        cache: &QsaCache,
        meta: &QsaMetadata,
    ) -> Result<()> {
        let rows = |t: &Tensor| rows_of_tokens(t, 0, meta.num_tokens);
        let positions = rows_of_tokens(positions, 1, meta.num_tokens)?;
        let projected_qk = rows(&core.projected_qk)?;
        let selected = self.indexer(rt, comm, &projected_qk, &positions, cache, meta)?;
        self.observe(rt, "indexer", &[&selected])?;
        let (key, value) = (rows(&core.key)?, rows(&core.value)?);
        self.write_kv(rt, &key, &value, cache, &meta.slot_mapping)?;
        ops::call_void("aten::zero_", "", &[Arg::Tensor(&core.output)])?;
        let (query, gate) = (rows(&core.query)?, rows(&core.gate)?);
        let output = rows(&core.output)?;
        self.sparse_attention(rt, dcp, &query, cache, &selected, meta, &output, &gate)
    }

    /// `do_kv_cache_update`: K and V (`[n, kv_heads, head_dim]`) into
    /// the main cache at their slots.
    fn write_kv(
        &self,
        rt: &Runtime,
        key: &Tensor,
        value: &Tensor,
        cache: &QsaCache,
        slots: &Tensor,
    ) -> Result<()> {
        match cache.kv_dtype {
            KvCacheDtype::Fp8 => reshape_and_cache_flash(
                key,
                value,
                &cache.key,
                &cache.value,
                slots,
                &self.w.k_scale,
                &self.w.v_scale,
            ),
            KvCacheDtype::Nvfp4 => {
                // store_nvfp4 over the [page, head, token, bytes] view: the
                // row base is K's, its strides (block, token, head) K's.
                let num_slots = size(slots, 0)?;
                if num_slots == 0 {
                    return Ok(());
                }
                let c = &cache.key;
                // num_warps=4, Triton's default num_stages.
                rt.triton(
                    STORE_NVFP4,
                    [grid_dim(num_slots)?, grid_dim(size(key, 1)?)?, 2],
                    &[
                        TritonArg::Tensor(key),
                        TritonArg::Tensor(value),
                        TritonArg::Tensor(c),
                        TritonArg::Tensor(slots),
                        TritonArg::Int(stride(key, 0)?),
                        TritonArg::Int(stride(key, 1)?),
                        TritonArg::Int(stride(value, 0)?),
                        TritonArg::Int(stride(value, 1)?),
                        TritonArg::Int(stride(c, 0)?),
                        TritonArg::Int(stride(c, 1)?),
                        TritonArg::Int(stride(c, 2)?),
                        // PAGE_SIZE, HEAD_DIM
                        TritonArg::Int(size(c, 1)?),
                        TritonArg::Int(self.dims.head_dim),
                    ],
                )
            }
        }
    }

    /// `_project_qkv_gate`, fused branch: (query `[n, heads, head_dim]`,
    /// key and value `[n, kv_heads, head_dim]`, raw gate `[n, q_size]`).
    fn project_qkv_gate(
        &self,
        rt: &Runtime,
        qkv: &Tensor,
        positions: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
        let d = &self.dims;
        let n = size(qkv, 0)?;
        let (q_gate, k, v) = three(
            ops::split_with_sizes(qkv, &[2 * d.q_size(), d.kv_size(), d.kv_size()], -1)?,
            "q/k/v",
        )?;
        let device = rt.device();
        let q_out = ops::empty(&[n, d.q_size()], PARAM_DTYPE, device)?;
        let k_out = ops::empty(&[n, d.kv_size()], PARAM_DTYPE, device)?;
        let gate_out = ops::empty_like(&q_out)?;
        let half_rotary = d.rotary_dim / 2;
        let head_block = next_power_of_2(d.head_dim);
        rt.triton_with(
            FUSED_QK_NORM_ROPE_GATE,
            [grid_dim(n)?, grid_dim(d.heads + d.kv_heads)?, 1],
            &[
                TritonArg::Tensor(&q_gate),
                TritonArg::Tensor(&k),
                TritonArg::Tensor(&q_out),
                TritonArg::Tensor(&k_out),
                TritonArg::Tensor(&gate_out),
                TritonArg::Tensor(&self.w.q_norm),
                TritonArg::Tensor(&self.w.k_norm),
                TritonArg::Tensor(self.cos_sin_cache),
                TritonArg::Tensor(positions),
                TritonArg::Int(stride(&q_gate, 0)?),
                TritonArg::Int(stride(&k, 0)?),
                TritonArg::Int(stride(&q_out, 0)?),
                TritonArg::Int(stride(&k_out, 0)?),
                TritonArg::Int(stride(&gate_out, 0)?),
                TritonArg::Int(stride(self.cos_sin_cache, 0)?),
                TritonArg::Int(stride(positions, 0)?),
                TritonArg::Int(stride(positions, 1)?),
                TritonArg::Int(d.heads),
                TritonArg::Int(d.kv_heads),
                TritonArg::Int(d.head_dim),
                TritonArg::Int(d.rotary_dim),
                TritonArg::Int(half_rotary),
                TritonArg::Float(d.eps),
                // norm_beta: GemmaRMSNorm's 1 + w.
                TritonArg::Float(1.0),
                TritonArg::Dtype("fp16"),
                TritonArg::Int(head_block),
                TritonArg::Int(next_power_of_2(half_rotary)),
                TritonArg::Bool(d.rotary_dim < d.head_dim),
                // HAS_MROPE with MROPE_SECTION_H, MROPE_SECTION_W
                TritonArg::Bool(true),
                TritonArg::Int(d.mrope_section[1]),
                TritonArg::Int(d.mrope_section[2]),
            ],
            TritonOptions {
                num_warps: (head_block / 64).max(1) as u32,
                num_stages: 2,
            },
        )?;
        Ok((
            ops::view(&q_out, &[n, d.heads, d.head_dim])?,
            ops::view(&k_out, &[n, d.kv_heads, d.head_dim])?,
            ops::view(&v, &[n, d.kv_heads, d.head_dim])?,
            gate_out,
        ))
    }

    /// The attention of the step's tokens to the `selected` ones.
    fn attention<'a>(
        &'a self,
        q: &'a Tensor,
        cache: &'a QsaCache,
        selected: &'a Tensor,
        meta: &'a QsaMetadata,
    ) -> SparseAttention<'a> {
        SparseAttention {
            q,
            k_cache: &cache.key,
            v_cache: &cache.value,
            kv_dtype: cache.kv_dtype,
            logical_indices: selected,
            block_table: &meta.block_table,
            token_to_req: &meta.token_to_req,
            use_prefill_config: meta.max_query_len > meta.max_decode_query_len,
            k_scale: self.k_scale,
            v_scale: self.v_scale,
            fast: self.fast.as_ref(),
        }
    }

    /// Everything between the projection of a step's tokens, `qkv`, and the
    /// indexer's choice: the queries, and the caches' new rows.
    pub fn prepare(
        &self,
        rt: &Runtime,
        qkv: &Tensor,
        positions: &Tensor,
        cache: &QsaCache,
        meta: &QsaMetadata,
    ) -> Result<QsaPrepared> {
        if let Some(own) = self.own_kernels(rt, qkv, positions, cache, meta)? {
            return self.own_rows(own, qkv, positions, cache, meta);
        }
        let d = &self.dims;
        let main = 2 * d.q_size() + 2 * d.kv_size();
        let parts = ops::split_with_sizes(qkv, &[main, d.index_qk_size()], -1)?;
        let (qkv_main, projected_qk) = two(parts, "qkv")?;
        let (query, key, value, gate) = self.project_qkv_gate(rt, &qkv_main, positions)?;
        let index_query = self.index_rows(rt, &projected_qk, positions, cache, meta)?;
        self.write_kv(rt, &key, &value, cache, &meta.slot_mapping)?;
        Ok(QsaPrepared {
            gate: ops::view(&gate, &query.sizes()?)?,
            query,
            index_query,
        })
    }

    /// The kernels of this port, if they are in use and can compute the step
    /// with the projection `qkv`: up to [`own::MAX_ROWS`] tokens, the FP8 cache
    /// and a ring that keeps the keys before the step while the step writes its
    /// own.
    fn own_kernels<'a>(
        &self,
        rt: &'a Runtime,
        qkv: &Tensor,
        positions: &Tensor,
        cache: &QsaCache,
        meta: &QsaMetadata,
    ) -> Result<Option<&'a OwnKernels>> {
        let Some(own) = rt.qwen4_kernels() else {
            return Ok(None);
        };
        if !rt.new_kernels().sparse_attention || cache.kv_dtype != KvCacheDtype::Fp8 {
            return Ok(None);
        }
        let d = &self.dims;
        let fits = (1..=own::MAX_ROWS).contains(&meta.num_tokens)
            && self.index_qk_proj.is_none()
            && meta.dcp() == (1, 0)
            && [d.heads, d.kv_heads, d.head_dim] == [OWN_HEADS, 1, OWN_HEAD_DIM]
            && [d.index_heads, d.index_head_dim] == [OWN_INDEX_HEADS, OWN_INDEX_HEAD_DIM]
            && d.compress_ratio == OWN_COMPRESS_RATIO
            && d.mrope_interleaved
            && d.rotary_dim <= OWN_INDEX_HEAD_DIM
            && size(&cache.ring_keys, 1)? >= meta.max_query_len + d.compress_ratio - 1
            && qkv.dtype()? == DType::F16
            && self.cos_sin_cache.dtype()? == DType::F16
            && positions.dtype()? == DType::I64
            && stride(positions, 1)? == 1
            && fits_own_attention(&cache.key, &cache.value)?;
        Ok(fits.then_some(own))
    }

    /// [`Self::prepare`] with `rust/kernels/sparse_rows.cuh`. The gates stay
    /// where they are in the projection.
    fn own_rows(
        &self,
        own: &OwnKernels,
        qkv: &Tensor,
        positions: &Tensor,
        cache: &QsaCache,
        meta: &QsaMetadata,
    ) -> Result<QsaPrepared> {
        let d = &self.dims;
        let (rows, device) = (meta.num_tokens, qkv.device()?);
        let query = ops::empty(&[rows, d.heads, d.head_dim], PARAM_DTYPE, device)?;
        let index_sizes = [rows, d.index_heads, d.index_head_dim];
        let index_query = ops::empty(&index_sizes, PARAM_DTYPE, device)?;
        let (ring, ring_positions) = (&cache.ring_keys, &cache.ring_positions);
        own.start(
            "sparse_rows_",
            8,
            rows * OWN_BLOCKS_PER_ROW,
            &[
                KernelArg::Tensor(qkv),
                KernelArg::Tensor(positions),
                KernelArg::Tensor(&meta.slot_mapping),
                KernelArg::Tensor(&meta.ring_slots),
                KernelArg::Tensor(&meta.compressed_slots),
                KernelArg::Tensor(&meta.logical_positions),
                KernelArg::Tensor(&meta.token_to_req),
                KernelArg::Tensor(&meta.query_start_loc),
                KernelArg::Tensor(&meta.ring_block_table),
                KernelArg::Tensor(&cache.key),
                KernelArg::Tensor(&cache.value),
                KernelArg::Tensor(&cache.compressed),
                KernelArg::Tensor(ring),
                KernelArg::Tensor(ring_positions),
                KernelArg::Tensor(self.cos_sin_cache),
                KernelArg::Tensor(&self.w.q_norm),
                KernelArg::Tensor(&self.w.k_norm),
                KernelArg::Tensor(&self.w.indexer_q_layernorm),
                KernelArg::Tensor(&self.w.indexer_k_layernorm),
                KernelArg::Tensor(&query),
                KernelArg::Tensor(&index_query),
                KernelArg::I64(stride(&cache.key, 0)?),
                KernelArg::I64(stride(&cache.compressed, 0)?),
                KernelArg::I64(stride(ring, 0)?),
                KernelArg::I64(stride(ring_positions, 0)?),
                KernelArg::F32(self.k_scale as f32),
                KernelArg::F32(self.v_scale as f32),
                KernelArg::F32(d.eps as f32),
                own::int(stride(qkv, 0)?)?,
                own::int(stride(positions, 0)?)?,
                own::int(stride(&cache.key, 1)?)?,
                own::int(size(&cache.key, 1)?)?,
                own::int(size(&cache.compressed, 1)?)?,
                own::int(size(ring, 0)?)?,
                own::int(size(ring, 1)?)?,
                own::int(stride(ring, 1)?)?,
                own::int(stride(ring_positions, 1)?)?,
                own::int(stride(self.cos_sin_cache, 0)?)?,
                own::int(d.rotary_dim)?,
                own::int(d.mrope_section[1])?,
                own::int(d.mrope_section[2])?,
            ],
        )?;
        let width = stride(qkv, 0)?;
        let gate = ops::as_strided(
            qkv,
            &[rows, d.heads, d.head_dim],
            &[width, 2 * d.head_dim, 1],
            qkv.storage_offset()? + d.head_dim,
        )?;
        Ok(QsaPrepared {
            query,
            gate,
            index_query,
        })
    }

    /// `apply_qsa_rope(rotary_emb, positions, x)` with 2-D positions: M-RoPE
    /// of `x` (`[n, heads, head]`) in place through `triton_mrope`.
    fn apply_rope(&self, rt: &Runtime, positions: &Tensor, x: &Tensor) -> Result<Tensor> {
        let d = &self.dims;
        let sizes = x.sizes()?;
        let [n, heads, head] = sizes[..] else {
            return Err(Error::new("QSA rope input must be [n, heads, head]"));
        };
        let cos_sin = ops::index(self.cos_sin_cache, &[Some(positions)])?;
        let (cos, sin) = two(ops::chunk(&cos_sin, 2, -1)?, "cos_sin")?;
        let flat = ops::reshape(x, &[n, -1])?;
        // The kernel rotates a key too; apply_qsa_rope passes a scratch one.
        let scratch = ops::new_empty(x, &[n, head])?;
        let cos = ops::contiguous(&cos)?;
        let sin = ops::contiguous(&sin)?;
        let rd = d.rotary_dim;
        rt.triton(
            MROPE,
            [grid_dim(n)?, 1, 1],
            &[
                TritonArg::Tensor(&flat),
                TritonArg::Tensor(&scratch),
                TritonArg::Tensor(&cos),
                TritonArg::Tensor(&sin),
                TritonArg::Int(n),
                TritonArg::Int(stride(&flat, 0)?),
                TritonArg::Int(stride(&scratch, 0)?),
                TritonArg::Int(heads),
                TritonArg::Int(1),
                TritonArg::Int(head),
                TritonArg::Int(rd),
                TritonArg::Int(next_power_of_2(heads)),
                TritonArg::Int(1),
                TritonArg::Int(next_power_of_2(rd)),
                TritonArg::Int(d.mrope_section[0]),
                TritonArg::Int(d.mrope_section[1]),
                TritonArg::Int(d.mrope_section[2]),
                TritonArg::Bool(d.mrope_interleaved),
                // is_neox_style (get_rope's default)
                TritonArg::Bool(true),
            ],
        )?;
        ops::reshape(&flat, &[n, heads, head])
    }

    /// `QSAIndexer.forward`, unfused branch: updates the indexer caches and
    /// returns the int32 selection `[n, selection_width + 1]` (token indices,
    /// -1 padded, then the count).
    fn indexer(
        &self,
        rt: &Runtime,
        comm: &TpCommunicator,
        projected_qk: &Tensor,
        positions: &Tensor,
        cache: &QsaCache,
        meta: &QsaMetadata,
    ) -> Result<Tensor> {
        let q = self.index_rows(rt, projected_qk, positions, cache, meta)?;
        self.choose_tokens(rt, comm, &q, cache, meta)
    }

    /// The first half of [`Self::indexer`]: writes the step's keys into the
    /// indexer caches and returns the queries `[n, index_heads, index_head]`.
    fn index_rows(
        &self,
        rt: &Runtime,
        projected_qk: &Tensor,
        positions: &Tensor,
        cache: &QsaCache,
        meta: &QsaMetadata,
    ) -> Result<Tensor> {
        let d = &self.dims;
        let ihd = d.index_head_dim;
        let (projected_q, raw_keys) = two(
            ops::split_with_sizes(projected_qk, &[d.index_heads * ihd, ihd], -1)?,
            "indexer q/k",
        )?;
        let q = ops::reshape(&projected_q, &[-1, d.index_heads, ihd])?;
        let normed = gemma_rmsnorm(
            &ops::reshape(&q, &[-1, ihd])?,
            &self.w.indexer_q_layernorm,
            d.eps,
        )?;
        let q = ops::reshape(&normed, &q.sizes()?)?;
        let q = self.apply_rope(rt, positions, &q)?;

        // canonical_qsa_rope_positions: [n, 1, 3], a view.
        let position_rows = ops::unsqueeze(&ops::transpose(positions, 0, 1)?, 1)?;
        let raw_rows = ops::reshape(&raw_keys, &[-1, 1, ihd])?;
        let (pooled, first_positions) =
            self.compress(rt, &raw_rows, &position_rows, cache, meta)?;
        let compressed = gemma_rmsnorm(
            &ops::reshape(&pooled, &[-1, ihd])?,
            &self.w.indexer_k_layernorm,
            d.eps,
        )?;
        let compressed = ops::reshape(&compressed, &[-1, 1, ihd])?;
        let first_positions = ops::transpose(&first_positions, 0, 1)?;
        let compressed = self.apply_rope(rt, &first_positions, &compressed)?;
        store_rows(rt, &cache.compressed, &meta.compressed_slots, &compressed)?;
        store_rows(rt, &cache.ring_keys, &meta.ring_slots, &raw_rows)?;
        store_rows(rt, &cache.ring_positions, &meta.ring_slots, &position_rows)?;
        Ok(q)
    }

    /// The second half of [`Self::indexer`]: the selection for the queries `q`.
    fn choose_tokens(
        &self,
        rt: &Runtime,
        comm: &TpCommunicator,
        q: &Tensor,
        cache: &QsaCache,
        meta: &QsaMetadata,
    ) -> Result<Tensor> {
        let d = &self.dims;
        let n = meta.num_tokens;
        let device = rt.device();
        let out = ops::empty(&[n, d.selection_width() + 1], DType::I32, device)?;
        let block_indices = ops::empty(&[n, d.block_topk()], DType::I32, device)?;
        // Decode requests lead and share one query length; the prefill
        // requests follow, their query_start_loc not rebased.
        let (decodes, decode_tokens) = (meta.num_decodes, meta.num_decode_tokens);
        let rows_of = |t: &Tensor, start: i64, end: Option<i64>| ops::slice(t, 0, Some(start), end);
        if decode_tokens > 0 {
            if decodes * meta.decode_query_len != decode_tokens {
                return Err(Error::new(
                    "QSA decode rows must form a uniform request batch",
                ));
            }
            let keys = IndexerKeys {
                q: &rows_of(q, 0, Some(decode_tokens))?,
                k_cache: &cache.compressed,
                page_table: &rows_of(&meta.compressed_table, 0, Some(decodes))?,
                visible_blocks: &rows_of(&meta.visible_blocks, 0, Some(decode_tokens))?,
            };
            select_paged_decode(
                rt,
                d,
                &keys,
                meta.decode_query_len,
                &rows_of(&block_indices, 0, Some(decode_tokens))?,
            )?;
        }
        if decode_tokens < n {
            let keys = IndexerKeys {
                q: &rows_of(q, decode_tokens, Some(n))?,
                k_cache: &cache.compressed,
                page_table: &rows_of(&meta.compressed_table, decodes, None)?,
                visible_blocks: &rows_of(&meta.visible_blocks, decode_tokens, Some(n))?,
            };
            let rows = PrefillRows {
                query_start_loc: &rows_of(&meta.query_start_loc, decodes, None)?,
                max_query_len: meta.max_query_len,
                max_seq_len: meta.max_seq_len,
                tiles: self.fast.as_ref().map(|_| meta.prefill_tiles()),
            };
            select_paged_prefill(
                rt,
                comm,
                d,
                &keys,
                &rows,
                &rows_of(&block_indices, decode_tokens, Some(n))?,
            )?;
        }
        expand_block_indices(
            rt,
            d,
            &block_indices,
            &meta.logical_positions,
            &meta.visible_blocks,
            &out,
        )?;
        Ok(out)
    }

    /// `qsa_compress_groups_with_ratio`: (pooled fp16 `[n, 1, head]`, the
    /// first positions of the groups int64 `[n, 3]`).
    fn compress(
        &self,
        rt: &Runtime,
        raw_rows: &Tensor,
        position_rows: &Tensor,
        cache: &QsaCache,
        meta: &QsaMetadata,
    ) -> Result<(Tensor, Tensor)> {
        let rows = meta.num_tokens;
        let head = self.dims.index_head_dim;
        let device = rt.device();
        let pooled = ops::empty(&[rows, 1, head], PARAM_DTYPE, device)?;
        let first_positions = ops::empty(&[rows, 3], DType::I64, device)?;
        let ring = &cache.ring_keys;
        let rope = &cache.ring_positions;
        let table = &meta.ring_block_table;
        rt.triton(
            COMPRESS_GROUPS,
            [grid_dim(rows)?, 1, 1],
            &[
                TritonArg::Tensor(raw_rows),
                TritonArg::Tensor(position_rows),
                TritonArg::Tensor(ring),
                TritonArg::Tensor(rope),
                TritonArg::Tensor(table),
                TritonArg::Tensor(&meta.token_to_req),
                TritonArg::Tensor(&meta.query_start_loc),
                TritonArg::Tensor(&meta.logical_positions),
                TritonArg::Tensor(&meta.compressed_slots),
                TritonArg::Tensor(&pooled),
                TritonArg::Tensor(&first_positions),
                TritonArg::Int(stride(raw_rows, 0)?),
                TritonArg::Int(stride(raw_rows, 2)?),
                TritonArg::Int(stride(position_rows, 0)?),
                TritonArg::Int(stride(position_rows, 2)?),
                TritonArg::Int(stride(ring, 0)?),
                TritonArg::Int(stride(ring, 1)?),
                TritonArg::Int(stride(ring, 3)?),
                TritonArg::Int(stride(rope, 0)?),
                TritonArg::Int(stride(rope, 1)?),
                TritonArg::Int(stride(rope, 3)?),
                TritonArg::Int(stride(table, 0)?),
                TritonArg::Int(stride(&pooled, 0)?),
                TritonArg::Int(stride(&pooled, 2)?),
                TritonArg::Int(stride(&first_positions, 0)?),
                TritonArg::Int(stride(&first_positions, 1)?),
                TritonArg::Int(rows),
                TritonArg::Int(size(ring, 0)?),
                TritonArg::Int(size(&meta.query_start_loc, 0)? - 1),
                TritonArg::Int(size(ring, 1)?),
                TritonArg::Int(self.dims.compress_ratio),
                TritonArg::Int(head),
                TritonArg::Int(next_power_of_2(head)),
                // LOAD_ROPE_POSITIONS: the ring keeps the rope positions.
                TritonArg::Bool(true),
            ],
        )?;
        Ok((pooled, first_positions))
    }

    /// `Qwen4ExpQSAImpl.forward` → `qsa_sparse_paged_attention` into `out`
    /// (`[n, heads, head_dim]`), gated by `sigmoid(gate)`.
    #[allow(clippy::too_many_arguments)]
    fn sparse_attention(
        &self,
        rt: &Runtime,
        dcp: Option<&GroupCommunicator>,
        q: &Tensor,
        cache: &QsaCache,
        selected: &Tensor,
        meta: &QsaMetadata,
        out: &Tensor,
        gate: &Tensor,
    ) -> Result<()> {
        let attention = self.attention(q, cache, selected, meta);
        // Qwen4ExpQSAImpl.forward: the DCP path with a DCP group of more
        // than one rank.
        match (meta.dcp(), dcp) {
            ((1, _), None) => {
                let context = meta.max_seq_len;
                if self.fast.is_some() && qsa_prefill::is_short_prefill(&attention, context)? {
                    return qsa_prefill::short_prefill(rt, &attention, context, out, gate);
                }
                sparse_paged_attention_gated(rt, &attention, out, gate)
            }
            ((size, rank), Some(group))
                if size > 1
                    && i64::try_from(group.world_size()).ok() == Some(size)
                    && i64::try_from(group.rank()).ok() == Some(rank) =>
            {
                forward_qsa_dcp(
                    rt,
                    group,
                    &self.dcp_ctx,
                    dcp::CP_KV_CACHE_INTERLEAVE_SIZE,
                    &attention,
                    out,
                    gate,
                )
            }
            ((size, rank), group) => Err(Error::new(format!(
                "{}: metadata of DCP rank {rank} of {size} with {}",
                self.name,
                group.map_or("no DCP group".to_string(), |g| format!(
                    "DCP rank {} of {}",
                    g.rank(),
                    g.world_size()
                ))
            ))),
        }
    }
}

/// What a step's attention needs, made from its projection
/// ([`QsaLayer::prepare`]).
#[derive(Debug)]
pub struct QsaPrepared {
    /// fp16 `[n, heads, head_dim]`: the queries, and the logits of their gates.
    pub query: Tensor,
    pub gate: Tensor,
    /// fp16 `[n, index_heads, index_head_dim]`: the indexer's queries.
    pub index_query: Tensor,
}

/// The inputs of `qsa_sparse_paged_attention` (`nvidia/ops/qsa.py`).
#[derive(Debug, Clone, Copy)]
pub struct SparseAttention<'a> {
    /// fp16 `[rows, heads, head_dim]`.
    pub q: &'a Tensor,
    /// uint8 `[blocks, page, kv_heads, half_row]`: the K and V halves of the
    /// main cache.
    pub k_cache: &'a Tensor,
    pub v_cache: &'a Tensor,
    pub kv_dtype: KvCacheDtype,
    /// int32 `[rows, selection_width + 1]`: token indices, then the count.
    pub logical_indices: &'a Tensor,
    pub block_table: &'a Tensor,
    pub token_to_req: &'a Tensor,
    /// `max_query_len > _max_decode_query_len`: steers the top of
    /// `_select_config`.
    pub use_prefill_config: bool,
    /// `_k_scale_float` and `_v_scale_float` (unused for nvfp4).
    pub k_scale: f64,
    pub v_scale: f64,
    /// `VLLM_SM75_QSA_ATTN_CUDA`: a prefill takes the fork's CUDA kernel.
    pub fast: Option<&'a FastPrefill>,
}

/// `qsa_sparse_paged_attention(..., out, output_gate=gate)`: the gated
/// output in `out`'s dtype (fp16 `[rows, heads, head_dim]`), from the raw
/// gate `[rows, heads * head_dim]`.
pub fn sparse_paged_attention_gated(
    rt: &Runtime,
    a: &SparseAttention<'_>,
    out: &Tensor,
    gate: &Tensor,
) -> Result<()> {
    let gate_view = ops::view(gate, &a.q.sizes()?)?;
    if let Some(own) = own_kernels(rt, a, out, &gate_view)? {
        return own_sparse_attention(own, a, out, &gate_view);
    }
    sparse_paged_attention(rt, a, out, None, &gate_view)
}

/// The kernels of this port, if they are in use and can compute this
/// attention: up to [`own::MAX_ROWS`] rows, one key head, the FP8 cache.
fn own_kernels<'a>(
    rt: &'a Runtime,
    a: &SparseAttention<'_>,
    out: &Tensor,
    gate: &Tensor,
) -> Result<Option<&'a OwnKernels>> {
    let Some(own) = rt.qwen4_kernels() else {
        return Ok(None);
    };
    if !rt.new_kernels().sparse_attention || a.kv_dtype != KvCacheDtype::Fp8 {
        return Ok(None);
    }
    let rows = size(a.q, 0)?;
    let queries = [rows, OWN_HEADS, OWN_HEAD_DIM];
    let mut fits = (1..=own::MAX_ROWS).contains(&rows) && fits_own_attention(a.k_cache, a.v_cache)?;
    for t in [a.q, gate, out] {
        fits &= own::is_plain(t, &queries)?;
    }
    for ints in [a.logical_indices, a.block_table, a.token_to_req] {
        fits &= ints.dtype()? == DType::I32;
    }
    Ok(fits.then_some(own))
}

/// Whether [`own_sparse_attention`] can read these halves of an FP8 cache.
fn fits_own_attention(k_cache: &Tensor, v_cache: &Tensor) -> Result<bool> {
    let mut fits = k_cache.strides()? == v_cache.strides()?;
    for cache in [k_cache, v_cache] {
        fits &= cache.dtype()? == DType::U8
            && cache.sizes()?[2..] == [1, OWN_HEAD_DIM]
            && cache.data_ptr()? % 16 == 0
            && stride(cache, 0)? % 16 == 0
            && stride(cache, 1)? % 16 == 0;
    }
    Ok(fits)
}

/// The attention with the kernels of `rust/kernels/sparse_attention.cuh`, into
/// `out` `[rows, heads, head_dim]` without gaps; `gate` may have gaps between
/// its rows and heads.
fn own_sparse_attention(
    own: &OwnKernels,
    a: &SparseAttention<'_>,
    out: &Tensor,
    gate: &Tensor,
) -> Result<()> {
    let (rows, device) = (size(a.q, 0)?, a.q.device()?);
    let width = size(a.logical_indices, 1)? - 1;
    let chunks = cdiv(width, OWN_TOKENS_PER_WARP * i64::from(OWN_WARPS));
    let parts = [rows, chunks, OWN_HEADS, OWN_HEAD_DIM];
    let parts = ops::empty(&parts, DType::F32, device)?;
    let softmax = ops::empty(&[rows, chunks, OWN_HEADS, 2], DType::F32, device)?;
    // The scores in units of log 2; both scales take the FP8 numbers as they
    // are read, 1/256 the size.
    let score_scale = (OWN_HEAD_DIM as f64).powf(-0.5) * a.k_scale * 256.0 * LOG2_E;
    own.start(
        "attend_",
        OWN_WARPS,
        rows * chunks,
        &[
            KernelArg::Tensor(a.q),
            KernelArg::Tensor(a.k_cache),
            KernelArg::Tensor(a.v_cache),
            KernelArg::Tensor(a.logical_indices),
            KernelArg::Tensor(a.block_table),
            KernelArg::Tensor(a.token_to_req),
            KernelArg::Tensor(&parts),
            KernelArg::Tensor(&softmax),
            KernelArg::F32(score_scale as f32),
            KernelArg::I64(stride(a.k_cache, 0)?),
            own::int(stride(a.k_cache, 1)?)?,
            own::int(stride(a.logical_indices, 0)?)?,
            own::int(stride(a.block_table, 0)?)?,
            own::int(size(a.k_cache, 0)?)?,
            own::int(size(a.block_table, 0)?)?,
            own::int(size(a.k_cache, 1)?)?,
            own::int(size(a.block_table, 1)?)?,
            own::int(width)?,
            own::int(chunks)?,
        ],
    )?;
    own.start(
        "attend_merge_",
        8,
        rows * OWN_HEADS,
        &[
            KernelArg::Tensor(&parts),
            KernelArg::Tensor(&softmax),
            KernelArg::Tensor(gate),
            KernelArg::Tensor(out),
            KernelArg::F32((a.v_scale * 256.0) as f32),
            own::int(stride(gate, 0)?)?,
            own::int(stride(gate, 1)?)?,
            own::int(chunks)?,
        ],
    )
}

/// `qsa_sparse_paged_attention(..., return_lse=True)`: fp32 ungated output
/// `[rows, heads, head_dim]` and log2 LSE `[rows, heads]` for a DCP merge.
/// A row without selected tokens gives zeros and `-inf`.
pub fn sparse_paged_attention_lse(
    rt: &Runtime,
    a: &SparseAttention<'_>,
) -> Result<(Tensor, Tensor)> {
    let sizes = a.q.sizes()?;
    let device = rt.device();
    // torch.empty_like(q, dtype=torch.float32): q is dense here.
    let out = ops::empty(&sizes, DType::F32, device)?;
    let lse = ops::empty(&sizes[..2], DType::F32, device)?;
    if sizes[0] > 0 {
        // The gate is unused; the query stands in for its pointer.
        sparse_paged_attention(rt, a, &out, Some(&lse), a.q)?;
    }
    Ok((out, lse))
}

/// The split-k launch of `qsa_sparse_paged_attention` and, with several
/// splits, the merge. `out_lse` selects `RETURN_LSE` (no gate) over the
/// gated output.
fn sparse_paged_attention(
    rt: &Runtime,
    a: &SparseAttention<'_>,
    out: &Tensor,
    out_lse: Option<&Tensor>,
    gate_view: &Tensor,
) -> Result<()> {
    let SparseAttention {
        q,
        k_cache,
        v_cache,
        logical_indices: selected,
        block_table: table,
        token_to_req,
        ..
    } = *a;
    let n = size(q, 0)?;
    if n == 0 {
        return Ok(());
    }
    let (heads, head_dim) = (size(q, 1)?, size(q, 2)?);
    let kv_heads = size(k_cache, 2)?;
    let group_size = heads / kv_heads;
    let selection_width = size(selected, 1)? - 1;
    // is_fp8 or nvfp4: both caches are quantized.
    let (block_n, num_warps, num_tiles, num_splits) =
        sparse_attention_config(n, kv_heads, a.use_prefill_config, selection_width, true);
    let nvfp4 = a.kv_dtype == KvCacheDtype::Nvfp4;
    let (softmax_scale, output_scale) = if nvfp4 {
        ((head_dim as f64).powf(-0.5), 1.0)
    } else {
        // Host scales: k_scale folded into the softmax scale, v_scale as
        // the output scale, both times 2^8 for the uint8 byte decode
        // (x * 2^-8).
        (
            (head_dim as f64).powf(-0.5) * a.k_scale * 256.0,
            a.v_scale * 256.0,
        )
    };
    let return_lse = out_lse.is_some();
    let partials;
    let (partial_output, partial_lse) = if num_splits == 1 {
        (out, out_lse.unwrap_or(out))
    } else {
        let device = rt.device();
        partials = (
            ops::empty(&[num_splits, n, heads, head_dim], DType::F32, device)?,
            ops::empty(&[num_splits, n, heads], DType::F32, device)?,
        );
        (&partials.0, &partials.1)
    };
    let splits = Splits {
        partial_output,
        partial_lse,
        out,
        gate: gate_view,
        softmax_scale,
        output_scale,
        num_splits,
        return_lse,
    };
    let launched = match a.fast {
        Some(fast) => qsa_prefill::launch_paged_wmma(rt, fast, a, &splits)?,
        None => false,
    };
    if !launched {
        rt.triton_with(
            SPARSE_SPLITK,
            [grid_dim(n)?, grid_dim(kv_heads)?, grid_dim(num_splits)?],
            &[
                TritonArg::Tensor(q),
                TritonArg::Tensor(k_cache),
                TritonArg::Tensor(v_cache),
                TritonArg::Tensor(selected),
                TritonArg::Tensor(table),
                TritonArg::Tensor(token_to_req),
                TritonArg::Tensor(partial_output),
                TritonArg::Tensor(partial_lse),
                TritonArg::Tensor(out),
                TritonArg::Float(softmax_scale),
                TritonArg::Float(output_scale),
                TritonArg::Tensor(gate_view),
                TritonArg::Int(stride(q, 0)?),
                TritonArg::Int(stride(q, 1)?),
                TritonArg::Int(stride(k_cache, 0)?),
                TritonArg::Int(stride(k_cache, 1)?),
                TritonArg::Int(stride(k_cache, 2)?),
                TritonArg::Int(stride(v_cache, 0)?),
                TritonArg::Int(stride(v_cache, 1)?),
                TritonArg::Int(stride(v_cache, 2)?),
                TritonArg::Int(stride(selected, 0)?),
                TritonArg::Int(stride(table, 0)?),
                TritonArg::Int(stride(out, 0)?),
                TritonArg::Int(stride(out, 1)?),
                TritonArg::Int(stride(gate_view, 0)?),
                TritonArg::Int(stride(gate_view, 1)?),
                TritonArg::Int(n),
                TritonArg::Int(size(k_cache, 0)?),
                TritonArg::Int(size(table, 0)?),
                TritonArg::Int(selection_width),
                TritonArg::Int(size(k_cache, 1)?),
                TritonArg::Int(size(table, 1)?),
                TritonArg::Int(group_size),
                TritonArg::Int(head_dim),
                TritonArg::Int(heads),
                TritonArg::Int(num_splits),
                // RETURN_LSE
                TritonArg::Bool(return_lse),
                TritonArg::Int(num_tiles),
                TritonArg::Int(next_power_of_2(group_size)),
                TritonArg::Int(block_n),
                // NVFP4
                TritonArg::Bool(nvfp4),
            ],
            TritonOptions {
                num_warps,
                num_stages: 2,
            },
        )?;
    }
    if num_splits == 1 {
        return Ok(());
    }
    rt.triton_with(
        MERGE_SPLITK,
        [grid_dim(n)?, grid_dim(heads)?, 1],
        &[
            TritonArg::Tensor(partial_output),
            TritonArg::Tensor(partial_lse),
            TritonArg::Tensor(out),
            TritonArg::Tensor(gate_view),
            TritonArg::Int(stride(out, 0)?),
            TritonArg::Int(stride(out, 1)?),
            TritonArg::Int(stride(gate_view, 0)?),
            TritonArg::Int(stride(gate_view, 1)?),
            TritonArg::Int(n),
            out_lse.map_or(TritonArg::None, TritonArg::Tensor),
            TritonArg::Int(head_dim),
            TritonArg::Int(heads),
            TritonArg::Int(num_splits),
            TritonArg::Int(next_power_of_2(num_splits)),
            // APPLY_GATE
            TritonArg::Bool(!return_lse),
        ],
        TritonOptions {
            num_warps: 2,
            num_stages: 1,
        },
    )
}

/// `ops.reshape_and_cache_flash(key, value, key_cache, value_cache,
/// slot_mapping, "fp8", k_scale, v_scale)`: K and V (fp16
/// `[n, kv_heads, head_dim]`) as e4m3 bytes into the uint8 caches at their
/// slots. A token with slot -1 (another DCP rank's, or padding) is not
/// written.
pub fn reshape_and_cache_flash(
    key: &Tensor,
    value: &Tensor,
    key_cache: &Tensor,
    value_cache: &Tensor,
    slots: &Tensor,
    k_scale: &Tensor,
    v_scale: &Tensor,
) -> Result<()> {
    ops::call_void(
        "_C_cache_ops::reshape_and_cache_flash",
        "",
        &[
            Arg::Tensor(key),
            Arg::Tensor(value),
            Arg::Tensor(key_cache),
            Arg::Tensor(value_cache),
            Arg::Tensor(slots),
            Arg::Str(FP8_CACHE_DTYPE),
            Arg::Tensor(k_scale),
            Arg::Tensor(v_scale),
        ],
    )
}

/// `Qwen4ExpQSAImpl._forward_qsa_dcp` in mode `safe`: the sparse attention
/// of this rank's query heads (`a.q`, fp16 `[rows, heads, head_dim]`) when
/// the KV tokens are shared out over the DCP group (token `p` on rank
/// `(p // interleave) % world`). `a.logical_indices` holds the selection in
/// global token indices, `a.block_table` this rank's pages of its share.
///
/// The query is gathered over the group along the heads, the attention runs
/// on this rank's tokens for all gathered heads with the LSE, the partial
/// outputs are merged by [`dcp::cp_lse_ag_out_rs`] (its correction kernel
/// in the variant `ctx` keeps), and `output` (fp16
/// `[rows, heads, head_dim]`) gets
/// `merged * sigmoid(output_gate.view_as(merged).float())`.
#[allow(clippy::too_many_arguments)]
pub fn forward_qsa_dcp(
    rt: &Runtime,
    group: &GroupCommunicator,
    ctx: &dcp::CpTritonContext,
    interleave: i64,
    a: &SparseAttention<'_>,
    output: &Tensor,
    output_gate: &Tensor,
) -> Result<()> {
    if group.world_size() < 2 {
        return Err(Error::new(
            "the QSA DCP path needs a DCP group of two or more",
        ));
    }
    if a.kv_dtype != KvCacheDtype::Fp8 {
        // Qwen4ExpQSAImpl: NVFP4 KV requires DCP1.
        return Err(Error::new("the QSA DCP path needs the fp8 KV cache"));
    }
    let world =
        i64::try_from(group.world_size()).map_err(|_| Error::new("DCP world size too large"))?;
    let rank = i64::try_from(group.rank()).map_err(|_| Error::new("DCP rank too large"))?;
    let local = dcp::localize_dcp_indices(rt, a.logical_indices, world, rank, interleave)?;
    dcp::observe(rt, "dcp.local_indices", &[&local])?;
    let query_all_heads = group.all_gather(&ops::contiguous(a.q)?, 1)?;
    let (partial_out, partial_lse) = sparse_paged_attention_lse(
        rt,
        &SparseAttention {
            q: &query_all_heads,
            logical_indices: &local,
            ..*a
        },
    )?;
    dcp::observe(rt, "dcp.attention", &[&partial_out, &partial_lse])?;
    let merged = dcp::cp_lse_ag_out_rs(rt, group, ctx, &partial_out, &partial_lse)?;
    dcp::observe(rt, "dcp.merged", &[&merged])?;
    let gate = ops::view(output_gate, &merged.sizes()?)?;
    let gated = ops::mul(&merged, &ops::sigmoid(&ops::to_dtype(&gate, DType::F32)?)?)?;
    ops::copy_(output, &gated, false)
}

/// `qsa_store_cache_rows(cache, slot_mapping, rows)`: rows with a slot
/// `>= 0` into a `[blocks, page, 1, width]` cache.
pub fn store_rows(rt: &Runtime, cache: &Tensor, slots: &Tensor, rows: &Tensor) -> Result<()> {
    let head;
    let rows = if rows.dim()? == 3 {
        // rows[:, 0]
        head = ops::select(rows, 1, 0)?;
        &head
    } else {
        rows
    };
    let num_rows = size(rows, 0)?;
    let width = size(cache, 3)?;
    if size(rows, 1)? != width || size(slots, 0)? != num_rows {
        return Err(Error::new(format!(
            "QSA cache rows {:?} with {:?} slots for width {width}",
            rows.sizes()?,
            slots.sizes()?
        )));
    }
    if num_rows == 0 {
        return Ok(());
    }
    rt.triton(
        STORE_ROWS,
        [grid_dim(num_rows)?, 1, 1],
        &[
            TritonArg::Tensor(cache),
            TritonArg::Tensor(slots),
            TritonArg::Tensor(rows),
            TritonArg::Int(stride(cache, 0)?),
            TritonArg::Int(stride(cache, 1)?),
            TritonArg::Int(stride(cache, 3)?),
            TritonArg::Int(stride(rows, 0)?),
            TritonArg::Int(stride(rows, 1)?),
            TritonArg::Int(num_rows),
            TritonArg::Int(size(cache, 0)?),
            TritonArg::Int(size(cache, 1)?),
            TritonArg::Int(width),
            TritonArg::Int(next_power_of_2(width)),
        ],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_lead_like_the_uniform_split() {
        assert_eq!(leading_decodes(&[1, 1, 1], 1), 3);
        assert_eq!(leading_decodes(&[1, 28, 35], 1), 1);
        assert_eq!(leading_decodes(&[1, 1, 1, 47], 1), 3);
        assert_eq!(leading_decodes(&[34], 1), 0);
        assert_eq!(leading_decodes(&[28, 1], 1), 0);
        // A whole one-token prompt counts as a decode here.
        assert_eq!(leading_decodes(&[1], 1), 1);
        // With seven drafts: requests of eight tokens lead, alone or before
        // a prompt; equal short prompts count as decodes, unequal ones only
        // up to the first that differs.
        assert_eq!(leading_decodes(&[8, 8, 8], 8), 3);
        assert_eq!(leading_decodes(&[8, 8, 1500], 8), 2);
        assert_eq!(leading_decodes(&[8, 1, 71], 8), 1);
        assert_eq!(leading_decodes(&[5], 8), 1);
        assert_eq!(leading_decodes(&[1, 5], 8), 1);
        assert_eq!(leading_decodes(&[28, 32], 8), 0);
    }

    /// The configurations the tape runs recorded for layer 3 (2051 columns).
    #[test]
    fn sparse_attention_config_follows_the_sm75_table() {
        // short-sky-blue prefill and decode
        assert_eq!(
            sparse_attention_config(28, 1, true, 2051, true),
            (32, 1, 65, 16)
        );
        assert_eq!(
            sparse_attention_config(1, 1, false, 2051, true),
            (32, 4, 65, 64)
        );
        // raw-repeat-9k step 3, medium-04 step 1
        assert_eq!(
            sparse_attention_config(1088, 1, true, 2051, true),
            (32, 2, 65, 1)
        );
        assert_eq!(
            sparse_attention_config(2689, 1, true, 2051, true),
            (16, 2, 129, 1)
        );
        assert_eq!(
            sparse_attention_config(300, 1, true, 2051, true),
            (32, 2, 65, 4)
        );
    }

    #[test]
    fn decode_scoring_launch_follows_the_reference() {
        assert_eq!(decode_tiles_per_program(1, 498 * 528), 1);
        assert_eq!(decode_kernel_launch(4, 128, 1), (64, 2));
        assert_eq!(decode_kernel_launch(4, 128, 8), (32, 4));
    }

    /// The logits widths the tape runs recorded.
    #[test]
    fn prefill_logits_width_matches_the_tapes() {
        let columns = 498 * 528;
        for (max_seq_len, width) in [
            (28, 64),
            (2689, 704),
            (4096, 1024),
            (8192, 2048),
            (9280, 2368),
            (61440, 15360),
        ] {
            assert_eq!(prefill_logits_width(max_seq_len, 4, columns), width);
        }
        let tp2 = sparse_indexer_max_logits_bytes(2);
        assert_eq!(tp2 / (15360 * 4), 546);
        assert_eq!(tp2 / (16064 * 4), 522);
        assert_eq!(sparse_indexer_max_logits_bytes(4), 512 * 1024 * 1024);
    }
}
