// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The n-gram embedding of a PLE layer (`Qwen4ExpNGramEmbedding`,
//! `qwen4_exp/nvidia/ngram_embedding.py`, and the n-gram context of
//! `model_state.py`): the hashed n-gram ids of the step's tokens
//! (`_ple_ngram_ids_kernel`), and their FP8 rows. The table is too large for
//! the GPUs; its rows come from one of two places ([`NgramRows`]):
//!
//! - from the checkpoint shards, with engram disk offload
//!   (`Qwen4ExpPLEDiskOffloadEmbedding`): the host waits for the ids, reads
//!   their rows and stages them to the device. The table is never loaded;
//! - from host memory, with engram CPU offload
//!   (`Qwen4ExpPLEPinnedHostEmbedding` of `common/ngram_embedding.py`): every
//!   rank holds its share of the rows page-locked, a kernel reads those of the
//!   ids from there, and an all-reduce brings the shares together. The host
//!   does not wait.
//!
//! The reference looks the rows up on a stream of its own while the layer
//! before runs. Here the rows of a step are ready before its forward either
//! way, so that a CUDA graph finds them in the same buffer; the lookup runs on
//! the stream of the step.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::ops::Range;
use std::sync::{Mutex, PoisonError};
use std::thread;

use vllm_loader::{Checkpoint, SafetensorsFile};
use vllm_sys::dist::TpCommunicator;
use vllm_sys::triton::{TritonArg, TritonOptions};
use vllm_sys::{DType, Device, Error, HostMemory, Result, Tensor};

use crate::embedding::VocabShard;
use crate::ops;
use crate::runtime::{cdiv, grid_dim, next_power_of_2, Runtime};
use crate::step_buffer::StepBuffer;
use crate::weights::{PleWeights, CKPT};
use crate::TextConfig;

const NGRAM_IDS: &str = "vllm.models.qwen4_exp.common.ops.ple._ple_ngram_ids_kernel";
/// `_ple_ngram_ids`'s token block.
const IDS_BLOCK_T: i64 = 8;
/// `mmap.PAGESIZE`.
const PAGE: u64 = 4096;
/// The threads that read the rows of a step, and the rows that are worth one.
const READERS: usize = 4;
const ROWS_PER_READER: usize = 256;
const LOOKUP: &str =
    "vllm.models.qwen4_exp.common.ngram_embedding._lookup_ple_embedding_from_pinned_kernel";
/// The most bytes of the table that a thread reads at once into host memory.
const LOAD_BYTES: usize = 16 << 20;
/// `current_platform.is_arch_support_pdl()` is false on SM75.
const LAUNCH_PDL: bool = false;

/// `Qwen4ExpModelState._prepare_ngram_context` for one request: the `len`
/// tokens before position `num_computed_tokens` of the request's tokens,
/// the EOS token where that position is negative.
pub fn ngram_context(
    tokens: &[i64],
    num_computed_tokens: usize,
    len: usize,
    eos: i64,
) -> Result<Vec<i32>> {
    (0..len)
        .map(|k| {
            let token = match (num_computed_tokens + k).checked_sub(len) {
                Some(position) => *tokens.get(position).ok_or_else(|| {
                    Error::new(format!(
                        "n-gram context position {position} past {} tokens",
                        tokens.len()
                    ))
                })?,
                None => eos,
            };
            i32::try_from(token)
                .map_err(|_| Error::new(format!("token {token} out of int32 range")))
        })
        .collect()
}

/// The single EOS token id the n-gram hash uses (`int(config.eos_token_id)`).
pub fn ngram_eos_token_id(config: &TextConfig) -> Result<i64> {
    match config.eos_token_id.as_slice() {
        [eos] => Ok(*eos),
        other => Err(Error::new(format!(
            "the n-gram embedding needs one EOS token id, the config has {other:?}"
        ))),
    }
}

/// Where the rows of the n-gram tables come from (`EngramConfig`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NgramRows {
    /// `disk_offload`: from the checkpoint files, step by step.
    File,
    /// `cpu_offload`: from page-locked host memory, which holds the whole
    /// tables, each rank's memory its share of them.
    Memory,
}

/// The n-gram table of a PLE layer in the checkpoint: shard `i` holds rows
/// `[i * shard_size, (i + 1) * shard_size)` as
/// `ngram_embedding.shard_<i>.weight`.
#[derive(Debug)]
pub struct NgramTable<'c> {
    /// Each shard's file and the file offset of its first row.
    shards: Vec<(&'c SafetensorsFile, u64)>,
    shard_size: i64,
    /// `org_vocab_size`: the padded vocabulary the ids index.
    rows: i64,
    row_bytes: usize,
}

impl<'c> NgramTable<'c> {
    /// Binds the shards of zero-indexed layer `layer`, sized as
    /// `Qwen4ExpNGramEmbedding.__init__` and `load_weights` size them.
    pub fn open(
        ckpt: &'c Checkpoint,
        config: &TextConfig,
        layer: usize,
        w: &PleWeights,
    ) -> Result<Self> {
        let sizes = w.ngram_heads_vocab_sizes.to_vec::<i64>()?;
        let offsets = w.ngram_heads_offsets.to_vec::<i64>()?;
        let (Some(size), Some(offset)) = (sizes.last(), offsets.last()) else {
            return Err(Error::new("the n-gram embedding has no heads"));
        };
        let divisor = config.make_ngram_vocab_size_divisible_by;
        let parts = config.split_ngram_parts;
        if divisor <= 0 || parts <= 0 {
            return Err(Error::new(format!(
                "n-gram vocabulary divisor {divisor}, {parts} parts"
            )));
        }
        // padded_vocab_size = round_up(total_vocab_size, divisor)
        let rows = cdiv(offset + size, divisor) * divisor;
        let shard_size = cdiv(rows, parts);
        let [_, head_dim] = w.ngram_weight.sizes()?[..] else {
            return Err(Error::new("n-gram weight placeholder is not 2-D"));
        };
        let row_bytes = usize::try_from(head_dim)
            .map_err(|_| Error::new(format!("n-gram head dim {head_dim}")))?;
        let prefix = format!("{CKPT}layers.{layer}.ple.ple_embedding.ngram_embedding.shard_");
        let mut shards = Vec::new();
        let mut covered = 0;
        for index in 0..parts {
            let expected = (rows - index * shard_size).clamp(0, shard_size);
            if expected == 0 {
                break;
            }
            let name = format!("{prefix}{index}.weight");
            let (file, info) = ckpt.info(&name)?;
            if info.dtype != DType::F8E4M3 || info.shape != [expected as usize, row_bytes] {
                return Err(Error::new(format!(
                    "{name}: {:?} {:?}, expected F8E4M3 [{expected}, {row_bytes}]",
                    info.dtype, info.shape
                )));
            }
            shards.push((file, info.offset));
            covered += expected;
        }
        if covered != rows {
            return Err(Error::new(format!(
                "PLE shards cover {covered} of {rows} rows"
            )));
        }
        Ok(Self {
            shards,
            shard_size,
            rows,
            row_bytes,
        })
    }

    /// `stage_rows` on the host: the rows of `ids`, in order, in `out`. Each
    /// row is read once, however often its id occurs; many of them by several
    /// threads.
    pub fn read(&self, ids: &[i64], out: &mut [u8]) -> Result<()> {
        let size = self.row_bytes;
        if out.len() != ids.len() * size {
            return Err(Error::new(format!(
                "{} bytes for {} PLE rows of {size}",
                out.len(),
                ids.len()
            )));
        }
        // Where the row of an id occurs first: there it is read, and from
        // there copied.
        let mut first: HashMap<i64, usize, BuildHasherDefault<IdHasher>> =
            HashMap::with_capacity_and_hasher(ids.len(), BuildHasherDefault::default());
        let mut distinct = Vec::new();
        let places: Vec<usize> = (ids.iter().enumerate())
            .map(|(i, &id)| {
                *first.entry(id).or_insert_with(|| {
                    distinct.push((id, i));
                    i
                })
            })
            .collect();
        if distinct.iter().any(|&(id, _)| id < 0 || id >= self.rows) {
            return Err(Error::new(format!(
                "PLE id out of range for {} rows",
                self.rows
            )));
        }
        let mut parts: Vec<Option<&mut [u8]>> = out.chunks_exact_mut(size).map(Some).collect();
        let mut rows: Vec<RowRead<'_>> = (distinct.iter())
            .filter_map(|&(id, place)| {
                let shard = (id / self.shard_size) as usize;
                let local = (id % self.shard_size) as u64;
                Some(RowRead {
                    shard,
                    offset: self.shards[shard].1 + local * size as u64,
                    to: parts[place].take()?,
                })
            })
            .collect();
        let readers = (rows.len() / ROWS_PER_READER).clamp(1, READERS);
        let share = rows.len().div_ceil(readers).max(1);
        thread::scope(|scope| {
            let mut shares = rows.chunks_mut(share);
            let own = shares.next();
            let others: Vec<_> = shares
                .map(|rows| scope.spawn(|| self.read_rows(rows)))
                .collect();
            let mut result = own.map_or(Ok(()), |rows| self.read_rows(rows));
            for other in others {
                let read = other
                    .join()
                    .unwrap_or_else(|_| Err(Error::new("a reader of PLE rows panicked")));
                result = result.and(read);
            }
            result
        })?;
        for (i, &place) in places.iter().enumerate() {
            if place != i {
                out.copy_within(place * size..(place + 1) * size, i * size);
            }
        }
        Ok(())
    }

    /// The rows `rows` of the table, in order, in `out`; read by
    /// [`READERS`] threads.
    fn read_range(&self, rows: Range<i64>, out: &mut [u8]) -> Result<()> {
        let size = self.row_bytes as u64;
        let bytes = (rows.end - rows.start).max(0) as u64 * size;
        if rows.start < 0 || rows.end > self.rows || out.len() as u64 != bytes {
            return Err(Error::new(format!(
                "{} bytes for the PLE rows {rows:?} of {} with {size} bytes each",
                out.len(),
                self.rows
            )));
        }
        // The pieces of the shards: where each lies and where it goes.
        let mut pieces = Vec::new();
        let (mut row, mut rest) = (rows.start, out);
        while row < rows.end {
            let (shard, local) = (row / self.shard_size, row % self.shard_size);
            let len = (self.shard_size - local).min(rows.end - row);
            let (part, after) = rest.split_at_mut(len as usize * self.row_bytes);
            let (file, start) = self.shards[shard as usize];
            let mut offset = start + local as u64 * size;
            for piece in part.chunks_mut(LOAD_BYTES) {
                let len = piece.len() as u64;
                pieces.push((file, offset, piece));
                offset += len;
            }
            (row, rest) = (row + len, after);
        }
        let pieces = Mutex::new(pieces.into_iter());
        let next = || {
            let mut pieces = pieces.lock().unwrap_or_else(PoisonError::into_inner);
            pieces.next()
        };
        let read = || {
            while let Some((file, offset, piece)) = next() {
                file.read_at(offset, piece)?;
            }
            Ok(())
        };
        thread::scope(|scope| {
            let readers: Vec<_> = (0..READERS).map(|_| scope.spawn(read)).collect();
            readers.into_iter().try_for_each(|reader| {
                reader
                    .join()
                    .unwrap_or_else(|_| Err(Error::new("a reader of the PLE table panicked")))
            })
        })
    }

    /// Reads `rows`. Those that are not in the page cache are all announced
    /// before the first of them is read: they come from the disk side by side.
    fn read_rows(&self, rows: &mut [RowRead<'_>]) -> Result<()> {
        let mut missing: Vec<&mut RowRead<'_>> = (rows.iter_mut())
            .filter_map(|row| {
                let (file, _) = self.shards[row.shard];
                (!file.read_cached(row.offset, row.to)).then_some(row)
            })
            .collect();
        missing.sort_unstable_by_key(|row| row.place());
        let places = missing.iter().map(|row| row.place());
        for (shard, pages) in page_runs(places, self.row_bytes as u64) {
            let (file, _) = self.shards[shard];
            file.will_need(pages.start * PAGE, (pages.end - pages.start) * PAGE)?;
        }
        for row in missing {
            let (file, _) = self.shards[row.shard];
            file.read_at(row.offset, row.to)?;
        }
        Ok(())
    }
}

/// A row of the table: where it lies and where it goes.
#[derive(Debug)]
struct RowRead<'a> {
    shard: usize,
    /// In the shard's file.
    offset: u64,
    to: &'a mut [u8],
}

impl RowRead<'_> {
    fn place(&self) -> (usize, u64) {
        (self.shard, self.offset)
    }
}

/// The pages of rows that lie at `places`, sorted by shard and offset, in runs
/// without gaps.
fn page_runs(
    places: impl Iterator<Item = (usize, u64)>,
    row_bytes: u64,
) -> Vec<(usize, Range<u64>)> {
    let mut runs: Vec<(usize, Range<u64>)> = Vec::new();
    for (row_shard, offset) in places {
        let first = offset / PAGE;
        let end = (offset + row_bytes).div_ceil(PAGE);
        match runs.last_mut() {
            Some((shard, pages)) if *shard == row_shard && first <= pages.end => pages.end = end,
            _ => runs.push((row_shard, first..end)),
        }
    }
    runs
}

/// Spreads the ids of rows over the places of a hash map: a multiplication, as
/// there are 16 ids for every token of a prompt and nobody chooses them to
/// collide.
#[derive(Debug, Default)]
struct IdHasher(u64);

impl Hasher for IdHasher {
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.write_u64(u64::from(byte));
        }
    }

    fn write_u64(&mut self, n: u64) {
        let mixed = (self.0 ^ n).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        self.0 = mixed ^ (mixed >> 32);
    }

    fn write_i64(&mut self, n: i64) {
        self.write_u64(n as u64);
    }

    fn finish(&self) -> u64 {
        self.0
    }
}

/// The rows of a table that one rank holds in host memory
/// (`Qwen4ExpPLEPinnedHostEmbedding`).
#[derive(Debug)]
struct OwnRows {
    /// int8 `[rows, row_bytes]`: the memory as the kernel reads it.
    table: Tensor,
    /// `org_vocab_start_index` and `org_vocab_end_index`.
    ids: Range<i64>,
}

impl OwnRows {
    /// Loads the share of rank `comm.rank()`.
    fn load(table: &NgramTable<'_>, divisor: i64, comm: &TpCommunicator) -> Result<Self> {
        let count = |n: usize| i64::try_from(n).map_err(|_| Error::new("rank"));
        let shard = VocabShard::new(
            table.rows,
            divisor,
            count(comm.rank())?,
            count(comm.world_size())?,
        )?;
        let ids = shard.org_vocab_start_index..shard.org_vocab_end_index;
        // The table is padded to the divisor already.
        let rows = ids.end - ids.start;
        if rows != shard.num_embeddings_per_partition || rows <= 0 {
            return Err(Error::new(format!(
                "{rows} PLE rows in a share of {}",
                shard.num_embeddings_per_partition
            )));
        }
        let mut memory = HostMemory::new(rows as usize * table.row_bytes, comm.device())?;
        table.read_range(ids.clone(), memory.bytes_mut())?;
        let table = memory.into_tensor(&[rows, table.row_bytes as i64], DType::I8)?;
        Ok(Self { table, ids })
    }

    /// `_lookup`: the rows of `ids` that this rank holds, zeros for the
    /// others; int8 `[ids, row_bytes]`.
    fn lookup(&self, rt: &Runtime, ids: &Tensor) -> Result<Tensor> {
        let row_bytes = self.table.sizes()?[1];
        let count = ids.numel()?;
        let out = Tensor::empty(&[count, row_bytes], DType::I8, rt.device())?;
        rt.triton(
            LOOKUP,
            [grid_dim(count)?, 1, 1],
            &[
                TritonArg::Tensor(&self.table),
                TritonArg::Tensor(ids),
                TritonArg::Tensor(&out),
                TritonArg::Int(row_bytes),
                TritonArg::Int(self.ids.start),
                TritonArg::Int(self.ids.end),
                TritonArg::Int(next_power_of_2(row_bytes)),
            ],
        )?;
        Ok(out)
    }
}

/// `Qwen4ExpNGramEmbedding` of one PLE layer on one rank.
#[derive(Debug)]
pub struct NgramEmbedding<'w, 'c> {
    /// The reference's module path, e.g.
    /// `language_model.model.layers.1.ple.ple_embedding`.
    name: String,
    w: &'w PleWeights,
    table: NgramTable<'c>,
    /// This rank's rows with [`NgramRows::Memory`].
    own: Option<OwnRows>,
    /// `make_ngram_vocab_size_divisible_by`.
    divisor: i64,
    context_len: i64,
    heads_per_ngram: i64,
    embed_dim: i64,
    eos_token_id: i64,
}

impl<'w, 'c> NgramEmbedding<'w, 'c> {
    pub fn new(
        name: String,
        config: &TextConfig,
        w: &'w PleWeights,
        table: NgramTable<'c>,
    ) -> Result<Self> {
        let context_len = config.ngram_size - 1;
        if context_len < 1 || config.heads_per_ngram <= 0 {
            return Err(Error::new(format!(
                "n-gram size {} with {} heads per n-gram",
                config.ngram_size, config.heads_per_ngram
            )));
        }
        let heads = context_len * config.heads_per_ngram;
        if config.ple_embed_dim != heads * table.row_bytes as i64 {
            return Err(Error::new(format!(
                "ple_embed_dim {} is not {heads} heads of {} bytes",
                config.ple_embed_dim, table.row_bytes
            )));
        }
        Ok(Self {
            name,
            w,
            table,
            own: None,
            divisor: config.make_ngram_vocab_size_divisible_by,
            context_len,
            heads_per_ngram: config.heads_per_ngram,
            embed_dim: config.ple_embed_dim,
            eos_token_id: ngram_eos_token_id(config)?,
        })
    }

    /// Loads this rank's share of the table into host memory: from now on the
    /// rows come from there ([`NgramRows::Memory`]).
    pub fn load(&mut self, comm: &TpCommunicator) -> Result<()> {
        self.own = Some(OwnRows::load(&self.table, self.divisor, comm)?);
        Ok(())
    }

    /// `ple_ngram_ids`: int64 `[tokens, ngram_heads]` from the step's int32
    /// `input_ids`, `query_start_loc` (`[reqs + 1]`) and `ngram_context`
    /// (`[reqs, ngram_size - 1]`).
    pub fn ids(
        &self,
        rt: &Runtime,
        input_ids: &Tensor,
        query_start_loc: &Tensor,
        ngram_context: &Tensor,
    ) -> Result<Tensor> {
        let tokens = input_ids.numel()?;
        let num_reqs = query_start_loc.numel()? - 1;
        let ctx = ngram_context.sizes()?;
        if ctx.len() != 2 || ctx[1] != self.context_len || ctx[0] < num_reqs || num_reqs < 1 {
            return Err(Error::new(format!(
                "{}: n-gram context {ctx:?} for {num_reqs} requests",
                self.name
            )));
        }
        let out = Tensor::empty(
            &[tokens, self.context_len * self.heads_per_ngram],
            DType::I64,
            rt.device(),
        )?;
        // num_reqs.bit_length()
        let bs_iters = i64::from(64 - (num_reqs as u64).leading_zeros());
        rt.triton_with(
            NGRAM_IDS,
            [grid_dim(cdiv(tokens, IDS_BLOCK_T))?, 1, 1],
            &[
                TritonArg::Tensor(input_ids),
                TritonArg::Tensor(query_start_loc),
                TritonArg::Tensor(ngram_context),
                TritonArg::Tensor(&self.w.layer_multipliers),
                TritonArg::Tensor(&self.w.ngram_heads_vocab_sizes),
                TritonArg::Tensor(&self.w.ngram_heads_offsets),
                TritonArg::Tensor(&out),
                TritonArg::Int(tokens),
                TritonArg::Int(num_reqs),
                TritonArg::Int(self.eos_token_id),
                TritonArg::Int(bs_iters),
                TritonArg::Int(self.context_len),
                TritonArg::Int(self.heads_per_ngram),
                TritonArg::Int(IDS_BLOCK_T),
                TritonArg::Bool(LAUNCH_PDL),
            ],
            TritonOptions {
                num_warps: 4,
                num_stages: 3,
            },
        )?;
        Ok(out)
    }

    /// The buffer of the module's rows for steps of up to `max_num_tokens`
    /// tokens.
    pub fn buffer(&self, max_num_tokens: i64, device: Device) -> Result<StepBuffer> {
        StepBuffer::new(max_num_tokens * self.embed_dim, DType::F8E4M3, device)
    }

    /// The float8_e4m3fn embeddings `[tokens, ple_embed_dim]` of the step's
    /// `ids` ([`NgramEmbedding::ids`]) in `buffer`, the module's output:
    ///
    /// - from the files (`stage_checkpoint_rows` and `staged_rows`): the host
    ///   waits for the ids;
    /// - from host memory (`start_prefetch` and `finalize_prefetch`): all
    ///   ranks come here together. Every row has one owner and is zero on the
    ///   other ranks, so the sum of the bytes is the row.
    pub fn stage(
        &self,
        rt: &Runtime,
        comm: &TpCommunicator,
        ids: &Tensor,
        buffer: &StepBuffer,
    ) -> Result<Tensor> {
        let shape = [ids.sizes()?[0], self.embed_dim];
        let embeddings = match &self.own {
            Some(own) => {
                let rows = comm.all_reduce(&own.lookup(rt, ids)?)?;
                let rows = ops::view(&ops::view_dtype(&rows, DType::F8E4M3)?, &shape)?;
                buffer.put_tensor(&rows)?
            }
            None => {
                let ids = ops::to_host(ids)?;
                rt.launched()?.synchronize()?;
                let ids = ids.to_vec::<i64>()?;
                buffer.put_with(&shape, |rows| self.table.read(&ids, rows))?
            }
        };
        if rt.observing() {
            rt.observe(&self.name, &[&embeddings])?;
        }
        Ok(embeddings)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_is_the_tokens_before_the_step() {
        let eos = 248_044;
        let prompt = [248_045, 8678, 198, 248_068];
        // The tape's prefill and first decode step of short-sky-blue.
        assert_eq!(
            ngram_context(&prompt, 0, 2, eos).unwrap(),
            [eos as i32, eos as i32]
        );
        assert_eq!(
            ngram_context(&prompt, 1, 2, eos).unwrap(),
            [eos as i32, 248_045]
        );
        assert_eq!(ngram_context(&prompt, 4, 2, eos).unwrap(), [198, 248_068]);
        assert!(ngram_context(&prompt, 5, 2, eos).is_err());
    }

    #[test]
    fn rows_come_from_the_shards_in_the_order_of_the_ids() {
        const ROW: usize = 160;
        const SHARD: usize = 100;
        let dir = std::env::temp_dir().join(format!("vllm-model-ngram-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // Three shards, the last one shorter: byte b of row r is r + b.
        let row = |r: usize| (0..ROW).map(move |b| (r + b) as u8);
        let lens = [SHARD, SHARD, 57];
        let files: Vec<SafetensorsFile> = (lens.iter().enumerate())
            .map(|(shard, &len)| {
                let header = format!(
                    r#"{{"w":{{"dtype":"F8_E4M3","shape":[{len},{ROW}],"data_offsets":[0,{}]}}}}"#,
                    len * ROW
                );
                let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
                bytes.extend_from_slice(header.as_bytes());
                bytes.extend((shard * SHARD..shard * SHARD + len).flat_map(row));
                let path = dir.join(format!("{shard}.safetensors"));
                std::fs::write(&path, bytes).unwrap();
                SafetensorsFile::open(&path).unwrap()
            })
            .collect();
        let table = NgramTable {
            shards: (files.iter())
                .map(|file| (file, file.info("w").unwrap().offset))
                .collect(),
            shard_size: SHARD as i64,
            rows: 257,
            row_bytes: ROW,
        };
        for ids in [
            vec![],
            vec![256],
            vec![256, 0, 99, 100, 0, 0, 199, 200, 99, 256],
            (0..5000).map(|i| i * 7919 % 257).collect::<Vec<i64>>(),
        ] {
            // What the memory held before must not matter.
            let mut out = vec![0xa5; ids.len() * ROW];
            table.read(&ids, &mut out).unwrap();
            let expected: Vec<u8> = ids.iter().flat_map(|&id| row(id as usize)).collect();
            assert!(out == expected, "{} ids", ids.len());
        }
        for rows in [0..257, 0..0, 128..256, 99..101, 200..257] {
            let mut out = vec![0xa5; (rows.end - rows.start) as usize * ROW];
            table.read_range(rows.clone(), &mut out).unwrap();
            let expected: Vec<u8> = rows.clone().flat_map(|id| row(id as usize)).collect();
            assert!(out == expected, "{rows:?}");
        }
        assert!(table.read_range(256..258, &mut [0; 2 * ROW]).is_err());
        assert!(table.read_range(1..3, &mut [0; ROW]).is_err());
        assert!(table.read(&[3, 257], &mut [0; 2 * ROW]).is_err());
        assert!(table.read(&[-1], &mut [0; ROW]).is_err());
        assert!(table.read(&[3], &mut [0; ROW - 1]).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn page_runs_join_pages_without_a_gap() {
        let runs = |places: &[(usize, u64)], bytes| page_runs(places.iter().copied(), bytes);
        let rows = [(0, 100), (0, 4000), (0, 12_288), (0, 20_480), (1, 24_576)];
        // The second row reaches into page 1, page 3 follows after a gap, as
        // does page 5; page 6 of another shard is a run of its own.
        assert_eq!(
            runs(&rows, 160),
            [(0, 0..2), (0, 3..4), (0, 5..6), (1, 6..7)]
        );
        assert_eq!(runs(&rows[..1], 4096), [(0, 0..2)]);
        assert_eq!(runs(&[(0, 0), (0, 4096)], 160), [(0, 0..2)]);
        assert!(runs(&[], 160).is_empty());
    }
}
