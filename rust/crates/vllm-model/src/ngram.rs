// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The n-gram embedding of a PLE layer under engram disk offload
//! (`Qwen4ExpNGramEmbedding` with `Qwen4ExpPLEDiskOffloadEmbedding`,
//! `qwen4_exp/nvidia/ngram_embedding.py`, and the n-gram context of
//! `model_state.py`): the hashed n-gram ids of the step's tokens
//! (`_ple_ngram_ids_kernel`), and their FP8 rows read on the host from the
//! checkpoint shards and staged to the device. The table itself is never
//! loaded.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::ops::Range;
use std::thread;

use vllm_loader::{Checkpoint, SafetensorsFile};
use vllm_sys::triton::{TritonArg, TritonOptions};
use vllm_sys::{DType, Device, Error, Result, Tensor};

use crate::ops;
use crate::runtime::{cdiv, grid_dim, Runtime};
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

/// `Qwen4ExpNGramEmbedding` of one PLE layer on one rank (every rank stages
/// full rows).
#[derive(Debug)]
pub struct NgramEmbedding<'w, 'c> {
    /// The reference's module path, e.g.
    /// `language_model.model.layers.1.ple.ple_embedding`.
    name: String,
    w: &'w PleWeights,
    table: NgramTable<'c>,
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
            context_len,
            heads_per_ngram: config.heads_per_ngram,
            embed_dim: config.ple_embed_dim,
            eos_token_id: ngram_eos_token_id(config)?,
        })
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

    /// The staging buffer of the module's rows for steps of up to
    /// `max_num_tokens` tokens.
    pub fn buffer(&self, max_num_tokens: i64, device: Device) -> Result<StepBuffer> {
        StepBuffer::new(max_num_tokens * self.embed_dim, DType::F8E4M3, device)
    }

    /// `stage_checkpoint_rows` and `staged_rows`: the float8_e4m3fn
    /// embeddings `[tokens, ple_embed_dim]` of the step's `ids`
    /// ([`NgramEmbedding::ids`]) in `buffer`, the module's output. The host
    /// waits for the ids.
    pub fn stage(&self, rt: &Runtime, ids: &Tensor, buffer: &StepBuffer) -> Result<Tensor> {
        let tokens = ids.sizes()?[0];
        let ids = ops::to_host(ids)?;
        rt.launched()?.synchronize()?;
        let ids = ids.to_vec::<i64>()?;
        let embeddings = buffer.put_with(&[tokens, self.embed_dim], |rows| {
            self.table.read(&ids, rows)
        })?;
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
