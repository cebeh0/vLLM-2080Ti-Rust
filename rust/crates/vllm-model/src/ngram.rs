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

use std::collections::BTreeMap;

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

    /// `stage_rows` on the host: the rows of `ids`, in order, read once per
    /// distinct id.
    pub fn read(&self, ids: &[i64]) -> Result<Vec<u8>> {
        let mut distinct: BTreeMap<i64, Vec<u8>> = ids.iter().map(|&id| (id, Vec::new())).collect();
        if let (Some((&first, _)), Some((&last, _))) =
            (distinct.first_key_value(), distinct.last_key_value())
        {
            if first < 0 || last >= self.rows {
                return Err(Error::new(format!(
                    "PLE id out of range for {} rows",
                    self.rows
                )));
            }
        }
        for (&id, row) in &mut distinct {
            let shard = id / self.shard_size;
            let local = (id - shard * self.shard_size) as u64;
            let (file, base) = self.shards[shard as usize];
            row.resize(self.row_bytes, 0);
            file.read_at(base + local * self.row_bytes as u64, row)?;
        }
        let mut out = Vec::with_capacity(ids.len() * self.row_bytes);
        for id in ids {
            out.extend_from_slice(&distinct[id]);
        }
        Ok(out)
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
        let rows = self.table.read(&ids.to_vec::<i64>()?)?;
        let embeddings = buffer.put_bytes(&rows, &[tokens, self.embed_dim])?;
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
}
