// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! `VocabParallelEmbedding` (`model_executor/layers/vocab_parallel_embedding.py`)
//! for unquantized weights with tensor parallelism: the fused
//! `_C::vocab_parallel_embedding` gather (zeros for ids of other ranks),
//! then an all-reduce over the TP group.

use vllm_sys::dist::TpCommunicator;
use vllm_sys::{Arg, Error, Result, Tensor};

use crate::ops;

/// `DEFAULT_VOCAB_PADDING_SIZE`.
pub const DEFAULT_VOCAB_PADDING_SIZE: i64 = 64;

/// `pad_vocab_size(vocab_size, pad_to)`.
pub fn pad_vocab_size(vocab_size: i64, pad_to: i64) -> i64 {
    (vocab_size + pad_to - 1) / pad_to * pad_to
}

/// `VocabParallelEmbeddingShardIndices` of one rank, without LoRA-added
/// embeddings (`org_num_embeddings` unset).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VocabShard {
    pub padded_org_vocab_start_index: i64,
    pub padded_org_vocab_end_index: i64,
    pub org_vocab_start_index: i64,
    pub org_vocab_end_index: i64,
    pub added_vocab_start_index: i64,
    pub added_vocab_end_index: i64,
    /// Rows of this rank's weight shard (`num_embeddings_per_partition`).
    pub num_embeddings_per_partition: i64,
}

impl VocabShard {
    /// `VocabParallelEmbedding._get_indices` for `num_embeddings` ids padded
    /// to `padding_size`.
    pub fn new(num_embeddings: i64, padding_size: i64, rank: i64, world_size: i64) -> Result<Self> {
        let org_vocab_size = num_embeddings;
        let org_vocab_size_padded = pad_vocab_size(org_vocab_size, padding_size);
        let num_embeddings_padded = pad_vocab_size(org_vocab_size_padded, padding_size);
        let divide = |n: i64| -> Result<i64> {
            if n % world_size != 0 {
                return Err(Error::new(format!(
                    "{n} is not divisible by the TP size {world_size}"
                )));
            }
            Ok(n / world_size)
        };
        let per_org = divide(org_vocab_size_padded)?;
        let padded_org_start = rank * per_org;
        let padded_org_end = padded_org_start + per_org;
        let per_added = divide(num_embeddings_padded - org_vocab_size_padded)?;
        let padded_added_start = rank * per_added + org_vocab_size;
        let padded_added_end = padded_added_start + per_added;
        Ok(Self {
            padded_org_vocab_start_index: padded_org_start,
            padded_org_vocab_end_index: padded_org_end,
            org_vocab_start_index: padded_org_start.min(org_vocab_size),
            org_vocab_end_index: padded_org_end.min(org_vocab_size),
            added_vocab_start_index: padded_added_start.min(num_embeddings),
            added_vocab_end_index: padded_added_end.min(num_embeddings),
            num_embeddings_per_partition: divide(num_embeddings_padded)?,
        })
    }

    /// `num_org_vocab_padding`.
    pub fn num_org_vocab_padding(&self) -> i64 {
        (self.padded_org_vocab_end_index - self.padded_org_vocab_start_index)
            - (self.org_vocab_end_index - self.org_vocab_start_index)
    }
}

/// `VocabParallelEmbedding.forward` with the fused kernel (TP > 1, CUDA,
/// unquantized): `[tokens]` ids to `[tokens, embedding_dim]`.
pub fn vocab_parallel_embedding(
    comm: &TpCommunicator,
    input_ids: &Tensor,
    weight: &Tensor,
    shard: &VocabShard,
) -> Result<Tensor> {
    let ids = if input_ids.dim()? == 1 {
        input_ids.shallow_clone()?
    } else {
        ops::reshape(input_ids, &[-1])?
    };
    let num_tokens = ids.sizes()?[0];
    let embedding_dim = weight.sizes()?[1];
    let out = ops::empty(
        &[num_tokens, embedding_dim],
        weight.dtype()?,
        weight.device()?,
    )?;
    ops::call_void(
        "_C::vocab_parallel_embedding",
        "",
        &[
            Arg::Tensor(&out),
            Arg::Tensor(&ids),
            Arg::Tensor(weight),
            Arg::Int(shard.org_vocab_start_index),
            Arg::Int(shard.org_vocab_end_index),
            Arg::Int(shard.num_org_vocab_padding()),
            Arg::Int(shard.added_vocab_start_index),
            Arg::Int(shard.added_vocab_end_index),
        ],
    )?;
    let out = if input_ids.dim()? == 1 {
        out
    } else {
        let mut shape = input_ids.sizes()?;
        shape.push(embedding_dim);
        ops::view(&out, &shape)?
    };
    comm.all_reduce(&out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shard_indices_of_the_route() {
        // vocab 248320 over TP2: the arguments of the tape's
        // _C::vocab_parallel_embedding call on rank 0 are 0 124160 0 248320 248320.
        let r0 = VocabShard::new(248_320, DEFAULT_VOCAB_PADDING_SIZE, 0, 2).unwrap();
        assert_eq!(
            (
                r0.org_vocab_start_index,
                r0.org_vocab_end_index,
                r0.num_org_vocab_padding(),
                r0.added_vocab_start_index,
                r0.added_vocab_end_index,
                r0.num_embeddings_per_partition
            ),
            (0, 124_160, 0, 248_320, 248_320, 124_160)
        );
        let r1 = VocabShard::new(248_320, DEFAULT_VOCAB_PADDING_SIZE, 1, 2).unwrap();
        assert_eq!(
            (r1.org_vocab_start_index, r1.org_vocab_end_index),
            (124_160, 248_320)
        );
        // Padding: 1010 ids pad to 1024, rank 1 of 2 owns 512..1010 plus 14 rows.
        let odd = VocabShard::new(1010, 64, 1, 2).unwrap();
        assert_eq!(
            (
                odd.org_vocab_start_index,
                odd.org_vocab_end_index,
                odd.num_org_vocab_padding()
            ),
            (512, 1010, 14)
        );
    }
}
