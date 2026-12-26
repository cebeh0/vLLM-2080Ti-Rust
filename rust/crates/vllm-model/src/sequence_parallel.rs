// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Sequence parallelism of the hyper-connections (`--enable-hc-sp`, mode
//! `fast`; `models/common/ops/sequence_parallel.py`, the forwards of
//! `nvidia/model.py`): in a long prefill each TP rank keeps the multi-stream
//! state of its share of the tokens only. Attention and MoE still see every
//! token, so their input is gathered over the ranks, and the sum of their
//! partial outputs is scattered over the ranks instead of all-reduced.
//!
//! `_prefill_hc_gather` and `_prefill_hc_reduce_scatter` go through symmetric
//! memory where the GPUs have it. Turing has none, so they are the plain
//! `sp_all_gather` and `sp_reduce_scatter` here.

use vllm_sys::dist::TpCommunicator;
use vllm_sys::{Error, Result, Tensor};

use crate::ops;

/// `Qwen4ExpModel.forward`: with `VLLM_QWEN4_SM75_TUNING` only steps of more
/// tokens than this share out the state.
const MIN_TOKENS: i64 = 128;

/// The rows of a step's multi-stream state when the ranks share them out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SharedRows {
    /// The tokens of the step (`positions.shape[-1]`).
    tokens: i64,
}

impl SharedRows {
    /// The shares of a step of `tokens` tokens, or `None` when every rank
    /// keeps all rows.
    pub fn of_step(tokens: i64) -> Option<Self> {
        (tokens > MIN_TOKENS).then_some(Self { tokens })
    }

    /// `sp_shard(x)`: this rank's share of the rows of `x`, a view. Rows are
    /// zero-padded to a multiple of the ranks.
    pub fn shard(self, comm: &TpCommunicator, x: &Tensor) -> Result<Tensor> {
        let world = world_size(comm)?;
        let rank = i64::try_from(comm.rank()).map_err(|_| Error::new("rank"))?;
        let x = padded(x, world)?;
        let share = x.sizes()?[0] / world;
        ops::narrow(&x, 0, rank * share, share)
    }

    /// `sp_all_gather(x)[:num_tokens]`: all rows from the ranks' shares.
    pub fn gather(self, comm: &TpCommunicator, x: &Tensor) -> Result<Tensor> {
        ops::narrow(&comm.sp_all_gather(x)?, 0, 0, self.tokens)
    }

    /// `sp_reduce_scatter(x)`: this rank's share of the rows of the sum over
    /// the ranks.
    pub fn reduce_scatter(self, comm: &TpCommunicator, x: &Tensor) -> Result<Tensor> {
        comm.sp_reduce_scatter(&padded(x, world_size(comm)?)?)
    }
}

fn world_size(comm: &TpCommunicator) -> Result<i64> {
    i64::try_from(comm.world_size()).map_err(|_| Error::new("world size"))
}

/// `x` (`[rows, width]`) with zero rows up to a multiple of `world`.
fn padded(x: &Tensor, world: i64) -> Result<Tensor> {
    let sizes = x.sizes()?;
    let [rows, _] = sizes[..] else {
        return Err(Error::new(format!("rows to share out of {sizes:?}")));
    };
    match (world - rows % world) % world {
        0 => x.shallow_clone(),
        missing => ops::pad(x, &[0, 0, 0, missing]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_long_steps_share_out_the_state() {
        assert_eq!(SharedRows::of_step(8), None);
        assert_eq!(SharedRows::of_step(128), None);
        assert_eq!(SharedRows::of_step(129), Some(SharedRows { tokens: 129 }));
    }
}
