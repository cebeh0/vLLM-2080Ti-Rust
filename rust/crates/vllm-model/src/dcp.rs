// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Decode context parallelism of the QSA attention in mode `safe` (Phase 4,
//! Baustein 4): the pieces of `Qwen4ExpQSAImpl._forward_qsa_dcp`
//! (`models/qwen4_exp/nvidia/qsa.py`) around the sparse attention.
//!
//! - `qsa_localize_dcp_indices` (`nvidia/ops/qsa_dcp.py`) as
//!   [`localize_dcp_indices`]. It keeps the global token indices of a
//!   selection that this rank holds, as local indices of its share of the
//!   KV cache.
//! - `cp_lse_ag_out_rs` (`v1/attention/ops/dcp.py`) as [`cp_lse_ag_out_rs`].
//!   It gathers the LSE, corrects the partial outputs
//!   (`CorrectAttnCPOutKernel`) and reduce-scatters them back to this rank's
//!   heads.
//!
//! Not on this path: the branches of `VLLM_QWEN4_SM75_TUNING` (mode `fast`),
//! the direct merge over symmetric memory, the empty-shard mask (the QSA
//! passes no `seq_lens`) and the `a2a` backend.
//!
//! The reference launches `CorrectAttnCPOutKernel` through a per-layer
//! `CPTritonContext`, which keeps the variant of the layer's first call for
//! all later ones. The port picks the variant per call, as Triton's binder
//! would. The variants differ only in whether the rank stride of the
//! gathered LSE is divisible by 16; the golden run found the reused variant
//! bitwise equal to the fresh one (BEFUND-PHASE4 §4).

use vllm_sys::dist::GroupCommunicator;
use vllm_sys::triton::TritonArg;
use vllm_sys::{Arg, DType, Error, Result, Tensor};

use crate::ops;
use crate::runtime::{grid_dim, next_power_of_2, Runtime};

/// `ParallelConfig.cp_kv_cache_interleave_size`: tokens a DCP rank keeps in
/// a row before the next rank's turn. The routes leave the default 1 (the
/// launcher sets no `--cp-kv-cache-interleave-size`; the engine core changes
/// it only for KV transfer with NIXL, `adjust_dcp_kv_cache_interleave_size`).
pub const CP_KV_CACHE_INTERLEAVE_SIZE: i64 = 1;

const LOCALIZE: &str = "vllm.models.qwen4_exp.nvidia.ops.qsa_dcp._qsa_localize_dcp_kernel";
const CORRECT_ATTN_OUT: &str = "vllm.v1.attention.ops.dcp.CorrectAttnCPOutKernel.kernel";

fn sizes3(t: &Tensor, what: &str) -> Result<[i64; 3]> {
    match t.sizes()?[..] {
        [a, b, c] => Ok([a, b, c]),
        ref other => Err(Error::new(format!(
            "{what}: {other:?}, expected 3 dimensions"
        ))),
    }
}

fn strides3(t: &Tensor) -> Result<[i64; 3]> {
    match t.strides()?[..] {
        [a, b, c] => Ok([a, b, c]),
        ref other => Err(Error::new(format!("strides {other:?}"))),
    }
}

/// `qsa_localize_dcp_indices(packed_indices, torch.empty_like(packed_indices),
/// world, rank, interleave)`: per row of the packed selection (int32
/// `[rows, width + 1]`, token indices then the count), the indices `g` this
/// rank holds (`(g // I) % world == rank`) as `(g // (world I)) I + g % I`,
/// in their order and packed to the front, the rest -1, and their count.
pub fn localize_dcp_indices(
    rt: &Runtime,
    packed: &Tensor,
    world: i64,
    rank: i64,
    interleave: i64,
) -> Result<Tensor> {
    let sizes = packed.sizes()?;
    let (rows, width_plus_count) = match sizes[..] {
        [r, w] if w >= 2 => (r, w),
        _ => return Err(Error::new(format!("packed QSA indices {sizes:?}"))),
    };
    if packed.dtype()? != DType::I32 {
        return Err(Error::new("packed QSA indices must be int32"));
    }
    if !(0..world).contains(&rank) || interleave <= 0 {
        return Err(Error::new(format!(
            "DCP rank {rank} of {world} with interleave {interleave}"
        )));
    }
    let out = ops::empty_like(packed)?;
    if world <= 1 {
        ops::copy_(&out, packed, false)?;
        return Ok(out);
    }
    if rows == 0 {
        return Ok(out);
    }
    let selection_width = width_plus_count - 1;
    rt.triton(
        LOCALIZE,
        [grid_dim(rows)?, 1, 1],
        &[
            TritonArg::Tensor(packed),
            TritonArg::Tensor(&out),
            TritonArg::Int(packed.strides()?[0]),
            TritonArg::Int(out.strides()?[0]),
            TritonArg::Int(rows),
            // WORLD, RANK, INTERLEAVE, SELECTION_WIDTH, BLOCK_W
            TritonArg::Int(world),
            TritonArg::Int(rank),
            TritonArg::Int(interleave),
            TritonArg::Int(selection_width),
            TritonArg::Int(next_power_of_2(selection_width.max(1))),
        ],
    )?;
    Ok(out)
}

/// `correct_attn_out(out, lses, cp_rank, ctx, is_lse_base_on_e=False)`:
/// scales this rank's partial output (`[B, H, D]`, in place) by
/// `2^(lse_rank - lse_all)` from the gathered log2 LSE (`[N, B, H]`) and
/// returns the combined LSE (`[B, H]`, the B/H strides of `lses`).
pub fn correct_attn_out(rt: &Runtime, out: &Tensor, lses: &Tensor, rank: i64) -> Result<Tensor> {
    let [b, h, d] = sizes3(out, "DCP partial output")?;
    let [n, lb, lh] = sizes3(lses, "gathered LSE")?;
    if (lb, lh) != (b, h) || !(0..n).contains(&rank) {
        return Err(Error::new(format!(
            "gathered LSE [{n}, {lb}, {lh}] for output [{b}, {h}, {d}] on rank {rank}"
        )));
    }
    let [o_sb, o_sh, o_sd] = strides3(out)?;
    let [l_sn, l_sb, l_sh] = strides3(lses)?;
    // torch.empty_strided((B, H), (l_sB, l_sH)).
    let lse = ops::call_tensor(
        "aten::empty_strided",
        "",
        &[
            Arg::IntList(&[b, h]),
            Arg::IntList(&[l_sb, l_sh]),
            Arg::ScalarType(lses.dtype()?),
            Arg::None,
            Arg::Device(lses.device()?),
            Arg::None,
        ],
    )?;
    rt.triton(
        CORRECT_ATTN_OUT,
        [grid_dim(b)?, grid_dim(h)?, 1],
        &[
            TritonArg::Tensor(out),
            TritonArg::Tensor(out),
            TritonArg::Tensor(lses),
            TritonArg::Tensor(&lse),
            TritonArg::Int(o_sb),
            TritonArg::Int(o_sh),
            TritonArg::Int(o_sd),
            TritonArg::Int(l_sn),
            TritonArg::Int(l_sb),
            TritonArg::Int(l_sh),
            TritonArg::Int(rank),
            // HEAD_DIM, N_ROUNDED (the rank count), IS_BASE_E
            TritonArg::Int(d),
            TritonArg::Int(n),
            TritonArg::Bool(false),
        ],
    )?;
    Ok(lse)
}

/// `cp_lse_ag_out_rs(cp_attn_out, cp_attn_lse, cp_group, ctx,
/// is_lse_base_on_e=False)`: the partial outputs of all ranks (fp32
/// `[B, H, D]`, this rank's corrected in place) summed and scattered along
/// the heads, `[B, H / world, D]`.
pub fn cp_lse_ag_out_rs(
    rt: &Runtime,
    group: &GroupCommunicator,
    out: &Tensor,
    lse: &Tensor,
) -> Result<Tensor> {
    if group.world_size() == 1 {
        return out.shallow_clone();
    }
    let lse = ops::contiguous(lse)?;
    let world =
        i64::try_from(group.world_size()).map_err(|_| Error::new("DCP world size too large"))?;
    let mut stacked = vec![world];
    stacked.extend(lse.sizes()?);
    let lses = ops::reshape(&group.all_gather(&lse, 0)?, &stacked)?;
    observe(rt, "dcp.lses", &[&lses])?;
    let rank = i64::try_from(group.rank()).map_err(|_| Error::new("DCP rank too large"))?;
    let combined = correct_attn_out(rt, out, &lses, rank)?;
    observe(rt, "dcp.corrected", &[out, &combined])?;
    group.reduce_scatter(out, 1)
}

/// Passes intermediates of the DCP path to the runtime's observer, if any.
pub(crate) fn observe(rt: &Runtime, name: &str, outputs: &[&Tensor]) -> Result<()> {
    if rt.observing() {
        rt.observe(name, outputs)
    } else {
        Ok(())
    }
}
