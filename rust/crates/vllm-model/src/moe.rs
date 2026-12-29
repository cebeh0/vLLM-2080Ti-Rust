// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The sparse MoE block of a decoder layer (`Qwen4ExpSparseMoeBlock`), as
//! the parity route runs it on SM75 with TP2: the shared expert
//! (`Qwen2MoeMLP` with its sigmoid gate, split across the ranks), the router
//! (`GateLinear`, a plain `F.linear` on SM75), `topk_softmax`, the routed
//! NVFP4 experts through the Humming launcher, `moe_fused_mul_sum`, the sum
//! with the shared output and one all-reduce. In decode steps two kernels of
//! this port can do the part up to the routed experts
//! ([`NewKernels`](crate::NewKernels)`::expert_block`).

use vllm_sys::cubin::KernelArg;
use vllm_sys::dist::TpCommunicator;
use vllm_sys::triton::{TritonArg, TritonOptions};
use vllm_sys::{Arg, DType, Device, Error, Result, Tensor};

use crate::cores::rows_of_tokens;
use crate::humming::{LauncherTable, MoeDispatch};
use crate::ops;
use crate::own::{self, OwnKernels};
use crate::quant::ExpertFormat;
use crate::runtime::{cdiv, grid_dim, next_power_of_2, Runtime};
use crate::weights::MoeWeights;
use crate::{TextConfig, TpRank};

const MUL_SUM: &str =
    "vllm.model_executor.layers.fused_moe.moe_fused_mul_sum.moe_fused_mul_sum_kernel";
/// `WorkspaceManager.get_simultaneous` rounds every request up to this many
/// bytes.
const WORKSPACE_ALIGN: i64 = 256;
/// `create_humming_locks`: this many locks per SM.
const LOCKS_PER_SM: i64 = 8;

/// Warps per thread block of `expert_in` and `expert_out`, the fastest of
/// those tried (`docs/rust-port/FINDINGS-KERNELS.md`).
const EXPERT_IN_WARPS: u32 = 4;
const EXPERT_OUT_WARPS: u32 = 1;

/// `forward_context.is_padding[:tokens]`, false for every token without a
/// mask.
fn padding_mask(padding: Option<&Tensor>, tokens: i64, device: Device) -> Result<Tensor> {
    match padding {
        Some(padding) => rows_of_tokens(padding, 0, tokens),
        None => ops::full(&[tokens], 0.0, DType::Bool, device),
    }
}

/// Sizes of the MoE block on one rank.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeDims {
    pub hidden: i64,
    pub num_experts: i64,
    pub top_k: i64,
    /// `moe_intermediate_size / tp`.
    pub intermediate: i64,
    /// `shared_expert_intermediate_size / tp`.
    pub shared_intermediate: i64,
    /// `norm_topk_prob`.
    pub renormalize: bool,
}

impl MoeDims {
    pub fn new(config: &TextConfig, tp: TpRank) -> Result<Self> {
        let world = tp.world as i64;
        let split = |what: &str, n: i64| {
            if n <= 0 || n % world != 0 {
                Err(Error::new(format!(
                    "{what} {n} does not split over {world} ranks"
                )))
            } else {
                Ok(n / world)
            }
        };
        if config.num_experts_per_tok <= 0 || config.num_experts_per_tok > config.num_experts {
            return Err(Error::new(format!(
                "top-{} of {} experts",
                config.num_experts_per_tok, config.num_experts
            )));
        }
        if config.hidden_act != "silu" {
            return Err(Error::new(format!(
                "MoE activation {} is not SiLU",
                config.hidden_act
            )));
        }
        Ok(Self {
            hidden: config.hidden_size,
            num_experts: config.num_experts,
            top_k: config.num_experts_per_tok,
            intermediate: split("moe_intermediate_size", config.moe_intermediate_size)?,
            shared_intermediate: split(
                "shared_expert_intermediate_size",
                config.shared_expert_intermediate_size,
            )?,
            renormalize: config.norm_topk_prob,
        })
    }
}

/// `SiluAndMul` (`_C::silu_and_mul`): `[n, 2 d]` in, `[n, d]` out.
pub fn silu_and_mul(x: &Tensor) -> Result<Tensor> {
    let sizes = x.sizes()?;
    let (Some(&n), Some(&two_d)) = (sizes.first(), sizes.last()) else {
        return Err(Error::new("silu_and_mul: input without dimensions"));
    };
    if sizes.len() != 2 || two_d % 2 != 0 {
        return Err(Error::new(format!("silu_and_mul: input {sizes:?}")));
    }
    let out = ops::empty(&[n, two_d / 2], x.dtype()?, x.device()?)?;
    ops::call_void("_C::silu_and_mul", "", &[Arg::Tensor(&out), Arg::Tensor(x)])?;
    Ok(out)
}

/// `topk_softmax` output: renormalized float32 weights and int32 expert ids,
/// `[tokens, top_k]` each.
#[derive(Debug)]
pub struct Routing {
    pub weights: Tensor,
    pub ids: Tensor,
}

/// `moe_align_block_size` output for one block size.
#[derive(Debug)]
struct Alignment {
    sorted_ids: Tensor,
    expert_ids: Tensor,
    num_tokens_padded: Tensor,
}

/// `max_num_tokens_padded` of `moe_align_block_size` (no `pad_sorted_ids`):
/// the length of `sorted_ids`.
fn padded_len(numel: i64, experts: i64, block_size: i64) -> i64 {
    let padded = numel + experts * (block_size - 1);
    if numel < experts {
        padded.min(numel * block_size)
    } else {
        padded
    }
}

/// `moe_fused_mul_sum`'s `_heuristic_config` for float16 inputs on SM75:
/// (BLOCK_K, num_warps, num_stages).
fn mul_sum_config(hidden: i64) -> (i64, u32, u32) {
    let (max_block_k, num_warps) = if hidden >= 1024 { (4096, 8) } else { (512, 2) };
    (
        128.max(next_power_of_2(hidden).min(max_block_k)),
        num_warps,
        3,
    )
}

/// The MoE block of one layer on one rank.
#[derive(Debug)]
pub struct MoeBlock<'w> {
    /// The reference's module path, e.g. `language_model.model.layers.0.mlp`.
    name: String,
    dims: MoeDims,
    w: &'w MoeWeights,
    dispatch: &'w MoeDispatch,
    /// `create_humming_locks`: zeros, one tensor per layer for the life of
    /// the model (used by stream-K kernels, which leave them zero).
    locks: Tensor,
    /// Whether the forward sums its output over the ranks.
    reduce_results: bool,
}

impl<'w> MoeBlock<'w> {
    pub fn new(
        name: String,
        config: &TextConfig,
        tp: TpRank,
        w: &'w MoeWeights,
        dispatch: &'w MoeDispatch,
        rt: &Runtime,
    ) -> Result<Self> {
        let locks = ops::full(
            &[rt.num_compute_units() * LOCKS_PER_SM],
            0.0,
            DType::I32,
            rt.device(),
        )?;
        Ok(Self {
            reduce_results: true,
            name,
            dims: MoeDims::new(config, tp)?,
            w,
            dispatch,
            locks,
        })
    }

    pub fn dims(&self) -> &MoeDims {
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

    /// `Qwen2MoeMLP.forward` of the shared expert with its gate: this rank's
    /// partial sum, reduced together with the routed experts.
    pub fn shared_expert(&self, rt: &Runtime, x: &Tensor) -> Result<Tensor> {
        let gate_up = ops::linear(x, &self.w.shared_gate_up)?;
        self.observe(rt, "shared_expert.gate_up_proj", &[&gate_up])?;
        let act = silu_and_mul(&gate_up)?;
        self.observe(rt, "shared_expert.act_fn", &[&act])?;
        let down = ops::linear(&act, &self.w.shared_down)?;
        self.observe(rt, "shared_expert.down_proj", &[&down])?;
        let gate = ops::linear(x, &self.w.shared_expert_gate)?;
        self.observe(rt, "shared_expert_gate", &[&gate])?;
        // F.sigmoid(self.expert_gate(x)[0]) * out
        let out = ops::mul(&ops::sigmoid(&gate)?, &down)?;
        self.observe(rt, "shared_expert", &[&out])?;
        Ok(out)
    }

    /// The router logits (`GateLinear`: `F.linear` in float16 on SM75).
    fn router_logits(&self, rt: &Runtime, x: &Tensor) -> Result<Tensor> {
        let logits = ops::linear(x, &self.w.gate)?;
        self.observe(rt, "gate", &[&logits])?;
        Ok(logits)
    }

    /// `fused_topk` (`_moe_C::topk_softmax`), no correction bias. The
    /// padding mask is `forward_context.is_padding[:tokens]`, false for
    /// every token the runner schedules.
    pub fn select_experts(&self, logits: &Tensor, padding: Option<&Tensor>) -> Result<Routing> {
        let tokens = logits.sizes()?[0];
        let device = logits.device()?;
        let shape = [tokens, self.dims.top_k];
        let weights = ops::empty(&shape, DType::F32, device)?;
        let ids = ops::empty(&shape, DType::I32, device)?;
        let token_expert_indices = ops::empty(&shape, DType::I32, device)?;
        let is_padding = padding_mask(padding, tokens, device)?;
        ops::call_void(
            "_moe_C::topk_softmax",
            "",
            &[
                Arg::Tensor(&weights),
                Arg::Tensor(&ids),
                Arg::Tensor(&token_expert_indices),
                Arg::Tensor(logits),
                Arg::Bool(self.dims.renormalize),
                Arg::None,
                Arg::Tensor(&is_padding),
            ],
        )?;
        Ok(Routing { weights, ids })
    }

    /// The output of the shared expert and the routed experts of the rows `x`
    /// with their weights.
    pub fn shared_expert_and_routing(
        &self,
        rt: &Runtime,
        x: &Tensor,
        padding: Option<&Tensor>,
    ) -> Result<(Tensor, Routing)> {
        if rt.new_kernels().expert_block {
            if let Some(own) = rt.qwen4_kernels() {
                if self.fits_own_kernels(x)? {
                    return self.own_shared_expert_and_routing(rt, own, x, padding);
                }
            }
        }
        let shared = self.shared_expert(rt, x)?;
        let logits = self.router_logits(rt, x)?;
        Ok((shared, self.select_experts(&logits, padding)?))
    }

    /// Whether `expert_in` and `expert_out` of `rust/kernels/qwen4.cu` can
    /// compute the block for the rows `x`.
    fn fits_own_kernels(&self, x: &Tensor) -> Result<bool> {
        let (d, w) = (&self.dims, self.w);
        let (hidden, inner) = (d.hidden, d.shared_intermediate);
        let rows = x.sizes()?[0];
        Ok((1..=own::MAX_ROWS).contains(&rows)
            && hidden % 128 == 0
            && inner % 128 == 0
            && d.num_experts % 16 == 0
            && d.num_experts <= 256
            && d.top_k <= 32
            && own::is_plain(x, &[rows, hidden])?
            && own::is_plain(&w.shared_gate_up, &[2 * inner, hidden])?
            && own::is_plain(&w.shared_down, &[hidden, inner])?
            && own::is_plain(&w.shared_expert_gate, &[1, hidden])?
            && own::is_plain(&w.gate, &[d.num_experts, hidden])?)
    }

    /// [`Self::shared_expert_and_routing`] in two kernels, for up to
    /// [`own::MAX_ROWS`] rows.
    fn own_shared_expert_and_routing(
        &self,
        rt: &Runtime,
        own: &OwnKernels,
        x: &Tensor,
        padding: Option<&Tensor>,
    ) -> Result<(Tensor, Routing)> {
        let MoeDims {
            hidden,
            num_experts: experts,
            top_k,
            shared_intermediate: inner,
            renormalize,
            ..
        } = self.dims;
        let (device, rows) = (x.device()?, x.sizes()?[0]);
        let act = ops::empty(&[rows, inner], DType::F16, device)?;
        let logits = ops::empty(&[rows, experts], DType::F32, device)?;
        let gate = ops::empty(&[rows], DType::F32, device)?;
        own.launch(
            "expert_in",
            rows,
            EXPERT_IN_WARPS,
            inner / 8 + experts / 16 + 1,
            &[
                KernelArg::Tensor(&self.w.shared_gate_up),
                KernelArg::Tensor(&self.w.gate),
                KernelArg::Tensor(&self.w.shared_expert_gate),
                KernelArg::Tensor(x),
                KernelArg::Tensor(&act),
                KernelArg::Tensor(&logits),
                KernelArg::Tensor(&gate),
                own::int(hidden)?,
                own::int(inner)?,
                own::int(experts)?,
                own::int(rows)?,
            ],
        )?;
        let out = ops::empty(&[rows, hidden], DType::F16, device)?;
        let weights = ops::empty(&[rows, top_k], DType::F32, device)?;
        let ids = ops::empty(&[rows, top_k], DType::I32, device)?;
        own.launch(
            "expert_out",
            rows,
            EXPERT_OUT_WARPS,
            hidden / 16 + rows,
            &[
                KernelArg::Tensor(&self.w.shared_down),
                KernelArg::Tensor(&act),
                KernelArg::Tensor(&logits),
                KernelArg::Tensor(&gate),
                KernelArg::Tensor(&padding_mask(padding, rows, device)?),
                KernelArg::Tensor(&out),
                KernelArg::Tensor(&weights),
                KernelArg::Tensor(&ids),
                own::int(hidden)?,
                own::int(inner)?,
                own::int(experts)?,
                own::int(top_k)?,
                KernelArg::I32(i32::from(renormalize)),
                own::int(rows)?,
            ],
        )?;
        self.observe(rt, "shared_expert", &[&out])?;
        Ok((out, Routing { weights, ids }))
    }

    /// `moe_align_block_size(topk_ids, block_size, num_experts,
    /// ignore_invalid_experts=True)` without an expert map.
    fn align(&self, ids: &Tensor, block_size: i64) -> Result<Alignment> {
        let experts = self.dims.num_experts;
        let padded = padded_len(ids.numel()?, experts, block_size);
        let device = ids.device()?;
        let alignment = Alignment {
            sorted_ids: ops::empty(&[padded], DType::I32, device)?,
            expert_ids: ops::empty(&[cdiv(padded, block_size)], DType::I32, device)?,
            num_tokens_padded: ops::empty(&[1], DType::I32, device)?,
        };
        ops::call_void(
            "_moe_C::moe_align_block_size",
            "",
            &[
                Arg::Tensor(ids),
                Arg::Int(experts),
                Arg::Int(block_size),
                Arg::Tensor(&alignment.sorted_ids),
                Arg::Tensor(&alignment.expert_ids),
                Arg::Tensor(&alignment.num_tokens_padded),
                Arg::None,
                Arg::None,
            ],
        )?;
        Ok(alignment)
    }

    /// One indexed Humming GEMM (`humming::launch_kernel.out`): rows
    /// `sorted_ids` of `a` (token = row / top_k) times the experts' NVFP4
    /// weights into `c`, scaled per row by `as2` when given.
    #[allow(clippy::too_many_arguments)]
    fn gemm(
        &self,
        table: &LauncherTable,
        a: &Tensor,
        weights: [&Tensor; 2],
        bs2: Option<&Tensor>,
        as2: Option<&Tensor>,
        c: &Tensor,
        alignment: &Alignment,
        top_k: i64,
        valid_shape_m: i64,
    ) -> Result<()> {
        let [b, bs] = weights;
        ops::call_void(
            "humming::launch_kernel",
            "out",
            &[
                Arg::Tensor(&table.configs),
                Arg::Tensor(a),
                Arg::Tensor(b),
                Arg::Tensor(bs),
                bs2.map_or(Arg::None, Arg::Tensor),
                Arg::None,
                as2.map_or(Arg::None, Arg::Tensor),
                Arg::None,
                Arg::None,
                Arg::Tensor(c),
                Arg::Tensor(&alignment.sorted_ids),
                Arg::Tensor(&alignment.expert_ids),
                Arg::Tensor(&alignment.num_tokens_padded),
                Arg::None,
                Arg::Tensor(&self.locks),
                Arg::Int(top_k),
                Arg::Int(valid_shape_m),
                Arg::Bool(true),
            ],
        )
    }

    /// `HummingIndexedExperts.apply` with the modular kernel's buffers, as
    /// the routes run it: no input quantization, SiLU-and-mul in
    /// process_input, then the sum over top-k. The NVFP4 oracle forces the
    /// routed output scale on SM75, so the w2 GEMM applies the router
    /// weights and the sum is unweighted (`already_weighted`); the INT4
    /// experts (WNA16 oracle) and the FP8 experts leave the weighting to the
    /// sum (`use_routed_output_scale` is only for float4e2m1 weights).
    /// Returns this rank's partial `[tokens, hidden]`.
    pub fn routed_experts(&self, rt: &Runtime, x: &Tensor, routing: &Routing) -> Result<Tensor> {
        let MoeDims {
            hidden,
            top_k,
            intermediate,
            ..
        } = self.dims;
        let tokens = x.sizes()?[0];
        let rows = tokens * top_k;
        // estimate_local_valid_shape_m: all experts are local.
        let valid_shape_m = rows;

        // The modular kernel's workspaces (get_buffer_metas, reversed
        // required buffers alternating between them): workspace13 holds
        // output, quanted_down_input and quanted_gate_up_input, workspace2
        // down_output and gate_up_output; the common workspace also covers
        // the fused output. Both are requested together, each rounded up to
        // 256 bytes, in one buffer.
        let ws13 = (tokens * hidden).max(rows * intermediate);
        let common = ws13.max(tokens * hidden);
        let ws2 = (rows * hidden).max(rows * 2 * intermediate);
        let round = |bytes: i64| cdiv(bytes, WORKSPACE_ALIGN) * WORKSPACE_ALIGN;
        let half = 2;
        let offset2 = round(common * half);
        let buffer = ops::empty(&[offset2 + round(ws2 * half)], DType::U8, rt.device())?;
        let common_ws = ops::view_dtype(
            &ops::slice(&buffer, 0, Some(0), Some(common * half))?,
            DType::F16,
        )?;
        let ws2_view = ops::view_dtype(
            &ops::slice(&buffer, 0, Some(offset2), Some(offset2 + ws2 * half))?,
            DType::F16,
        )?;
        let resize = |ws: &Tensor, shape: &[i64]| -> Result<Tensor> {
            ops::view(
                &ops::slice(ws, 0, Some(0), Some(shape.iter().product()))?,
                shape,
            )
        };
        let quanted_down_input = resize(&common_ws, &[rows, intermediate])?;
        let gate_up_output = resize(&ws2_view, &[rows, 2 * intermediate])?;
        let down_output = resize(&ws2_view, &[rows, hidden])?;
        let output = ops::new_empty(x, &[tokens, hidden])?;

        let w13_block = self.dispatch.w13.block_size(valid_shape_m);
        let w2_block = self.dispatch.w2.block_size(valid_shape_m);
        let alignment = self.align(&routing.ids, w13_block)?;
        let alignment2 = if w2_block == w13_block {
            None
        } else {
            Some(self.align(&routing.ids, w2_block)?)
        };

        let experts = &self.w.experts;
        // w2_applies_router_weights: set by the NVFP4 oracle only.
        let w2_applies_router_weights = experts.format == ExpertFormat::Nvfp4;
        self.gemm(
            &self.dispatch.w13,
            x,
            [&experts.w13, &experts.w13_scale],
            experts.w13_scale_2.as_ref(),
            None,
            &gate_up_output,
            &alignment,
            top_k,
            valid_shape_m,
        )?;
        ops::call_void(
            "humming::launch_process_input",
            "",
            &[
                Arg::Tensor(&self.dispatch.process_input),
                Arg::Tensor(&gate_up_output),
                Arg::Tensor(&quanted_down_input),
                Arg::None,
                Arg::None,
                Arg::None,
                Arg::None,
                Arg::None,
            ],
        )?;
        // topk_weights.float().reshape(-1, 1).contiguous()
        let as2 = if w2_applies_router_weights {
            Some(ops::reshape(&routing.weights, &[-1, 1])?)
        } else {
            None
        };
        self.gemm(
            &self.dispatch.w2,
            &quanted_down_input,
            [&experts.w2, &experts.w2_scale],
            experts.w2_scale_2.as_ref(),
            as2.as_ref(),
            &down_output,
            alignment2.as_ref().unwrap_or(&alignment),
            1,
            valid_shape_m,
        )?;

        let inputs = ops::view(&down_output, &[tokens, top_k, -1])?;
        let (block_k, num_warps, num_stages) = mul_sum_config(hidden);
        rt.triton_with(
            MUL_SUM,
            [grid_dim(tokens)?, 1, 1],
            &[
                TritonArg::Tensor(&inputs),
                TritonArg::Tensor(&routing.weights),
                TritonArg::Tensor(&output),
                TritonArg::Tensor(&routing.ids),
                TritonArg::None,
                TritonArg::None,
                TritonArg::Int(top_k * hidden),
                TritonArg::Bool(true),
                TritonArg::Bool(false),
                TritonArg::Bool(false),
                TritonArg::Bool(w2_applies_router_weights),
                TritonArg::Int(top_k),
                TritonArg::Int(hidden),
                TritonArg::Int(block_k),
            ],
            TritonOptions {
                num_warps,
                num_stages,
            },
        )?;
        Ok(output)
    }

    /// `reduce_results=False`: the forward returns this rank's part of the
    /// output and leaves the sum over the ranks to its caller.
    pub(crate) fn leave_partial(&mut self) {
        self.reduce_results = false;
    }

    /// `Qwen3NextSparseMoeBlock.forward` without sequence parallelism:
    /// `[tokens, hidden]` in, the all-reduced `[tokens, hidden]` out.
    pub fn forward(
        &self,
        rt: &Runtime,
        comm: &TpCommunicator,
        x: &Tensor,
        padding: Option<&Tensor>,
    ) -> Result<Tensor> {
        let sizes = x.sizes()?;
        if sizes.len() != 2 || sizes[1] != self.dims.hidden {
            return Err(Error::new(format!(
                "{}: input {sizes:?}, expected [tokens, {}]",
                self.name, self.dims.hidden
            )));
        }
        // MoERunner._forward_impl: shared expert, router, routed experts.
        let (shared, routing) = self.shared_expert_and_routing(rt, x, padding)?;
        let routed = self.routed_experts(rt, x, &routing)?;
        // shared_output + fused_output, then the all-reduce of the block
        // (without it: `skip_final_all_reduce`).
        let partial = ops::add(&shared, &routed)?;
        let out = if self.reduce_results {
            comm.all_reduce(&partial)?
        } else {
            partial
        };
        self.observe(rt, "experts", &[&out])?;
        self.observe(rt, "", &[&out])?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn align_sizes_follow_the_tape() {
        // step1: 28 tokens x top-8, step2: one token (block size 8).
        assert_eq!(padded_len(224, 256, 8), 1792);
        assert_eq!(cdiv(1792, 8), 224);
        assert_eq!(padded_len(8, 256, 8), 64);
        // At least as many routed rows as experts: the plain bound.
        assert_eq!(padded_len(4096, 256, 16), 4096 + 256 * 15);
    }

    #[test]
    fn mul_sum_config_is_the_sm75_heuristic() {
        assert_eq!(mul_sum_config(2048), (2048, 8, 3));
        assert_eq!(mul_sum_config(8192), (4096, 8, 3));
        assert_eq!(mul_sum_config(512), (512, 2, 3));
        assert_eq!(mul_sum_config(64), (128, 2, 3));
    }
}
