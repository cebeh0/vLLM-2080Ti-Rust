// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! HyperConnection (gated residual) of the NVIDIA Qwen4-Exp model:
//! `models/qwen4_exp/nvidia/hyperconnection.py` and the glue kernels of
//! `models/qwen4_exp/nvidia/ops/hc.py`.
//!
//! The hidden state between layers is `[tokens, hc_count * hidden]` (HC
//! outer, hidden inner). On SM75 with FP16 parameters the reference takes the
//! unfused paths: the CuTe-DSL down+SiLU GEMM needs BF16 on SM90, the fused
//! up+gate+mix kernel BF16 on SM100. So `mix` is grouped Gemma RMSNorm ->
//! down(+inject) GEMM -> `hc_silu` -> up GEMM -> `hc_gate_mix`. In decode
//! steps two kernels of this port can do all of it, and the combine before it
//! ([`NewKernels`](crate::NewKernels)`::hyper_connection`).

use vllm_sys::cubin::KernelArg;
use vllm_sys::triton::TritonArg;
use vllm_sys::{DType, Error, Result, Tensor};

use crate::ops;
use crate::own::{self, OwnKernels};
use crate::runtime::{cdiv, grid_dim, Runtime};

const GROUPED_GEMMA_RMSNORM: &str =
    "vllm.models.qwen4_exp.nvidia.ops.hc._grouped_gemma_rmsnorm_kernel";
const HC_SILU: &str = "vllm.models.qwen4_exp.nvidia.ops.hc._hc_silu_kernel";
const HC_GATE_MIX: &str = "vllm.models.qwen4_exp.nvidia.ops.hc._hc_gate_mix_kernel";
const HC_COMBINE: &str = "vllm.models.qwen4_exp.nvidia.ops.hc._hc_combine_kernel";
const HC_COMBINE_NORM: &str = "vllm.models.qwen4_exp.nvidia.ops.hc._hc_combine_norm_kernel";

/// `current_platform.is_arch_support_pdl()`: programmatic dependent launch
/// needs SM90, so it is off on SM75.
const LAUNCH_PDL: bool = false;

/// The `BLOCK_SIZE` the wrappers of `hc_gate_mix`, `hc_combine` and
/// `hc_combine_norm` pass.
const HC_BLOCK_SIZE: i64 = 512;

/// The streams and the rank of the mix that `rust/kernels/qwen4.cu` is made
/// for.
const OWN_STREAMS: i64 = 4;
const OWN_LOWRANK: i64 = 256;
/// Between the rows of the logits that `mix_up` writes: the kernels of the
/// original that read them are compiled for a multiple of 16.
const OWN_INJECTION_STRIDE: i64 = 16;
/// Warps per thread block of `mix_down`, the fastest of those tried
/// (`docs/rust-port/FINDINGS-KERNELS.md`), and of `mix_up`, one per stream.
const MIX_DOWN_WARPS: u32 = 8;
const MIX_UP_WARPS: u32 = 4;

fn dims2(x: &Tensor, what: &str) -> Result<(i64, i64)> {
    match x.sizes()?.as_slice() {
        &[n, d] => Ok((n, d)),
        s => Err(Error::new(format!(
            "{what}: expected a 2-D tensor, got {s:?}"
        ))),
    }
}

fn stride(x: &Tensor, dim: usize) -> Result<i64> {
    x.strides()?
        .get(dim)
        .copied()
        .ok_or_else(|| Error::new(format!("tensor has no dimension {dim}")))
}

fn require_unit_inner_stride(x: &Tensor, what: &str) -> Result<()> {
    if stride(x, 1)? != 1 {
        return Err(Error::new(format!("{what} requires unit inner stride")));
    }
    Ok(())
}

/// `grouped_gemma_rmsnorm(x, weight, eps, num_groups)`.
pub fn grouped_gemma_rmsnorm(
    rt: &Runtime,
    x: &Tensor,
    weight: &Tensor,
    eps: f64,
    num_groups: i64,
) -> Result<Tensor> {
    let (n, dim) = dims2(x, "grouped Gemma RMSNorm")?;
    require_unit_inner_stride(x, "grouped Gemma RMSNorm")?;
    if !weight.is_contiguous()? {
        return Err(Error::new(
            "grouped Gemma RMSNorm weight must be contiguous",
        ));
    }
    if dim % num_groups != 0 {
        return Err(Error::new("grouped Gemma RMSNorm: DIM % num_groups != 0"));
    }
    let group_dim = dim / num_groups;
    let numel = weight.numel()?;
    if numel != group_dim && numel != dim {
        return Err(Error::new("grouped Gemma RMSNorm: weight size"));
    }
    let y = ops::new_empty(x, &[n, dim])?;
    rt.triton(
        GROUPED_GEMMA_RMSNORM,
        [grid_dim(n * num_groups)?, 1, 1],
        &[
            TritonArg::Tensor(x),
            TritonArg::Tensor(weight),
            TritonArg::Tensor(&y),
            TritonArg::Int(stride(x, 0)?),
            TritonArg::Int(stride(&y, 0)?),
            TritonArg::Int(dim),
            TritonArg::Int(num_groups),
            TritonArg::Bool(numel == group_dim),
            TritonArg::Float(eps),
            TritonArg::Bool(LAUNCH_PDL),
        ],
    )?;
    Ok(y)
}

/// `hc_silu(x, hc_count)`: `silu(x / hc_count)` per row.
pub fn hc_silu(rt: &Runtime, x: &Tensor, hc_count: i64) -> Result<Tensor> {
    let (num_tokens, dim) = dims2(x, "hc_silu")?;
    require_unit_inner_stride(x, "hc_silu")?;
    let output = ops::new_empty(x, &[num_tokens, dim])?;
    rt.triton(
        HC_SILU,
        [grid_dim(num_tokens)?, 1, 1],
        &[
            TritonArg::Tensor(x),
            TritonArg::Tensor(&output),
            TritonArg::Int(stride(x, 0)?),
            TritonArg::Int(stride(&output, 0)?),
            TritonArg::Int(dim),
            TritonArg::Int(hc_count),
            TritonArg::Bool(LAUNCH_PDL),
        ],
    )?;
    Ok(output)
}

/// `hc_gate_mix(x, gate, hc_count)`: the sigmoid-gated mean over the HC
/// streams, `[N, hc_count * D] -> [N, D]`.
pub fn hc_gate_mix(rt: &Runtime, x: &Tensor, gate: &Tensor, hc_count: i64) -> Result<Tensor> {
    let (n, dim) = dims2(gate, "hc_gate_mix")?;
    if x.sizes()? != gate.sizes()? {
        return Err(Error::new("hc_gate_mix: x and gate shapes differ"));
    }
    if dim % hc_count != 0 {
        return Err(Error::new("hc_gate_mix: DIM % hc_count != 0"));
    }
    require_unit_inner_stride(x, "hc_gate_mix")?;
    require_unit_inner_stride(gate, "hc_gate_mix")?;
    let hc_dim = dim / hc_count;
    let out = ops::new_empty(x, &[n, hc_dim])?;
    rt.triton(
        HC_GATE_MIX,
        [grid_dim(n)?, grid_dim(cdiv(hc_dim, HC_BLOCK_SIZE))?, 1],
        &[
            TritonArg::Tensor(x),
            TritonArg::Tensor(gate),
            TritonArg::Tensor(&out),
            TritonArg::Int(stride(x, 0)?),
            TritonArg::Int(stride(gate, 0)?),
            TritonArg::Int(stride(&out, 0)?),
            TritonArg::Int(dim),
            TritonArg::Int(hc_count),
            TritonArg::Int(HC_BLOCK_SIZE),
            TritonArg::Bool(LAUNCH_PDL),
        ],
    )?;
    Ok(out)
}

fn check_combine_inputs(
    residual: &Tensor,
    block_output: &Tensor,
    injection: Option<&Tensor>,
    hc_count: i64,
) -> Result<(i64, i64, i64)> {
    let (n, dim) = dims2(residual, "hc combine")?;
    if dim % hc_count != 0 {
        return Err(Error::new("hc combine: DIM % hc_count != 0"));
    }
    let hc_dim = dim / hc_count;
    if block_output.sizes()? != [n, hc_dim] {
        return Err(Error::new("hc combine: block output shape"));
    }
    require_unit_inner_stride(residual, "hc combine")?;
    require_unit_inner_stride(block_output, "hc combine")?;
    let stride_injection = match injection {
        Some(inj) => {
            if inj.sizes()? != [n, hc_count] {
                return Err(Error::new("hc combine: injection shape"));
            }
            require_unit_inner_stride(inj, "hc combine")?;
            stride(inj, 0)?
        }
        None => 0,
    };
    Ok((n, hc_dim, stride_injection))
}

fn optional(t: Option<&Tensor>) -> TritonArg<'_> {
    t.map_or(TritonArg::None, TritonArg::Tensor)
}

/// `hc_combine(residual, block_output, injection_logits, hc_count)`: adds
/// the block output to every HC stream, weighted by
/// `2 * sigmoid(injection / hc_count)` or with unit weight.
pub fn hc_combine(
    rt: &Runtime,
    residual: &Tensor,
    block_output: &Tensor,
    injection: Option<&Tensor>,
    hc_count: i64,
) -> Result<Tensor> {
    let (n, hc_dim, stride_injection) =
        check_combine_inputs(residual, block_output, injection, hc_count)?;
    let out = ops::new_empty(residual, &residual.sizes()?)?;
    rt.triton(
        HC_COMBINE,
        [grid_dim(n)?, grid_dim(cdiv(hc_dim, HC_BLOCK_SIZE))?, 1],
        &[
            TritonArg::Tensor(block_output),
            TritonArg::Tensor(residual),
            optional(injection),
            TritonArg::Tensor(&out),
            TritonArg::Int(stride(block_output, 0)?),
            TritonArg::Int(stride(residual, 0)?),
            TritonArg::Int(stride_injection),
            TritonArg::Int(stride(&out, 0)?),
            TritonArg::Int(hc_dim),
            TritonArg::Int(hc_count),
            TritonArg::Int(HC_BLOCK_SIZE),
            TritonArg::Bool(LAUNCH_PDL),
        ],
    )?;
    Ok(out)
}

/// `hc_combine_norm(...)`: the combine of [`hc_combine`] fused with the
/// grouped Gemma RMSNorm of the next mix. Returns (combined state, normed).
pub fn hc_combine_norm(
    rt: &Runtime,
    residual: &Tensor,
    block_output: &Tensor,
    injection: Option<&Tensor>,
    norm_weight: &Tensor,
    eps: f64,
    hc_count: i64,
) -> Result<(Tensor, Tensor)> {
    let (n, hc_dim, stride_injection) =
        check_combine_inputs(residual, block_output, injection, hc_count)?;
    if !norm_weight.is_contiguous()? {
        return Err(Error::new(
            "hc_combine_norm: norm weight must be contiguous",
        ));
    }
    let numel = norm_weight.numel()?;
    if numel != hc_dim && numel != hc_dim * hc_count {
        return Err(Error::new("hc_combine_norm: norm weight size"));
    }
    let sizes = residual.sizes()?;
    let out = ops::new_empty(residual, &sizes)?;
    let y = ops::new_empty(residual, &sizes)?;
    rt.triton(
        HC_COMBINE_NORM,
        [grid_dim(n * hc_count)?, 1, 1],
        &[
            TritonArg::Tensor(block_output),
            TritonArg::Tensor(residual),
            optional(injection),
            TritonArg::Tensor(norm_weight),
            TritonArg::Tensor(&out),
            TritonArg::Tensor(&y),
            TritonArg::Int(stride(block_output, 0)?),
            TritonArg::Int(stride(residual, 0)?),
            TritonArg::Int(stride_injection),
            TritonArg::Int(stride(&out, 0)?),
            TritonArg::Int(stride(&y, 0)?),
            TritonArg::Int(hc_dim),
            TritonArg::Int(hc_count),
            TritonArg::Bool(numel == hc_dim),
            TritonArg::Float(eps),
            TritonArg::Int(HC_BLOCK_SIZE),
            TritonArg::Bool(LAUNCH_PDL),
        ],
    )?;
    Ok((out, y))
}

/// Weights of one `GatedResidual` module.
#[derive(Debug)]
pub struct GatedResidualWeights {
    /// `hc_norm.weight`, `[hc_count * hidden]` (per-branch affine).
    pub hc_norm: Tensor,
    /// `input_mix_weight_down_block_inject.weight`
    /// `[hc_lowrank + hc_count + pad, hc_count * hidden]` (with combine) or
    /// `input_mix_weight_down.weight` `[hc_lowrank, hc_count * hidden]`
    /// (final mixer).
    pub down: Tensor,
    /// `input_mix_weight_up.weight`, `[hc_count * hidden, hc_lowrank]`.
    pub up: Tensor,
}

impl GatedResidualWeights {
    /// New handles on the same tensors, for a `GatedResidual` built from
    /// weights another owner keeps.
    pub fn shallow_clone(&self) -> Result<Self> {
        Ok(Self {
            hc_norm: self.hc_norm.shallow_clone()?,
            down: self.down.shallow_clone()?,
            up: self.up.shallow_clone()?,
        })
    }
}

/// `GatedResidual` (`hyperconnection.py`).
#[derive(Debug)]
pub struct GatedResidual {
    /// The reference's module path, e.g.
    /// `language_model.model.layers.0.attn_hyper_connection`.
    name: String,
    hc_count: i64,
    hc_lowrank: i64,
    eps: f64,
    use_combine: bool,
    /// Rows that pad the merged down+inject projection to a multiple of 16.
    pad_size: i64,
    w: GatedResidualWeights,
}

/// Output of a mix: the multi-stream state, the block input and the
/// injection logits (a view into the down+inject GEMM output).
#[derive(Debug)]
pub struct Mixed {
    pub hidden_states: Tensor,
    pub block_input: Tensor,
    pub injection: Option<Tensor>,
}

impl GatedResidual {
    pub fn new(
        name: String,
        hc_count: i64,
        hc_lowrank: i64,
        eps: f64,
        use_combine: bool,
        w: GatedResidualWeights,
    ) -> Self {
        let pad_size = if use_combine {
            (-(hc_lowrank + hc_count)).rem_euclid(16)
        } else {
            0
        };
        Self {
            name,
            hc_count,
            hc_lowrank,
            eps,
            use_combine,
            pad_size,
            w,
        }
    }

    pub fn weights(&self) -> &GatedResidualWeights {
        &self.w
    }

    /// `_down_and_inject`: down projection + SiLU, and the injection logits
    /// with combine.
    fn down_and_inject(&self, rt: &Runtime, xn: &Tensor) -> Result<(Tensor, Option<Tensor>)> {
        if !self.use_combine {
            let down = ops::linear(xn, &self.w.down)?;
            if rt.observing() {
                rt.observe(&format!("{}.input_mix_weight_down", self.name), &[&down])?;
            }
            return Ok((hc_silu(rt, &down, self.hc_count)?, None));
        }
        let down_and_injection = ops::linear(xn, &self.w.down)?;
        if rt.observing() {
            rt.observe(
                &format!("{}.input_mix_weight_down_block_inject", self.name),
                &[&down_and_injection],
            )?;
        }
        let parts = ops::split_with_sizes(
            &down_and_injection,
            &[self.hc_lowrank, self.hc_count, self.pad_size],
            -1,
        )?;
        let mut parts = parts.into_iter();
        let (Some(lowrank), Some(injection)) = (parts.next(), parts.next()) else {
            return Err(Error::new("down+inject split returned too few parts"));
        };
        Ok((hc_silu(rt, &lowrank, self.hc_count)?, Some(injection)))
    }

    /// `_up_gate_mix`: up projection, sigmoid gate and gated mean.
    fn up_gate_mix(&self, rt: &Runtime, lowrank: &Tensor, xn: &Tensor) -> Result<Tensor> {
        let gate = ops::linear(lowrank, &self.w.up)?;
        if rt.observing() {
            rt.observe(&format!("{}.input_mix_weight_up", self.name), &[&gate])?;
        }
        hc_gate_mix(rt, xn, &gate, self.hc_count)
    }

    /// Whether `mix_down` and `mix_up` of `rust/kernels/qwen4.cu` can compute
    /// the mix of `state`.
    fn fits_own_kernels(&self, state: &Tensor) -> Result<bool> {
        let (rows, dim) = dims2(state, "hyperconnection")?;
        let outputs = self.w.down.sizes()?[0];
        Ok((1..=own::MAX_ROWS).contains(&rows)
            && self.hc_count == OWN_STREAMS
            && self.hc_lowrank == OWN_LOWRANK
            && dim % (128 * OWN_STREAMS) == 0
            && outputs % 16 == 0
            && own::is_plain(state, &[rows, dim])?
            && own::is_plain(&self.w.hc_norm, &[dim])?
            && own::is_plain(&self.w.down, &[outputs, dim])?
            && own::is_plain(&self.w.up, &[dim, OWN_LOWRANK])?)
    }

    /// The mix in two kernels, for up to [`own::MAX_ROWS`] rows. With the
    /// output of the block before and its injection logits, the kernels add it
    /// to the state first, which is new then.
    fn own_mix(
        &self,
        own: &OwnKernels,
        state: &Tensor,
        block: Option<(&Tensor, Option<&Tensor>)>,
    ) -> Result<Mixed> {
        let (rows, dim) = dims2(state, "hyperconnection")?;
        let (hidden, outputs) = (dim / OWN_STREAMS, self.w.down.sizes()?[0]);
        let device = state.device()?;
        let mut injection_stride = 0;
        if let Some((block, injection)) = block {
            injection_stride = check_combine_inputs(state, block, injection, self.hc_count)?.2;
            if !own::is_plain(block, &[rows, hidden])? {
                return Err(Error::new("hyperconnection: block output"));
            }
        }
        let combined = block
            .map(|_| ops::empty(&[rows, dim], DType::F16, device))
            .transpose()?;
        let scales = ops::empty(&[rows, OWN_STREAMS], DType::F32, device)?;
        let parts = ops::empty(&[OWN_STREAMS, rows, outputs], DType::F32, device)?;
        own.launch(
            "mix_down",
            rows,
            MIX_DOWN_WARPS,
            OWN_STREAMS * outputs / 16,
            &[
                KernelArg::Tensor(state),
                own::optional(block.map(|(block, _)| block)),
                own::optional(block.and_then(|(_, injection)| injection)),
                KernelArg::Tensor(&self.w.hc_norm),
                KernelArg::Tensor(&self.w.down),
                own::optional(combined.as_ref()),
                KernelArg::Tensor(&scales),
                KernelArg::Tensor(&parts),
                own::int(injection_stride)?,
                own::int(hidden)?,
                own::int(outputs)?,
                own::int(rows)?,
                KernelArg::F32(self.eps as f32),
            ],
        )?;
        let block_input = ops::empty(&[rows, hidden], DType::F16, device)?;
        let injection = (self.use_combine)
            .then(|| {
                let wide = ops::empty(&[rows, OWN_INJECTION_STRIDE], DType::F16, device)?;
                ops::narrow(&wide, 1, 0, OWN_STREAMS)
            })
            .transpose()?;
        own.launch(
            "mix_up",
            rows,
            MIX_UP_WARPS,
            hidden / 16 + i64::from(self.use_combine),
            &[
                KernelArg::Tensor(state),
                own::optional(block.map(|(block, _)| block)),
                own::optional(block.and_then(|(_, injection)| injection)),
                KernelArg::Tensor(&self.w.hc_norm),
                KernelArg::Tensor(&self.w.up),
                KernelArg::Tensor(&scales),
                KernelArg::Tensor(&parts),
                KernelArg::Tensor(&block_input),
                own::optional(injection.as_ref()),
                own::int(injection_stride)?,
                own::int(OWN_INJECTION_STRIDE)?,
                own::int(hidden)?,
                own::int(outputs)?,
                own::int(rows)?,
            ],
        )?;
        let hidden_states = match combined {
            Some(combined) => combined,
            None => state.shallow_clone()?,
        };
        Ok(Mixed {
            hidden_states,
            block_input,
            injection,
        })
    }

    /// The kernels of this port, if they are in use and can mix `state`.
    fn own_kernels<'r>(&self, rt: &'r Runtime, state: &Tensor) -> Result<Option<&'r OwnKernels>> {
        match rt.qwen4_kernels() {
            Some(own) if rt.new_kernels().hyper_connection && self.fits_own_kernels(state)? => {
                Ok(Some(own))
            }
            _ => Ok(None),
        }
    }

    /// `mix(hidden_states)`.
    pub fn mix(&self, rt: &Runtime, hidden_states: Tensor) -> Result<Mixed> {
        if let Some(own) = self.own_kernels(rt, &hidden_states)? {
            return self.own_mix(own, &hidden_states, None);
        }
        let xn =
            grouped_gemma_rmsnorm(rt, &hidden_states, &self.w.hc_norm, self.eps, self.hc_count)?;
        let (lowrank, injection) = self.down_and_inject(rt, &xn)?;
        let block_input = self.up_gate_mix(rt, &lowrank, &xn)?;
        Ok(Mixed {
            hidden_states,
            block_input,
            injection,
        })
    }

    /// `combine_and_mix(hidden_states, prev_block_output, prev_injection)`.
    pub fn combine_and_mix(
        &self,
        rt: &Runtime,
        hidden_states: &Tensor,
        prev_block_output: &Tensor,
        prev_injection: Option<&Tensor>,
    ) -> Result<Mixed> {
        if let Some(own) = self.own_kernels(rt, hidden_states)? {
            return self.own_mix(
                own,
                hidden_states,
                Some((prev_block_output, prev_injection)),
            );
        }
        let (hidden_states, xn) = hc_combine_norm(
            rt,
            hidden_states,
            prev_block_output,
            prev_injection,
            &self.w.hc_norm,
            self.eps,
            self.hc_count,
        )?;
        let (lowrank, injection) = self.down_and_inject(rt, &xn)?;
        let block_input = self.up_gate_mix(rt, &lowrank, &xn)?;
        Ok(Mixed {
            hidden_states,
            block_input,
            injection,
        })
    }

    /// `combine(hidden_states, block_output, injection)`.
    pub fn combine(
        &self,
        rt: &Runtime,
        hidden_states: &Tensor,
        block_output: &Tensor,
        injection: Option<&Tensor>,
    ) -> Result<Tensor> {
        hc_combine(rt, hidden_states, block_output, injection, self.hc_count)
    }
}
