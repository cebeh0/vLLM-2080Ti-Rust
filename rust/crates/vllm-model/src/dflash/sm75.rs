// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The SM75 transport of DFlash2 (`models/dflash2_sm75.py`): the draft was
//! trained in BF16, whose range FP16 tensor cores do not have. The layers
//! run in FP16 on values scaled down by [`RESIDUAL_GAIN`], the residual
//! stream stays in FP32 with BF16's precision, and the MLP's activations
//! are encoded with one power-of-two scale per row so that no partial sum
//! of the down projection leaves FP16's range.

use vllm_sys::dist::TpCommunicator;
use vllm_sys::triton::{TritonArg, TritonOptions};
use vllm_sys::{DType, Error, Result, Tensor};

use super::config::DraftKind;
use crate::ops;
use crate::runtime::{grid_dim, next_power_of_2, Runtime};

const RESIDUAL_NORM: &str = "vllm.model_executor.models.dflash2_sm75._sm75_residual_norm";
const ENCODE_ROWS: &str = "vllm.model_executor.models.dflash2_sm75._sm75_encode_mlp_rows";
const RESTORE_ROWS: &str = "vllm.model_executor.models.dflash2_sm75._sm75_restore_mlp_rows";

/// `_RESIDUAL_GAIN`: what attention and MLP outputs are divided by.
pub const RESIDUAL_GAIN: f64 = 256.0;
/// `_ACTIVATION_GAIN`: what the MLP's input is divided by.
pub const ACTIVATION_GAIN: f64 = 32.0;
/// `_HALF_PAYLOAD_LIMIT`: half of FP16's largest value, rounded down to
/// BF16's precision.
const HALF_PAYLOAD_LIMIT: f64 = 32752.0;

/// `_block_size(width)` and `_num_warps(width)`.
fn codec_launch(width: i64) -> Result<(i64, TritonOptions)> {
    let block = next_power_of_2(width);
    if block > 65536 {
        return Err(Error::new(format!(
            "DFlash2 SM75 row width {width} exceeds codec limits"
        )));
    }
    let num_warps = match width {
        ..=1024 => 4,
        1025..=8192 => 8,
        _ => 16,
    };
    Ok((
        block,
        TritonOptions {
            num_warps,
            ..TritonOptions::default()
        },
    ))
}

/// Rows and row width of a 2-D tensor.
fn rows_of(what: &str, x: &Tensor) -> Result<(i64, i64)> {
    match x.sizes()?[..] {
        [rows, width] if rows > 0 => Ok((rows, width)),
        ref other => Err(Error::new(format!("{what}: rows of shape {other:?}"))),
    }
}

/// `Sm75DFlash2ResidualNorm`, and `WideResidualNorm` of a draft whose
/// layers' outputs are not scaled down.
#[derive(Debug)]
pub struct ResidualNorm<'w> {
    weight: &'w Tensor,
    eps: f64,
    /// What the layers' outputs were divided by.
    gain: f64,
}

impl<'w> ResidualNorm<'w> {
    pub fn new(weight: &'w Tensor, eps: f64, kind: DraftKind) -> Self {
        let gain = match kind {
            DraftKind::Sm75Transport => RESIDUAL_GAIN,
            DraftKind::WideResidual => 1.0,
        };
        Self { weight, eps, gain }
    }

    /// The norm of `x`, float16, without a residual.
    pub fn forward(&self, rt: &Runtime, x: &Tensor) -> Result<Tensor> {
        let source = ops::contiguous(x)?;
        let output = ops::empty_like_dtype(&source, self.weight.dtype()?)?;
        self.launch(rt, &output, &output, &source, &source, false)?;
        Ok(output)
    }

    /// Adds `x`, scaled up again, to `residual`: the norm of the sum
    /// (float16) and the sum itself (float32), the next residual.
    pub fn with_residual(
        &self,
        rt: &Runtime,
        x: &Tensor,
        residual: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let source = ops::contiguous(x)?;
        let incoming = ops::contiguous(residual)?;
        let output = ops::empty_like_dtype(&source, self.weight.dtype()?)?;
        let state = ops::empty_like_dtype(&source, DType::F32)?;
        self.launch(rt, &output, &state, &source, &incoming, true)?;
        Ok((output, state))
    }

    fn launch(
        &self,
        rt: &Runtime,
        output: &Tensor,
        state: &Tensor,
        source: &Tensor,
        residual: &Tensor,
        writes_state: bool,
    ) -> Result<()> {
        let (rows, width) = rows_of("DFlash2 residual norm", source)?;
        if residual.sizes()? != [rows, width] || self.weight.sizes()? != [width] {
            return Err(Error::new(format!(
                "DFlash2 residual norm of {:?} over {:?} and {:?}",
                self.weight.sizes()?,
                source.sizes()?,
                residual.sizes()?
            )));
        }
        let (block, options) = codec_launch(width)?;
        rt.triton_with(
            RESIDUAL_NORM,
            [grid_dim(rows)?, 1, 1],
            &[
                TritonArg::Tensor(output),
                TritonArg::Tensor(state),
                TritonArg::Tensor(source),
                TritonArg::Tensor(residual),
                TritonArg::Tensor(self.weight),
                TritonArg::Int(width),
                TritonArg::Float(self.eps),
                TritonArg::Float(self.gain),
                TritonArg::Bool(writes_state),
                TritonArg::Int(block),
            ],
            options,
        )
    }
}

/// `Sm75DFlash2MLP`: SwiGLU whose activations travel in FP16 rows of their
/// own scale.
#[derive(Debug)]
pub struct Mlp<'w> {
    /// The reference's module path under `draft.`.
    name: String,
    gate_up_proj: &'w Tensor,
    down_proj: &'w Tensor,
    l2_bound: f64,
    /// Each rank adds an FP16 part to the all-reduce of the projection.
    accumulation_limit: f64,
}

impl<'w> Mlp<'w> {
    pub fn new(
        name: String,
        gate_up_proj: &'w Tensor,
        down_proj: &'w Tensor,
        l2_bound: f64,
        world: usize,
    ) -> Self {
        Self {
            name,
            gate_up_proj,
            down_proj,
            l2_bound,
            accumulation_limit: HALF_PAYLOAD_LIMIT / world.max(1) as f64,
        }
    }

    pub fn accumulation_limit(&self) -> f64 {
        self.accumulation_limit
    }

    pub fn forward(&self, rt: &Runtime, comm: &TpCommunicator, x: &Tensor) -> Result<Tensor> {
        let name = &self.name;
        let gate_up = ops::linear(&ops::div_scalar(x, ACTIVATION_GAIN)?, self.gate_up_proj)?;
        rt.observe(&format!("{name}.gate_up_proj"), &[&gate_up])?;
        let (payload, scales) = self.encode(rt, &gate_up)?;
        rt.observe(&format!("{name}.encode"), &[&payload, &scales])?;
        let (payload, scales) = synchronize_scales(comm, payload, scales)?;
        rt.observe(&format!("{name}.synchronize"), &[&payload, &scales])?;
        let projected = comm.all_reduce(&ops::linear(&payload, self.down_proj)?)?;
        rt.observe(&format!("{name}.down_proj"), &[&projected])?;
        let restored = restore(rt, &projected, &scales)?;
        rt.observe(&format!("{name}.restore"), &[&restored])?;
        rt.observe(name, &[&restored])?;
        Ok(restored)
    }

    /// `encode_dflash2_mlp_sm75`: SwiGLU of the rows, float16, each divided
    /// by its scale (float32, a power of two).
    fn encode(&self, rt: &Runtime, gate_up: &Tensor) -> Result<(Tensor, Tensor)> {
        let source = ops::contiguous(gate_up)?;
        let (rows, both) = rows_of("DFlash2 MLP", &source)?;
        if both % 2 != 0 || source.dtype()? != DType::F16 {
            return Err(Error::new(format!(
                "DFlash2 MLP: gate and up of {both} columns, {:?}",
                source.dtype()?
            )));
        }
        let width = both / 2;
        let payload = ops::new_empty(&source, &[rows, width])?;
        let scales = ops::empty(&[rows], DType::F32, rt.device())?;
        let (block, options) = codec_launch(width)?;
        rt.triton_with(
            ENCODE_ROWS,
            [grid_dim(rows)?, 1, 1],
            &[
                TritonArg::Tensor(&source),
                TritonArg::Tensor(&payload),
                TritonArg::Tensor(&scales),
                TritonArg::Float(self.l2_bound),
                TritonArg::Int(width),
                TritonArg::Float(ACTIVATION_GAIN),
                TritonArg::Float(HALF_PAYLOAD_LIMIT),
                TritonArg::Float(self.accumulation_limit),
                TritonArg::Int(block),
            ],
            options,
        )?;
        Ok((payload, scales))
    }
}

/// `synchronize_dflash2_mlp_scales`: the ranks' parts of a row in one scale,
/// the largest of theirs, before they are summed.
fn synchronize_scales(
    comm: &TpCommunicator,
    payload: Tensor,
    scales: Tensor,
) -> Result<(Tensor, Tensor)> {
    if comm.world_size() <= 1 {
        return Ok((payload, scales));
    }
    let world = i64::try_from(comm.world_size()).map_err(|_| Error::new("TP size"))?;
    let gathered = comm.all_gather(&scales, 0)?;
    let shared = ops::amax(&ops::view(&gathered, &[world, -1])?, &[0])?;
    let ratio = ops::to_dtype(&ops::div(&scales, &shared)?, payload.dtype()?)?;
    let payload = ops::mul(&payload, &ops::unsqueeze(&ratio, -1)?)?;
    Ok((payload, shared))
}

/// `restore_dflash2_mlp_sm75`: the projected rows in the residual stream's
/// scale.
fn restore(rt: &Runtime, projected: &Tensor, scales: &Tensor) -> Result<Tensor> {
    let source = ops::contiguous(projected)?;
    let (rows, width) = rows_of("DFlash2 MLP projection", &source)?;
    if scales.sizes()? != [rows] {
        return Err(Error::new(format!(
            "DFlash2 MLP: scales {:?} for {rows} rows",
            scales.sizes()?
        )));
    }
    let restored = ops::empty_like(&source)?;
    let (block, options) = codec_launch(width)?;
    rt.triton_with(
        RESTORE_ROWS,
        [grid_dim(rows)?, 1, 1],
        &[
            TritonArg::Tensor(&source),
            TritonArg::Tensor(scales),
            TritonArg::Tensor(&restored),
            TritonArg::Int(width),
            TritonArg::Float(RESIDUAL_GAIN),
            TritonArg::Int(block),
        ],
        options,
    )?;
    Ok(restored)
}
