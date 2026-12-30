// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! A decoder layer for the few rows of a decode step with this port's kernels
//! (`rust/kernels/muse.cu`), if [`NewKernels`](crate::NewKernels)`::decoder_layer`
//! is on: six around the attention itself, where the original has up to
//! eighteen. They keep in FP32 what the original rounds to FP16 between two of
//! its kernels, so the last bits differ.

use vllm_sys::cubin::KernelArg;
use vllm_sys::{DType, Error, Result, Tensor};

use super::attention::AttentionPages;
use super::weights::MuseLayerWeights;
use crate::linear::Nvfp4Weight;
use crate::ops;
use crate::own::{self, OwnKernels};
use crate::runtime::Runtime;

/// What the kernels are made for: heads of 128, thread blocks of 64 outputs,
/// steps of 32 inputs, norms of up to 8192 values.
const HEAD_DIM: i64 = 128;
const OUTPUTS: i64 = 64;
const STEP: i64 = 32;
const MAX_NORM: i64 = 8192;
/// The kernels are built for steps of up to two tiles of 8 rows; the route has
/// one request, whose decode steps need one.
const MAX_ROWS: i64 = 16;
/// Warps per thread block, the fastest in FINDINGS-KERNELS.md.
const NORM_WARPS: u32 = 32;
const ATTENTION_IN_WARPS: u32 = 8;
const ATTENTION_OUT_WARPS: u32 = 4;
const MLP_IN_WARPS: u32 = 2;
const MLP_OUT_WARPS: u32 = 8;

/// The sizes of a layer on this rank and the constants of its norms.
#[derive(Debug, Clone, Copy)]
pub struct LayerSizes {
    pub hidden: i64,
    pub heads: i64,
    pub kv_heads: i64,
    pub head_dim: i64,
    pub rms_norm_eps: f64,
    pub post_norm_eps: f64,
    pub qk_scale_factor: f64,
}

/// FP16 rows in the order in which the products read them.
#[derive(Debug)]
pub struct Sorted(Tensor);

impl Sorted {
    fn new(rows: i64, size: i64, like: &Tensor) -> Result<Self> {
        let sizes = [size / STEP * tiles(rows) * 8 * STEP];
        ops::empty(&sizes, DType::F16, like.device()?).map(Self)
    }

    /// `[rows, size]`, row after row.
    pub fn plain(&self, rows: i64) -> Result<Tensor> {
        // [steps, tiles, row of 8, pair, eight, value]
        let steps = self.0.numel()? / (tiles(rows) * 8 * STEP);
        let split = ops::view(&self.0, &[steps, tiles(rows) * 8, 4, 4, 2])?;
        let eights = ops::transpose(&split, 2, 3)?;
        let by_row = ops::contiguous(&ops::transpose(&eights, 0, 1)?)?;
        let plain = ops::view(&by_row, &[tiles(rows) * 8, steps * STEP])?;
        ops::contiguous(&ops::narrow(&plain, 0, 0, rows)?)
    }
}

/// Tiles of 8 rows.
fn tiles(rows: i64) -> i64 {
    (rows + 7) / 8
}

/// The queries of a step's attention and the sigmoid of the gate on its
/// output.
#[derive(Debug)]
pub struct AttentionInputs {
    /// float16 `[rows, heads, head_dim]`.
    pub query: Tensor,
    pub gate: Sorted,
}

/// Where the keys and values of a step go, and its positions.
#[derive(Debug, Clone, Copy)]
pub struct Places<'a> {
    pub pages: &'a AttentionPages,
    /// int64 `[rows]`.
    pub slots: &'a Tensor,
    /// int64 `[rows]`.
    pub positions: &'a Tensor,
    /// float16 `[max_position, head_dim]`; none for a layer without RoPE.
    pub cos_sin: Option<&'a Tensor>,
}

/// The kernels for the layers of one step.
#[derive(Debug)]
pub struct FewRows<'a> {
    own: &'a OwnKernels,
    d: LayerSizes,
    rows: i64,
    /// Where thread blocks that make a result together leave their sums, and
    /// how many have done so: zeros between two launches.
    sums: Tensor,
    arrived: Tensor,
}

impl<'a> FewRows<'a> {
    /// The kernels for a step of `rows` tokens, if they are in use and can
    /// compute layers of these sizes.
    pub fn new(
        rt: &'a Runtime,
        d: LayerSizes,
        w: &MuseLayerWeights,
        rows: i64,
    ) -> Result<Option<Self>> {
        let Some(own) = rt.muse_kernels() else {
            return Ok(None);
        };
        let (queries, inner) = (d.heads * d.head_dim, w.down_proj.shape_k);
        let is = |p: &Nvfp4Weight, outputs, inputs| {
            p.outputs == outputs && p.shape_k == inputs && outputs % OUTPUTS == 0
        };
        let fits = (1..=MAX_ROWS).contains(&rows)
            && [d.kv_heads, d.head_dim] == [1, HEAD_DIM]
            && d.hidden <= MAX_NORM
            && [d.hidden, queries, inner].iter().all(|n| n % STEP == 0)
            && is(&w.qkv_proj, queries + 2 * HEAD_DIM, d.hidden)
            && is(&w.output_gate_proj, queries, d.hidden)
            && is(&w.o_proj, d.hidden, queries)
            && is(&w.gate_up_proj, 2 * inner, d.hidden)
            && is(&w.down_proj, d.hidden, inner)
            && [&w.o_proj, &w.gate_up_proj, &w.down_proj]
                .iter()
                .all(|p| p.outputs == p.shape_n);
        if !fits {
            return Ok(None);
        }
        let groups = (d.heads + 1).max(inner / OUTPUTS);
        let sums = [groups * 2, i64::from(own::WARP), 16 * tiles(rows)];
        Ok(Some(Self {
            own,
            d,
            rows,
            sums: ops::empty(&sums, DType::F32, rt.device())?,
            arrived: ops::zeros(&[groups], DType::I32, rt.device())?,
        }))
    }

    /// The layer's hidden states with the output `x` of attention or MLP
    /// behind its norm `weight` added, and the norm `next` of those in front
    /// of the next products, as far as each is wanted. Without `x` the hidden
    /// states stay as they are.
    pub fn norms(
        &self,
        x: Option<(&Tensor, &Tensor)>,
        hidden: &Tensor,
        next: Option<&Tensor>,
    ) -> Result<(Option<Tensor>, Option<Sorted>)> {
        let (d, sizes) = (&self.d, [self.rows, self.d.hidden]);
        for t in x.iter().map(|x| x.0).chain([hidden]) {
            check(t, &sizes)?;
        }
        for w in x.iter().map(|x| x.1).chain(next) {
            check(w, &sizes[1..])?;
        }
        let sum = x.map(|_| ops::empty_like(hidden)).transpose()?;
        let normed = next
            .map(|_| Sorted::new(self.rows, d.hidden, hidden))
            .transpose()?;
        self.own.launch(
            "norms",
            self.rows,
            NORM_WARPS,
            self.rows,
            &[
                own::optional(x.map(|x| x.0)),
                own::optional(x.map(|x| x.1)),
                KernelArg::Tensor(hidden),
                own::optional(next),
                own::optional(sum.as_ref()),
                own::optional(normed.as_ref().map(|t| &t.0)),
                own::int(d.hidden)?,
                KernelArg::F32(d.post_norm_eps as f32),
                KernelArg::F32(d.rms_norm_eps as f32),
            ],
        )?;
        Ok((sum, normed))
    }

    /// The queries and the gate of a layer's attention, whose keys and values
    /// go to the cache.
    pub fn attention_in(
        &self,
        w: &MuseLayerWeights,
        x: &Sorted,
        to: &Places<'_>,
    ) -> Result<AttentionInputs> {
        let (d, device) = (&self.d, x.0.device()?);
        let query = [self.rows, d.heads, d.head_dim];
        let query = ops::empty(&query, DType::F16, device)?;
        let gate = Sorted::new(self.rows, d.heads * d.head_dim, &x.0)?;
        let [keys, values] = to.pages.stored();
        let strides = keys.strides()?;
        if strides != values.strides()? || to.slots.sizes()? != [self.rows] {
            return Err(Error::new("keys and values that the kernels cannot store"));
        }
        for t in [to.slots, to.positions] {
            if t.dtype()? != DType::I64 || t.strides()? != [1] {
                return Err(Error::new("slots and positions have to be int64 in a row"));
            }
        }
        if let Some(table) = to.cos_sin {
            check(table, &[table.sizes()?[0], HEAD_DIM])?;
        }
        let (qkv, gates) = (&w.qkv_proj, &w.output_gate_proj);
        let mut args = Vec::from(weight(qkv));
        args.extend(weight(gates));
        args.insert(0, KernelArg::Tensor(&x.0));
        args.extend([
            KernelArg::Tensor(&self.sums),
            KernelArg::Tensor(&self.arrived),
            KernelArg::Tensor(to.positions),
            own::optional(to.cos_sin),
            KernelArg::Tensor(to.slots),
            KernelArg::Tensor(&query),
            KernelArg::Tensor(&gate.0),
            KernelArg::Tensor(keys),
            KernelArg::Tensor(values),
            KernelArg::I64(strides[0]),
            own::int(strides[1])?,
            own::int(keys.sizes()?[1])?,
            own::int(d.heads)?,
            KernelArg::F32(d.qk_scale_factor as f32),
            // The checkpoint has no scales for keys and values.
            KernelArg::F32(1.0),
            KernelArg::F32(1.0),
            KernelArg::F32(d.rms_norm_eps as f32),
            own::int(qkv.shape_n)?,
            own::int(gates.shape_n)?,
            own::int(d.hidden)?,
            own::int(self.rows)?,
        ]);
        let blocks = (qkv.outputs + gates.outputs) / OUTPUTS;
        (self.own).launch("attention_in", self.rows, ATTENTION_IN_WARPS, blocks, &args)?;
        Ok(AttentionInputs { query, gate })
    }

    /// This rank's part of a layer's attention output from that of the
    /// attention itself, float16 `[rows, heads, head_dim]`.
    pub fn attention_out(&self, w: &Nvfp4Weight, x: &Tensor, gate: &Sorted) -> Result<Tensor> {
        check(x, &[self.rows, self.d.heads, self.d.head_dim])?;
        let rows = [KernelArg::Tensor(x), KernelArg::Tensor(&gate.0)];
        self.out("attention_out", ATTENTION_OUT_WARPS, &rows, w)
    }

    /// `silu(gate) * up` of a layer's MLP.
    pub fn mlp_in(&self, w: &Nvfp4Weight, x: &Sorted) -> Result<Sorted> {
        let inner = w.outputs / 2;
        let act = Sorted::new(self.rows, inner, &x.0)?;
        let [codes, scales, scale] = weight(w);
        self.own.launch(
            "mlp_in",
            self.rows,
            MLP_IN_WARPS,
            w.outputs / OUTPUTS,
            &[
                KernelArg::Tensor(&x.0),
                codes,
                scales,
                scale,
                KernelArg::Tensor(&self.sums),
                KernelArg::Tensor(&self.arrived),
                KernelArg::Tensor(&act.0),
                own::int(w.shape_k)?,
                own::int(inner)?,
                own::int(self.rows)?,
            ],
        )?;
        Ok(act)
    }

    /// This rank's part of the output of a layer's MLP.
    pub fn mlp_out(&self, w: &Nvfp4Weight, act: &Sorted) -> Result<Tensor> {
        self.out("mlp_out", MLP_OUT_WARPS, &[KernelArg::Tensor(&act.0)], w)
    }

    fn out(
        &self,
        kernel: &str,
        warps: u32,
        rows: &[KernelArg<'_>],
        w: &Nvfp4Weight,
    ) -> Result<Tensor> {
        let y = ops::empty(&[self.rows, w.outputs], DType::F16, w.weight.device()?)?;
        let mut args = Vec::with_capacity(rows.len() + 7);
        args.extend_from_slice(rows);
        args.extend(weight(w));
        args.extend([
            KernelArg::Tensor(&y),
            own::int(w.shape_k)?,
            own::int(w.outputs)?,
            own::int(self.rows)?,
        ]);
        (self.own).launch(kernel, self.rows, warps, w.outputs / OUTPUTS, &args)?;
        Ok(y)
    }
}

/// The kernels read the scales of the 4-bit codes as numbers without a sign,
/// as every quantizer writes them. Another weight is an error at the start.
pub fn check_scales(rt: &Runtime, w: &MuseLayerWeights) -> Result<()> {
    if rt.muse_kernels().is_none() {
        return Ok(());
    }
    let attention = [&w.qkv_proj, &w.output_gate_proj, &w.o_proj];
    for w in attention.into_iter().chain([&w.gate_up_proj, &w.down_proj]) {
        let largest = ops::amax(&ops::view_dtype(&w.scale, DType::U8)?, &[0, 1])?;
        if largest.to_vec::<u8>()?.iter().any(|bits| bits & 0x80 != 0) {
            return Err(Error::new(
                "a weight with a negative scale, which the kernels of decoder-layer cannot read",
            ));
        }
    }
    Ok(())
}

/// The codes, the scales and the scale of the tensor.
fn weight(w: &Nvfp4Weight) -> [KernelArg<'_>; 3] {
    [&w.weight, &w.scale, &w.scale_2].map(KernelArg::Tensor)
}

/// The kernels read `t` as FP16 values `sizes` without gaps.
fn check(t: &Tensor, sizes: &[i64]) -> Result<()> {
    match own::is_plain(t, sizes)? {
        true => Ok(()),
        false => Err(Error::new(format!(
            "{:?} {:?} for kernels that read float16 {sizes:?}",
            t.dtype()?,
            t.sizes()?
        ))),
    }
}
