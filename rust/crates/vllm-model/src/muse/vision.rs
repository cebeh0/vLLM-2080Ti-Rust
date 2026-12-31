// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The vision encoder of Muse Glimmer 1.5 (`MuseGlimmerVisionEncoder`,
//! `MuseGlimmerVisionAdapter` and `_encode_pixel_values` in
//! `model_executor/models/muse_glimmer.py`) on one rank of a tensor-parallel
//! group, and its weights.
//!
//! The NVFP4 checkpoint has the encoder's matrices as MXFP8 and NVFP4, the
//! INT4 one as 4-bit codes with a scale and a least value, and as INT8. The
//! reference decodes them while it loads (`unpack_vision_weights` in
//! `muse_nvfp4.py`, `dequantized_weights` in `load_weights` of
//! `muse_glimmer.py`) and computes in float16, but for the last block's MLP
//! output and the norm behind it, whose values leave float16's range on SM75.
//!
//! Most blocks attend within windows of 32x32 patches, every fourth one and
//! the last one over the whole image. The patches are in the order of the
//! windows between the first norm and the last.

use std::path::Path;

use half::f16;
use vllm_loader::{Checkpoint, HostTensor};
use vllm_sys::dist::TpCommunicator;
use vllm_sys::{DType, Device, Error, Result, Tensor};

use super::model::rms_norm;
use super::MuseConfig;
use crate::config::{read_json, Fields};
use crate::ops;
use crate::runtime::Runtime;
use crate::vision::{apply_rotary, attend, row_parallel, Affine, VisionInput};
use crate::weights::{expect_shape, usize_of, Source, TpRank, PARAM_DTYPE};

const CLASS: &str = "Muse Glimmer vision config";
const CKPT: &str = "model.vision_tower.";
const ENCODER: &str = "vision_encoder";
const CHANNELS: i64 = 3;
/// Epsilon of `nn.LayerNorm`, which the reference leaves at its default.
const LAYER_NORM_EPS: f64 = 1e-5;
/// The base in `_make_2d_rope`.
const ROPE_THETA: f64 = 10000.0;
/// Input channels per scale of the weight formats.
const MXFP8_BLOCK: usize = 32;
const NVFP4_GROUP: usize = 16;
const INT_GROUP: usize = 32;

fn err(msg: impl Into<String>) -> Error {
    Error::new(format!("vision encoder: {}", msg.into()))
}

/// `vision_config` of the checkpoint, what surrounds the encoder, and the
/// values the image processor normalizes the pixels with.
#[derive(Debug, Clone, PartialEq)]
pub struct MuseVisionConfig {
    pub hidden_size: i64,
    pub intermediate_size: i64,
    pub num_heads: i64,
    pub patch_size: i64,
    pub patch_temporal: i64,
    pub merge_size: i64,
    /// Patches down and across of the learned position embeddings, and of a
    /// window.
    pub pos_emb_height: i64,
    pub pos_emb_width: i64,
    /// Whether each block attends over the whole image, not in windows.
    pub full_attention: Vec<bool>,
    /// The width of a token made of `merge_size` x `merge_size` patches.
    pub out_hidden_size: i64,
    pub projector_hidden_size: i64,
    /// `hidden_size` and `rms_norm_eps` of the text model.
    pub text_hidden_size: i64,
    pub text_norm_eps: f64,
    /// A pixel value is `(byte - pixel_mean) / pixel_std` in float32.
    pub pixel_mean: f32,
    pub pixel_std: f32,
}

impl MuseVisionConfig {
    /// Reads `config.json` and `processor_config.json`.
    pub fn from_checkpoint(dir: &Path, text: &MuseConfig) -> Result<Self> {
        let config = read_json(CLASS, &dir.join("config.json"))?;
        let processor = read_json(CLASS, &dir.join("processor_config.json"))?;
        Self::from_json(&config, &processor, (text.hidden_size, text.rms_norm_eps))
    }

    fn from_json(
        config: &serde_json::Value,
        processor: &serde_json::Value,
        (text_hidden_size, text_norm_eps): (i64, f64),
    ) -> Result<Self> {
        let config = Fields::new(CLASS, config)?;
        let vision = config
            .object("vision_config")?
            .ok_or_else(|| err("no vision_config"))?;
        let processor = Fields::new(CLASS, processor)?
            .object("image_processor")?
            .ok_or_else(|| err("no image_processor"))?;
        let positive = |fields: &Fields<'_>, key: &str| match fields.int(key, 0)? {
            n if n > 0 => Ok(n),
            n => Err(err(format!("{key} = {n}"))),
        };
        for (fields, key) in [(&vision, "hidden_act"), (&config, "projector_hidden_act")] {
            let act = fields.opt_str(key)?;
            if act.as_deref() != Some("gelu") {
                return Err(err(format!("{key} {act:?}")));
            }
        }
        let layer_types = vision
            .get("layer_types")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| err("no layer_types"))?;
        let c = Self {
            hidden_size: positive(&vision, "hidden_size")?,
            intermediate_size: positive(&vision, "intermediate_size")?,
            num_heads: positive(&vision, "num_attention_heads")?,
            patch_size: positive(&vision, "patch_size")?,
            patch_temporal: positive(&vision, "patch_temporal")?,
            merge_size: positive(&vision, "merge_size")?,
            pos_emb_height: positive(&vision, "pos_emb_height")?,
            pos_emb_width: positive(&vision, "pos_emb_width")?,
            full_attention: layer_types
                .iter()
                .map(|kind| kind == "full_attention")
                .collect(),
            out_hidden_size: positive(&config, "out_hidden_size")?,
            projector_hidden_size: positive(&config, "projector_hidden_size")?,
            text_hidden_size,
            text_norm_eps,
            pixel_mean: one_value(&processor, "image_mean")?,
            pixel_std: one_value(&processor, "image_std")?,
        };
        let layers = positive(&vision, "num_hidden_layers")?;
        if c.full_attention.len() as i64 != layers {
            return Err(err(format!(
                "{} layer_types for {layers} layers",
                c.full_attention.len()
            )));
        }
        if c.hidden_size % c.num_heads != 0 || c.head_dim() % 4 != 0 {
            return Err(err(format!(
                "{} heads for a width of {}",
                c.num_heads, c.hidden_size
            )));
        }
        if c.out_hidden_size != c.hidden_size * c.merge_size * c.merge_size {
            return Err(err(format!("out_hidden_size = {}", c.out_hidden_size)));
        }
        Ok(c)
    }

    pub fn head_dim(&self) -> i64 {
        self.hidden_size / self.num_heads
    }

    /// 8-bit values of a patch.
    pub fn patch_bytes(&self) -> i64 {
        self.patch_temporal * CHANNELS * self.patch_size * self.patch_size
    }

    /// Patches that become a token.
    pub fn merge_unit(&self) -> i64 {
        self.merge_size * self.merge_size
    }
}

/// The image processor's `key` (one number for all channels) times what
/// undoes `rescale_factor`: `_fuse_mean_std_and_rescale_factor` of the
/// transformers library.
fn one_value(processor: &Fields<'_>, key: &str) -> Result<f32> {
    let rescale = processor.float("rescale_factor", 0.0)?;
    match processor.float_list(key)?.as_deref() {
        Some([a, b, c]) if a == b && b == c && rescale > 0.0 => {
            Ok(*a as f32 * (1.0 / rescale) as f32)
        }
        other => Err(err(format!("{key} {other:?}, rescale_factor {rescale}"))),
    }
}

/// `MuseGlimmerVisionBlock`.
#[derive(Debug)]
pub struct MuseVisionBlockWeights {
    pub ln_1: Affine,
    /// This rank's heads: query rows, then key rows, then value rows.
    pub qkv_proj: Affine,
    /// This rank's input columns; the bias is whole on every rank.
    pub o_proj: Affine,
    pub ln_2: Affine,
    pub c_fc: Affine,
    /// As `o_proj`; float32 in the last block.
    pub c_proj: Affine,
}

/// The encoder and what follows it on one rank.
#[derive(Debug)]
pub struct MuseVisionWeights {
    pub conv1_linear: Tensor,
    pub positional_embedding: Tensor,
    pub ln_pre: Affine,
    pub blocks: Vec<MuseVisionBlockWeights>,
    /// float32
    pub ln_post: Affine,
    pub adapter_fc: Tensor,
    pub adapter_proj: Tensor,
    pub projection: Tensor,
}

/// The value of a float8_e4m3fn.
fn e4m3(byte: u8) -> f32 {
    let (exponent, mantissa) = (i32::from(byte >> 3 & 15), f32::from(byte & 7));
    let magnitude = match (exponent, byte & 7) {
        (15, 7) => f32::NAN,
        (0, _) => mantissa / 512.0,
        _ => (1.0 + mantissa / 8.0) * 2f32.powi(exponent - 7),
    };
    match byte & 0x80 {
        0 => magnitude,
        _ => -magnitude,
    }
}

/// The value of a float4_e2m1.
fn e2m1(code: u8) -> f32 {
    let magnitude = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][usize::from(code & 7)];
    match code & 8 {
        0 => magnitude,
        _ => -magnitude,
    }
}

/// `x.to(torch.bfloat16)`: to the nearest, ties to even.
fn bf16(x: f32) -> [u8; 2] {
    if x.is_nan() {
        return 0x7fc0u16.to_le_bytes();
    }
    let bits = x.to_bits();
    let rounded = bits + ((bits >> 16 & 1) + 0x7fff);
    ((rounded >> 16) as u16).to_le_bytes()
}

fn bf16_tensor(rows: usize, columns: usize, bytes: Vec<u8>) -> HostTensor {
    HostTensor {
        dtype: DType::BF16,
        shape: vec![rows, columns],
        bytes,
    }
}

/// `dequant_mxfp8_to_bf16`: 8-bit floats with a power of two per 32 columns,
/// of which the checkpoint has the biased exponent.
fn decode_mxfp8(codes: &HostTensor, scales: &HostTensor) -> HostTensor {
    let values: Vec<f32> = (0..=255).map(e4m3).collect();
    let powers: Vec<f32> = (0..=255).map(|s| 2f64.powi(s - 127) as f32).collect();
    let bytes = (codes.bytes.chunks_exact(MXFP8_BLOCK))
        .zip(&scales.bytes)
        .flat_map(|(block, &scale)| {
            let power = powers[usize::from(scale)];
            let values = &values;
            block
                .iter()
                .flat_map(move |&code| bf16(values[usize::from(code)] * power))
        })
        .collect();
    bf16_tensor(codes.shape[0], codes.shape[1], bytes)
}

/// `dequantize_to_dtype(..., torch.bfloat16)` of `nvfp4_emulation_utils.py`:
/// two 4-bit floats per byte, the first in its low half, with an 8-bit scale
/// per 16 columns and one for the matrix.
fn decode_nvfp4(codes: &HostTensor, scales: &HostTensor, global: f32) -> HostTensor {
    let bytes = (codes.bytes.chunks_exact(NVFP4_GROUP / 2))
        .zip(&scales.bytes)
        .flat_map(|(group, &scale)| {
            let factor = e4m3(scale) * global;
            group.iter().flat_map(move |&pair| {
                let [low, high] = [pair & 15, pair >> 4].map(|code| bf16(e2m1(code) * factor));
                [low[0], low[1], high[0], high[1]]
            })
        })
        .collect();
    bf16_tensor(codes.shape[0], 2 * codes.shape[1], bytes)
}

/// The values of float16 `bytes`.
fn halves(bytes: &[u8]) -> impl Iterator<Item = f32> + '_ {
    (bytes.chunks_exact(2)).map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32())
}

/// Two 4-bit codes per byte, the first in its low half, with a scale and a
/// least value per 32 columns.
fn decode_affine(codes: &HostTensor, scales: &HostTensor, least: &HostTensor) -> HostTensor {
    let bytes = (codes.bytes.chunks_exact(INT_GROUP / 2))
        .zip(halves(&scales.bytes).zip(halves(&least.bytes)))
        .flat_map(|(group, (scale, least))| {
            group.iter().flat_map(move |&pair| {
                let [low, high] =
                    [pair & 15, pair >> 4].map(|code| bf16(f32::from(code) * scale + least));
                [low[0], low[1], high[0], high[1]]
            })
        })
        .collect();
    bf16_tensor(codes.shape[0], 2 * codes.shape[1], bytes)
}

/// INT8 with a scale per 32 columns.
fn decode_int8(codes: &HostTensor, scales: &HostTensor) -> HostTensor {
    let bytes = (codes.bytes.chunks_exact(INT_GROUP))
        .zip(halves(&scales.bytes))
        .flat_map(|(group, scale)| {
            (group.iter()).flat_map(move |&code| bf16(f32::from(code as i8) * scale))
        })
        .collect();
    bf16_tensor(codes.shape[0], codes.shape[1], bytes)
}

/// The tensors of a checkpoint's encoder for one rank.
struct Loader<'a> {
    src: Source<'a>,
}

impl Loader<'_> {
    fn plain(&self, name: &str, shape: &[i64], dtype: DType) -> Result<Tensor> {
        let host = self.src.read(name)?;
        let shape = (shape.iter())
            .map(|&n| usize_of(n, name))
            .collect::<Result<Vec<_>>>()?;
        expect_shape(name, &host, &shape)?;
        self.src.upload(&host, dtype)
    }

    fn norm(&self, layer: &str, width: i64, dtype: DType) -> Result<Affine> {
        Ok(Affine {
            weight: self.plain(&format!("{layer}.weight"), &[width], dtype)?,
            bias: self.plain(&format!("{layer}.bias"), &[width], dtype)?,
        })
    }

    /// This rank's part along `dim` of the matrix `[outputs, inputs]` of
    /// `layer`, in the format its tensors show.
    fn matrix(&self, layer: &str, shape: [i64; 2], dim: usize) -> Result<HostTensor> {
        let has = |suffix: &str| self.src.ckpt.contains(&format!("{layer}.{suffix}"));
        match () {
            () if has("weight_min") => self.affine(layer, shape, dim),
            () if has("weight_scale_inv") => self.mxfp8(layer, shape, dim),
            () if has("weight_scale_2") && dim == 0 => self.nvfp4(layer, shape),
            () if has("weight_scale") => self.int8(layer, shape, dim),
            () => Err(err(format!("{layer} is in no format of the port"))),
        }
    }

    /// The parts of a matrix with groups of [`INT_GROUP`] columns: `suffix`,
    /// type and columns per entry of each.
    fn parts<const N: usize>(
        &self,
        layer: &str,
        [outputs, inputs]: [i64; 2],
        dim: usize,
        parts: [(&str, DType, usize); N],
    ) -> Result<[HostTensor; N]> {
        let mut shape = [usize_of(outputs, layer)?, usize_of(inputs, layer)?];
        shape[dim] = self.src.tp.shard(shape[dim])?.1;
        if shape[1] % INT_GROUP != 0 {
            return Err(err(format!("{layer}: {} columns on a rank", shape[1])));
        }
        let read = |(suffix, dtype, columns): (&str, DType, usize)| {
            let name = format!("{layer}.{suffix}");
            let host = self.src.sharded(&name, dim)?;
            expect_shape(&name, &host, &[shape[0], shape[1] / columns])?;
            match host.dtype == dtype {
                true => Ok(host),
                false => Err(err(format!("{name}: {:?}, not {dtype:?}", host.dtype))),
            }
        };
        let hosts = parts.into_iter().map(read).collect::<Result<Vec<_>>>()?;
        hosts
            .try_into()
            .map_err(|_| err(format!("{layer}: a part is missing")))
    }

    /// This rank's part along `dim` of a matrix of 4-bit codes.
    fn affine(&self, layer: &str, shape: [i64; 2], dim: usize) -> Result<HostTensor> {
        let [codes, scales, least] = self.parts(
            layer,
            shape,
            dim,
            [
                ("weight_packed", DType::U8, 2),
                ("weight_scale", DType::F16, INT_GROUP),
                ("weight_min", DType::F16, INT_GROUP),
            ],
        )?;
        Ok(decode_affine(&codes, &scales, &least))
    }

    /// This rank's part along `dim` of an INT8 matrix.
    fn int8(&self, layer: &str, shape: [i64; 2], dim: usize) -> Result<HostTensor> {
        let [codes, scales] = self.parts(
            layer,
            shape,
            dim,
            [
                ("weight", DType::I8, 1),
                ("weight_scale", DType::F16, INT_GROUP),
            ],
        )?;
        Ok(decode_int8(&codes, &scales))
    }

    /// This rank's part along `dim` of an MXFP8 matrix `[outputs, inputs]`.
    fn mxfp8(&self, layer: &str, [outputs, inputs]: [i64; 2], dim: usize) -> Result<HostTensor> {
        let mut shape = [usize_of(outputs, layer)?, usize_of(inputs, layer)?];
        shape[dim] = self.src.tp.shard(shape[dim])?.1;
        if shape[1] % MXFP8_BLOCK != 0 {
            return Err(err(format!("{layer}: {} columns on a rank", shape[1])));
        }
        let name = format!("{layer}.weight");
        let codes = self.src.sharded(&name, dim)?;
        expect_shape(&name, &codes, &shape)?;
        let name = format!("{layer}.weight_scale_inv");
        let scales = self.src.sharded(&name, dim)?;
        expect_shape(&name, &scales, &[shape[0], shape[1] / MXFP8_BLOCK])?;
        if (codes.dtype, scales.dtype) != (DType::F8E4M3, DType::U8) {
            return Err(err(format!(
                "{layer}: {:?} with scales in {:?}",
                codes.dtype, scales.dtype
            )));
        }
        Ok(decode_mxfp8(&codes, &scales))
    }

    /// This rank's rows of an NVFP4 matrix `[outputs, inputs]`.
    fn nvfp4(&self, layer: &str, [outputs, inputs]: [i64; 2]) -> Result<HostTensor> {
        let rows = self.src.tp.shard(usize_of(outputs, layer)?)?.1;
        let inputs = usize_of(inputs, layer)?;
        let name = format!("{layer}.weight");
        let codes = self.src.sharded(&name, 0)?;
        expect_shape(&name, &codes, &[rows, inputs / 2])?;
        let name = format!("{layer}.weight_scale");
        let scales = self.src.sharded(&name, 0)?;
        expect_shape(&name, &scales, &[rows, inputs / NVFP4_GROUP])?;
        let name = format!("{layer}.weight_scale_2");
        let global = self.src.read(&name)?;
        if (codes.dtype, scales.dtype, global.dtype) != (DType::U8, DType::F8E4M3, DType::F32) {
            return Err(err(format!("{layer} is not in the NVFP4 format")));
        }
        let global = <[u8; 4]>::try_from(&global.bytes[..])
            .map_err(|_| err(format!("{name} is not one number")))?;
        Ok(decode_nvfp4(&codes, &scales, f32::from_le_bytes(global)))
    }

    /// `RowParallelLinear`: this rank's input columns and the whole bias.
    fn rows(&self, layer: &str, shape: [i64; 2], dtype: DType) -> Result<Affine> {
        Ok(Affine {
            weight: self.src.upload(&self.matrix(layer, shape, 1)?, dtype)?,
            bias: self.plain(&format!("{layer}.bias"), &shape[..1], dtype)?,
        })
    }

    fn block(&self, c: &MuseVisionConfig, l: usize) -> Result<MuseVisionBlockWeights> {
        let (hidden, up) = (c.hidden_size, c.intermediate_size);
        let name = |module: &str| format!("{CKPT}layers.{l}.{module}");
        let qkv = ["q_proj", "k_proj", "v_proj"].map(|part| name(&format!("attn.{part}")));
        let bias = |layer: &str| self.src.sharded(&format!("{layer}.bias"), 0);
        let last = l + 1 == c.full_attention.len();
        Ok(MuseVisionBlockWeights {
            ln_1: self.norm(&name("norm1"), hidden, PARAM_DTYPE)?,
            qkv_proj: Affine {
                weight: self.src.half(&HostTensor::cat_rows(
                    &(qkv.iter())
                        .map(|layer| self.matrix(layer, [hidden, hidden], 0))
                        .collect::<Result<Vec<_>>>()?,
                )?)?,
                bias: self.src.half(&HostTensor::cat_rows(
                    &(qkv.iter())
                        .map(|layer| bias(layer))
                        .collect::<Result<Vec<_>>>()?,
                )?)?,
            },
            o_proj: self.rows(&name("attn.proj"), [hidden, hidden], PARAM_DTYPE)?,
            ln_2: self.norm(&name("norm2"), hidden, PARAM_DTYPE)?,
            c_fc: Affine {
                weight: self
                    .src
                    .half(&self.matrix(&name("mlp.fc1"), [up, hidden], 0)?)?,
                bias: self.src.half(&bias(&name("mlp.fc1"))?)?,
            },
            c_proj: self.rows(
                &name("mlp.fc2"),
                [hidden, up],
                if last { DType::F32 } else { PARAM_DTYPE },
            )?,
        })
    }
}

impl MuseVisionWeights {
    /// Loads the encoder of rank `tp` onto `device`.
    pub fn load(
        ckpt: &Checkpoint,
        config: &MuseVisionConfig,
        tp: TpRank,
        device: Device,
    ) -> Result<Self> {
        let c = config;
        let loader = Loader {
            src: Source::new(ckpt, tp, device)?,
        };
        let half = |name: &str, shape: [i64; 2]| loader.plain(name, &shape, PARAM_DTYPE);
        let (hidden, projector) = (c.hidden_size, c.projector_hidden_size);
        Ok(Self {
            conv1_linear: half(
                &format!("{CKPT}patch_embedder.patch_embedding.weight"),
                [hidden, c.patch_bytes()],
            )?,
            positional_embedding: half(
                &format!("{CKPT}patch_embedder.position_embedding_table.weight"),
                [c.pos_emb_height * c.pos_emb_width, hidden],
            )?,
            ln_pre: loader.norm(&format!("{CKPT}ln_pre"), hidden, PARAM_DTYPE)?,
            blocks: (0..c.full_attention.len())
                .map(|l| loader.block(c, l))
                .collect::<Result<_>>()?,
            ln_post: loader.norm(&format!("{CKPT}ln_post"), hidden, DType::F32)?,
            adapter_fc: half(
                "model.vision_adapter.fc1.weight",
                [projector, c.out_hidden_size],
            )?,
            adapter_proj: half("model.vision_adapter.fc2.weight", [projector, projector])?,
            projection: half(
                "model.vision_projection.weight",
                [c.text_hidden_size, projector],
            )?,
        })
    }

    /// Every tensor under the reference's runtime name.
    pub fn named_tensors(&self) -> Vec<(String, &Tensor)> {
        let mut out: Vec<(String, &Tensor)> = [
            ("vision_encoder.conv1_linear.weight", &self.conv1_linear),
            (
                "vision_encoder.positional_embedding_vlm",
                &self.positional_embedding,
            ),
            ("vision_adapter.c_fc.weight", &self.adapter_fc),
            ("vision_adapter.c_proj.weight", &self.adapter_proj),
            ("vision_projection.weight", &self.projection),
        ]
        .map(|(name, t)| (name.to_owned(), t))
        .into();
        let mut layers = vec![
            ("ln_pre".to_owned(), &self.ln_pre),
            ("ln_post".to_owned(), &self.ln_post),
        ];
        for (l, block) in self.blocks.iter().enumerate() {
            let p = format!("transformer.{l}");
            layers.extend([
                (format!("{p}.ln_1"), &block.ln_1),
                (format!("{p}.attn.qkv_proj"), &block.qkv_proj),
                (format!("{p}.attn.o_proj"), &block.o_proj),
                (format!("{p}.ln_2"), &block.ln_2),
                (format!("{p}.mlp.c_fc"), &block.c_fc),
                (format!("{p}.mlp.c_proj"), &block.c_proj),
            ]);
        }
        for (layer, affine) in layers {
            out.push((format!("{ENCODER}.{layer}.weight"), &affine.weight));
            out.push((format!("{ENCODER}.{layer}.bias"), &affine.bias));
        }
        out
    }
}

/// Where the patches of an image go: down and across, in rows.
#[derive(Debug, Clone, Copy)]
struct Grid {
    height: i64,
    width: i64,
}

impl Grid {
    fn patches(self) -> i64 {
        self.height * self.width
    }

    /// Row and column of every patch.
    fn places(self) -> impl Iterator<Item = (i64, i64)> {
        (0..self.height).flat_map(move |row| (0..self.width).map(move |column| (row, column)))
    }

    /// `_get_sparse_permutation`: the patches window by window, and how many
    /// each window has.
    fn windows(self, height: i64, width: i64) -> (Vec<i64>, Vec<i64>) {
        let (mut order, mut lens) = (Vec::new(), Vec::new());
        for top in (0..self.height).step_by(height as usize) {
            for left in (0..self.width).step_by(width as usize) {
                let (bottom, right) = (self.height.min(top + height), self.width.min(left + width));
                order
                    .extend((top..bottom).flat_map(|row| {
                        (left..right).map(move |column| row * self.width + column)
                    }));
                lens.push((bottom - top) * (right - left));
            }
        }
        (order, lens)
    }

    /// The order in which `_pixel_shuffle_downsample` takes the patches:
    /// `side` x `side` neighbours after each other.
    fn merged(self, side: i64) -> Vec<i64> {
        self.windows(side, side).0
    }
}

/// `argsort` of a permutation.
fn inverse(order: &[i64]) -> Vec<i64> {
    let mut places = vec![0; order.len()];
    for (place, &patch) in (0..).zip(order) {
        places[patch as usize] = place;
    }
    places
}

/// The two entries next to each of `count` patches along one side of a table
/// of `size` learned positions stretched over them, with their weights: those
/// past the edge count nothing (`_get_pos_emb`, in float32 as there).
fn neighbours(count: i64, size: i64) -> Vec<[(i64, f32); 2]> {
    let stretch = (size as f64 / count as f64) as f32;
    (0..count)
        .map(|i| {
            let place = (i as f32 + 0.5) * stretch - 0.5;
            let floor = place.floor();
            let part = place - floor;
            let entry = |at: i64, weight: f32| match (0..size).contains(&at) {
                true => (at, weight),
                false => (at.clamp(0, size - 1), 0.0),
            };
            [
                entry(floor as i64, 1.0 - part),
                entry(floor as i64 + 1, part),
            ]
        })
        .collect()
}

/// What the blocks of one run have in common.
struct Run<'a> {
    rt: &'a Runtime,
    comm: &'a TpCommunicator,
    /// Patches that attend to each other: of each window and of each image.
    windows: &'a [i64],
    images: &'a [i64],
    /// float32 `[patches, head_dim / 2]`
    cos: &'a Tensor,
    sin: &'a Tensor,
}

/// The vision encoder of Muse Glimmer on one rank.
#[derive(Debug)]
pub struct MuseVisionEncoder<'w> {
    config: MuseVisionConfig,
    /// This rank's attention heads.
    heads: i64,
    /// Whether this rank adds the bias of the row-parallel layers, whose
    /// outputs are summed over the ranks.
    adds_bias: bool,
    /// Divides the pixels; on the device, as a number would become a
    /// multiplication by its inverse.
    pixel_std: Tensor,
    /// `inv_freq` of `_make_2d_rope`, float32.
    inv_freq: Tensor,
    weights: &'w MuseVisionWeights,
}

impl<'w> MuseVisionEncoder<'w> {
    pub fn new(
        config: &MuseVisionConfig,
        tp: TpRank,
        weights: &'w MuseVisionWeights,
        device: Device,
    ) -> Result<Self> {
        if weights.blocks.len() != config.full_attention.len() {
            return Err(err(format!(
                "{} blocks of weights for {}",
                weights.blocks.len(),
                config.full_attention.len()
            )));
        }
        let spatial = config.head_dim() / 2;
        let steps = ops::arange_start_step(0, spatial, 2, DType::F32, device)?;
        let powers = ops::scalar_pow(ROPE_THETA, &ops::div_scalar(&steps, spatial as f64)?)?;
        Ok(Self {
            config: config.clone(),
            heads: tp.shard(usize_of(config.num_heads, "num_heads")?)?.1 as i64,
            adds_bias: tp.rank == 0,
            pixel_std: Tensor::from_slice(&[config.pixel_std], &[1], device)?,
            // `1.0 / x` is `x.reciprocal() * 1.0` (Tensor.__rtruediv__).
            inv_freq: ops::mul_scalar(&ops::reciprocal(&powers)?, 1.0)?,
            weights,
        })
    }

    pub fn config(&self) -> &MuseVisionConfig {
        &self.config
    }

    /// Tokens an image of `grid` patches becomes.
    pub fn tokens(&self, grid: [i64; 3]) -> i64 {
        grid.iter().product::<i64>() / self.config.merge_unit()
    }

    /// `_encode_pixel_values`: one run of the encoder over all of `images`,
    /// and the embeddings `[tokens, text_hidden_size]` of each.
    pub fn embed(
        &self,
        rt: &Runtime,
        comm: &TpCommunicator,
        images: &[VisionInput<'_>],
    ) -> Result<Vec<Tensor>> {
        let (c, w) = (&self.config, self.weights);
        let features = self.encode(rt, comm, images)?;
        let up = ops::linear(&features, &w.adapter_fc)?;
        rt.observe("vision_adapter.c_fc", &[&up])?;
        let out = ops::linear(&ops::gelu(&up, "none")?, &w.adapter_proj)?;
        rt.observe("vision_adapter.c_proj", &[&out])?;
        let out = ops::gelu(&out, "none")?;
        rt.observe("vision_adapter", &[&out])?;
        let out = ops::linear(&out, &w.projection)?;
        rt.observe("vision_projection", &[&out])?;
        let out = rms_norm(&out, c.text_norm_eps)?;
        rt.observe("perception_emb_norm", &[&out])?;
        let sizes: Vec<i64> = images.iter().map(|i| self.tokens(i.grid)).collect();
        ops::split_with_sizes(&out, &sizes, 0)
    }

    /// `MuseGlimmerVisionEncoder.forward`: `[tokens, out_hidden_size]` of all
    /// images, one after the other.
    fn encode(
        &self,
        rt: &Runtime,
        comm: &TpCommunicator,
        images: &[VisionInput<'_>],
    ) -> Result<Tensor> {
        let c = &self.config;
        let places = |order: &[i64]| Tensor::from_slice(order, &[order.len() as i64], rt.device());
        let (mut windows, mut whole) = (Vec::new(), Vec::new());
        let (mut hidden, mut coses, mut sines) = (Vec::new(), Vec::new(), Vec::new());
        let mut orders = Vec::with_capacity(images.len());
        for image in images {
            let grid = self.grid(image)?;
            let patches = self.embed_patches(rt, image.pixels, grid)?;
            let (cos, sin) = self.rotary(rt, grid)?;
            let (order, lens) = grid.windows(c.pos_emb_height, c.pos_emb_width);
            let at = places(&order)?;
            hidden.push(ops::index(&patches, &[Some(&at)])?);
            coses.push(ops::index(&cos, &[Some(&at)])?);
            sines.push(ops::index(&sin, &[Some(&at)])?);
            windows.extend(lens);
            whole.push(grid.patches());
            orders.push((grid, order));
        }
        if images.is_empty() {
            return Err(err("no images"));
        }
        let joined = |parts: &[Tensor]| ops::cat(&parts.iter().collect::<Vec<_>>(), 0);
        let (cos, sin) = (joined(&coses)?, joined(&sines)?);
        let mut x = joined(&hidden)?;
        drop((hidden, coses, sines));
        let run = Run {
            rt,
            comm,
            windows: &windows,
            images: &whole,
            cos: &cos,
            sin: &sin,
        };
        for l in 0..self.weights.blocks.len() {
            x = self.block(&run, l, &x)?;
        }
        let mut start = 0;
        let features = (orders.iter())
            .map(|(grid, order)| {
                let item = ops::narrow(&x, 0, start, grid.patches())?;
                start += grid.patches();
                let item = ops::index(&item, &[Some(&places(&inverse(order))?)])?;
                let w = &self.weights.ln_post;
                let item = ops::layer_norm(&item, &w.weight, &w.bias, LAYER_NORM_EPS)?;
                self.observe(rt, "ln_post", &item)?;
                let item = ops::to_dtype(&item, PARAM_DTYPE)?;
                // `_pixel_shuffle_downsample`
                let item = ops::index(&item, &[Some(&places(&grid.merged(c.merge_size))?)])?;
                let tokens = grid.patches() / c.merge_unit();
                let item = ops::view(&item, &[tokens, c.merge_unit(), c.hidden_size])?;
                let item = ops::contiguous(&ops::permute(&item, &[0, 2, 1])?)?;
                ops::view(&item, &[tokens, c.out_hidden_size])
            })
            .collect::<Result<Vec<_>>>()?;
        let out = joined(&features)?;
        rt.observe(ENCODER, &[&out])?;
        Ok(out)
    }

    /// The patches of `image`, checked against its pixels.
    fn grid(&self, image: &VisionInput<'_>) -> Result<Grid> {
        let c = &self.config;
        let [t, height, width] = image.grid;
        let whole = |n: i64| n > 0 && n % c.merge_size == 0;
        if t != 1 || !whole(height) || !whole(width) {
            return Err(err(format!("an image of {t}x{height}x{width} patches")));
        }
        let grid = Grid { height, width };
        if image.pixels.len() as i64 != grid.patches() * c.patch_bytes() {
            return Err(err(format!(
                "{} bytes for {height}x{width} patches of {} bytes",
                image.pixels.len(),
                c.patch_bytes()
            )));
        }
        Ok(grid)
    }

    /// Reports the output of the module `name` of the encoder.
    fn observe(&self, rt: &Runtime, name: &str, out: &Tensor) -> Result<()> {
        match rt.observing() {
            true => rt.observe(&format!("{ENCODER}.{name}"), &[out]),
            false => Ok(()),
        }
    }

    /// The pixels as the model gets them from the image processor, which
    /// normalizes in float32: `(bytes - mean) / std` in float16.
    pub fn normalize(&self, bytes: &Tensor) -> Result<Tensor> {
        let wide = ops::to_dtype(bytes, DType::F32)?;
        let shifted = ops::add_scalar(&wide, -f64::from(self.config.pixel_mean))?;
        ops::to_dtype(&ops::div(&shifted, &self.pixel_std)?, PARAM_DTYPE)
    }

    /// The first layer over an image's patches `[patches, hidden_size]` with
    /// their positions, normalized.
    fn embed_patches(&self, rt: &Runtime, pixels: &[u8], grid: Grid) -> Result<Tensor> {
        let (c, w) = (&self.config, self.weights);
        // The leading 1 is the reference's `patches.unsqueeze(0)`.
        let shape = [1, grid.patches(), c.patch_bytes()];
        let pixels = self.normalize(&Tensor::from_slice(pixels, &shape, rt.device())?)?;
        let x = ops::linear(&pixels, &w.conv1_linear)?;
        self.observe(rt, "conv1_linear", &x)?;
        let positions = ops::unsqueeze(&self.positions(rt, grid)?, 0)?;
        let x = ops::add(&x, &ops::to_dtype(&positions, PARAM_DTYPE)?)?;
        let x = ops::view(&x, &[-1, c.hidden_size])?;
        let x = ops::layer_norm(&x, &w.ln_pre.weight, &w.ln_pre.bias, LAYER_NORM_EPS)?;
        self.observe(rt, "ln_pre", &x)?;
        Ok(x)
    }

    /// `_get_pos_emb`: the learned positions stretched over the image, in
    /// float32 `[patches, hidden_size]`.
    fn positions(&self, rt: &Runtime, grid: Grid) -> Result<Tensor> {
        let c = &self.config;
        let rows = neighbours(grid.height, c.pos_emb_height);
        let columns = neighbours(grid.width, c.pos_emb_width);
        let corners = [(0, 0), (0, 1), (1, 0), (1, 1)];
        let (indices, weights): (Vec<i64>, Vec<f32>) = (corners.iter())
            .flat_map(|&(down, across)| {
                let (rows, columns) = (&rows, &columns);
                grid.places().map(move |(row, column)| {
                    let (y, down) = rows[row as usize][down];
                    let (x, across) = columns[column as usize][across];
                    (y * c.pos_emb_width + x, down * across)
                })
            })
            .unzip();
        let indices = Tensor::from_slice(&indices, &[4, grid.patches()], rt.device())?;
        let weights = Tensor::from_slice(&weights, &[4, grid.patches(), 1], rt.device())?;
        let entries = ops::index(&self.weights.positional_embedding, &[Some(&indices)])?;
        ops::sum(&ops::mul(&entries, &weights)?, 0)
    }

    /// `_make_2d_rope`: cosine and sine of every patch's column and row,
    /// counted from 1.
    fn rotary(&self, rt: &Runtime, grid: Grid) -> Result<(Tensor, Tensor)> {
        let (rows, columns): (Vec<f32>, Vec<f32>) = (grid.places())
            .map(|(row, column)| ((row + 1) as f32, (column + 1) as f32))
            .unzip();
        let outer = |places: &[f32]| {
            let places = Tensor::from_slice(places, &[grid.patches(), 1], rt.device())?;
            ops::mul(&places, &self.inv_freq)
        };
        let angles = ops::cat(&[&outer(&columns)?, &outer(&rows)?], -1)?;
        Ok((ops::cos(&angles)?, ops::sin(&angles)?))
    }

    /// `MuseGlimmerVisionBlock` over `x` `[patches, hidden_size]`. Every
    /// intermediate goes as soon as nothing needs it: the encoder over the
    /// largest image is what a step needs most memory for, and the KV cache
    /// gets only what that leaves.
    fn block(&self, run: &Run<'_>, l: usize, x: &Tensor) -> Result<Tensor> {
        let (rt, w) = (run.rt, &self.weights.blocks[l]);
        let name = |module: &str| format!("transformer.{l}{module}");
        let normed = ops::layer_norm(x, &w.ln_1.weight, &w.ln_1.bias, LAYER_NORM_EPS)?;
        self.observe(rt, &name(".ln_1"), &normed)?;
        let attn = self.attention(run, l, &normed)?;
        drop(normed);
        let x = ops::add(x, &attn)?;
        drop(attn);

        let normed = ops::layer_norm(&x, &w.ln_2.weight, &w.ln_2.bias, LAYER_NORM_EPS)?;
        self.observe(rt, &name(".ln_2"), &normed)?;
        let mut up = ops::linear_bias(&normed, &w.c_fc.weight, &w.c_fc.bias)?;
        drop(normed);
        self.observe(rt, &name(".mlp.c_fc"), &up)?;
        up = ops::gelu(&up, "none")?;
        up = ops::to_dtype(&up, w.c_proj.weight.dtype()?)?;
        let mlp = row_parallel(run.comm, &up, &w.c_proj, self.adds_bias)?;
        drop(up);
        self.observe(rt, &name(".mlp.c_proj"), &mlp)?;
        self.observe(rt, &name(".mlp"), &mlp)?;
        // float32 behind the last block, whose MLP is
        let out = ops::add(&x, &mlp)?;
        if rt.observing() {
            // the blocks of the reference keep a leading dimension
            self.observe(rt, &name(""), &ops::unsqueeze(&out, 0)?)?;
        }
        Ok(out)
    }

    /// `MuseGlimmerVisionAttention`, whose rotary embedding is in float32.
    fn attention(&self, run: &Run<'_>, l: usize, x: &Tensor) -> Result<Tensor> {
        let (rt, w) = (run.rt, &self.weights.blocks[l]);
        let name = |module: &str| format!("transformer.{l}.attn{module}");
        let (heads, dim) = (self.heads, self.config.head_dim());
        let patches = x.sizes()?[0];
        let qkv = ops::linear_bias(x, &w.qkv_proj.weight, &w.qkv_proj.bias)?;
        self.observe(rt, &name(".qkv_proj"), &qkv)?;
        let qkv = ops::view(&qkv, &[patches, 3, heads, dim])?;
        let part = |i: i64| ops::select(&qkv, 1, i);
        let mut rotated = ops::contiguous(&ops::stack(&[&part(0)?, &part(1)?], 0)?)?;
        rotated = ops::to_dtype(&rotated, DType::F32)?;
        rotated = apply_rotary(rt, &rotated, run.cos, run.sin)?;
        rotated = ops::to_dtype(&rotated, PARAM_DTYPE)?;
        self.observe(rt, &name(".apply_rotary_emb"), &rotated)?;
        let batch = |t: Tensor| ops::unsqueeze(&t, 0);
        let q = batch(ops::select(&rotated, 0, 0)?)?;
        let k = batch(ops::select(&rotated, 0, 1)?)?;
        let lens = match self.config.full_attention[l] {
            true => run.images,
            false => run.windows,
        };
        let context = attend([&q, &k, &batch(part(2)?)?], lens, dim)?;
        self.observe(rt, &name(".attn"), &context)?;
        let context = ops::reshape(&context, &[patches, heads * dim])?;
        let out = row_parallel(run.comm, &context, &w.o_proj, self.adds_bias)?;
        self.observe(rt, &name(".o_proj"), &out)?;
        self.observe(rt, &name(""), &out)?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Width and epsilon of the text model.
    const TEXT: (i64, f64) = (6656, 1e-5);

    fn configs() -> (serde_json::Value, serde_json::Value) {
        let layers: Vec<&str> = (0..50)
            .map(|l| match l % 4 == 3 || l == 49 {
                true => "full_attention",
                false => "window_attention",
            })
            .collect();
        (
            serde_json::json!({
                "out_hidden_size": 6144, "projector_hidden_size": 4096,
                "projector_hidden_act": "gelu",
                "vision_config": {
                    "hidden_act": "gelu", "hidden_size": 1536, "intermediate_size": 8960,
                    "layer_types": layers, "merge_size": 2, "num_attention_heads": 16,
                    "num_hidden_layers": 50, "patch_size": 14, "patch_temporal": 2,
                    "pos_emb_height": 32, "pos_emb_width": 32,
                }
            }),
            serde_json::json!({"image_processor": {
                "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
                "rescale_factor": 0.003_921_568_627_450_98,
            }}),
        )
    }

    #[test]
    fn reads_the_configuration_of_the_route() {
        let (config, processor) = configs();
        let c = MuseVisionConfig::from_json(&config, &processor, TEXT).unwrap();
        assert_eq!(
            (c.head_dim(), c.patch_bytes(), c.merge_unit()),
            (96, 1176, 4)
        );
        assert_eq!((c.pixel_mean, c.pixel_std), (127.5, 127.5));
        let full: Vec<usize> = (0..50).filter(|&l| c.full_attention[l]).collect();
        assert_eq!(full, [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 49]);
    }

    #[test]
    fn refuses_what_the_route_does_not_have() {
        let (config, processor) = configs();
        let refused = |config: &serde_json::Value, processor: &serde_json::Value| {
            MuseVisionConfig::from_json(config, processor, TEXT).unwrap_err();
        };
        for (key, value) in [
            ("hidden_act", serde_json::json!("silu")),
            ("num_hidden_layers", serde_json::json!(49)),
            ("num_attention_heads", serde_json::json!(7)),
            ("merge_size", serde_json::json!(4)),
        ] {
            let mut config = config.clone();
            config["vision_config"][key] = value;
            refused(&config, &processor);
        }
        let mut processor = processor.clone();
        processor["image_processor"]["image_mean"] = serde_json::json!([0.5, 0.4, 0.5]);
        refused(&config, &processor);
    }

    #[test]
    fn windows_and_tokens_cover_each_patch_once() {
        let grid = Grid {
            height: 4,
            width: 6,
        };
        let (order, lens) = grid.windows(3, 4);
        assert_eq!(lens, [12, 6, 4, 2]);
        assert_eq!(order[..12], [0, 1, 2, 3, 6, 7, 8, 9, 12, 13, 14, 15]);
        assert_eq!(order[12..18], [4, 5, 10, 11, 16, 17]);
        assert_eq!(order[18..], [18, 19, 20, 21, 22, 23]);
        let back = inverse(&order);
        assert!((0..24).all(|patch: i64| back[order[patch as usize] as usize] == patch));
        assert_eq!(grid.merged(2)[..8], [0, 1, 6, 7, 2, 3, 8, 9]);
    }

    #[test]
    fn positions_past_the_edge_count_nothing() {
        // As many patches as positions: each has its own.
        for (i, [low, high]) in (0..).zip(neighbours(32, 32)) {
            assert_eq!((low, high.1), ((i, 1.0), 0.0));
        }
        // Twice as many: the outer ones lie half outside.
        let double = neighbours(64, 32);
        assert_eq!(double[0], [(0, 0.0), (0, 0.75)]);
        assert_eq!(double[1], [(0, 0.75), (1, 0.25)]);
        assert_eq!(double[63], [(31, 0.75), (31, 0.0)]);
        // Half as many: between two each.
        assert_eq!(neighbours(16, 32)[0], [(0, 0.5), (1, 0.5)]);
    }

    #[test]
    fn decodes_both_weight_formats() {
        assert_eq!(
            [0x00, 0x01, 0x38, 0x3c, 0x7e, 0xc0].map(e4m3),
            [0.0, 1.0 / 512.0, 1.0, 1.5, 448.0, -2.0]
        );
        assert!(e4m3(0x7f).is_nan() && e4m3(0xff).is_nan());
        assert_eq!([1, 7, 9, 15].map(e2m1), [0.5, 6.0, -0.5, -6.0]);
        // Ties go to the even neighbour.
        let half_up = f32::from_bits(0x3f80_8000);
        assert_eq!(bf16(half_up), 0x3f80u16.to_le_bytes());
        assert_eq!(bf16(f32::from_bits(0x3f81_8000)), 0x3f82u16.to_le_bytes());

        let host = |dtype, shape: [usize; 2], bytes: Vec<u8>| HostTensor {
            dtype,
            shape: shape.into(),
            bytes,
        };
        let mut codes = vec![0x38; 64];
        codes[33] = 0xc0;
        let out = decode_mxfp8(
            &host(DType::F8E4M3, [1, 64], codes),
            &host(DType::U8, [1, 2], vec![127, 126]),
        );
        let value = |t: &HostTensor, i: usize| {
            f32::from_bits(
                u32::from(u16::from_le_bytes([t.bytes[2 * i], t.bytes[2 * i + 1]])) << 16,
            )
        };
        assert_eq!((out.dtype, &out.shape[..]), (DType::BF16, &[1, 64][..]));
        assert_eq!([0, 32, 33].map(|i| value(&out, i)), [1.0, 0.5, -1.0]);

        let out = decode_nvfp4(
            &host(DType::U8, [1, 16], [vec![0x92; 8], vec![0x07; 8]].concat()),
            &host(DType::F8E4M3, [1, 2], vec![0x38, 0x40]),
            0.25,
        );
        assert_eq!(out.shape, [1, 32]);
        assert_eq!(
            [0, 1, 16, 17].map(|i| value(&out, i)),
            [0.25, -0.125, 3.0, 0.0]
        );
    }
}
