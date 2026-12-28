// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The vision tower on one tensor-parallel rank: `Qwen3_VisionTransformer`
//! of `vllm/model_executor/models/qwen3_vl.py` with the attention of
//! `qwen2_5_vl.py`, from the 8-bit patches of a step's images to their
//! embeddings, one row per merged token.
//!
//! The input normalization, the position embeddings and the rotary embedding
//! run the reference's Triton kernels; everything else runs libtorch with the
//! same calls on tensors of the same shapes. The attention goes through
//! `scaled_dot_product_attention` (vLLM's `TORCH_SDPA`, its choice on SM75),
//! one image at a time.
//!
//! The checkpoints of the routes have no deepstack layers
//! (`deepstack_visual_indexes` is empty), so the port refuses a configuration
//! with some.

use std::path::Path;

use serde_json::Value;
use vllm_loader::{Checkpoint, HostTensor};
use vllm_sys::dist::TpCommunicator;
use vllm_sys::triton::TritonArg;
use vllm_sys::{Device, Error, Result, Tensor};

use crate::ops;
use crate::runtime::{cdiv, grid_dim, next_power_of_2, Runtime};
use crate::weights::{rotary_cos_sin_cache, Source, TpRank, PARAM_DTYPE};

/// Module path of the tower in the reference.
pub const VISUAL: &str = "visual";
/// Checkpoint prefix of its weights.
const CKPT: &str = "model.visual.";

const INPUT_NORM: &str =
    "vllm.model_executor.layers.fusion.mm_input_norm._fused_mm_input_norm_kernel";
const POS_EMBED: &str = "vllm.model_executor.models.qwen3_vl._bilinear_pos_embed_kernel";
const ROTARY: &str = "vllm.vllm_flash_attn.ops.triton.rotary.rotary_kernel";

/// `BLOCK_SIZE` of `fused_mm_input_norm_triton`.
const NORM_BLOCK: i64 = 1024;
/// `max_position` and `rope_theta` of the tower's `get_rope` call.
const ROPE_POSITIONS: i64 = 8192;
const ROPE_THETA: f64 = 10000.0;
/// `BLOCK_K` and `BLOCK_M` of `apply_rotary` for a rotary dimension from 65
/// to 128.
pub(crate) const ROTARY_BLOCK_K: i64 = 128;
const ROTARY_BLOCK_M: i64 = 8;

fn err(msg: impl Into<String>) -> Error {
    Error::new(format!("vision tower: {}", msg.into()))
}

/// `vision_config` of the checkpoint and the values of its image processor
/// the tower normalizes the pixels with.
#[derive(Debug, Clone, PartialEq)]
pub struct VisionConfig {
    pub depth: usize,
    pub hidden_size: i64,
    pub intermediate_size: i64,
    pub num_heads: i64,
    pub in_channels: i64,
    pub patch_size: i64,
    pub temporal_patch_size: i64,
    pub spatial_merge_size: i64,
    pub num_position_embeddings: i64,
    pub out_hidden_size: i64,
    /// `rms_norm_eps` of the text configuration: the reference builds every
    /// layer norm of the tower with it.
    pub norm_eps: f64,
    pub image_mean: Vec<f64>,
    pub image_std: Vec<f64>,
    pub rescale_factor: f64,
}

fn read_json(path: &Path) -> Result<Value> {
    let text =
        std::fs::read_to_string(path).map_err(|e| err(format!("{}: {e}", path.display())))?;
    serde_json::from_str(&text).map_err(|e| err(format!("{}: {e}", path.display())))
}

/// `get_processor_config`: the first of the checkpoint's files that names a
/// processor.
fn processor_config(dir: &Path) -> Result<Value> {
    for name in [
        "processor_config.json",
        "preprocessor_config.json",
        "tokenizer_config.json",
    ] {
        let path = dir.join(name);
        if path.is_file() {
            let config = read_json(&path)?;
            if config.get("processor_class").is_some() {
                return Ok(config);
            }
        }
    }
    Err(err(format!("{} names no processor", dir.display())))
}

impl VisionConfig {
    /// Reads `config.json` and the processor's configuration. `norm_eps` is
    /// the text configuration's `rms_norm_eps`.
    pub fn from_checkpoint(dir: &Path, norm_eps: f64) -> Result<Self> {
        let config = read_json(&dir.join("config.json"))?;
        let vision = config
            .get("vision_config")
            .ok_or_else(|| err(format!("{} has no vision_config", dir.display())))?;
        let mut processor = processor_config(dir)?;
        if ![
            "do_normalize",
            "do_rescale",
            "image_mean",
            "image_std",
            "image_processor",
        ]
        .iter()
        .any(|key| processor.get(key).is_some())
        {
            // hf_image_processor_config
            processor = read_json(&dir.join("preprocessor_config.json"))?;
        }
        Self::from_json(vision, &processor, norm_eps)
    }

    /// The configuration from the objects `vision_config` and the image
    /// processor's.
    pub fn from_json(vision: &Value, processor: &Value, norm_eps: f64) -> Result<Self> {
        let int = |key: &str| {
            vision
                .get(key)
                .and_then(Value::as_i64)
                .filter(|&v| v > 0)
                .ok_or_else(|| err(format!("vision_config.{key} is not a positive integer")))
        };
        if vision
            .get("deepstack_visual_indexes")
            .is_some_and(|v| v.as_array().map_or(true, |a| !a.is_empty()))
        {
            return Err(err("deepstack layers are not part of the routes"));
        }
        let act = vision.get("hidden_act").and_then(Value::as_str);
        if act != Some("gelu_pytorch_tanh") {
            return Err(err(format!("hidden_act {act:?} is not part of the routes")));
        }
        let processor = processor.get("image_processor").unwrap_or(processor);
        let processor = processor.get("media_proc_cfg").unwrap_or(processor);
        let floats = |key: &str| -> Result<Vec<f64>> {
            processor
                .get(key)
                .and_then(Value::as_array)
                .and_then(|a| a.iter().map(Value::as_f64).collect::<Option<Vec<_>>>())
                .ok_or_else(|| err(format!("the image processor has no {key}")))
        };
        for key in ["do_normalize", "do_rescale"] {
            if processor.get(key).is_some_and(|v| v != &Value::Bool(true)) {
                return Err(err(format!(
                    "{key} is off, which is not part of the routes"
                )));
            }
        }
        let config = Self {
            depth: usize::try_from(int("depth")?).map_err(|_| err("depth"))?,
            hidden_size: int("hidden_size")?,
            intermediate_size: int("intermediate_size")?,
            num_heads: int("num_heads")?,
            in_channels: int("in_channels")?,
            patch_size: int("patch_size")?,
            temporal_patch_size: int("temporal_patch_size")?,
            spatial_merge_size: int("spatial_merge_size")?,
            num_position_embeddings: int("num_position_embeddings")?,
            out_hidden_size: int("out_hidden_size")?,
            norm_eps,
            image_mean: floats("image_mean")?,
            image_std: floats("image_std")?,
            rescale_factor: match processor.get("rescale_factor") {
                None => 1.0 / 255.0,
                Some(v) => v
                    .as_f64()
                    .ok_or_else(|| err("rescale_factor is not a number"))?,
            },
        };
        let channels = usize::try_from(config.in_channels).map_err(|_| err("in_channels"))?;
        if config.image_mean.len() != channels || config.image_std.len() != channels {
            return Err(err(format!(
                "image_mean and image_std need {channels} values"
            )));
        }
        if config.hidden_size % config.num_heads != 0 || config.head_dim() % 4 != 0 {
            return Err(err(format!(
                "{} channels for {} heads",
                config.hidden_size, config.num_heads
            )));
        }
        if !(65..=ROTARY_BLOCK_K).contains(&config.head_dim()) {
            return Err(err(format!(
                "heads of {} channels are not part of the routes",
                config.head_dim()
            )));
        }
        if config.grid_side().pow(2) != config.num_position_embeddings {
            return Err(err(format!(
                "{} position embeddings are no square",
                config.num_position_embeddings
            )));
        }
        Ok(config)
    }

    pub fn head_dim(&self) -> i64 {
        self.hidden_size / self.num_heads
    }

    /// `num_grid_per_side`.
    fn grid_side(&self) -> i64 {
        (self.num_position_embeddings as f64).sqrt() as i64
    }

    /// Bytes of one patch: every channel, frame, row and column.
    pub fn patch_bytes(&self) -> i64 {
        self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size
    }

    /// Patches of one merged token.
    pub fn merge_unit(&self) -> i64 {
        self.spatial_merge_size * self.spatial_merge_size
    }

    /// Channels of the merger: a merged token's patches.
    fn merged_size(&self) -> i64 {
        self.hidden_size * self.merge_unit()
    }
}

/// `weight` and `bias` of a layer.
#[derive(Debug)]
pub struct Affine {
    pub weight: Tensor,
    pub bias: Tensor,
}

/// `Qwen3_VisionBlock`.
#[derive(Debug)]
pub struct VisionBlockWeights {
    pub norm1: Affine,
    /// This rank's heads: query rows, then key rows, then value rows.
    pub qkv: Affine,
    /// This rank's input columns; the bias is whole on every rank.
    pub proj: Affine,
    pub norm2: Affine,
    pub fc1: Affine,
    pub fc2: Affine,
}

/// The tower on one rank.
#[derive(Debug)]
pub struct VisionWeights {
    /// `input_norm`, float32.
    pub input_norm: Affine,
    pub patch_embed: Affine,
    pub pos_embed: Tensor,
    pub blocks: Vec<VisionBlockWeights>,
    pub merger_norm: Affine,
    pub merger_fc1: Affine,
    pub merger_fc2: Affine,
    /// `rotary_pos_emb.cos_sin_cache`.
    pub rotary_cos_sin: Tensor,
}

/// The buffers of `FusedMMInputNorm`: `weight = rescale_factor / std` and
/// `bias = -mean / std` in float32, which Python computes on the host.
fn input_norm(config: &VisionConfig, device: Device) -> Result<Affine> {
    let weight: Vec<f32> = config
        .image_std
        .iter()
        // `x / tensor` is `tensor.reciprocal() * x` (Tensor.__rtruediv__).
        .map(|&std| (1.0 / std as f32) * config.rescale_factor as f32)
        .collect();
    let bias: Vec<f32> = config
        .image_mean
        .iter()
        .zip(&config.image_std)
        .map(|(&mean, &std)| -(mean as f32) / std as f32)
        .collect();
    let shape = [config.in_channels];
    Ok(Affine {
        weight: Tensor::from_slice(&weight, &shape, device)?,
        bias: Tensor::from_slice(&bias, &shape, device)?,
    })
}

/// The tensors of a checkpoint's tower for one rank.
struct Loader<'a> {
    src: Source<'a>,
}

impl Loader<'_> {
    fn checked(&self, name: &str, shape: &[i64]) -> Result<()> {
        let (_, info) = self.src.ckpt.info(name)?;
        if info
            .shape
            .iter()
            .map(|&d| i64::try_from(d))
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_or(true, |s| s != shape)
        {
            return Err(err(format!(
                "{name}: shape {:?}, expected {shape:?}",
                info.shape
            )));
        }
        Ok(())
    }

    fn whole(&self, name: &str, shape: &[i64]) -> Result<Tensor> {
        self.checked(name, shape)?;
        self.src.half(&self.src.ckpt.read(name)?)
    }

    /// A layer without tensor parallelism: norms and the patch embedding.
    fn replicated(&self, layer: &str, weight: &[i64]) -> Result<Affine> {
        Ok(Affine {
            weight: self.whole(&format!("{CKPT}{layer}.weight"), weight)?,
            bias: self.whole(&format!("{CKPT}{layer}.bias"), &weight[..1])?,
        })
    }

    /// `parts` equal groups of output rows, of each of which the rank takes
    /// its share: `ColumnParallelLinear`, and with three groups
    /// `QKVParallelLinear`.
    fn columns(&self, layer: &str, outputs: i64, inputs: i64, parts: usize) -> Result<Affine> {
        let read = |name: String, shape: &[i64]| -> Result<Tensor> {
            self.checked(&name, shape)?;
            let rows = usize::try_from(outputs).map_err(|_| err("rows"))?;
            if rows % parts != 0 {
                return Err(err(format!("{name}: {rows} rows in {parts} groups")));
            }
            let (start, len) = self.src.tp.shard(rows / parts)?;
            let mut host: Option<HostTensor> = None;
            for part in 0..parts {
                let first = part * (rows / parts) + start;
                let shard = self.src.ckpt.read_narrow(&name, 0, first, len)?;
                match &mut host {
                    None => host = Some(shard),
                    Some(host) => {
                        host.bytes.extend_from_slice(&shard.bytes);
                        host.shape[0] += len;
                    }
                }
            }
            self.src.half(&host.ok_or_else(|| err("no rows"))?)
        };
        Ok(Affine {
            weight: read(format!("{CKPT}{layer}.weight"), &[outputs, inputs])?,
            bias: read(format!("{CKPT}{layer}.bias"), &[outputs])?,
        })
    }

    /// `RowParallelLinear`: the rank's input columns and the whole bias.
    fn rows(&self, layer: &str, outputs: i64, inputs: i64) -> Result<Affine> {
        let name = format!("{CKPT}{layer}.weight");
        self.checked(&name, &[outputs, inputs])?;
        Ok(Affine {
            weight: self.src.half(&self.src.sharded(&name, 1)?)?,
            bias: self.whole(&format!("{CKPT}{layer}.bias"), &[outputs])?,
        })
    }
}

impl VisionWeights {
    /// Loads the tower of rank `tp` onto `device`.
    pub fn load(
        ckpt: &Checkpoint,
        config: &VisionConfig,
        tp: TpRank,
        device: Device,
    ) -> Result<Self> {
        let c = config;
        let loader = Loader {
            src: Source::new(ckpt, tp, device)?,
        };
        let (hidden, merged) = (c.hidden_size, c.merged_size());
        let blocks = (0..c.depth)
            .map(|l| {
                let p = format!("blocks.{l}");
                Ok(VisionBlockWeights {
                    norm1: loader.replicated(&format!("{p}.norm1"), &[hidden])?,
                    qkv: loader.columns(&format!("{p}.attn.qkv"), 3 * hidden, hidden, 3)?,
                    proj: loader.rows(&format!("{p}.attn.proj"), hidden, hidden)?,
                    norm2: loader.replicated(&format!("{p}.norm2"), &[hidden])?,
                    fc1: loader.columns(
                        &format!("{p}.mlp.linear_fc1"),
                        c.intermediate_size,
                        hidden,
                        1,
                    )?,
                    fc2: loader.rows(
                        &format!("{p}.mlp.linear_fc2"),
                        hidden,
                        c.intermediate_size,
                    )?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            input_norm: input_norm(c, device)?,
            patch_embed: loader.replicated(
                "patch_embed.proj",
                &[
                    hidden,
                    c.in_channels,
                    c.temporal_patch_size,
                    c.patch_size,
                    c.patch_size,
                ],
            )?,
            pos_embed: loader.whole(
                &format!("{CKPT}pos_embed.weight"),
                &[c.num_position_embeddings, hidden],
            )?,
            blocks,
            merger_norm: loader.replicated("merger.norm", &[hidden])?,
            merger_fc1: loader.columns("merger.linear_fc1", merged, merged, 1)?,
            merger_fc2: loader.rows("merger.linear_fc2", c.out_hidden_size, merged)?,
            // get_rope(head_size, partial_rotary_factor=0.5)
            rotary_cos_sin: rotary_cos_sin_cache(
                c.head_dim() / 2,
                ROPE_THETA,
                ROPE_POSITIONS,
                device,
            )?,
        })
    }

    /// Every tensor under the reference's runtime name.
    pub fn named_tensors(&self) -> Vec<(String, &Tensor)> {
        let mut out = vec![
            (format!("{VISUAL}.pos_embed.weight"), &self.pos_embed),
            (
                format!("{VISUAL}.rotary_pos_emb.cos_sin_cache"),
                &self.rotary_cos_sin,
            ),
        ];
        let mut layers: Vec<(String, &Affine)> = vec![
            ("input_norm".to_owned(), &self.input_norm),
            ("patch_embed.proj".to_owned(), &self.patch_embed),
            ("merger.norm".to_owned(), &self.merger_norm),
            ("merger.linear_fc1".to_owned(), &self.merger_fc1),
            ("merger.linear_fc2".to_owned(), &self.merger_fc2),
        ];
        for (l, block) in self.blocks.iter().enumerate() {
            let p = format!("blocks.{l}");
            layers.extend([
                (format!("{p}.norm1"), &block.norm1),
                (format!("{p}.attn.qkv"), &block.qkv),
                (format!("{p}.attn.proj"), &block.proj),
                (format!("{p}.norm2"), &block.norm2),
                (format!("{p}.mlp.linear_fc1"), &block.fc1),
                (format!("{p}.mlp.linear_fc2"), &block.fc2),
            ]);
        }
        for (layer, affine) in layers {
            out.push((format!("{VISUAL}.{layer}.weight"), &affine.weight));
            out.push((format!("{VISUAL}.{layer}.bias"), &affine.bias));
        }
        out
    }
}

/// One image of a step.
#[derive(Debug, Clone, Copy)]
pub struct VisionInput<'a> {
    /// Its patches in time, down and across (`image_grid_thw`); one in time.
    pub grid: [i64; 3],
    /// Its patches, each with [`VisionConfig::patch_bytes`] 8-bit values.
    pub pixels: &'a [u8],
}

/// What the blocks of one run have in common.
struct Run<'a> {
    rt: &'a Runtime,
    comm: &'a TpCommunicator,
    /// Patches of each image.
    lens: &'a [i64],
    /// `[patches, head_dim / 2]`
    cos: &'a Tensor,
    sin: &'a Tensor,
}

/// `Qwen3_VisionTransformer` on one rank.
#[derive(Debug)]
pub struct VisionTower<'w> {
    config: VisionConfig,
    /// This rank's attention heads.
    heads: i64,
    /// Whether this rank adds the bias of the row-parallel layers, whose
    /// outputs are summed over the ranks.
    adds_bias: bool,
    weights: &'w VisionWeights,
}

impl<'w> VisionTower<'w> {
    pub fn new(config: &VisionConfig, tp: TpRank, weights: &'w VisionWeights) -> Result<Self> {
        let heads = usize::try_from(config.num_heads).map_err(|_| err("num_heads"))?;
        if weights.blocks.len() != config.depth {
            return Err(err(format!(
                "{} blocks of weights for a depth of {}",
                weights.blocks.len(),
                config.depth
            )));
        }
        Ok(Self {
            config: config.clone(),
            heads: tp.shard(heads)?.1 as i64,
            adds_bias: tp.rank == 0,
            weights,
        })
    }

    pub fn config(&self) -> &VisionConfig {
        &self.config
    }

    /// Tokens an image of `grid` patches becomes.
    pub fn tokens(&self, grid: [i64; 3]) -> i64 {
        grid.iter().product::<i64>() / self.config.merge_unit()
    }

    /// `embed_multimodal` for images: one run of the tower over all of
    /// `images`, and the embeddings `[tokens, out_hidden_size]` of each.
    pub fn embed(
        &self,
        rt: &Runtime,
        comm: &TpCommunicator,
        images: &[VisionInput<'_>],
    ) -> Result<Vec<Tensor>> {
        let embeds = self.forward(rt, comm, images)?;
        let sizes: Vec<i64> = images.iter().map(|i| self.tokens(i.grid)).collect();
        ops::split_with_sizes(&embeds, &sizes, 0)
    }

    /// `Qwen3_VisionTransformer.forward`: the embeddings of all images, one
    /// after the other.
    pub fn forward(
        &self,
        rt: &Runtime,
        comm: &TpCommunicator,
        images: &[VisionInput<'_>],
    ) -> Result<Tensor> {
        let c = &self.config;
        let mut lens = Vec::with_capacity(images.len());
        for image in images {
            let [t, h, w] = image.grid;
            let merge = c.spatial_merge_size;
            if t != 1 || h <= 0 || w <= 0 || h % merge != 0 || w % merge != 0 {
                return Err(err(format!("an image of {t}x{h}x{w} patches")));
            }
            if h > ROPE_POSITIONS || w > ROPE_POSITIONS {
                return Err(err(format!(
                    "{h}x{w} patches are past the {ROPE_POSITIONS} rotary positions"
                )));
            }
            if image.pixels.len() as i64 != h * w * c.patch_bytes() {
                return Err(err(format!(
                    "{} bytes for {h}x{w} patches of {} bytes",
                    image.pixels.len(),
                    c.patch_bytes()
                )));
            }
            lens.push(h * w);
        }
        if images.is_empty() {
            return Err(err("no images"));
        }
        let patches: i64 = lens.iter().sum();
        let pixels = match images {
            [one] => Tensor::from_slice(one.pixels, &[patches, c.patch_bytes()], rt.device())?,
            _ => Tensor::from_slice(
                &images.iter().map(|i| i.pixels).collect::<Vec<_>>().concat(),
                &[patches, c.patch_bytes()],
                rt.device(),
            )?,
        };
        let hidden = self.normalize(rt, &pixels)?;
        let hidden = self.patch_embed(rt, &hidden)?;
        let positions = self.position_embeddings(rt, images)?;
        let (cos, sin) = self.rotary(rt, images)?;
        let hidden = ops::add(&hidden, &positions)?;
        let mut hidden = ops::unsqueeze(&hidden, 1)?;
        let run = Run {
            rt,
            comm,
            lens: &lens,
            cos: &cos,
            sin: &sin,
        };
        for (l, block) in self.weights.blocks.iter().enumerate() {
            hidden = self.block(&run, l, block, &hidden)?;
        }
        let out = self.merge(rt, comm, &hidden)?;
        self.observe(rt, "", &out)?;
        Ok(out)
    }

    /// Reports the output of the module `name` of the tower, or of the
    /// tower itself for an empty name.
    fn observe(&self, rt: &Runtime, name: &str, out: &Tensor) -> Result<()> {
        if !rt.observing() {
            return Ok(());
        }
        if name.is_empty() {
            rt.observe(VISUAL, &[out])
        } else {
            rt.observe(&format!("{VISUAL}.{name}"), &[out])
        }
    }

    /// `FusedMMInputNorm.forward_cuda`: the 8-bit values rescaled and
    /// normalized per channel, computed in float32.
    fn normalize(&self, rt: &Runtime, pixels: &Tensor) -> Result<Tensor> {
        let c = &self.config;
        let sizes = pixels.sizes()?;
        let out = ops::empty(&sizes, PARAM_DTYPE, rt.device())?;
        let numel = pixels.numel()?;
        if i32::try_from(numel).is_err() {
            return Err(err(format!("{numel} pixel values in one step")));
        }
        let length = c.patch_bytes() / c.in_channels;
        let shape = [sizes[0], c.in_channels, length];
        rt.triton(
            INPUT_NORM,
            [grid_dim(cdiv(numel, NORM_BLOCK))?, 1, 1],
            &[
                TritonArg::Tensor(&ops::reshape(pixels, &shape)?),
                TritonArg::Tensor(&ops::view(&out, &shape)?),
                TritonArg::Tensor(&self.weights.input_norm.weight),
                TritonArg::Tensor(&self.weights.input_norm.bias),
                TritonArg::Int(numel),
                TritonArg::Int(length),
                TritonArg::Int(c.in_channels),
                TritonArg::Int(NORM_BLOCK),
            ],
        )?;
        self.observe(rt, "input_norm", &out)?;
        Ok(out)
    }

    /// `Qwen3_VisionPatchEmbed`: its convolution has the kernel of a whole
    /// patch, which `Conv3dLayer._forward_mulmat` runs as a linear layer.
    fn patch_embed(&self, rt: &Runtime, x: &Tensor) -> Result<Tensor> {
        let c = &self.config;
        let w = &self.weights.patch_embed;
        let weight = ops::view(&w.weight, &[c.hidden_size, c.patch_bytes()])?;
        let out = ops::linear_bias(x, &weight, &w.bias)?;
        if rt.observing() {
            let shape = [x.sizes()?[0], c.hidden_size, 1, 1, 1];
            self.observe(rt, "patch_embed.proj", &ops::view(&out, &shape)?)?;
        }
        Ok(out)
    }

    /// `fast_pos_embed_interpolate`: the learned position embeddings
    /// stretched over each image, in the order of its patches.
    fn position_embeddings(&self, rt: &Runtime, images: &[VisionInput<'_>]) -> Result<Tensor> {
        let c = &self.config;
        let side = c.grid_side();
        let scale = |n: i64| {
            if n > 1 {
                (side - 1) as f64 / (n - 1) as f64
            } else {
                0.0
            }
        };
        let outputs = images
            .iter()
            .map(|image| {
                let [t, h, w] = image.grid;
                let total = t * h * w;
                let out = ops::empty(&[total, c.hidden_size], PARAM_DTYPE, rt.device())?;
                rt.triton(
                    POS_EMBED,
                    [grid_dim(total)?, 1, 1],
                    &[
                        TritonArg::Tensor(&self.weights.pos_embed),
                        TritonArg::Tensor(&out),
                        TritonArg::Int(h),
                        TritonArg::Int(w),
                        TritonArg::Float(scale(h)),
                        TritonArg::Float(scale(w)),
                        TritonArg::Int(side),
                        TritonArg::Int(c.spatial_merge_size),
                        TritonArg::Int(c.hidden_size),
                        TritonArg::Int(next_power_of_2(c.hidden_size)),
                    ],
                )?;
                Ok(out)
            })
            .collect::<Result<Vec<_>>>()?;
        ops::cat(&outputs.iter().collect::<Vec<_>>(), 0)
    }

    /// `rot_pos_emb`: cosine and sine `[patches, head_dim / 2]` of every
    /// patch's row and column.
    fn rotary(&self, rt: &Runtime, images: &[VisionInput<'_>]) -> Result<(Tensor, Tensor)> {
        let mut ids: Vec<i64> = Vec::new();
        for image in images {
            patch_positions(image.grid, self.config.spatial_merge_size, &mut ids);
        }
        let ids = Tensor::from_slice(&ids, &[ids.len() as i64 / 2, 2], rt.device())?;
        let half = self.config.head_dim() / 4;
        let pick = |start: i64| {
            let values = ops::slice(
                &self.weights.rotary_cos_sin,
                -1,
                Some(start),
                Some(start + half),
            )?;
            ops::flatten(&ops::index(&values, &[Some(&ids)])?, 1, -1)
        };
        Ok((pick(0)?, pick(half)?))
    }

    /// `Qwen3_VisionBlock` over `x` `[patches, 1, hidden]`.
    fn block(&self, run: &Run<'_>, l: usize, w: &VisionBlockWeights, x: &Tensor) -> Result<Tensor> {
        let (rt, comm) = (run.rt, run.comm);
        let eps = self.config.norm_eps;
        let name = |module: &str| format!("blocks.{l}{module}");
        let normed = ops::layer_norm(x, &w.norm1.weight, &w.norm1.bias, eps)?;
        self.observe(rt, &name(".norm1"), &normed)?;
        let qkv = ops::linear_bias(&normed, &w.qkv.weight, &w.qkv.bias)?;
        self.observe(rt, &name(".attn.qkv"), &qkv)?;
        let context = self.attention(run, &name(".attn"), &qkv)?;
        let attn = self.row_parallel(comm, &context, &w.proj)?;
        self.observe(rt, &name(".attn.proj"), &attn)?;
        self.observe(rt, &name(".attn"), &attn)?;
        let x = ops::add(x, &attn)?;

        let normed = ops::layer_norm(&x, &w.norm2.weight, &w.norm2.bias, eps)?;
        self.observe(rt, &name(".norm2"), &normed)?;
        let up = ops::linear_bias(&normed, &w.fc1.weight, &w.fc1.bias)?;
        self.observe(rt, &name(".mlp.linear_fc1"), &up)?;
        let act = ops::gelu(&up, "tanh")?;
        // One module for all blocks, which goes by its first name.
        self.observe(rt, "blocks.0.mlp.act_fn", &act)?;
        let mlp = self.row_parallel(comm, &act, &w.fc2)?;
        self.observe(rt, &name(".mlp.linear_fc2"), &mlp)?;
        self.observe(rt, &name(".mlp"), &mlp)?;
        ops::add(&x, &mlp)
    }

    /// `Qwen2_5_VisionAttention` between its two projections: `qkv`
    /// `[patches, 1, 3 * heads * head_dim]` to `[patches, 1, heads *
    /// head_dim]`. Each image's patches attend to each other.
    fn attention(&self, run: &Run<'_>, name: &str, qkv: &Tensor) -> Result<Tensor> {
        let rt = run.rt;
        let (heads, dim) = (self.heads, self.config.head_dim());
        let patches = qkv.sizes()?[0];
        // "s b (three head head_dim) -> b s three head head_dim"
        let qkv = ops::transpose(&ops::reshape(qkv, &[patches, 1, 3, heads, dim])?, 0, 1)?;
        let qk = ops::slice(&qkv, 2, None, Some(2))?;
        let v = ops::select(&qkv, 2, 2)?;
        // "b s two head head_dim -> (two b) s head head_dim"
        let qk = ops::permute(&qk, &[2, 0, 1, 3, 4])?;
        let qk = ops::contiguous(&ops::reshape(&qk, &[2, patches, heads, dim])?)?;
        let rotated = apply_rotary(rt, &qk, run.cos, run.sin)?;
        self.observe(rt, &format!("{name}.apply_rotary_emb"), &rotated)?;
        let rotated = ops::view(&rotated, &[2, 1, patches, heads, dim])?;
        let q = ops::select(&rotated, 0, 0)?;
        let k = ops::select(&rotated, 0, 1)?;

        let context = attend([&q, &k, &v], run.lens, dim)?;
        self.observe(rt, &format!("{name}.attn"), &context)?;
        // "b s h d -> s b (h d)"
        let context = ops::reshape(&ops::transpose(&context, 0, 1)?, &[patches, 1, heads * dim])?;
        ops::contiguous(&context)
    }

    /// [`row_parallel`] on this rank.
    fn row_parallel(&self, comm: &TpCommunicator, x: &Tensor, w: &Affine) -> Result<Tensor> {
        row_parallel(comm, x, w, self.adds_bias)
    }

    /// `Qwen3_VisionPatchMerger`: four neighbouring patches to one token.
    fn merge(&self, rt: &Runtime, comm: &TpCommunicator, x: &Tensor) -> Result<Tensor> {
        let (c, w) = (&self.config, self.weights);
        let normed = ops::layer_norm(x, &w.merger_norm.weight, &w.merger_norm.bias, c.norm_eps)?;
        self.observe(rt, "merger.norm", &normed)?;
        let x = ops::view(&normed, &[-1, c.merged_size()])?;
        let up = ops::linear_bias(&x, &w.merger_fc1.weight, &w.merger_fc1.bias)?;
        self.observe(rt, "merger.linear_fc1", &up)?;
        let act = ops::gelu(&up, "none")?;
        self.observe(rt, "merger.act_fn", &act)?;
        let out = self.row_parallel(comm, &act, &w.merger_fc2)?;
        self.observe(rt, "merger.linear_fc2", &out)?;
        self.observe(rt, "merger", &out)?;
        Ok(out)
    }
}

/// `torch_sdpa_wrapper`: the attention of `[q, k, v]`, each `[1, patches,
/// heads, head_dim]`, in which only the patches of the same run of `lens`
/// attend to each other.
pub(crate) fn attend(qkv: [&Tensor; 3], lens: &[i64], head_dim: i64) -> Result<Tensor> {
    let scale = (head_dim as f64).powf(-0.5);
    let [q, k, v] = qkv.map(|x| ops::split_with_sizes(x, lens, 1));
    let outputs = q?
        .iter()
        .zip(&k?)
        .zip(&v?)
        .map(|((q, k), v)| {
            let out = ops::scaled_dot_product_attention(
                &ops::transpose(q, 1, 2)?,
                &ops::transpose(k, 1, 2)?,
                &ops::transpose(v, 1, 2)?,
                scale,
            )?;
            ops::transpose(&out, 1, 2)
        })
        .collect::<Result<Vec<_>>>()?;
    ops::cat(&outputs.iter().collect::<Vec<_>>(), 1)
}

/// `apply_rotary` of vLLM's flash attention over `x` `[batch, patches,
/// heads, head_dim]`, with `cos` and `sin` `[patches, head_dim / 2]` of the
/// dtype of `x`.
pub(crate) fn apply_rotary(rt: &Runtime, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let sizes = x.sizes()?;
    let [batch, seqlen, heads, head_dim] = sizes[..] else {
        return Err(err(format!("rotary embedding of a tensor {sizes:?}")));
    };
    let out = ops::empty_like(x)?;
    let (cos, sin) = (ops::contiguous(cos)?, ops::contiguous(sin)?);
    let mut args = vec![
        TritonArg::Tensor(&out),
        TritonArg::Tensor(x),
        TritonArg::Tensor(&cos),
        TritonArg::Tensor(&sin),
        // cu_seqlens, seqlen_offsets
        TritonArg::None,
        TritonArg::Int(0),
        TritonArg::Int(seqlen),
        TritonArg::Int(head_dim),
        TritonArg::Int(cos.sizes()?[0]),
    ];
    args.extend(out.strides()?.into_iter().map(TritonArg::Int));
    args.extend(x.strides()?.into_iter().map(TritonArg::Int));
    args.extend([
        TritonArg::Int(ROTARY_BLOCK_K),
        // IS_SEQLEN_OFFSETS_TENSOR, IS_VARLEN, INTERLEAVED, CONJUGATE
        TritonArg::Bool(false),
        TritonArg::Bool(false),
        TritonArg::Bool(false),
        TritonArg::Bool(false),
        TritonArg::Int(ROTARY_BLOCK_M),
    ]);
    rt.triton(
        ROTARY,
        [
            grid_dim(cdiv(seqlen, ROTARY_BLOCK_M))?,
            grid_dim(heads)?,
            grid_dim(batch)?,
        ],
        &args,
    )?;
    Ok(out)
}

/// `RowParallelLinear`: the product with this rank's columns, summed over
/// the ranks; the first rank adds the bias.
pub(crate) fn row_parallel(
    comm: &TpCommunicator,
    x: &Tensor,
    w: &Affine,
    adds_bias: bool,
) -> Result<Tensor> {
    let out = if adds_bias {
        ops::linear_bias(x, &w.weight, &w.bias)?
    } else {
        ops::linear(x, &w.weight)?
    };
    if comm.world_size() > 1 {
        comm.all_reduce(&out)
    } else {
        Ok(out)
    }
}

/// `rot_pos_ids`: the row and column of each patch of a grid, in the order
/// of the patches: the `merge` x `merge` patches of a token after each
/// other.
fn patch_positions([_, h, w]: [i64; 3], merge: i64, out: &mut Vec<i64>) {
    for block_row in 0..h / merge {
        for block_column in 0..w / merge {
            for row in 0..merge {
                for column in 0..merge {
                    out.push(block_row * merge + row);
                    out.push(block_column * merge + column);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn patches_of_a_token_follow_each_other() {
        let mut ids = Vec::new();
        patch_positions([1, 2, 4], 2, &mut ids);
        assert_eq!(ids, [0, 0, 0, 1, 1, 0, 1, 1, 0, 2, 0, 3, 1, 2, 1, 3],);
    }

    fn vision_config() -> Value {
        json!({
            "deepstack_visual_indexes": [], "depth": 27, "hidden_act": "gelu_pytorch_tanh",
            "hidden_size": 1152, "in_channels": 3, "intermediate_size": 4304, "num_heads": 16,
            "num_position_embeddings": 2304, "out_hidden_size": 2048, "patch_size": 16,
            "spatial_merge_size": 2, "temporal_patch_size": 2
        })
    }

    #[test]
    fn reads_the_configuration_of_the_routes() {
        let processor = json!({"image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]});
        let config = VisionConfig::from_json(&vision_config(), &processor, 1e-6).unwrap();
        assert_eq!(config.head_dim(), 72);
        assert_eq!(config.patch_bytes(), 1536);
        assert_eq!(config.merge_unit(), 4);
        assert_eq!(config.grid_side(), 48);
        assert_eq!(config.rescale_factor, 1.0 / 255.0);
        let mut small = vision_config();
        small["depth"] = json!(1);
        let small = VisionConfig::from_json(&small, &processor, 1e-6).unwrap();
        assert_eq!(small.depth, 1);
        assert_eq!(
            VisionConfig::from_json(
                &vision_config(),
                &json!({"image_processor": processor}),
                1e-6
            )
            .unwrap(),
            config
        );
    }

    #[test]
    fn refuses_what_the_routes_do_not_have() {
        let processor = json!({"image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]});
        for (key, value) in [
            ("deepstack_visual_indexes", json!([5, 11, 17])),
            ("deepstack_visual_indexes", json!(5)),
            ("hidden_act", json!("gelu")),
            ("num_position_embeddings", json!(2300)),
            ("num_heads", json!(7)),
            ("num_heads", json!(32)),
            ("in_channels", json!(1)),
            ("depth", json!(0)),
        ] {
            let mut vision = vision_config();
            vision[key] = value.clone();
            assert!(
                VisionConfig::from_json(&vision, &processor, 1e-6).is_err(),
                "{key} = {value}"
            );
        }
        let mut off = processor;
        off["do_rescale"] = json!(false);
        assert!(VisionConfig::from_json(&vision_config(), &off, 1e-6).is_err());
    }
}
