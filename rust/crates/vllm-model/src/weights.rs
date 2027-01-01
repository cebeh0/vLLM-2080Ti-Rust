// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The parameters and buffers of the text model on one tensor-parallel rank,
//! built from the checkpoint the way the reference builds them:
//! `Qwen4ExpModel.load_weights` with its stacked-parameter mapper, the
//! weight loaders of the linear, embedding and fused-MoE layers, and
//! `process_weights_after_loading` (only the routed experts change there:
//! the Humming repack). Shards, fusions, dtypes and layouts are the
//! reference's, so the forward runs the reference kernels on them; the test
//! `weights_match_reference` compares every tensor with the reference's
//! weight manifest by SHA-256.
//!
//! Dense checkpoint tensors are bf16; the reference copies them into fp16
//! parameters with `param.copy_(loaded)` from host memory, which converts on
//! the host before the transfer. The port makes the same libtorch call.

use std::sync::mpsc;
use std::thread;

use vllm_loader::{Checkpoint, HostTensor};
use vllm_sys::w4a8::PackedWeight;
use vllm_sys::{DType, Device, Error, Result, Tensor};

use crate::config::{LayerType, TextConfig};
use crate::embedding::{VocabShard, DEFAULT_VOCAB_PADDING_SIZE};
use crate::hc::GatedResidualWeights;
use crate::humming::{permute_group_scales, WeightRepack};
use crate::kv_scales::KvScales;
use crate::linear::{LinearWeight, Nvfp4Weight};
use crate::ops;
use crate::quant::WeightQuant;

/// `--dtype half` of the route: the dtype of every parameter created
/// without an explicit one. On SM75 the hyper-connection parameters take
/// the model dtype too (`Qwen4ExpDecoderLayer`, capability (7, 5)).
pub const PARAM_DTYPE: DType = DType::F16;

/// Checkpoint prefix of the text model (`model.language_model.`, mapped to
/// `language_model.model.` by the reference).
pub(crate) const CKPT: &str = "model.language_model.";
/// Prefix of the reference's runtime names of the text model.
const RUNTIME: &str = "language_model.model.";
/// So many layers may be in the page cache before the loader takes them.
const LAYERS_AHEAD: usize = 2;

/// `mrope_positions_factor`: 4 only with multimodal pruning, which the
/// route does not enable.
const MROPE_POSITIONS_FACTOR: i64 = 1;

/// One rank of a tensor-parallel group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TpRank {
    pub rank: usize,
    pub world: usize,
}

impl TpRank {
    pub fn new(rank: usize, world: usize) -> Result<Self> {
        if world == 0 || rank >= world {
            return Err(Error::new(format!("rank {rank} of a group of {world}")));
        }
        Ok(Self { rank, world })
    }

    /// `[start, start + size)` of this rank in an even split of `len` (the
    /// reference's `divide` asserts divisibility).
    pub fn shard(self, len: usize) -> Result<(usize, usize)> {
        if len % self.world != 0 {
            return Err(Error::new(format!(
                "{len} does not split evenly over {} ranks",
                self.world
            )));
        }
        let size = len / self.world;
        Ok((self.rank * size, size))
    }
}

/// `Qwen3_5GatedDeltaNet` (linear attention) of one layer.
#[derive(Debug)]
pub struct GdnWeights {
    /// `in_proj_qkvz.weight`: this rank's q, k, v and z rows.
    pub in_proj_qkvz: Tensor,
    /// `in_proj_ba.weight`: this rank's b and a rows.
    pub in_proj_ba: Tensor,
    /// `conv1d.weight`, `[channels, 1, kernel]`: the q, k, v channels of
    /// this rank.
    pub conv1d: Tensor,
    pub dt_bias: Tensor,
    /// `A_log`, float32.
    pub a_log: Tensor,
    /// `norm.weight` of the gated RMSNorm (used as is, not `1 + w`).
    pub norm: Tensor,
    pub out_proj: Tensor,
}

/// `Qwen4ExpQSAAttention` of one layer, with the indexer projection fused
/// into `qkv_proj` (`Qwen4ExpQSAQKVIndexerLinear`).
#[derive(Debug)]
pub struct QsaWeights {
    /// `[q+gate of this rank's heads | k | v]`, followed by the indexer q
    /// and k rows (replicated).
    pub qkv_proj: Tensor,
    pub o_proj: Tensor,
    pub q_norm: Tensor,
    pub k_norm: Tensor,
    pub indexer_q_layernorm: Tensor,
    pub indexer_k_layernorm: Tensor,
    /// The attention's quantization scale buffers (0-dim float32, 1.0: the
    /// checkpoint has none).
    pub k_scale: Tensor,
    pub v_scale: Tensor,
    pub q_scale: Tensor,
    pub prob_scale: Tensor,
}

/// The token mixer of a decoder layer.
#[derive(Debug)]
pub enum MixerWeights {
    Gdn(GdnWeights),
    Qsa(QsaWeights),
}

/// The NVFP4 routed experts after `convert_to_humming_moe_kernel_format`.
#[derive(Debug)]
pub struct ExpertWeights {
    /// int32 `[E, K / 16, 2 * N]` for `w13` (gate rows, then up rows).
    pub w13: Tensor,
    /// int32 `[E, K / 16, 2 * N]` for `w2`.
    pub w2: Tensor,
    /// Group scales permuted per 64 channels, float8_e4m3fn `[E, K / 16, N]`.
    pub w13_scale: Tensor,
    pub w2_scale: Tensor,
    /// float32 `[E]`, the per-expert global scale (gate's, equal to up's).
    pub w13_scale_2: Tensor,
    pub w2_scale_2: Tensor,
}

/// The sparse MoE block of a decoder layer.
#[derive(Debug)]
pub struct MoeWeights {
    /// `gate.weight`, the router.
    pub gate: Tensor,
    pub shared_expert_gate: Tensor,
    /// `shared_expert.gate_up_proj.weight`: this rank's gate rows, then up
    /// rows.
    pub shared_gate_up: Tensor,
    pub shared_down: Tensor,
    pub experts: ExpertWeights,
}

/// `Qwen4ExpPLELayer` (one layer of the route has it).
#[derive(Debug)]
pub struct PleWeights {
    /// `kv_proj.weight`: key rows, then value rows (replicated).
    pub kv_proj: Tensor,
    pub norm_key: Tensor,
    pub norm_query: Tensor,
    pub norm_conv: Tensor,
    pub conv1d: Tensor,
    /// `ngram_embedding.weight`: empty `[0, head_dim]` float8_e4m3fn, as the
    /// reference has it under engram disk offload. The rows come from
    /// [`crate::ngram`].
    pub ngram_weight: Tensor,
    /// `ngram_embedding.weight_scale`, float32 `[1]`.
    pub ngram_weight_scale: Tensor,
    /// int64 hash buffers of the n-gram embedding.
    pub layer_multipliers: Tensor,
    pub ngram_heads_vocab_sizes: Tensor,
    pub ngram_heads_offsets: Tensor,
}

/// One decoder layer.
#[derive(Debug)]
pub struct LayerWeights {
    pub attn_hc: GatedResidualWeights,
    pub mlp_hc: GatedResidualWeights,
    pub mixer: MixerWeights,
    pub ple: Option<PleWeights>,
    pub mlp: MoeWeights,
}

/// The text model on one rank.
#[derive(Debug)]
pub struct ModelWeights {
    pub embed_tokens: Tensor,
    pub layers: Vec<LayerWeights>,
    pub final_mixer: GatedResidualWeights,
    pub lm_head: Tensor,
    /// `rotary_emb.cos_sin_cache` `[max_position, rotary_dim]` of the QSA
    /// layers (one memoized module shared by all of them and their
    /// indexers); `None` without QSA layers.
    pub rotary_cos_sin: Option<Tensor>,
}

pub(crate) fn usize_of(v: i64, what: &str) -> Result<usize> {
    usize::try_from(v).map_err(|_| Error::new(format!("{what} = {v} is negative")))
}

pub(crate) fn expect_shape(name: &str, host: &HostTensor, shape: &[usize]) -> Result<()> {
    if host.shape != shape {
        return Err(Error::new(format!(
            "{name}: shape {:?}, expected {shape:?}",
            host.shape
        )));
    }
    Ok(())
}

/// `rows` zero rows of the dtype and row shape of `like`.
pub(crate) fn zero_rows(like: &HostTensor, rows: usize) -> HostTensor {
    let row_bytes = like.bytes.len() / like.shape[0].max(1);
    let mut shape = like.shape.clone();
    shape[0] = rows;
    HostTensor {
        dtype: like.dtype,
        shape,
        bytes: vec![0; rows * row_bytes],
    }
}

/// A tensor of `dtype` on `device` holding `host`: `param.copy_(loaded)`
/// with `loaded` in host memory.
pub(crate) fn upload(host: &HostTensor, dtype: DType, device: Device) -> Result<Tensor> {
    let src = host.to_tensor(Device::Cpu)?;
    let dst = Tensor::empty(&host.sizes(), dtype, device)?;
    ops::copy_(&dst, &src, false)?;
    Ok(dst)
}

/// `load` for each of the `count` decoder layers, in order. Reads of one
/// small tensor after the other leave a cold disk at half its speed: a thread
/// of its own announces a layer's.
pub(crate) fn announce_layers<L>(
    ckpt: &Checkpoint,
    count: usize,
    load: impl Fn(usize) -> Result<L>,
) -> Result<Vec<L>> {
    thread::scope(|scope| {
        let (announced, next) = mpsc::sync_channel(LAYERS_AHEAD);
        let announcer = scope.spawn(move || -> Result<()> {
            for l in 0..count {
                let p = format!("{CKPT}layers.{l}.");
                // Qwen4's n-gram table stays on the disk.
                let table = format!("{p}ple.ple_embedding.ngram_embedding.shard_");
                ckpt.will_need(|name| name.starts_with(&p) && !name.starts_with(&table))?;
                if announced.send(()).is_err() {
                    break; // the loader gave up
                }
            }
            Ok(())
        });
        let layers = (0..count)
            .map(|l| {
                // The announcer's own error takes the place of this one.
                next.recv()
                    .map_err(|_| Error::new("the reads of a layer are not announced"))?;
                load(l)
            })
            .collect::<Result<Vec<_>>>();
        drop(next);
        match announcer.join() {
            Ok(announced) => announced.and(layers),
            Err(panic) => std::panic::resume_unwind(panic),
        }
    })
}

/// Reads checkpoint tensors for one rank and places them on its device.
#[derive(Debug)]
pub(crate) struct Source<'a> {
    pub(crate) ckpt: &'a Checkpoint,
    pub(crate) tp: TpRank,
    pub(crate) device: Device,
}

impl Source<'_> {
    pub(crate) fn read(&self, name: &str) -> Result<HostTensor> {
        self.ckpt.read(name)
    }

    pub(crate) fn rows(&self, name: &str, start: usize, len: usize) -> Result<HostTensor> {
        self.ckpt.read_narrow(name, 0, start, len)
    }

    fn dim(&self, name: &str, dim: usize) -> Result<usize> {
        let (_, info) = self.ckpt.info(name)?;
        info.shape
            .get(dim)
            .copied()
            .ok_or_else(|| Error::new(format!("{name}: no dimension {dim} in {:?}", info.shape)))
    }

    /// This rank's shard of `name` along `dim` (0: column-parallel output
    /// rows, 1: row-parallel input columns).
    pub(crate) fn sharded(&self, name: &str, dim: usize) -> Result<HostTensor> {
        let (start, len) = self.tp.shard(self.dim(name, dim)?)?;
        self.ckpt.read_narrow(name, dim, start, len)
    }

    /// A tensor of `dtype` on the device holding `host`: `param.copy_(loaded)`
    /// with `loaded` in host memory.
    pub(crate) fn upload(&self, host: &HostTensor, dtype: DType) -> Result<Tensor> {
        upload(host, dtype, self.device)
    }

    pub(crate) fn half(&self, host: &HostTensor) -> Result<Tensor> {
        self.upload(host, PARAM_DTYPE)
    }

    /// A replicated fp16 parameter of the given shape.
    pub(crate) fn replicated(&self, name: &str, shape: &[usize]) -> Result<Tensor> {
        let host = self.read(name)?;
        expect_shape(name, &host, shape)?;
        self.half(&host)
    }

    /// The bytes of `host` on the device, unchanged.
    pub(crate) fn raw(&self, host: &HostTensor) -> Result<Tensor> {
        host.to_tensor(self.device)
    }

    /// A 0-dim float32 buffer of value 1.0 (`torch.tensor(1.0)`).
    fn unit_scale(&self) -> Result<Tensor> {
        ops::full(&[], 1.0, DType::F32, self.device)
    }
}

/// Model dimensions the loader needs, as sizes.
#[derive(Debug)]
struct Dims {
    hidden: usize,
    hc_count: usize,
    hc_lowrank: usize,
    num_experts: usize,
    moe_intermediate: usize,
    shared_intermediate: usize,
    gdn_key_dim: usize,
    gdn_value_dim: usize,
    gdn_value_heads: usize,
    gdn_conv_kernel: usize,
    gdn_value_head_dim: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    index_qk_rows: usize,
    index_head_dim: usize,
    ngram_heads: usize,
    ple_conv_kernel: usize,
}

impl Dims {
    fn new(c: &TextConfig) -> Result<Self> {
        let index_heads = c.indexer_n_heads.unwrap_or(0) + c.indexer_kv_heads.unwrap_or(0);
        let index_head_dim = c.indexer_head_dim.unwrap_or(0);
        Ok(Self {
            hidden: usize_of(c.hidden_size, "hidden_size")?,
            hc_count: usize_of(c.hc_count, "hc_count")?,
            hc_lowrank: usize_of(c.hc_lowrank, "hc_lowrank")?,
            num_experts: usize_of(c.num_experts, "num_experts")?,
            moe_intermediate: usize_of(c.moe_intermediate_size, "moe_intermediate_size")?,
            shared_intermediate: usize_of(
                c.shared_expert_intermediate_size,
                "shared_expert_intermediate_size",
            )?,
            gdn_key_dim: usize_of(
                c.linear_num_key_heads * c.linear_key_head_dim,
                "linear key dim",
            )?,
            gdn_value_dim: usize_of(
                c.linear_num_value_heads * c.linear_value_head_dim,
                "linear value dim",
            )?,
            gdn_value_heads: usize_of(c.linear_num_value_heads, "linear_num_value_heads")?,
            gdn_conv_kernel: usize_of(c.linear_conv_kernel_dim, "linear_conv_kernel_dim")?,
            gdn_value_head_dim: usize_of(c.linear_value_head_dim, "linear_value_head_dim")?,
            heads: usize_of(c.num_attention_heads, "num_attention_heads")?,
            kv_heads: usize_of(c.num_key_value_heads, "num_key_value_heads")?,
            head_dim: usize_of(c.head_dim, "head_dim")?,
            index_qk_rows: usize_of(index_heads * index_head_dim, "indexer projection")?,
            index_head_dim: usize_of(index_head_dim, "indexer_head_dim")?,
            ngram_heads: usize_of(c.ngram_heads(), "ngram heads")?,
            ple_conv_kernel: usize_of(c.ple_conv_kernel_size, "ple_conv_kernel_size")?,
        })
    }

    fn hc_width(&self) -> usize {
        self.hc_count * self.hidden
    }
}

/// Loads the parts of the text model for one rank, so that a caller can
/// load all of it ([`ModelWeights::load`]) or single layers.
#[derive(Debug)]
pub struct WeightLoader<'a> {
    src: Source<'a>,
    config: &'a TextConfig,
    d: Dims,
}

impl<'a> WeightLoader<'a> {
    /// The loader of rank `tp` of `config`'s text model in `ckpt`, placing
    /// the tensors on `device`.
    pub fn new(
        ckpt: &'a Checkpoint,
        config: &'a TextConfig,
        tp: TpRank,
        device: Device,
    ) -> Result<Self> {
        if WeightQuant::from_checkpoint(ckpt.dir())? != WeightQuant::ModelOptNvfp4 {
            return Err(Error::new("the experts of Qwen4 have to be NVFP4"));
        }
        Ok(Self {
            src: Source { ckpt, tp, device },
            config,
            d: Dims::new(config)?,
        })
    }

    fn vocab_shard(&self) -> Result<VocabShard> {
        VocabShard::new(
            self.config.vocab_size,
            DEFAULT_VOCAB_PADDING_SIZE,
            self.src.tp.rank as i64,
            self.src.tp.world as i64,
        )
    }

    /// `embed_tokens.weight`: this rank's vocabulary rows.
    pub fn embed_tokens(&self) -> Result<Tensor> {
        load_vocab_shard(
            &self.src,
            &format!("{CKPT}embed_tokens.weight"),
            &self.vocab_shard()?,
            &self.d,
        )
    }

    /// `lm_head.weight`: this rank's vocabulary rows.
    pub fn lm_head(&self) -> Result<Tensor> {
        load_vocab_shard(&self.src, "lm_head.weight", &self.vocab_shard()?, &self.d)
    }

    /// Decoder layer `l`, its routed experts repacked with `repack` (loaded
    /// on the same device).
    pub fn layer(&self, l: usize, repack: &WeightRepack) -> Result<LayerWeights> {
        let (src, d) = (&self.src, &self.d);
        let layer_type = self
            .config
            .layer_types
            .get(l)
            .ok_or_else(|| Error::new(format!("no layer {l}")))?;
        let p = format!("{CKPT}layers.{l}.");
        let mixer = match layer_type {
            LayerType::LinearAttention => MixerWeights::Gdn(load_gdn(src, &p, d)?),
            LayerType::IndexedAttention if self.config.uses_qsa() => {
                MixerWeights::Qsa(load_qsa(src, &p, d)?)
            }
            LayerType::IndexedAttention => {
                return Err(Error::new(format!(
                    "layer {l}: full attention without the QSA indexer is not part of the route"
                )))
            }
        };
        let ple = match self.config.ple_dense_layer_id(l) {
            Some(_) => Some(load_ple(src, &p, d)?),
            None => None,
        };
        Ok(LayerWeights {
            attn_hc: load_hc_combine(src, &format!("{p}attn_hyper_connection."), d)?,
            mlp_hc: load_hc_combine(src, &format!("{p}mlp_hyper_connection."), d)?,
            mixer,
            ple,
            mlp: load_moe(src, &p, d, repack)?,
        })
    }

    /// `hyper_connection_mixer` (no block injection).
    pub fn final_mixer(&self) -> Result<GatedResidualWeights> {
        let (src, d) = (&self.src, &self.d);
        let m = format!("{CKPT}hyper_connection_mixer.");
        Ok(GatedResidualWeights {
            hc_norm: src.replicated(&format!("{m}hc_norm.weight"), &[d.hc_width()])?,
            down: src.replicated(
                &format!("{m}input_mix_weight_down.weight"),
                &[d.hc_lowrank, d.hc_width()],
            )?,
            up: src.replicated(
                &format!("{m}input_mix_weight_up.weight"),
                &[d.hc_width(), d.hc_lowrank],
            )?,
        })
    }

    /// The QSA layers' shared `rotary_emb.cos_sin_cache`.
    pub fn rotary_cos_sin(&self) -> Result<Tensor> {
        text_rotary_cos_sin(self.config, self.src.device)
    }
}

impl ModelWeights {
    /// Loads the text model of `config` from `ckpt` for rank `tp` onto
    /// `device`, repacking the routed experts with `repack` (loaded on the
    /// same device).
    pub fn load(
        ckpt: &Checkpoint,
        config: &TextConfig,
        tp: TpRank,
        device: Device,
        repack: &WeightRepack,
    ) -> Result<Self> {
        let loader = WeightLoader::new(ckpt, config, tp, device)?;
        let count = config.layer_types.len();
        let layers = announce_layers(ckpt, count, |l| loader.layer(l, repack))?;
        let has_qsa = layers
            .iter()
            .any(|l| matches!(l.mixer, MixerWeights::Qsa(_)));
        Ok(Self {
            embed_tokens: loader.embed_tokens()?,
            layers,
            final_mixer: loader.final_mixer()?,
            lm_head: loader.lm_head()?,
            rotary_cos_sin: if has_qsa {
                Some(loader.rotary_cos_sin()?)
            } else {
                None
            },
        })
    }

    /// `Qwen4ExpQSAAttention._apply_fp8_kv_scales`: gives every QSA layer its
    /// scales from `scales` in place of the 1.0 it is loaded with.
    pub fn with_kv_scales(mut self, scales: &KvScales) -> Result<Self> {
        for (l, layer) in self.layers.iter_mut().enumerate() {
            if let MixerWeights::Qsa(q) = &mut layer.mixer {
                let given = scales.layer(l)?;
                let full = |like: &Tensor, v| ops::full(&[], v, DType::F32, like.device()?);
                q.k_scale = full(&q.k_scale, given.k)?;
                q.v_scale = full(&q.v_scale, given.v)?;
            }
        }
        Ok(self)
    }

    /// Every tensor under the reference's runtime name (parameters and
    /// buffers of `named_parameters()` / `named_buffers()`, without the
    /// aliases the reference lists for shared storage).
    pub fn named_tensors(&self) -> Vec<(String, &Tensor)> {
        let mut out: Vec<(String, &Tensor)> = Vec::new();
        out.push((format!("{RUNTIME}embed_tokens.weight"), &self.embed_tokens));
        out.push(("language_model.lm_head.weight".to_owned(), &self.lm_head));
        push_hc(
            &mut out,
            &format!("{RUNTIME}hyper_connection_mixer."),
            &self.final_mixer,
            "input_mix_weight_down",
        );
        let mut rotary_named = false;
        for (l, layer) in self.layers.iter().enumerate() {
            let p = format!("{RUNTIME}layers.{l}.");
            for (name, hc) in [("attn", &layer.attn_hc), ("mlp", &layer.mlp_hc)] {
                push_hc(
                    &mut out,
                    &format!("{p}{name}_hyper_connection."),
                    hc,
                    "input_mix_weight_down_block_inject",
                );
            }
            match &layer.mixer {
                MixerWeights::Gdn(g) => {
                    let a = format!("{p}linear_attn.");
                    out.extend([
                        (format!("{a}in_proj_qkvz.weight"), &g.in_proj_qkvz),
                        (format!("{a}out_proj.weight"), &g.out_proj),
                        (format!("{a}in_proj_ba.weight"), &g.in_proj_ba),
                        (format!("{a}conv1d.weight"), &g.conv1d),
                        (format!("{a}dt_bias"), &g.dt_bias),
                        (format!("{a}A_log"), &g.a_log),
                        (format!("{a}norm.weight"), &g.norm),
                    ]);
                }
                MixerWeights::Qsa(q) => {
                    let a = format!("{p}self_attn.");
                    out.extend([
                        (format!("{a}qkv_proj.weight"), &q.qkv_proj),
                        (format!("{a}o_proj.weight"), &q.o_proj),
                        (format!("{a}q_norm.weight"), &q.q_norm),
                        (format!("{a}k_norm.weight"), &q.k_norm),
                        (
                            format!("{a}indexer.q_layernorm.weight"),
                            &q.indexer_q_layernorm,
                        ),
                        (
                            format!("{a}indexer.k_layernorm.weight"),
                            &q.indexer_k_layernorm,
                        ),
                        (format!("{a}_k_scale"), &q.k_scale),
                        (format!("{a}_v_scale"), &q.v_scale),
                        (format!("{a}_q_scale"), &q.q_scale),
                        (format!("{a}_prob_scale"), &q.prob_scale),
                    ]);
                    // The reference names the shared cache first under the
                    // first QSA layer; later names are aliases.
                    if let (false, Some(cache)) = (rotary_named, &self.rotary_cos_sin) {
                        out.push((format!("{a}rotary_emb.cos_sin_cache"), cache));
                        rotary_named = true;
                    }
                }
            }
            if let Some(ple) = &layer.ple {
                let a = format!("{p}ple.");
                let e = format!("{a}ple_embedding.");
                out.extend([
                    (format!("{a}kv_proj.weight"), &ple.kv_proj),
                    (format!("{a}norm_key.weight"), &ple.norm_key),
                    (format!("{a}norm_query.weight"), &ple.norm_query),
                    (format!("{a}norm_conv.weight"), &ple.norm_conv),
                    (format!("{a}conv1d.weight"), &ple.conv1d),
                    (format!("{e}ngram_embedding.weight"), &ple.ngram_weight),
                    (
                        format!("{e}ngram_embedding.weight_scale"),
                        &ple.ngram_weight_scale,
                    ),
                    (format!("{e}layer_multipliers"), &ple.layer_multipliers),
                    (
                        format!("{e}ngram_heads_vocab_sizes"),
                        &ple.ngram_heads_vocab_sizes,
                    ),
                    (format!("{e}ngram_heads_offsets"), &ple.ngram_heads_offsets),
                ]);
            }
            let m = format!("{p}mlp.");
            let x = &layer.mlp.experts;
            let e = format!("{m}experts.routed_experts.");
            out.extend([
                (format!("{m}gate.weight"), &layer.mlp.gate),
                (
                    format!("{m}shared_expert_gate.weight"),
                    &layer.mlp.shared_expert_gate,
                ),
                (
                    format!("{m}shared_expert.gate_up_proj.weight"),
                    &layer.mlp.shared_gate_up,
                ),
                (
                    format!("{m}shared_expert.down_proj.weight"),
                    &layer.mlp.shared_down,
                ),
                (format!("{e}w13_weight"), &x.w13),
                (format!("{e}w2_weight"), &x.w2),
                (format!("{e}w13_weight_scale"), &x.w13_scale),
                (format!("{e}w2_weight_scale"), &x.w2_scale),
                (format!("{e}w13_weight_scale_2"), &x.w13_scale_2),
                (format!("{e}w2_weight_scale_2"), &x.w2_scale_2),
            ]);
        }
        out
    }
}

/// The parameters of a linear layer: `weight`, for NVFP4 those of
/// [`push_nvfp4`], for fractional INT4 those of [`push_w4a8`].
pub(crate) fn push_linear<'a>(out: &mut Vec<(String, &'a Tensor)>, p: &str, w: &'a LinearWeight) {
    match w {
        LinearWeight::Half(t) => out.push((format!("{p}weight"), t)),
        LinearWeight::Nvfp4(q) => push_nvfp4(out, p, q),
        LinearWeight::W4a8(q) => push_w4a8(out, p, q),
    }
}

/// The parameters of an NVFP4 layer. The reference calls the packed codes
/// `weight` and, as an alias, `weight_packed`.
pub(crate) fn push_nvfp4<'a>(out: &mut Vec<(String, &'a Tensor)>, p: &str, w: &'a Nvfp4Weight) {
    out.extend([
        (format!("{p}weight"), &w.weight),
        (format!("{p}weight_scale"), &w.scale),
        (format!("{p}weight_scale_2"), &w.scale_2),
    ]);
}

/// The buffers of a fractional INT4 layer
/// (`MuseW4A8LinearMethod._try_repack_custom`).
pub(crate) fn push_w4a8<'a>(out: &mut Vec<(String, &'a Tensor)>, p: &str, w: &'a PackedWeight) {
    out.extend([
        (format!("{p}_w4a8_codes"), &w.codes),
        (format!("{p}_w4a8_params"), &w.params),
    ]);
}

fn push_hc<'a>(
    out: &mut Vec<(String, &'a Tensor)>,
    p: &str,
    w: &'a GatedResidualWeights,
    down: &str,
) {
    out.extend([
        (format!("{p}hc_norm.weight"), &w.hc_norm),
        (format!("{p}{down}.weight"), &w.down),
        (format!("{p}input_mix_weight_up.weight"), &w.up),
    ]);
}

/// `VocabParallelEmbedding.weight_loader` (also `ParallelLMHead`): the rows
/// of this rank's part of the original vocabulary, zero rows for its
/// padding.
fn load_vocab_shard(src: &Source<'_>, name: &str, shard: &VocabShard, d: &Dims) -> Result<Tensor> {
    let start = usize_of(shard.org_vocab_start_index, "org_vocab_start_index")?;
    let end = usize_of(shard.org_vocab_end_index, "org_vocab_end_index")?;
    let rows = usize_of(
        shard.num_embeddings_per_partition,
        "num_embeddings_per_partition",
    )?;
    let loaded = src.rows(name, start, end - start)?;
    expect_shape(name, &loaded, &[end - start, d.hidden])?;
    let host = if rows > loaded.shape[0] {
        let pad = zero_rows(&loaded, rows - loaded.shape[0]);
        HostTensor::cat_rows(&[loaded, pad])?
    } else {
        loaded
    };
    src.half(&host)
}

/// A per-layer `GatedResidual` with `use_combine=True`: the down projection
/// merged with the block-injection rows and zero rows up to a multiple of
/// 16 (`MergedColumnParallelLinear([lowrank, hc_count, pad])`,
/// `disable_tp=True`, padding written by `load_hyperconnection_padding`).
fn load_hc_combine(src: &Source<'_>, p: &str, d: &Dims) -> Result<GatedResidualWeights> {
    let width = d.hc_width();
    let down_name = format!("{p}input_mix_weight_down.weight");
    let down = src.read(&down_name)?;
    expect_shape(&down_name, &down, &[d.hc_lowrank, width])?;
    let inject_name = format!("{p}block_inject_weight.weight");
    let inject = src.read(&inject_name)?;
    expect_shape(&inject_name, &inject, &[d.hc_count, width])?;
    let pad = (16 - (d.hc_lowrank + d.hc_count) % 16) % 16;
    let pad_rows = zero_rows(&down, pad);
    let merged = HostTensor::cat_rows(&[down, inject, pad_rows])?;
    Ok(GatedResidualWeights {
        hc_norm: src.replicated(&format!("{p}hc_norm.weight"), &[width])?,
        down: src.half(&merged)?,
        up: src.replicated(
            &format!("{p}input_mix_weight_up.weight"),
            &[width, d.hc_lowrank],
        )?,
    })
}

/// `QwenGatedDeltaNetAttention` (non-interleaved q/k/v/z layout).
fn load_gdn(src: &Source<'_>, p: &str, d: &Dims) -> Result<GdnWeights> {
    let a = format!("{p}linear_attn.");
    let (q0, qn) = src.tp.shard(d.gdn_key_dim)?;
    let (v0, vn) = src.tp.shard(d.gdn_value_dim)?;
    let (h0, hn) = src.tp.shard(d.gdn_value_heads)?;
    let k = d.gdn_key_dim;
    // in_proj_qkv carries shard ids (0, 1, 2) = q, k, v; in_proj_z id 3.
    let qkv = format!("{a}in_proj_qkv.weight");
    let qkvz = HostTensor::cat_rows(&[
        src.rows(&qkv, q0, qn)?,
        src.rows(&qkv, k + q0, qn)?,
        src.rows(&qkv, 2 * k + v0, vn)?,
        src.rows(&format!("{a}in_proj_z.weight"), v0, vn)?,
    ])?;
    expect_shape("in_proj_qkvz", &qkvz, &[2 * (qn + vn), d.hidden])?;
    // in_proj_b is shard 0, in_proj_a shard 1.
    let ba = HostTensor::cat_rows(&[
        src.rows(&format!("{a}in_proj_b.weight"), h0, hn)?,
        src.rows(&format!("{a}in_proj_a.weight"), h0, hn)?,
    ])?;
    expect_shape("in_proj_ba", &ba, &[2 * hn, d.hidden])?;
    // mamba_v2_sharded_weight_loader over (key, key, value) channels.
    let conv = format!("{a}conv1d.weight");
    let conv1d = HostTensor::cat_rows(&[
        src.rows(&conv, q0, qn)?,
        src.rows(&conv, k + q0, qn)?,
        src.rows(&conv, 2 * k + v0, vn)?,
    ])?;
    expect_shape(&conv, &conv1d, &[2 * qn + vn, 1, d.gdn_conv_kernel])?;
    let dt_bias = src.rows(&format!("{a}dt_bias"), h0, hn)?;
    let a_log = src.rows(&format!("{a}A_log"), h0, hn)?;
    Ok(GdnWeights {
        in_proj_qkvz: src.half(&qkvz)?,
        in_proj_ba: src.half(&ba)?,
        conv1d: src.half(&conv1d)?,
        dt_bias: src.half(&dt_bias)?,
        a_log: src.upload(&a_log, DType::F32)?,
        norm: src.replicated(&format!("{a}norm.weight"), &[d.gdn_value_head_dim])?,
        out_proj: row_parallel(src, &format!("{a}out_proj.weight"), d.hidden, vn)?,
    })
}

/// `Qwen4ExpQSAAttention` with `Qwen4ExpQSAQKVIndexerLinear`: q (with the
/// per-head output gate) by rank, k and v by kv head (`QKVParallelLinear`
/// replicates kv heads when the group outnumbers them), the indexer rows
/// whole on every rank.
fn load_qsa(src: &Source<'_>, p: &str, d: &Dims) -> Result<QsaWeights> {
    let a = format!("{p}self_attn.");
    let tp = src.tp;
    // The doubled head count carries the sigmoid output gate.
    let (q0, qn) = tp.shard(2 * d.heads * d.head_dim)?;
    let (kv_heads, kv_rank) = if tp.world >= d.kv_heads {
        if tp.world % d.kv_heads != 0 {
            return Err(Error::new(format!(
                "{} kv heads over {} ranks",
                d.kv_heads, tp.world
            )));
        }
        (1, tp.rank / (tp.world / d.kv_heads))
    } else {
        if d.kv_heads % tp.world != 0 {
            return Err(Error::new(format!(
                "{} kv heads over {} ranks",
                d.kv_heads, tp.world
            )));
        }
        (d.kv_heads / tp.world, tp.rank)
    };
    let kv_rows = kv_heads * d.head_dim;
    let index_name = format!("{a}indexer.index_qk_proj.weight");
    let index = src.read(&index_name)?;
    expect_shape(&index_name, &index, &[d.index_qk_rows, d.hidden])?;
    let rows =
        |proj: &str, start: usize, len: usize| src.rows(&format!("{a}{proj}.weight"), start, len);
    let qkv = HostTensor::cat_rows(&[
        rows("q_proj", q0, qn)?,
        rows("k_proj", kv_rank * kv_rows, kv_rows)?,
        rows("v_proj", kv_rank * kv_rows, kv_rows)?,
        index,
    ])?;
    let qkv_rows = qn + 2 * kv_rows + d.index_qk_rows;
    expect_shape("qkv_proj", &qkv, &[qkv_rows, d.hidden])?;
    let o_proj = format!("{a}o_proj.weight");
    Ok(QsaWeights {
        qkv_proj: src.half(&qkv)?,
        o_proj: row_parallel(src, &o_proj, d.hidden, d.heads * d.head_dim / tp.world)?,
        q_norm: src.replicated(&format!("{a}q_norm.weight"), &[d.head_dim])?,
        k_norm: src.replicated(&format!("{a}k_norm.weight"), &[d.head_dim])?,
        indexer_q_layernorm: src.replicated(
            &format!("{a}indexer.q_layernorm.weight"),
            &[d.index_head_dim],
        )?,
        indexer_k_layernorm: src.replicated(
            &format!("{a}indexer.k_layernorm.weight"),
            &[d.index_head_dim],
        )?,
        k_scale: src.unit_scale()?,
        v_scale: src.unit_scale()?,
        q_scale: src.unit_scale()?,
        prob_scale: src.unit_scale()?,
    })
}

/// `Qwen4ExpPLELayer`, replicated (`disable_tp=True`), with the n-gram
/// table left in the checkpoint files ([`crate::ngram`] reads it).
fn load_ple(src: &Source<'_>, p: &str, d: &Dims) -> Result<PleWeights> {
    let a = format!("{p}ple.");
    let width = d.hc_width();
    let key = src.read(&format!("{a}key_proj.weight"))?;
    let value = src.read(&format!("{a}value_proj.weight"))?;
    let kv = HostTensor::cat_rows(&[key, value])?;
    expect_shape("ple.kv_proj", &kv, &[width + d.hidden, d.hidden])?;
    let e = format!("{a}ple_embedding.");
    let scale_name = format!("{e}ngram_embedding.weight_scale");
    let scale = src.read(&scale_name)?;
    expect_shape(&scale_name, &scale, &[1])?;
    // create_fp8_scale_parameter: a float32 parameter, which the loader
    // fills with `copy_` (the checkpoint stores float32, others bfloat16).
    if !matches!(scale.dtype, DType::F32 | DType::BF16) {
        return Err(Error::new(format!(
            "{scale_name}: {:?}, expected F32 or BF16",
            scale.dtype
        )));
    }
    let buffer = |name: &str, len: usize| -> Result<Tensor> {
        let full = format!("{e}{name}");
        let host = src.read(&full)?;
        expect_shape(&full, &host, &[len])?;
        // `buffer.copy_(loaded.to(dtype=torch.long))`.
        src.upload(&host, DType::I64)
    };
    if d.hidden % d.ngram_heads != 0 {
        return Err(Error::new(format!(
            "hidden size {} over {} n-gram heads",
            d.hidden, d.ngram_heads
        )));
    }
    let head_dim = (d.hidden / d.ngram_heads) as i64;
    Ok(PleWeights {
        kv_proj: src.half(&kv)?,
        norm_key: src.replicated(&format!("{a}norm_key.weight"), &[width])?,
        norm_query: src.replicated(&format!("{a}norm_query.weight"), &[width])?,
        norm_conv: src.replicated(&format!("{a}norm_conv.weight"), &[width])?,
        conv1d: src.replicated(&format!("{a}conv1d.weight"), &[width, 1, d.ple_conv_kernel])?,
        ngram_weight: Tensor::empty(&[0, head_dim], DType::F8E4M3, src.device)?,
        ngram_weight_scale: src.upload(&scale, DType::F32)?,
        layer_multipliers: buffer("layer_multipliers", 3)?,
        ngram_heads_vocab_sizes: buffer("ngram_heads_vocab_sizes", d.ngram_heads)?,
        ngram_heads_offsets: buffer("ngram_heads_offsets", d.ngram_heads)?,
    })
}

/// The sparse MoE block: router and shared expert as fp16 linears, routed
/// experts as NVFP4 in Humming's layout.
fn load_moe(src: &Source<'_>, p: &str, d: &Dims, repack: &WeightRepack) -> Result<MoeWeights> {
    let m = format!("{p}mlp.");
    let (s0, sn) = src.tp.shard(d.shared_intermediate)?;
    let s = format!("{m}shared_expert.");
    let gate_up = HostTensor::cat_rows(&[
        src.rows(&format!("{s}gate_proj.weight"), s0, sn)?,
        src.rows(&format!("{s}up_proj.weight"), s0, sn)?,
    ])?;
    expect_shape("shared_expert.gate_up_proj", &gate_up, &[2 * sn, d.hidden])?;
    Ok(MoeWeights {
        gate: src.replicated(&format!("{m}gate.weight"), &[d.num_experts, d.hidden])?,
        shared_expert_gate: src
            .replicated(&format!("{m}shared_expert_gate.weight"), &[1, d.hidden])?,
        shared_gate_up: src.half(&gate_up)?,
        shared_down: row_parallel(src, &format!("{s}down_proj.weight"), d.hidden, sn)?,
        experts: load_experts(src, &format!("{m}experts."), d, repack)?,
    })
}

/// A float32 scalar of the checkpoint.
fn read_f32_scalar(src: &Source<'_>, name: &str) -> Result<[u8; 4]> {
    let host = src.read(name)?;
    if host.dtype != DType::F32 || host.bytes.len() != 4 {
        return Err(Error::new(format!(
            "{name}: {:?} {:?}, expected a float32 scalar",
            host.dtype, host.shape
        )));
    }
    Ok([host.bytes[0], host.bytes[1], host.bytes[2], host.bytes[3]])
}

/// The routed experts of one layer: `FusedMoE` weight loading
/// (`_load_w13`: gate rows then up rows of this rank's intermediate shard;
/// `_load_w2`: this rank's input columns), then
/// `ModelOptNvFp4FusedMoE.process_weights_after_loading` on the Humming
/// backend: weights repacked by `weight_repack_nk`, group scales transposed
/// and permuted, `w13_weight_scale_2` = gate's global scale (the TENSOR
/// path, taken only when it equals up's in every expert).
fn load_experts(
    src: &Source<'_>,
    p: &str,
    d: &Dims,
    repack: &WeightRepack,
) -> Result<ExpertWeights> {
    let e_count = d.num_experts;
    let hidden_bytes = d.hidden / 2;
    let (i0, iln) = src.tp.shard(d.moe_intermediate)?;
    let (b0, bn) = src.tp.shard(d.moe_intermediate / 2)?;
    // Group scales cover 16 elements.
    let (g0, gn) = src.tp.shard(d.moe_intermediate / 16)?;
    let hidden_groups = d.hidden / 16;
    let mut w13 = Vec::with_capacity(e_count * 2 * iln * hidden_bytes);
    let mut w13_s = Vec::with_capacity(e_count * 2 * iln * hidden_groups);
    let mut w2 = Vec::with_capacity(e_count * d.hidden * bn);
    let mut w2_s = Vec::with_capacity(e_count * d.hidden * gn);
    let mut w13_scale_2 = Vec::with_capacity(4 * e_count);
    let mut w2_scale_2 = Vec::with_capacity(4 * e_count);
    for e in 0..e_count {
        let x = format!("{p}{e}.");
        for proj in ["gate_proj", "up_proj"] {
            let w = src.rows(&format!("{x}{proj}.weight"), i0, iln)?;
            expect_shape(&format!("{x}{proj}.weight"), &w, &[iln, hidden_bytes])?;
            w13.extend_from_slice(&w.bytes);
            let s = src.rows(&format!("{x}{proj}.weight_scale"), i0, iln)?;
            expect_shape(
                &format!("{x}{proj}.weight_scale"),
                &s,
                &[iln, hidden_groups],
            )?;
            w13_s.extend_from_slice(&s.bytes);
        }
        let down = src.read(&format!("{x}down_proj.weight"))?;
        expect_shape(
            &format!("{x}down_proj.weight"),
            &down,
            &[d.hidden, d.moe_intermediate / 2],
        )?;
        w2.extend_from_slice(&down.narrow(1, b0, bn)?.bytes);
        let down_s = src.read(&format!("{x}down_proj.weight_scale"))?;
        expect_shape(
            &format!("{x}down_proj.weight_scale"),
            &down_s,
            &[d.hidden, d.moe_intermediate / 16],
        )?;
        w2_s.extend_from_slice(&down_s.narrow(1, g0, gn)?.bytes);
        let gate_2 = read_f32_scalar(src, &format!("{x}gate_proj.weight_scale_2"))?;
        let up_2 = read_f32_scalar(src, &format!("{x}up_proj.weight_scale_2"))?;
        if gate_2 != up_2 {
            return Err(Error::new(format!(
                "{x}: gate and up global scales differ; the reference then takes the \
                 per-channel scale_2 path, which the route does not use and the port does not have"
            )));
        }
        w13_scale_2.extend_from_slice(&gate_2);
        w2_scale_2.extend_from_slice(&read_f32_scalar(
            src,
            &format!("{x}down_proj.weight_scale_2"),
        )?);
    }
    let packed = |bytes: Vec<u8>, n: usize, k_bytes: usize| -> Result<Tensor> {
        let host = HostTensor {
            dtype: DType::U8,
            shape: vec![e_count, n, k_bytes],
            bytes,
        };
        let raw = src.raw(&host)?;
        let words = ops::view_dtype(&raw, DType::I32)?;
        repack.repack(&words)
    };
    let scales = |bytes: Vec<u8>, n: usize, groups: usize| -> Result<Tensor> {
        let permuted = permute_group_scales(&bytes, e_count, n, groups)?;
        src.raw(&HostTensor {
            dtype: DType::F8E4M3,
            shape: vec![e_count, groups, n],
            bytes: permuted,
        })
    };
    let vector = |bytes: Vec<u8>| -> Result<Tensor> {
        src.raw(&HostTensor {
            dtype: DType::F32,
            shape: vec![e_count],
            bytes,
        })
    };
    Ok(ExpertWeights {
        w13: packed(w13, 2 * iln, hidden_bytes)?,
        w2: packed(w2, d.hidden, bn)?,
        w13_scale: scales(w13_s, 2 * iln, hidden_groups)?,
        w2_scale: scales(w2_s, d.hidden, gn)?,
        w13_scale_2: vector(w13_scale_2)?,
        w2_scale_2: vector(w2_scale_2)?,
    })
}

/// A row-parallel layer (`RowParallelLinear`): this rank's `inputs` of the
/// columns of `name`, for `outputs` outputs.
fn row_parallel(src: &Source<'_>, name: &str, outputs: usize, inputs: usize) -> Result<Tensor> {
    let weight = src.sharded(name, 1)?;
    expect_shape(name, &weight, &[outputs, inputs])?;
    src.half(&weight)
}

/// [`rotary_cos_sin_cache`] of the QSA layers.
fn text_rotary_cos_sin(config: &TextConfig, device: Device) -> Result<Tensor> {
    let base = config
        .rope_parameters
        .as_ref()
        .map(|r| r.rope_theta)
        .ok_or_else(|| Error::new("QSA layers without rope_parameters"))?;
    let positions = config.max_position_embeddings * MROPE_POSITIONS_FACTOR;
    rotary_cos_sin_cache(config.rotary_dim(), base, positions, device)
}

/// `RotaryEmbedding._compute_cos_sin_cache` on the device, cast to the
/// model dtype: `inv_freq = 1.0 / (base ** (arange(0, rotary_dim, 2) /
/// rotary_dim))`, `freqs = einsum("i,j -> ij", arange(max_position),
/// inv_freq)`, `cat(cos, sin)`. The reference builds the model under the
/// target device, so these run on the GPU with the same libtorch kernels.
pub(crate) fn rotary_cos_sin_cache(
    rotary_dim: i64,
    base: f64,
    positions: i64,
    device: Device,
) -> Result<Tensor> {
    let idx = ops::arange_start_step(0, rotary_dim, 2, DType::F32, device)?;
    let exponent = ops::div_scalar(&idx, rotary_dim as f64)?;
    let powers = ops::scalar_pow(base, &exponent)?;
    // `1.0 / x` is `x.reciprocal() * 1.0` (Tensor.__rtruediv__).
    let inv_freq = ops::mul_scalar(&ops::reciprocal(&powers)?, 1.0)?;
    let t = ops::arange(positions, DType::F32, device)?;
    let freqs = ops::einsum("i,j -> ij", &[&t, &inv_freq])?;
    let cache = ops::cat(&[&ops::cos(&freqs)?, &ops::sin(&freqs)?], -1)?;
    ops::to_dtype(&cache, PARAM_DTYPE)
}
