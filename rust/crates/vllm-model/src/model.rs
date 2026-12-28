// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The text model on one rank: `Qwen4ExpModel.forward` of the route
//! (`qwen4_exp/nvidia/model.py`) from the token embeddings through all
//! decoder layers to the final hyper-connection mixer, which consumes the
//! pending combine and returns the single stream the sampler reads, and
//! `compute_logits` (`LogitsProcessor` of
//! `model_executor/layers/logits_processor.py`): the LM head on this rank's
//! vocabulary rows, all-gathered across the TP group. The route runs
//! without pipeline parallelism, HC sequence parallelism, deepstack
//! embeddings and the looped core.
//!
//! As in the reference's model runner, the token embeddings
//! (`prepare_inputs_embeds`) and the n-gram rows (`stage_checkpoint_rows`,
//! for which the host reads the disk) come before the forward
//! ([`TextModel::embed`]). The forward itself runs on the GPU alone.

use vllm_loader::Checkpoint;
use vllm_sys::dist::{GroupCommunicator, TpCommunicator};
use vllm_sys::{DType, Device, Error, Result, Tensor};

use crate::config::TextConfig;
use crate::cores::{Core, CoreRecorder, Cores};
use crate::decoder::{DecoderLayer, HcState, Mixer, MixerStep, PleStep};
use crate::dflash::{SharedLayers, TargetHead};
use crate::embedding::{vocab_parallel_embedding, VocabShard, DEFAULT_VOCAB_PADDING_SIZE};
use crate::gdn::{GdnLayer, GdnMetadata, GdnState};
use crate::hc::{GatedResidual, GatedResidualWeights};
use crate::humming::HummingDispatch;
use crate::moe::MoeBlock;
use crate::ngram::{NgramEmbedding, NgramRows, NgramTable};
use crate::ops;
use crate::ple::{PleLayer, PleMetadata, PleState};
use crate::qsa::{KvCacheDtype, QsaCache, QsaLayer, QsaMetadata};
use crate::qsa_prefill::FastPrefill;
use crate::runtime::Runtime;
use crate::sequence_parallel::SharedRows;
use crate::step_buffer::{StepBuffer, StepSignature};
use crate::weights::{MixerWeights, ModelWeights, TpRank, PARAM_DTYPE};

/// Module path of the text model in the reference.
pub const TEXT_MODEL: &str = "language_model.model";
/// Module path of the token embedding.
pub const EMBED_TOKENS: &str = "language_model.model.embed_tokens";
/// Module path of the final mixer.
pub const FINAL_MIXER: &str = "language_model.model.hyper_connection_mixer";
/// Module path of the logits processor.
pub const LOGITS_PROCESSOR: &str = "language_model.logits_processor";

/// `hyper_connection_mixer.combine_and_mix(hidden_states, block_output,
/// injection)` after the last layer: the sampled single stream
/// `[tokens, hidden]` (the text model's output). `aux` are the step's
/// auxiliary states, which only an observer sees here, behind the stream.
pub fn final_mix(
    rt: &Runtime,
    mixer: &GatedResidual,
    state: HcState,
    aux: &[Tensor],
    shared: Option<(SharedRows, &TpCommunicator)>,
) -> Result<Tensor> {
    let Some(pending) = state.pending else {
        return Err(Error::new(
            "the final mixer needs the last layer's pending output",
        ));
    };
    let mixed = mixer.combine_and_mix(
        rt,
        &state.hidden_states,
        &pending.block_output,
        pending.injection.as_ref(),
    )?;
    let sampled = match shared {
        Some((rows, comm)) => rows.gather(comm, &mixed.block_input)?,
        None => mixed.block_input,
    };
    if rt.observing() {
        let mut outputs = vec![&sampled];
        outputs.extend(aux);
        rt.observe(TEXT_MODEL, &outputs)?;
    }
    Ok(sampled)
}

/// `compute_logits(hidden_states[logits_indices])`: the logits `[rows,
/// vocab_size]` of the int64 `logits_indices` rows, from this rank's
/// `lm_head` rows all-gathered along the vocabulary and cut to
/// `vocab_size` (`logits[..., :org_vocab_size]`).
pub fn compute_logits(
    rt: &Runtime,
    comm: &TpCommunicator,
    lm_head: &Tensor,
    hidden_states: &Tensor,
    logits_indices: &Tensor,
    vocab_size: i64,
) -> Result<Tensor> {
    let local = local_logits(lm_head, hidden_states, logits_indices)?;
    let logits = gather_logits(comm, &local, vocab_size)?;
    if rt.observing() {
        rt.observe(LOGITS_PROCESSOR, &[&logits])?;
    }
    Ok(logits)
}

/// The first half of [`compute_logits`]: this rank's `lm_head` rows applied
/// to the `logits_indices` rows.
fn local_logits(
    lm_head: &Tensor,
    hidden_states: &Tensor,
    logits_indices: &Tensor,
) -> Result<Tensor> {
    if logits_indices.dtype()? != DType::I64 {
        return Err(Error::new("logits indices must be int64"));
    }
    let rows = ops::index(hidden_states, &[Some(logits_indices)])?;
    ops::linear(&rows, lm_head)
}

/// The second half of [`compute_logits`]: the ranks' parts side by side, cut
/// to `vocab_size`.
pub(crate) fn gather_logits(
    comm: &TpCommunicator,
    local: &Tensor,
    vocab_size: i64,
) -> Result<Tensor> {
    let gathered = if comm.world_size() > 1 {
        comm.all_gather(local, -1)?
    } else {
        local.shallow_clone()?
    };
    let width = *gathered
        .sizes()?
        .last()
        .ok_or_else(|| Error::new("logits without a vocabulary dimension"))?;
    if width < vocab_size {
        return Err(Error::new(format!(
            "{width} gathered logits for a vocabulary of {vocab_size}"
        )));
    }
    ops::slice(&gathered, -1, None, Some(vocab_size))
}

/// A layer's mixer state in the KV-cache pages.
#[derive(Debug)]
pub enum MixerCache {
    /// A GDN layer's conv and SSM state, read with the metadata of GDN
    /// KV-cache group `group`.
    Gdn { state: GdnState, group: usize },
    /// A QSA layer's caches.
    Qsa(QsaCache),
}

/// The KV-cache views of one decoder layer.
#[derive(Debug)]
pub struct LayerCache {
    pub mixer: MixerCache,
    /// The conv state of the layer's PLE, for a layer with one.
    pub ple: Option<PleState>,
}

/// The step's tokens, as the model runner prepares them.
#[derive(Debug, Clone, Copy)]
pub struct StepTokens<'a> {
    /// int32 `[tokens]`.
    pub input_ids: &'a Tensor,
    /// int32 `[max_num_seqs + 1]`: the n-gram embedding's query_start_loc,
    /// whose entries past the step's requests hold the step's tokens.
    pub query_start_loc: &'a Tensor,
    /// int32 `[max_num_seqs, ngram_size - 1]`: each request's tokens before
    /// the step, then rows of eos.
    pub ngram_context: &'a Tensor,
    /// The embeddings of images among the step's tokens.
    pub images: &'a [ImageEmbeds],
}

/// Where [`TextModel::embed`] puts a step's embeddings
/// (`encoder_runner.inputs_embeds` and the staged rows of each
/// `Qwen4ExpNGramEmbedding`).
#[derive(Debug)]
pub struct EmbedBuffers {
    hidden: i64,
    embeds: StepBuffer,
    /// Per layer, for one with PLE.
    ngrams: Vec<Option<StepBuffer>>,
}

impl EmbedBuffers {
    /// The first `rows` rows, those of `step` in front: what is behind them
    /// is of earlier steps.
    pub fn with_rows(&self, step: &StepEmbeds, rows: i64) -> Result<StepEmbeds> {
        let front = |buffer: &StepBuffer, of_step: &Tensor| match of_step.sizes()?[..] {
            [tokens, width] if tokens <= rows => buffer.front(&[rows, width]),
            ref sizes => Err(Error::new(format!("{rows} rows for embeddings {sizes:?}"))),
        };
        let ngrams = (self.ngrams.iter().zip(&step.ngrams)).map(|pair| match pair {
            (Some(buffer), Some(of_step)) => front(buffer, of_step).map(Some),
            _ => Ok(None),
        });
        Ok(StepEmbeds {
            embeds: front(&self.embeds, &step.embeds)?,
            ngrams: ngrams.collect::<Result<_>>()?,
        })
    }
}

/// What the forward reads of a step's tokens: views of [`EmbedBuffers`].
#[derive(Debug)]
pub struct StepEmbeds {
    /// fp16 `[tokens, hidden]`, with the images in the place of the tokens
    /// that stand for them.
    pub embeds: Tensor,
    /// float8_e4m3fn `[tokens, ple_embed_dim]` of each layer with PLE.
    pub ngrams: Vec<Option<Tensor>>,
}

/// The step's inputs to the text model.
#[derive(Debug, Clone, Copy)]
pub struct ModelStep<'a> {
    pub embeds: &'a StepEmbeds,
    /// The int64 `[3, rows]` view of the rope position buffer.
    pub positions: &'a Tensor,
    /// `is_padding`: bool `[rows]`, true for the rows of the embeddings and
    /// the positions behind the step's tokens. None if there are no such rows.
    pub padding: Option<&'a Tensor>,
    /// The metadata of each GDN KV-cache group.
    pub gdn: &'a [GdnMetadata],
    /// The metadata of the PLE group, for a model with PLE layers.
    pub ple: Option<&'a PleMetadata>,
    /// The metadata of the QSA layers, for a model with them.
    pub qsa: Option<&'a QsaMetadata>,
    /// This rank's DCP group, with decode context parallelism.
    pub dcp: Option<&'a GroupCommunicator>,
}

impl ModelStep<'_> {
    /// The step's tokens, as its metadata have them.
    fn num_tokens(&self) -> Option<i64> {
        (self.gdn.first().map(GdnMetadata::num_tokens)).or(self.qsa.map(QsaMetadata::num_tokens))
    }

    /// What the graphs around the cores keep of the step: they take the rest
    /// of it anew each time ([`TextModel::run_core`]).
    pub fn piece_signature(&self) -> Result<StepSignature> {
        let mut signature = StepSignature::default();
        self.sign_rows(&mut signature)?;
        if let Some(padding) = self.padding {
            signature.tensor("padding", padding)?;
        }
        Ok(signature)
    }

    fn sign_rows(&self, signature: &mut StepSignature) -> Result<()> {
        signature.tensor("embeddings", &self.embeds.embeds)?;
        for rows in self.embeds.ngrams.iter().flatten() {
            signature.tensor("n-gram rows", rows)?;
        }
        signature.tensor("positions", self.positions)
    }

    /// What a CUDA graph of the step's forward would keep of the step. None
    /// if a request of the step does not verify drafts: then the forward
    /// makes tensors of its own from what the host knows of the step.
    pub fn signature(&self) -> Result<Option<StepSignature>> {
        let mut signature = StepSignature::default();
        self.sign_rows(&mut signature)?;
        let mut verifies = self.padding.is_none();
        for gdn in self.gdn {
            verifies &= gdn.sign(&mut signature)?;
        }
        if let Some(ple) = self.ple {
            verifies &= ple.sign(&mut signature)?;
        }
        if let Some(qsa) = self.qsa {
            verifies &= qsa.sign(&mut signature)?;
        }
        Ok(verifies.then_some(signature))
    }
}

/// Embeddings `[n, hidden]` of an image, from the vision tower, for the `n`
/// tokens of the step from `start` on that stand for them.
#[derive(Debug)]
pub struct ImageEmbeds {
    pub start: i64,
    pub embeds: Tensor,
}

/// What a text model returns for a step.
#[derive(Debug)]
pub struct ModelOutput {
    /// `[tokens, hidden]`, with Qwen4 the sampled single stream.
    pub hidden_states: Tensor,
    /// `aux_hidden_states`: per layer of [`TextModel::with_aux_layers`], in
    /// layer order, the input of its mixer `[tokens, hidden]`; with Muse
    /// Glimmer what [`with_aux_layers`] of its model says. The draft model
    /// reads them.
    ///
    /// [`with_aux_layers`]: crate::muse::MuseModel::with_aux_layers
    pub aux_hidden_states: Vec<Tensor>,
}

impl ModelOutput {
    /// All its tensors, by the same work on each.
    fn each(&self, work: impl Fn(&Tensor) -> Result<Tensor>) -> Result<Self> {
        Ok(Self {
            hidden_states: work(&self.hidden_states)?,
            aux_hidden_states: (self.aux_hidden_states.iter())
                .map(work)
                .collect::<Result<_>>()?,
        })
    }

    /// Another handle on the same tensors.
    pub fn shallow_clone(&self) -> Result<Self> {
        self.each(Tensor::shallow_clone)
    }

    /// Tensors of the same shapes, uninitialized.
    pub fn empty_like(&self) -> Result<Self> {
        self.each(ops::empty_like)
    }

    /// The rows of the first `tokens` tokens: views.
    pub fn first(&self, tokens: i64) -> Result<Self> {
        self.each(|t| ops::narrow(t, 0, 0, tokens))
    }

    /// Copies `other`, of the same shapes, into these tensors.
    pub fn copy_from(&self, other: &Self) -> Result<()> {
        if self.aux_hidden_states.len() != other.aux_hidden_states.len() {
            return Err(Error::new("outputs with different auxiliary states"));
        }
        ops::copy_(&self.hidden_states, &other.hidden_states, false)?;
        (self.aux_hidden_states.iter().zip(&other.aux_hidden_states))
            .try_for_each(|(to, from)| ops::copy_(to, from, false))
    }
}

/// What the mixer and the PLE of `layer` take of `step`; `embeddings` are the
/// n-gram rows of the layer.
fn inputs_of<'a>(
    layer: &DecoderLayer<'_>,
    cache: &'a LayerCache,
    step: &ModelStep<'a>,
    embeddings: Option<&'a Tensor>,
) -> Result<(MixerStep<'a>, Option<PleStep<'a>>)> {
    let missing = |what: &str| Error::new(format!("{}: {what}", layer.name()));
    let mixer = match &cache.mixer {
        MixerCache::Gdn { state, group } => MixerStep::Gdn {
            state,
            meta: (step.gdn.get(*group))
                .ok_or_else(|| missing(&format!("no metadata for GDN group {group}")))?,
        },
        MixerCache::Qsa(cache) => MixerStep::Qsa {
            cache,
            meta: step.qsa.ok_or_else(|| missing("no QSA metadata"))?,
            positions: step.positions,
            dcp: step.dcp,
        },
    };
    let ple = match (embeddings, &cache.ple) {
        (Some(embeddings), Some(state)) => Some(PleStep {
            embeddings,
            state,
            meta: step.ple.ok_or_else(|| missing("no PLE metadata"))?,
        }),
        (None, None) => None,
        (Some(_), None) => return Err(missing("no PLE state in the layer's cache")),
        (None, Some(_)) => return Err(missing("a PLE state for a layer without PLE")),
    };
    Ok((mixer, ple))
}

/// `Qwen4ExpModel` and the LM head on one rank. The hyper-connections hold
/// handles on the weights; the other modules borrow them.
#[derive(Debug)]
pub struct TextModel<'w, 'c> {
    embed_tokens: &'w Tensor,
    vocab: VocabShard,
    vocab_size: i64,
    hidden: i64,
    hc_count: i64,
    layers: Vec<DecoderLayer<'w>>,
    /// The n-gram embedding of each layer with PLE, `None` for the others.
    ngrams: Vec<Option<NgramEmbedding<'w, 'c>>>,
    final_mixer: GatedResidual,
    lm_head: &'w Tensor,
    /// `aux_hidden_state_layers`: the layers whose mixer input the forward
    /// returns, sorted.
    aux_layers: Vec<usize>,
    /// `--enable-hc-sp` with several ranks: they share out the rows of the
    /// multi-stream state in a long prefill.
    shares_rows: bool,
}

impl<'w, 'c> TextModel<'w, 'c> {
    /// The width of the hidden states.
    pub fn hidden_size(&self) -> i64 {
        self.hidden
    }

    /// The model of rank `tp` over `weights`, loaded from `ckpt` (whose FP8
    /// n-gram tables stay on disk) with the Humming kernels of `dispatch`.
    pub fn new(
        config: &TextConfig,
        tp: TpRank,
        weights: &'w ModelWeights,
        ckpt: &'c Checkpoint,
        dispatch: &'w HummingDispatch,
        rt: &Runtime,
    ) -> Result<Self> {
        if weights.layers.len() != config.layer_types.len() {
            return Err(Error::new(format!(
                "{} layers of weights for {} layers",
                weights.layers.len(),
                config.layer_types.len()
            )));
        }
        let hc = |name: String, w: &GatedResidualWeights, use_combine: bool| {
            Ok::<_, Error>(GatedResidual::new(
                name,
                config.hc_count,
                config.hc_lowrank,
                config.rms_norm_eps,
                use_combine,
                w.shallow_clone()?,
            ))
        };
        let mut layers = Vec::with_capacity(weights.layers.len());
        let mut ngrams = Vec::with_capacity(weights.layers.len());
        for (l, w) in weights.layers.iter().enumerate() {
            let name = format!("{TEXT_MODEL}.layers.{l}");
            let mixer = match &w.mixer {
                MixerWeights::Gdn(gdn) => Mixer::Gdn(GdnLayer::new(
                    format!("{name}.linear_attn"),
                    config,
                    tp,
                    gdn,
                    &dispatch.dense,
                    rt,
                )?),
                MixerWeights::Qsa(qsa) => {
                    let cos_sin = weights.rotary_cos_sin.as_ref().ok_or_else(|| {
                        Error::new(format!("{name}: QSA layer without the rotary cache"))
                    })?;
                    Mixer::Qsa(QsaLayer::new(
                        format!("{name}.self_attn"),
                        config,
                        tp,
                        qsa,
                        cos_sin,
                        &dispatch.dense,
                        rt,
                    )?)
                }
            };
            let (ple, ngram) = match &w.ple {
                Some(p) => {
                    let table = NgramTable::open(ckpt, config, l, p)?;
                    (
                        Some(PleLayer::new(format!("{name}.ple"), config, p)?),
                        Some(NgramEmbedding::new(
                            format!("{name}.ple.ple_embedding"),
                            config,
                            p,
                            table,
                        )?),
                    )
                }
                None => (None, None),
            };
            let moe = MoeBlock::new(format!("{name}.mlp"), config, tp, &w.mlp, &dispatch.moe, rt)?;
            let attn_hc = hc(format!("{name}.attn_hyper_connection"), &w.attn_hc, true)?;
            let mlp_hc = hc(format!("{name}.mlp_hyper_connection"), &w.mlp_hc, true)?;
            layers.push(DecoderLayer::new(name, attn_hc, mlp_hc, ple, mixer, moe));
            ngrams.push(ngram);
        }
        Ok(Self {
            embed_tokens: &weights.embed_tokens,
            vocab: VocabShard::new(
                config.vocab_size,
                DEFAULT_VOCAB_PADDING_SIZE,
                tp.rank as i64,
                tp.world as i64,
            )?,
            vocab_size: config.vocab_size,
            hidden: config.hidden_size,
            hc_count: config.hc_count,
            layers,
            ngrams,
            final_mixer: hc(FINAL_MIXER.to_owned(), &weights.final_mixer, false)?,
            lm_head: &weights.lm_head,
            aux_layers: Vec::new(),
            shares_rows: false,
        })
    }

    /// Where the rows of the n-gram tables come from: at first from the files.
    /// [`NgramRows::Memory`] loads this rank's share of the tables, which takes
    /// a while; all ranks have to choose the same.
    pub fn with_ngram_rows(mut self, comm: &TpCommunicator, rows: NgramRows) -> Result<Self> {
        if rows == NgramRows::Memory {
            for ngram in self.ngrams.iter_mut().flatten() {
                ngram.load(comm)?;
            }
        }
        Ok(self)
    }

    /// The prefill ways of mode `fast` (`QWEN4_SM75_TUNING=1` and
    /// `--enable-hc-sp`), for a model on `world` ranks over a cache of
    /// `kv_dtype`. Decode steps compute what they compute without it.
    pub fn with_sm75_tuning(
        mut self,
        kv_dtype: KvCacheDtype,
        world: usize,
        device: Device,
    ) -> Result<Self> {
        let prefill = FastPrefill::new(kv_dtype, device)?;
        self.shares_rows = world > 1;
        for layer in &mut self.layers {
            layer.tune_sm75(&prefill, self.shares_rows)?;
        }
        Ok(self)
    }

    /// `set_aux_hidden_state_layers`: the forward also returns the mixer
    /// inputs of `layers`, for a draft that names the layers before them
    /// (`target_layer_ids` of a DFlash config, one less each).
    pub fn with_aux_layers(mut self, layers: &[usize]) -> Result<Self> {
        if let Some(layer) = layers.iter().find(|&&l| l >= self.layers.len()) {
            return Err(Error::new(format!(
                "auxiliary states of layer {layer} of {}",
                self.layers.len()
            )));
        }
        self.aux_layers = layers.to_vec();
        self.aux_layers.sort_unstable();
        self.aux_layers.dedup();
        Ok(self)
    }

    pub fn layers(&self) -> &[DecoderLayer<'w>] {
        &self.layers
    }

    /// What the reference's startup run of `num_tokens` tokens leaves
    /// behind with DCP: each QSA layer keeps the DCP correction's kernel
    /// variant of that run ([`QsaLayer::prime_dcp_context`]).
    pub fn prime_dcp_contexts(
        &self,
        rt: &Runtime,
        dcp: &GroupCommunicator,
        num_tokens: i64,
    ) -> Result<()> {
        let world =
            i64::try_from(dcp.world_size()).map_err(|_| Error::new("DCP world size too large"))?;
        let rank = i64::try_from(dcp.rank()).map_err(|_| Error::new("DCP rank too large"))?;
        for layer in &self.layers {
            if let Mixer::Qsa(qsa) = layer.mixer() {
                qsa.prime_dcp_context(rt, num_tokens, world, rank)?;
            }
        }
        Ok(())
    }

    /// Buffers for the embeddings of steps of up to `max_num_tokens` tokens.
    pub fn embed_buffers(&self, max_num_tokens: i64, device: Device) -> Result<EmbedBuffers> {
        Ok(EmbedBuffers {
            hidden: self.hidden,
            embeds: StepBuffer::new(max_num_tokens * self.hidden, PARAM_DTYPE, device)?,
            ngrams: self
                .ngrams
                .iter()
                .map(|ngram| {
                    ngram
                        .as_ref()
                        .map(|n| n.buffer(max_num_tokens, device))
                        .transpose()
                })
                .collect::<Result<_>>()?,
        })
    }

    /// `prepare_inputs_embeds` and `stage_checkpoint_rows`: the embeddings
    /// of the step's tokens and the n-gram rows of the layers with PLE, in
    /// `buffers`. The host waits for the n-gram ids if their rows come from
    /// the files.
    pub fn embed(
        &self,
        rt: &Runtime,
        comm: &TpCommunicator,
        tokens: &StepTokens<'_>,
        buffers: &EmbedBuffers,
    ) -> Result<StepEmbeds> {
        if buffers.hidden != self.hidden || buffers.ngrams.len() != self.ngrams.len() {
            return Err(Error::new("the embedding buffers of another model"));
        }
        let own = vocab_parallel_embedding(comm, tokens.input_ids, self.embed_tokens, &self.vocab)?;
        if rt.observing() {
            rt.observe(EMBED_TOKENS, &[&own])?;
        }
        let embeds = buffers.embeds.put_tensor(&own)?;
        // `_merge_multimodal_embeddings`: in place of the embeddings of the
        // tokens that stand for them. The n-gram embedding still sees these
        // tokens.
        for image in tokens.images {
            let len = image.embeds.sizes()?.first().copied().unwrap_or(0);
            let rows = ops::narrow(&embeds, 0, image.start, len)?;
            ops::copy_(&rows, &image.embeds, false)?;
        }
        // All ids first: the host waits for the device once, if at all.
        let ids = self
            .ngrams
            .iter()
            .map(|ngram| {
                ngram
                    .as_ref()
                    .map(|n| {
                        n.ids(
                            rt,
                            tokens.input_ids,
                            tokens.query_start_loc,
                            tokens.ngram_context,
                        )
                    })
                    .transpose()
            })
            .collect::<Result<Vec<_>>>()?;
        let mut ngrams = Vec::with_capacity(ids.len());
        for ((ngram, ids), buffer) in self.ngrams.iter().zip(&ids).zip(&buffers.ngrams) {
            ngrams.push(match (ngram, ids, buffer) {
                (Some(ngram), Some(ids), Some(buffer)) => Some(ngram.stage(rt, comm, ids, buffer)?),
                (None, None, None) => None,
                _ => return Err(Error::new("the embedding buffers of another model")),
            });
        }
        Ok(StepEmbeds { embeds, ngrams })
    }

    /// `Qwen4ExpModel.forward` of one step: the sampled single stream and
    /// the auxiliary states, with the layers' states and caches in `caches`
    /// (one per layer) updated.
    pub fn forward(
        &self,
        rt: &Runtime,
        comm: &TpCommunicator,
        caches: &[LayerCache],
        step: &ModelStep<'_>,
    ) -> Result<ModelOutput> {
        self.run(rt, comm, caches, step, None)
    }

    /// The forward without its cores, for the graphs around them: `recorder`
    /// gets each in the order in which [`TextModel::run_core`] has to run
    /// them between the graphs.
    pub fn forward_in_pieces(
        &self,
        rt: &Runtime,
        comm: &TpCommunicator,
        caches: &[LayerCache],
        step: &ModelStep<'_>,
        recorder: &mut dyn CoreRecorder,
    ) -> Result<ModelOutput> {
        if self.shares_rows {
            return Err(Error::new(
                "the ranks share out the rows of a long step, which graphs with padded rows cannot",
            ));
        }
        self.run(rt, comm, caches, step, Some(recorder))
    }

    /// Runs the core of layer `layer` that [`TextModel::forward_in_pieces`]
    /// left out, for the requests of `step`.
    pub fn run_core(
        &self,
        rt: &Runtime,
        comm: &TpCommunicator,
        caches: &[LayerCache],
        step: &ModelStep<'_>,
        layer: usize,
        core: &Core,
    ) -> Result<()> {
        let (Some(of_layer), Some(cache)) = (self.layers.get(layer), caches.get(layer)) else {
            return Err(Error::new(format!("a core of layer {layer}")));
        };
        let embeddings = step.embeds.ngrams.get(layer).and_then(Option::as_ref);
        let (mixer_step, ple_step) = inputs_of(of_layer, cache, step, embeddings)?;
        of_layer.run_core(rt, comm, core, mixer_step, ple_step)
    }

    fn run(
        &self,
        rt: &Runtime,
        comm: &TpCommunicator,
        caches: &[LayerCache],
        step: &ModelStep<'_>,
        mut recorder: Option<&mut dyn CoreRecorder>,
    ) -> Result<ModelOutput> {
        if caches.len() != self.layers.len() {
            return Err(Error::new(format!(
                "{} layer caches for {} layers",
                caches.len(),
                self.layers.len()
            )));
        }
        if step.embeds.ngrams.len() != self.layers.len() {
            return Err(Error::new(format!(
                "n-gram rows for {} of {} layers",
                step.embeds.ngrams.len(),
                self.layers.len()
            )));
        }
        let embeds = &step.embeds.embeds;
        let tokens = embeds.sizes()?.first().copied().unwrap_or(0);
        let rows = match step.padding {
            Some(padding) => padding.numel()?,
            None => step.num_tokens().unwrap_or(tokens),
        };
        if rows != tokens {
            return Err(Error::new(format!(
                "embeddings of {tokens} rows, expected {rows}"
            )));
        }
        // One mask for the routing of all layers.
        let no_padding;
        let padding = match step.padding {
            Some(padding) => padding,
            None => {
                no_padding = ops::full(&[rows], 0.0, DType::Bool, embeds.device()?)?;
                &no_padding
            }
        };
        let shared = (self.shares_rows)
            .then(|| SharedRows::of_step(tokens))
            .flatten();
        let mut hc_state = HcState::new(match shared {
            Some(rows) => ops::repeat(&rows.shard(comm, embeds)?, &[1, self.hc_count])?,
            None => ops::repeat(embeds, &[1, self.hc_count])?,
        });
        let mut aux = Vec::with_capacity(self.aux_layers.len());
        for (l, ((layer, cache), embeddings)) in self
            .layers
            .iter()
            .zip(caches)
            .zip(&step.embeds.ngrams)
            .enumerate()
        {
            let (mixer_step, ple_step) = inputs_of(layer, cache, step, embeddings.as_ref())?;
            let mut cores = Cores {
                layer: l,
                recorder: match &mut recorder {
                    Some(recorder) => Some(&mut **recorder),
                    None => None,
                },
            };
            let wanted = self.aux_layers.binary_search(&l).is_ok();
            hc_state = layer.forward(
                rt,
                comm,
                hc_state,
                mixer_step,
                ple_step,
                wanted.then_some(&mut aux),
                shared,
                Some(padding),
                &mut cores,
            )?;
        }
        Ok(ModelOutput {
            hidden_states: final_mix(
                rt,
                &self.final_mixer,
                hc_state,
                &aux,
                shared.map(|rows| (rows, comm)),
            )?,
            aux_hidden_states: aux,
        })
    }

    /// The embedding and the head as a draft model shares them.
    pub fn target_head(&self) -> TargetHead<'w> {
        TargetHead {
            layers: SharedLayers::Half {
                embed_tokens: self.embed_tokens,
                lm_head: self.lm_head,
            },
            vocab: self.vocab,
            vocab_size: self.vocab_size,
        }
    }

    /// The logits `[rows, vocab_size]` of the int64 `logits_indices` rows
    /// of the forward's output.
    pub fn compute_logits(
        &self,
        rt: &Runtime,
        comm: &TpCommunicator,
        hidden_states: &Tensor,
        logits_indices: &Tensor,
    ) -> Result<Tensor> {
        compute_logits(
            rt,
            comm,
            self.lm_head,
            hidden_states,
            logits_indices,
            self.vocab_size,
        )
    }

    /// This rank's part of the logits of every row of `hidden_states`, for
    /// [`TextModel::gather_logits`]. Prompt logprobs gather a chunk's rows in
    /// pieces: the whole chunk's logits need several times their own size.
    pub fn local_logits(&self, rt: &Runtime, hidden_states: &Tensor) -> Result<Tensor> {
        let rows = hidden_states.sizes()?[0];
        let indices = ops::arange(rows, DType::I64, rt.device())?;
        local_logits(self.lm_head, hidden_states, &indices)
    }

    /// The logits `[rows, vocab_size]` of rows of [`TextModel::local_logits`].
    pub fn gather_logits(&self, comm: &TpCommunicator, local: &Tensor) -> Result<Tensor> {
        gather_logits(comm, local, self.vocab_size)
    }
}
