// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! `Qwen4ExpDecoderLayer.forward` on the route (`qwen4_exp/nvidia/model.py`):
//! the attention hyper-connection, the PLE layer where the layer has one,
//! the mixer, the MLP hyper-connection and the MoE block. The combine of a
//! layer's output into the multi-stream state is delayed into the next
//! layer's mix, so a layer passes on its state with the pending block output
//! and injection. The input of a layer's mixer is what DFlash reads of the
//! layer (`dflash_aux_states`); the text model keeps it for the layers the
//! draft names. The route runs without HC or MoE sequence parallelism,
//! deepstack embeddings and the looped core.

use vllm_sys::dist::{GroupCommunicator, TpCommunicator};
use vllm_sys::{Error, Result, Tensor};

use crate::gdn::{GdnLayer, GdnMetadata, GdnState};
use crate::hc::GatedResidual;
use crate::moe::MoeBlock;
use crate::ple::{PleLayer, PleMetadata, PleState};
use crate::qsa::{QsaCache, QsaLayer, QsaMetadata};
use crate::runtime::Runtime;

/// The multi-stream state between layers: `(hidden_states, block_output,
/// injection)` of the reference, the last two not yet combined.
#[derive(Debug)]
pub struct HcState {
    pub hidden_states: Tensor,
    pub pending: Option<Pending>,
}

/// A block output not yet combined into the multi-stream state.
#[derive(Debug)]
pub struct Pending {
    pub block_output: Tensor,
    pub injection: Option<Tensor>,
}

impl HcState {
    /// The state entering the first layer: the embeddings repeated per HC
    /// stream (`hidden_states.repeat(1, hc_count)`).
    pub fn new(hidden_states: Tensor) -> Self {
        Self {
            hidden_states,
            pending: None,
        }
    }
}

/// The mixer of a layer.
#[derive(Debug)]
pub enum Mixer<'w> {
    Gdn(GdnLayer<'w>),
    Qsa(QsaLayer<'w>),
}

/// The step's inputs of a layer's mixer.
#[derive(Debug, Clone, Copy)]
pub enum MixerStep<'a> {
    Gdn {
        state: &'a GdnState,
        meta: &'a GdnMetadata,
    },
    /// The layer's caches, the step's metadata, the int64 `[3, n]` view
    /// of the rope positions and, with DCP, this rank's DCP group.
    Qsa {
        cache: &'a QsaCache,
        meta: &'a QsaMetadata,
        positions: &'a Tensor,
        dcp: Option<&'a GroupCommunicator>,
    },
}

/// The step's inputs of a layer's PLE: the looked-up FP8 n-gram embeddings
/// of the tokens, the conv state and the metadata of the PLE group.
#[derive(Debug, Clone, Copy)]
pub struct PleStep<'a> {
    pub embeddings: &'a Tensor,
    pub state: &'a PleState,
    pub meta: &'a PleMetadata,
}

/// One decoder layer on one rank.
#[derive(Debug)]
pub struct DecoderLayer<'w> {
    /// The reference's module path, e.g. `language_model.model.layers.1`.
    name: String,
    attn_hc: GatedResidual,
    mlp_hc: GatedResidual,
    ple: Option<PleLayer<'w>>,
    mixer: Mixer<'w>,
    moe: MoeBlock<'w>,
}

impl<'w> DecoderLayer<'w> {
    pub fn new(
        name: String,
        attn_hc: GatedResidual,
        mlp_hc: GatedResidual,
        ple: Option<PleLayer<'w>>,
        mixer: Mixer<'w>,
        moe: MoeBlock<'w>,
    ) -> Self {
        Self {
            name,
            attn_hc,
            mlp_hc,
            ple,
            mixer,
            moe,
        }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn has_ple(&self) -> bool {
        self.ple.is_some()
    }

    pub fn mixer(&self) -> &Mixer<'w> {
        &self.mixer
    }

    /// The layer's forward. Returns the new state with this layer's MoE
    /// output pending, and appends the mixer's input `[tokens, hidden]` to
    /// `aux`, if given.
    pub fn forward(
        &self,
        rt: &Runtime,
        comm: &TpCommunicator,
        state: HcState,
        mixer_step: MixerStep<'_>,
        ple_step: Option<PleStep<'_>>,
        aux: Option<&mut Vec<Tensor>>,
    ) -> Result<HcState> {
        let HcState {
            mut hidden_states,
            mut pending,
        } = state;
        match (&self.ple, ple_step) {
            (Some(ple), Some(step)) => {
                // PLE adds directly to the multi-stream state: materialize
                // the pending combine first.
                if let Some(p) = pending.take() {
                    hidden_states = self.attn_hc.combine(
                        rt,
                        &hidden_states,
                        &p.block_output,
                        p.injection.as_ref(),
                    )?;
                }
                hidden_states =
                    ple.forward(rt, &hidden_states, step.embeddings, step.state, step.meta)?;
            }
            (None, None) => {}
            (Some(_), None) => {
                return Err(Error::new(format!(
                    "{}: PLE inputs were not prepared",
                    self.name
                )))
            }
            (None, Some(_)) => return Err(Error::new(format!("{} has no PLE layer", self.name))),
        }
        let mixed = match &pending {
            Some(p) => self.attn_hc.combine_and_mix(
                rt,
                &hidden_states,
                &p.block_output,
                p.injection.as_ref(),
            )?,
            None => self.attn_hc.mix(rt, hidden_states)?,
        };
        if let Some(aux) = aux {
            aux.push(mixed.block_input.shallow_clone()?);
        }
        let attn_out = match (&self.mixer, mixer_step) {
            (Mixer::Gdn(gdn), MixerStep::Gdn { state, meta }) => {
                gdn.forward(rt, comm, &mixed.block_input, state, meta)?
            }
            (
                Mixer::Qsa(qsa),
                MixerStep::Qsa {
                    cache,
                    meta,
                    positions,
                    dcp,
                },
            ) => qsa.forward(rt, comm, dcp, &mixed.block_input, positions, cache, meta)?,
            (Mixer::Gdn(_), MixerStep::Qsa { .. }) | (Mixer::Qsa(_), MixerStep::Gdn { .. }) => {
                return Err(Error::new(format!(
                    "{}: the step's mixer inputs are for the other mixer",
                    self.name
                )))
            }
        };
        let mlp_mixed = self.mlp_hc.combine_and_mix(
            rt,
            &mixed.hidden_states,
            &attn_out,
            mixed.injection.as_ref(),
        )?;
        let mlp_out = self.moe.forward(rt, comm, &mlp_mixed.block_input)?;
        if rt.observing() {
            let mut outputs = vec![&mlp_mixed.hidden_states, &mlp_out];
            outputs.extend(mlp_mixed.injection.as_ref());
            rt.observe(&self.name, &outputs)?;
        }
        Ok(HcState {
            hidden_states: mlp_mixed.hidden_states,
            pending: Some(Pending {
                block_output: mlp_out,
                injection: mlp_mixed.injection,
            }),
        })
    }
}
