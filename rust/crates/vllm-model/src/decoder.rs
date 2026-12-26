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
//! draft names. In mode `fast` the ranks share out the state's rows in a
//! long prefill ([`crate::sequence_parallel`]). The routes run without MoE
//! sequence parallelism, deepstack embeddings and the looped core.

use vllm_sys::dist::{GroupCommunicator, TpCommunicator};
use vllm_sys::{Error, Result, Tensor};

use crate::cores::{Core, Cores};
use crate::gdn::{GdnLayer, GdnMetadata, GdnState};
use crate::hc::GatedResidual;
use crate::moe::MoeBlock;
use crate::ple::{PleLayer, PleMetadata, PleState};
use crate::qsa::{QsaCache, QsaLayer, QsaMetadata};
use crate::qsa_prefill::FastPrefill;
use crate::runtime::Runtime;
use crate::sequence_parallel::SharedRows;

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
    /// `use_hc_sequence_parallel`: the mixer and the MoE return partial
    /// outputs, which the layer sums over the ranks.
    sums_partials: bool,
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
            sums_partials: false,
        }
    }

    /// Mode `fast`: the prefill ways of the mixer and, with several ranks
    /// (`--enable-hc-sp`), partial outputs of the mixer and the MoE.
    pub(crate) fn tune_sm75(&mut self, prefill: &FastPrefill, several_ranks: bool) -> Result<()> {
        match &mut self.mixer {
            Mixer::Gdn(gdn) => gdn.tune_sm75()?,
            Mixer::Qsa(qsa) => qsa.tune_sm75(prefill.shallow_clone()?),
        }
        if several_ranks {
            match &mut self.mixer {
                Mixer::Gdn(gdn) => gdn.leave_partial(),
                Mixer::Qsa(qsa) => qsa.leave_partial(),
            }
            self.moe.leave_partial();
            self.sums_partials = true;
        }
        Ok(())
    }

    /// The sum over the ranks of a mixer's or the MoE's output, or of it
    /// this rank's share of the rows.
    fn sum(
        &self,
        comm: &TpCommunicator,
        output: Tensor,
        shared: Option<SharedRows>,
    ) -> Result<Tensor> {
        match shared {
            Some(rows) => rows.reduce_scatter(comm, &output),
            None if self.sums_partials => comm.all_reduce(&output),
            None => Ok(output),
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

    fn other_mixer(&self) -> Error {
        Error::new(format!(
            "{}: the step's mixer inputs are for the other mixer",
            self.name
        ))
    }

    /// Runs a core that a forward left to a recorder.
    pub(crate) fn run_core(
        &self,
        rt: &Runtime,
        comm: &TpCommunicator,
        core: &Core,
        mixer_step: MixerStep<'_>,
        ple_step: Option<PleStep<'_>>,
    ) -> Result<()> {
        match core {
            Core::Ple(core) => match (&self.ple, ple_step) {
                (Some(ple), Some(step)) => ple.run_core(rt, core, step.state, step.meta),
                _ => Err(Error::new(format!(
                    "{}: a PLE core without a PLE step",
                    self.name
                ))),
            },
            Core::Gdn(core) => match (&self.mixer, mixer_step) {
                (Mixer::Gdn(gdn), MixerStep::Gdn { state, meta }) => {
                    gdn.run_core(rt, core, state, meta)
                }
                _ => Err(self.other_mixer()),
            },
            Core::Qsa(core) => match (&self.mixer, mixer_step) {
                (
                    Mixer::Qsa(qsa),
                    MixerStep::Qsa {
                        cache,
                        meta,
                        positions,
                        dcp,
                    },
                ) => qsa.run_core(rt, comm, dcp, core, positions, cache, meta),
                _ => Err(self.other_mixer()),
            },
        }
    }

    /// The layer's forward. Returns the new state with this layer's MoE
    /// output pending, and appends the mixer's input `[tokens, hidden]` to
    /// `aux`, if given. With `shared` the state holds this rank's share of
    /// the rows (only in a layer that sums partial outputs). `padding` marks
    /// the rows that are no tokens of the step.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward(
        &self,
        rt: &Runtime,
        comm: &TpCommunicator,
        state: HcState,
        mixer_step: MixerStep<'_>,
        ple_step: Option<PleStep<'_>>,
        aux: Option<&mut Vec<Tensor>>,
        shared: Option<SharedRows>,
        padding: Option<&Tensor>,
        cores: &mut Cores<'_>,
    ) -> Result<HcState> {
        if shared.is_some() && !self.sums_partials {
            return Err(Error::new(format!(
                "{}: a share of the rows, but complete outputs",
                self.name
            )));
        }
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
                if let Some(rows) = shared {
                    hidden_states = rows.gather(comm, &hidden_states)?;
                }
                hidden_states = ple.forward(
                    rt,
                    &hidden_states,
                    step.embeddings,
                    step.state,
                    step.meta,
                    cores,
                )?;
                if let Some(rows) = shared {
                    hidden_states = rows.shard(comm, &hidden_states)?;
                }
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
        let mut mixed = match &pending {
            Some(p) => self.attn_hc.combine_and_mix(
                rt,
                &hidden_states,
                &p.block_output,
                p.injection.as_ref(),
            )?,
            None => self.attn_hc.mix(rt, hidden_states)?,
        };
        if let Some(rows) = shared {
            mixed.block_input = rows.gather(comm, &mixed.block_input)?;
        }
        if let Some(aux) = aux {
            aux.push(mixed.block_input.shallow_clone()?);
        }
        let attn_out = match (&self.mixer, mixer_step) {
            (Mixer::Gdn(gdn), MixerStep::Gdn { state, meta }) => {
                gdn.forward(rt, comm, &mixed.block_input, state, meta, cores)?
            }
            (
                Mixer::Qsa(qsa),
                MixerStep::Qsa {
                    cache,
                    meta,
                    positions,
                    dcp,
                },
            ) => qsa.forward(
                rt,
                comm,
                dcp,
                &mixed.block_input,
                positions,
                cache,
                meta,
                cores,
            )?,
            (Mixer::Gdn(_), MixerStep::Qsa { .. }) | (Mixer::Qsa(_), MixerStep::Gdn { .. }) => {
                return Err(self.other_mixer())
            }
        };
        let attn_out = self.sum(comm, attn_out, shared)?;
        let mut mlp_mixed = self.mlp_hc.combine_and_mix(
            rt,
            &mixed.hidden_states,
            &attn_out,
            mixed.injection.as_ref(),
        )?;
        if let Some(rows) = shared {
            mlp_mixed.block_input = rows.gather(comm, &mlp_mixed.block_input)?;
        }
        let mlp_out = self
            .moe
            .forward(rt, comm, &mlp_mixed.block_input, padding)?;
        let mlp_out = self.sum(comm, mlp_out, shared)?;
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
