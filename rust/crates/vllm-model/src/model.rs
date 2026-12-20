// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The end of the text model: `Qwen4ExpModel.forward` after the last layer
//! (`qwen4_exp/nvidia/model.py`), where the final hyper-connection mixer
//! consumes the pending combine and returns the single stream the sampler
//! reads, and `compute_logits` (`LogitsProcessor` of
//! `model_executor/layers/logits_processor.py`): the LM head on this rank's
//! vocabulary rows, all-gathered across the TP group.

use vllm_sys::dist::TpCommunicator;
use vllm_sys::{DType, Error, Result, Tensor};

use crate::decoder::HcState;
use crate::hc::GatedResidual;
use crate::ops;
use crate::runtime::Runtime;

/// Module path of the text model in the reference.
pub const TEXT_MODEL: &str = "language_model.model";
/// Module path of the final mixer.
pub const FINAL_MIXER: &str = "language_model.model.hyper_connection_mixer";
/// Module path of the logits processor.
pub const LOGITS_PROCESSOR: &str = "language_model.logits_processor";

/// `hyper_connection_mixer.combine_and_mix(hidden_states, block_output,
/// injection)` after the last layer: the sampled single stream
/// `[tokens, hidden]` (the text model's output).
pub fn final_mix(rt: &Runtime, mixer: &GatedResidual, state: HcState) -> Result<Tensor> {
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
    if rt.observing() {
        rt.observe(TEXT_MODEL, &[&mixed.block_input])?;
    }
    Ok(mixed.block_input)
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
    if logits_indices.dtype()? != DType::I64 {
        return Err(Error::new("logits indices must be int64"));
    }
    let rows = ops::index(hidden_states, &[Some(logits_indices)])?;
    let local = ops::linear(&rows, lm_head)?;
    let gathered = if comm.world_size() > 1 {
        comm.all_gather(&local, -1)?
    } else {
        local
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
    let logits = ops::slice(&gathered, -1, None, Some(vocab_size))?;
    if rt.observing() {
        rt.observe(LOGITS_PROCESSOR, &[&logits])?;
    }
    Ok(logits)
}
