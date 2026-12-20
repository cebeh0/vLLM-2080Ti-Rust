// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! `ThinkingBudgetState` (`v1/worker/gpu/sample/thinking_budget.py`): once
//! a request has spent its thinking-token budget inside a reasoning block,
//! forces the reasoning end marker. Enabled when the reasoning parser has
//! start and end markers (`ReasoningConfig.initialize_token_ids`); for the
//! route's `qwen4` parser they are `<think>` and `</think>`, and the
//! natural end is `</think>` too.

use std::path::Path;

use serde_json::Value as Json;
use vllm_sys::triton::TritonArg;
use vllm_sys::{DType, Device, Error, Result, Tensor};

use super::buffers::{int64_tensor, len_i64, SlotValues};
use super::params::SamplingParams;
use super::penalties::index_fill_;
use super::requests::RequestTokens;
use super::StepRows;
use crate::ops;
use crate::runtime::{grid_dim, Runtime};

const UPDATE_CACHE: &str =
    "vllm.v1.worker.gpu.sample.thinking_budget._update_committed_marker_cache_kernel";
const THINKING_BUDGET: &str = "vllm.v1.worker.gpu.sample.thinking_budget._thinking_budget_kernel";
/// `_COLD_SCAN_BLOCK`.
const COLD_SCAN_BLOCK: i64 = 1024;

/// The marker token ids of `ReasoningConfig`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReasoningMarkers {
    pub start: Vec<i64>,
    pub end: Vec<i64>,
    pub natural_end: Vec<i64>,
}

impl ReasoningMarkers {
    /// The markers of the `qwen4` reasoning parser (`<think>`, `</think>`),
    /// each a single added token, by their ids in `tokenizer_config.json`'s
    /// `added_tokens_decoder` (what `tokenizer.encode` returns for them).
    pub fn qwen4(model_dir: &Path) -> Result<Self> {
        let path = model_dir.join("tokenizer_config.json");
        let text = std::fs::read_to_string(&path)
            .map_err(|e| Error::new(format!("{}: {e}", path.display())))?;
        let config: Json = serde_json::from_str(&text)
            .map_err(|e| Error::new(format!("{}: {e}", path.display())))?;
        Self::qwen4_from_tokenizer_config(&config)
    }

    fn qwen4_from_tokenizer_config(config: &Json) -> Result<Self> {
        let decoder = config["added_tokens_decoder"]
            .as_object()
            .ok_or_else(|| Error::new("tokenizer_config.json without added_tokens_decoder"))?;
        let id_of = |content: &str| -> Result<i64> {
            let ids: Vec<&String> = decoder
                .iter()
                .filter(|(_, t)| t["content"] == content)
                .map(|(id, _)| id)
                .collect();
            match ids[..] {
                [id] => id
                    .parse()
                    .map_err(|_| Error::new(format!("added token id {id:?}"))),
                _ => Err(Error::new(format!(
                    "{content:?} has {} ids in added_tokens_decoder",
                    ids.len()
                ))),
            }
        };
        let start = id_of("<think>")?;
        let end = id_of("</think>")?;
        Ok(Self {
            start: vec![start],
            end: vec![end],
            natural_end: vec![end],
        })
    }
}

#[derive(Debug)]
struct Enabled {
    budget: SlotValues<i32>,
    use_thinking_budget: Vec<bool>,
    cached_last_start: Tensor,
    cached_last_end: Tensor,
    cached_scan_pos: Tensor,
    reset_reqs: Vec<usize>,
    budget_dirty: bool,
    start_ids: Tensor,
    natural_end_ids: Tensor,
    end_ids: Tensor,
    start_len: i64,
    natural_end_len: i64,
    end_len: i64,
}

#[derive(Debug)]
pub struct ThinkingBudgetState {
    enabled: Option<Enabled>,
    device: Device,
}

fn ids_tensor(ids: &[i64], device: Device) -> Result<Tensor> {
    let v = ids
        .iter()
        .map(|&t| i32::try_from(t).map_err(|_| Error::new(format!("token id {t} out of range"))))
        .collect::<Result<Vec<i32>>>()?;
    Tensor::from_slice(&v, &[len_i64(v.len())?], device)
}

impl ThinkingBudgetState {
    /// Disabled without markers or when any of the three is empty.
    pub fn new(slots: usize, markers: Option<&ReasoningMarkers>, device: Device) -> Result<Self> {
        let enabled = match markers {
            Some(m) if !m.start.is_empty() && !m.end.is_empty() && !m.natural_end.is_empty() => {
                let rows = len_i64(slots)?;
                Some(Enabled {
                    budget: SlotValues::new(slots, -1, device)?,
                    use_thinking_budget: vec![false; slots],
                    cached_last_start: ops::full(&[rows], -1.0, DType::I32, device)?,
                    cached_last_end: ops::full(&[rows], -1.0, DType::I32, device)?,
                    cached_scan_pos: ops::full(&[rows], 0.0, DType::I32, device)?,
                    reset_reqs: Vec::new(),
                    budget_dirty: false,
                    start_ids: ids_tensor(&m.start, device)?,
                    natural_end_ids: ids_tensor(&m.natural_end, device)?,
                    end_ids: ids_tensor(&m.end, device)?,
                    start_len: len_i64(m.start.len())?,
                    natural_end_len: len_i64(m.natural_end.len())?,
                    end_len: len_i64(m.end.len())?,
                })
            }
            _ => None,
        };
        Ok(Self { enabled, device })
    }

    pub fn add_request(&mut self, slot: usize, params: &SamplingParams) -> bool {
        let Some(state) = &mut self.enabled else {
            return false;
        };
        let use_budget = params.thinking_token_budget.is_some();
        state.use_thinking_budget[slot] = use_budget;
        let budget = match params.thinking_token_budget {
            None => -1,
            Some(b) => {
                state.reset_reqs.push(slot);
                i32::try_from(b).unwrap_or(i32::MAX)
            }
        };
        if state.budget.host[slot] != budget {
            state.budget.host[slot] = budget;
            state.budget_dirty = true;
        }
        use_budget
    }

    pub fn apply_staged_writes(&mut self) -> Result<()> {
        let Some(state) = &mut self.enabled else {
            return Ok(());
        };
        if !state.reset_reqs.is_empty() {
            let slots: Vec<i64> = state
                .reset_reqs
                .iter()
                .map(|&s| len_i64(s))
                .collect::<Result<_>>()?;
            let idx = int64_tensor(&slots, self.device)?;
            index_fill_(&state.cached_last_start, &idx, -1)?;
            index_fill_(&state.cached_last_end, &idx, -1)?;
            index_fill_(&state.cached_scan_pos, &idx, 0)?;
            state.reset_reqs.clear();
        }
        if state.budget_dirty {
            state.budget.upload()?;
            state.budget_dirty = false;
        }
        Ok(())
    }

    /// `apply`: `logits` (float32) in place.
    pub fn apply(
        &self,
        rt: &Runtime,
        logits: &Tensor,
        rows: &StepRows,
        requests: &RequestTokens,
    ) -> Result<()> {
        let Some(state) = &self.enabled else {
            return Ok(());
        };
        if !rows.slots.iter().any(|&s| state.use_thinking_budget[s]) {
            return Ok(());
        }
        // Without speculative decoding the request and row mappings agree.
        let idx_mapping = &rows.idx_mapping;
        let num_reqs = idx_mapping.sizes()?[0];
        let all_token_ids = requests.all_token_ids.gpu();
        rt.triton(
            UPDATE_CACHE,
            [grid_dim(num_reqs)?, 1, 1],
            &[
                TritonArg::Tensor(idx_mapping),
                TritonArg::Tensor(state.budget.gpu()),
                TritonArg::Tensor(all_token_ids),
                TritonArg::Int(all_token_ids.strides()?[0]),
                TritonArg::Tensor(&requests.total_len),
                TritonArg::Tensor(&state.cached_last_start),
                TritonArg::Tensor(&state.cached_last_end),
                TritonArg::Tensor(&state.cached_scan_pos),
                TritonArg::Tensor(&state.start_ids),
                TritonArg::Tensor(&state.natural_end_ids),
                TritonArg::Int(state.start_len),
                TritonArg::Int(state.natural_end_len),
                TritonArg::Int(state.start_len.max(state.natural_end_len)),
                TritonArg::Int(COLD_SCAN_BLOCK),
            ],
        )?;
        rt.triton(
            THINKING_BUDGET,
            [grid_dim(logits.sizes()?[0])?, 1, 1],
            &[
                TritonArg::Tensor(logits),
                TritonArg::Int(logits.strides()?[0]),
                TritonArg::Tensor(&rows.idx_mapping),
                TritonArg::Tensor(state.budget.gpu()),
                TritonArg::Tensor(all_token_ids),
                TritonArg::Int(all_token_ids.strides()?[0]),
                TritonArg::Tensor(&requests.total_len),
                TritonArg::Tensor(&rows.input_ids),
                TritonArg::Tensor(&rows.expanded_local_pos),
                TritonArg::Tensor(&state.cached_last_start),
                TritonArg::Tensor(&state.cached_last_end),
                TritonArg::Tensor(&state.start_ids),
                TritonArg::Tensor(&state.natural_end_ids),
                TritonArg::Tensor(&state.end_ids),
                TritonArg::Int(state.start_len),
                TritonArg::Int(state.natural_end_len),
                TritonArg::Int(state.end_len),
            ],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen4_markers_come_from_the_added_tokens() {
        let config: Json = serde_json::from_str(
            r#"{"added_tokens_decoder": {
                "248046": {"content": "<|im_end|>"},
                "248068": {"content": "<think>"},
                "248069": {"content": "</think>"}}}"#,
        )
        .unwrap();
        assert_eq!(
            ReasoningMarkers::qwen4_from_tokenizer_config(&config).unwrap(),
            ReasoningMarkers {
                start: vec![248_068],
                end: vec![248_069],
                natural_end: vec![248_069],
            }
        );
    }
}
