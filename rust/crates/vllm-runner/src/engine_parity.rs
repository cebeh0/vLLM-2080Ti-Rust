// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The files of an engine parity run (`rust/parity/run_engine.sh`, Phase 5,
//! building block 6) and the driver that repeats one through the port's engine:
//! - [`ScheduleTape`]: the settings and arrivals of a run's schedule tape
//!   (`parity/probes/rp_schedule.py`). An arrival is placed by the number of
//!   plans made and outputs taken before it.
//! - [`EngineRecord`]: what the client sent and got per request
//!   (`parity/engine_load.py`).
//! - [`TopkTape`]: a rank's recorded QSA block selections
//!   (`parity/probes/rp_topk.py`) for the replay of deviation A6.
//! - [`TapeWriter`]: the port's schedule tape, with the reference's records,
//!   so `parity/engine_compare.py` sets both side by side.
//! - [`DraftTape`], written by a [`TapedExecutor`]: likewise the port's tape
//!   of speculative decoding (`parity/probes/rp_spec.py`, Phase 6).
//! - [`run_arrivals`]: feeds an engine at the recorded places.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde_json::{json, Value as Json};
use vllm_core::kv::NewBlockIds;
use vllm_core::{EngineCoreOutput, FinishReason, Scheduler, SchedulerOutput, StopReason};
use vllm_model::ops;
use vllm_sys::{DType, Error, Result, Tensor};

use crate::engine::{
    EngineCore, EngineRequest, RankExecutor, RequestOutput, StepExecutor, StepHooks,
};
use crate::runner::{PromptLogprobs, SampledRow, StepPlan};

fn read_lines(path: &Path) -> Result<Vec<Json>> {
    let file = File::open(path).map_err(|e| Error::new(format!("{}: {e}", path.display())))?;
    BufReader::new(file)
        .lines()
        .enumerate()
        .map(|(i, line)| {
            line.map_err(|e| Error::new(e.to_string()))
                .and_then(|l| serde_json::from_str(&l).map_err(|e| Error::new(e.to_string())))
                .map_err(|e| Error::new(format!("{} line {}: {e}", path.display(), i + 1)))
        })
        .collect()
}

fn count(record: &Json, key: &str) -> Result<usize> {
    record[key]
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| Error::new(format!("{key} = {} is not a count", record[key])))
}

fn text(record: &Json, key: &str) -> Result<String> {
    record[key]
        .as_str()
        .map(str::to_owned)
        .ok_or_else(|| Error::new(format!("{key} = {} is not a string", record[key])))
}

fn token_ids(record: &Json, key: &str) -> Result<Vec<i64>> {
    record[key]
        .as_array()
        .and_then(|list| list.iter().map(Json::as_i64).collect())
        .ok_or_else(|| Error::new(format!("{key} is not a list of token ids")))
}

/// The scheduler settings of a run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TapeConfig {
    pub num_blocks: usize,
    pub prefix_caching: bool,
    pub max_model_len: usize,
    pub max_num_seqs: usize,
    pub max_num_batched_tokens: usize,
    pub long_prefill_token_threshold: usize,
}

/// A request entering the scheduler.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Arrival {
    /// The engine's id: `cmpl-<name>-<prompt index>-<8 random characters>`.
    pub request_id: String,
    /// Plans made before it.
    pub schedules: u64,
    /// Outputs taken before it.
    pub updates: u64,
    pub prompt_token_ids: Vec<i64>,
}

/// The name the client gave a request in `X-Request-Id`.
pub fn request_name(request_id: &str) -> Option<&str> {
    let rest = request_id.strip_prefix("cmpl-")?;
    let (rest, random) = rest.rsplit_once('-')?;
    let (name, index) = rest.rsplit_once('-')?;
    let ok = random.len() == 8
        && random.bytes().all(|b| b.is_ascii_hexdigit())
        && !index.is_empty()
        && index.bytes().all(|b| b.is_ascii_digit());
    ok.then_some(name)
}

/// The settings and arrivals of a schedule tape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScheduleTape {
    pub config: TapeConfig,
    pub arrivals: Vec<Arrival>,
}

impl ScheduleTape {
    /// The one tape in `dir` (`trace/schedule/<pid>.jsonl`).
    pub fn find(dir: &Path) -> Result<PathBuf> {
        let entries =
            std::fs::read_dir(dir).map_err(|e| Error::new(format!("{}: {e}", dir.display())))?;
        let mut paths = Vec::new();
        for entry in entries {
            let path = entry.map_err(|e| Error::new(e.to_string()))?.path();
            if path.extension().is_some_and(|e| e == "jsonl") {
                paths.push(path);
            }
        }
        match paths.as_slice() {
            [path] => Ok(path.clone()),
            _ => Err(Error::new(format!(
                "{}: {} schedule tapes",
                dir.display(),
                paths.len()
            ))),
        }
    }

    pub fn read(path: &Path) -> Result<Self> {
        Self::from_records(&read_lines(path)?)
            .map_err(|e| Error::new(format!("{}: {e}", path.display())))
    }

    fn from_records(records: &[Json]) -> Result<Self> {
        let mut config = None;
        let mut arrivals = Vec::new();
        for r in records {
            match r["kind"].as_str() {
                Some("config") if config.is_none() => {
                    config = Some(TapeConfig {
                        num_blocks: count(r, "num_blocks")?,
                        prefix_caching: r["prefix_caching"]
                            .as_bool()
                            .ok_or_else(|| Error::new("prefix_caching is not a bool"))?,
                        max_model_len: count(r, "max_model_len")?,
                        max_num_seqs: count(r, "max_num_seqs")?,
                        max_num_batched_tokens: count(r, "max_num_batched_tokens")?,
                        long_prefill_token_threshold: count(r, "long_prefill_token_threshold")?,
                    });
                }
                Some("config") => return Err(Error::new("two schedulers in one tape")),
                Some("add") => {
                    if r["mm"] != json!(false) {
                        return Err(Error::new(format!("request {} has images", r["req"])));
                    }
                    arrivals.push(Arrival {
                        request_id: text(r, "req")?,
                        schedules: count(r, "step")? as u64,
                        updates: count(r, "updates")? as u64,
                        prompt_token_ids: token_ids(r, "prompt")?,
                    });
                }
                Some("schedule" | "output") => {}
                // The server's shutdown aborts whatever still runs: nothing.
                Some("finish") if r["reqs"] == json!([]) => {}
                // The client neither aborts nor sends stop strings, and an
                // error is a gap in the tape.
                other => return Err(Error::new(format!("a record of kind {other:?}"))),
            }
        }
        Ok(Self {
            config: config.ok_or_else(|| Error::new("no config record"))?,
            arrivals,
        })
    }
}

/// A request of the client's result file: what it sent.
#[derive(Debug, Clone, PartialEq)]
pub struct EngineRecord {
    pub id: String,
    pub kind: String,
    pub prompt_token_ids: Vec<i64>,
    /// The sampling fields of the request body.
    pub body: Json,
    pub salt: Option<String>,
}

impl EngineRecord {
    pub fn read_all(path: &Path) -> Result<Vec<Self>> {
        read_lines(path)?
            .iter()
            .enumerate()
            .map(|(i, r)| {
                Self::from_json(r)
                    .map_err(|e| Error::new(format!("{} line {}: {e}", path.display(), i + 1)))
            })
            .collect()
    }

    fn from_json(r: &Json) -> Result<Self> {
        if !r["body"].is_object() {
            return Err(Error::new("body is not an object"));
        }
        Ok(Self {
            id: text(r, "id")?,
            kind: text(r, "kind")?,
            prompt_token_ids: token_ids(r, "prompt_token_ids")?,
            body: r["body"].clone(),
            salt: match &r["salt"] {
                Json::Null => None,
                _ => Some(text(r, "salt")?),
            },
        })
    }

    /// The port's answer in the client's format: the outputs of the request
    /// in the order they came.
    pub fn result_line(&self, outputs: &[RequestOutput]) -> Json {
        let tokens: Vec<i64> = outputs
            .iter()
            .flat_map(|o| o.new_token_ids.iter().copied())
            .collect();
        let top: Vec<Json> = outputs
            .iter()
            .flat_map(|o| &o.logprobs)
            .map(|pos| Json::Array(pos.iter().map(|&(t, lp)| json!([t, lp])).collect()))
            .collect();
        json!({
            "id": self.id,
            "kind": self.kind,
            "prompt_token_ids": self.prompt_token_ids,
            "body": self.body,
            "salt": self.salt,
            "output_token_ids": tokens,
            "finish_reason": outputs.iter().find_map(|o| o.finish_reason).map(FinishReason::as_str),
            "top_logprobs": top,
            "prompt_logprobs": outputs
                .iter()
                .find_map(|o| o.prompt_logprobs.as_ref())
                .map(prompt_logprobs_json),
        })
    }
}

/// What each request of a run with speculative decoding sampled, by id, from
/// the run's drafts tape: its output, and after it what its last steps
/// accepted past the end.
pub fn sampled_tokens(tape: &Path) -> Result<HashMap<String, Vec<i64>>> {
    let mut sampled: HashMap<String, Vec<i64>> = HashMap::new();
    for (i, step) in read_lines(tape)?.iter().enumerate() {
        let bad = || Error::new(format!("{} line {}: a bad step", tape.display(), i + 1));
        let reqs = step["reqs"].as_array().ok_or_else(bad)?;
        let rows = step["sampled"].as_array().ok_or_else(bad)?;
        if reqs.len() != rows.len() {
            return Err(bad());
        }
        for (req, row) in reqs.iter().zip(rows) {
            let id = req.as_str().ok_or_else(bad)?;
            let tokens: Option<Vec<i64>> =
                (row.as_array()).and_then(|row| row.iter().map(Json::as_i64).collect());
            let output = sampled.entry(id.to_owned()).or_default();
            output.extend(tokens.ok_or_else(bad)?);
        }
    }
    Ok(sampled)
}

/// The blocks a plan lists for zeroing, as the reference's tape holds them:
/// a list for the shared pool, per group a list by its number else.
fn zero_json(ids: &NewBlockIds) -> Json {
    match ids {
        NewBlockIds::Shared(ids) => json!(ids),
        NewBlockIds::PerGroup(groups) => groups
            .iter()
            .map(|(g, ids)| (g.to_string(), json!(ids)))
            .collect::<serde_json::Map<String, Json>>()
            .into(),
    }
}

/// Prompt logprobs as the completions API serves them: nothing for the
/// first position, then per position a dict of token to logprob and rank.
/// The prompt token comes first with its own rank; if it is also among the
/// top tokens, that entry replaces its values and keeps its place. -inf
/// becomes -9999 (`clamp_prompt_logprobs`).
fn prompt_logprobs_json(p: &PromptLogprobs) -> Json {
    let mut positions = vec![Json::Null];
    for row in 0..p.num_rows() {
        let mut entries: Vec<(i64, f64, i64)> = Vec::with_capacity(p.width);
        for column in 0..p.width {
            let at = row * p.width + column;
            let token = p.token_ids[at];
            let logprob = f64::from(p.logprobs[at]);
            let logprob = if logprob == f64::NEG_INFINITY {
                -9999.0
            } else {
                logprob
            };
            let rank = if column == 0 {
                p.ranks[row]
            } else {
                column as i64
            };
            match entries.iter_mut().find(|e| e.0 == token) {
                Some(entry) => *entry = (token, logprob, rank),
                None => entries.push((token, logprob, rank)),
            }
        }
        positions.push(
            entries
                .iter()
                .map(|&(t, lp, r)| json!([t, lp, r]))
                .collect(),
        );
    }
    Json::Array(positions)
}

/// The mark in front of every recorded selection.
const TOPK_MAGIC: i32 = 0x544F_504B;

/// One recorded call of the indexer's selection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Selection {
    pub width: usize,
    /// Per row, how many blocks it could see.
    pub visible_blocks: Vec<i32>,
    /// The `[rows, width]` selected blocks, little-endian int32.
    pub block_indices: Vec<u8>,
}

/// A rank's recorded block selections, in call order.
#[derive(Debug)]
pub struct TopkTape<R> {
    input: R,
    calls: u64,
}

impl TopkTape<BufReader<File>> {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).map_err(|e| Error::new(format!("{}: {e}", path.display())))?;
        Ok(Self::new(BufReader::with_capacity(1 << 20, file)))
    }
}

impl<R: BufRead> TopkTape<R> {
    pub fn new(input: R) -> Self {
        Self { input, calls: 0 }
    }

    /// Selections read so far.
    pub fn calls(&self) -> u64 {
        self.calls
    }

    fn bytes(&mut self, n: usize) -> Result<Vec<u8>> {
        let mut out = vec![0; n];
        self.input
            .read_exact(&mut out)
            .map_err(|e| Error::new(format!("selection {}: {e}", self.calls)))?;
        Ok(out)
    }

    /// The next selection; `None` at the end of the tape.
    pub fn next_selection(&mut self) -> Result<Option<Selection>> {
        if self
            .input
            .fill_buf()
            .map_err(|e| Error::new(e.to_string()))?
            .is_empty()
        {
            return Ok(None);
        }
        let ints = |bytes: &[u8]| -> Vec<i32> {
            bytes
                .chunks_exact(4)
                .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect()
        };
        let head = ints(&self.bytes(12)?);
        let (rows, width) = match head[..] {
            [TOPK_MAGIC, rows, width] if rows > 0 && width > 0 => (rows as usize, width as usize),
            _ => {
                return Err(Error::new(format!(
                    "selection {}: bad head {head:?}",
                    self.calls
                )))
            }
        };
        let visible_blocks = ints(&self.bytes(rows * 4)?);
        let block_indices = self.bytes(rows * width * 4)?;
        self.calls += 1;
        Ok(Some(Selection {
            width,
            visible_blocks,
            block_indices,
        }))
    }

    /// Fills the forward's selection from the next recorded one, after
    /// checking that the forward asks for the same rows with the same
    /// visible blocks.
    pub fn replay(&mut self, visible: &Tensor, block_indices: &Tensor) -> Result<bool> {
        let call = self.calls;
        let recorded = self.next_selection()?.ok_or_else(|| {
            Error::new(format!(
                "the forward selects more often than the {call} times recorded"
            ))
        })?;
        let rows = recorded.visible_blocks.len() as i64;
        let sizes = [rows, recorded.width as i64];
        if visible.dtype()? != DType::I32 || block_indices.dtype()? != DType::I32 {
            return Err(Error::new(format!(
                "selection {call}: the forward's tensors are not int32"
            )));
        }
        if block_indices.sizes()? != sizes {
            return Err(Error::new(format!(
                "selection {call}: recorded {sizes:?}, the forward's {:?}",
                block_indices.sizes()?
            )));
        }
        if visible.to_vec::<i32>()? != recorded.visible_blocks {
            return Err(Error::new(format!(
                "selection {call}: the forward's visible blocks differ from the recorded ones"
            )));
        }
        let selected = Tensor::from_bytes(
            &recorded.block_indices,
            &sizes,
            DType::I32,
            block_indices.device()?,
        )?;
        ops::copy_(block_indices, &selected, false)?;
        Ok(true)
    }
}

/// Writes the engine's plans and outputs as `rp_schedule.py` does, without
/// time, process and phase.
#[derive(Debug)]
pub struct TapeWriter<W: Write> {
    out: W,
    /// `num_speculative_tokens`, with speculative decoding.
    num_drafts: Option<usize>,
    schedules: u64,
    updates: u64,
    error: Option<Error>,
}

impl<W: Write> TapeWriter<W> {
    pub fn new(out: W, num_drafts: Option<usize>) -> Self {
        Self {
            out,
            num_drafts,
            schedules: 0,
            updates: 0,
            error: None,
        }
    }

    fn record(&mut self, record: &Json) {
        if self.error.is_none() {
            if let Err(e) = writeln!(self.out, "{record}") {
                self.error = Some(Error::new(format!("schedule tape: {e}")));
            }
        }
    }

    fn check(&mut self) -> Result<()> {
        self.error.take().map_or(Ok(()), Err)
    }

    /// The scheduler settings, before the first event.
    pub fn config(&mut self, c: &TapeConfig) {
        self.record(&json!({
            "kind": "config",
            "num_blocks": c.num_blocks,
            "prefix_caching": c.prefix_caching,
            "max_model_len": c.max_model_len,
            "max_num_seqs": c.max_num_seqs,
            "max_num_batched_tokens": c.max_num_batched_tokens,
            "long_prefill_token_threshold": c.long_prefill_token_threshold,
            "enable_chunked_prefill": true,
        }));
    }

    fn add(&mut self, r: &EngineRequest) {
        self.record(&json!({
            "kind": "add",
            "step": self.schedules,
            "updates": self.updates,
            "req": r.id,
            "prompt_len": r.prompt_token_ids.len(),
            "max_tokens": r.params.max_tokens,
            "mm": false,
            "prompt": r.prompt_token_ids,
        }));
    }

    pub fn finish(mut self) -> Result<()> {
        self.check()?;
        self.out
            .flush()
            .map_err(|e| Error::new(format!("schedule tape: {e}")))
    }
}

impl<W: Write> StepHooks for TapeWriter<W> {
    fn scheduled(&mut self, step: u64, plan: &SchedulerOutput, scheduler: &Scheduler) {
        self.schedules += 1;
        let new: Vec<Json> = plan
            .scheduled_new_reqs
            .iter()
            .map(|r| json!({"req": r.req_id, "computed": r.num_computed_tokens, "blocks": r.block_ids}))
            .collect();
        let cached: Vec<Json> = plan
            .scheduled_cached_reqs
            .iter()
            .map(|r| {
                json!({
                    "req": r.req_id,
                    "computed": r.num_computed_tokens,
                    "output": r.num_output_tokens,
                    "new_blocks": r.new_block_ids,
                })
            })
            .collect();
        let tokens: Vec<Json> = plan
            .num_scheduled_tokens
            .iter()
            .map(|(id, n)| json!([id, n]))
            .collect();
        let mut record = json!({
            "kind": "schedule",
            "step": step,
            "new": new,
            "cached": cached,
            "tokens": tokens,
            "total": plan.total_num_scheduled_tokens,
            "finished": plan.finished_req_ids,
            "preempted": plan.preempted_req_ids,
            "zero": plan.new_block_ids_to_zero.as_ref().map(zero_json),
            // The port's scheduler plans no block copies.
            "copies": [],
            "running": scheduler.running().len(),
            "waiting": scheduler.waiting().count(),
        });
        if let Some(n) = self.num_drafts {
            let drafts: Vec<Json> = plan
                .num_scheduled_drafts
                .iter()
                .map(|(id, n)| json!([id, n]))
                .collect();
            record["spec"] = drafts.into();
            record["spec_next"] = n.into();
        }
        self.record(&record);
    }

    fn updated(&mut self, step: u64, outputs: &[EngineCoreOutput], _scheduler: &Scheduler) {
        self.updates += 1;
        let outs: Vec<Json> = outputs
            .iter()
            .map(|o| {
                json!({
                    "req": o.request_id,
                    "tokens": o.new_token_ids,
                    "finish": o.finish_reason.map(FinishReason::as_str),
                    "stop_reason": match o.stop_reason {
                        None => Json::Null,
                        Some(StopReason::Token(t)) => json!(t),
                        Some(StopReason::RepetitionDetected) => json!("repetition_detected"),
                    },
                })
            })
            .collect();
        self.record(&json!({"kind": "output", "step": step, "at": self.schedules, "outs": outs}));
    }
}

/// Writes the steps of speculative decoding as `rp_spec.py` does, without the
/// places in the reference's graphs and selections.
#[derive(Debug)]
pub struct DraftTape<W: Write> {
    out: W,
    steps: u64,
    /// The newest token of each request with an output: the first of the
    /// tokens its next step computes.
    newest: HashMap<String, i64>,
    /// The tokens every other request was admitted with. A step that ends
    /// them with a single one gets drafts beside it.
    prefill: HashMap<String, Vec<i64>>,
}

impl<W: Write> DraftTape<W> {
    pub fn new(out: W) -> Self {
        Self {
            out,
            steps: 0,
            newest: HashMap::new(),
            prefill: HashMap::new(),
        }
    }

    /// A step that sampled `rows`, in batch order: `verified` holds the drafts
    /// it looked at, by request, `proposed` for each row those it made.
    fn step(
        &mut self,
        plan: &StepPlan,
        verified: &HashMap<&str, Vec<i64>>,
        rows: &[SampledRow],
        proposed: &[Vec<i64>],
    ) -> Result<()> {
        for id in plan.finished.iter().chain(&plan.preempted) {
            self.newest.remove(id);
            self.prefill.remove(id);
        }
        for new in &plan.new {
            let tokens = new.prefill_token_ids.clone();
            self.prefill.insert(new.id.clone(), tokens);
        }
        let mut lists: [Vec<Json>; 7] = Default::default();
        for row in rows {
            let id = row.id.as_str();
            let missing = |what: &str| Error::new(format!("request {id}: no {what} in the plan"));
            let computed = (plan.new.iter().map(|r| (&r.id, r.num_computed_tokens)))
                .chain(plan.cached.iter().map(|r| (&r.id, r.num_computed_tokens)))
                .find_map(|(r, n)| (r == id).then_some(n))
                .ok_or_else(|| missing("computed tokens"))?;
            let tokens = (plan.num_scheduled_tokens.iter())
                .find_map(|(r, n)| (r == id).then_some(*n))
                .ok_or_else(|| missing("scheduled tokens"))?;
            let drafts = verified.get(id).map_or(&[][..], Vec::as_slice);
            let input = if drafts.is_empty() {
                Json::Null
            } else {
                let newest = self.newest.get(id).or_else(|| {
                    let at = usize::try_from(computed + tokens).ok()?;
                    let last = at.checked_sub(drafts.len() + 1)?;
                    self.prefill.get(id)?.get(last)
                });
                let newest = newest
                    .ok_or_else(|| Error::new(format!("request {id}: drafts before a token")))?;
                std::iter::once(newest).chain(drafts).copied().collect()
            };
            // A chunk that does not end its prompt samples and rejects nothing.
            let rejected = match row.tokens.len() {
                0 => 0,
                n => (drafts.len() + 1).checked_sub(n).ok_or_else(|| {
                    Error::new(format!(
                        "request {id}: {n} tokens from {} drafts",
                        drafts.len()
                    ))
                })?,
            };
            let values = [
                json!(id),
                json!(computed),
                json!(tokens),
                json!(drafts.len()),
                input,
                json!(row.tokens),
                json!(rejected),
            ];
            for (list, value) in lists.iter_mut().zip(values) {
                list.push(value);
            }
            if let Some(&token) = row.tokens.last() {
                self.newest.insert(row.id.clone(), token);
                self.prefill.remove(id);
            }
        }
        let [reqs, computed, tokens, drafts, input, sampled, rejected] = lists;
        let record = json!({
            "step": self.steps,
            "reqs": reqs,
            "computed": computed,
            "tokens": tokens,
            "drafts": drafts,
            "input": input,
            "sampled": sampled,
            "rejected": rejected,
            "proposed": proposed,
        });
        self.steps += 1;
        writeln!(self.out, "{record}").map_err(|e| Error::new(format!("drafts tape: {e}")))
    }

    pub fn finish(mut self) -> Result<()> {
        self.out
            .flush()
            .map_err(|e| Error::new(format!("drafts tape: {e}")))
    }
}

/// Rank 0's executor that writes a [`DraftTape`] if it has one. It reads the
/// drafts back from the GPU before and after every step.
#[derive(Debug)]
pub struct TapedExecutor<'a, 'm, 'w, 'c, W: Write> {
    inner: RankExecutor<'a, 'm, 'w, 'c>,
    tape: Option<DraftTape<W>>,
}

impl<'a, 'm, 'w, 'c, W: Write> TapedExecutor<'a, 'm, 'w, 'c, W> {
    pub fn new(inner: RankExecutor<'a, 'm, 'w, 'c>, tape: Option<DraftTape<W>>) -> Self {
        Self { inner, tape }
    }

    /// Ends the other ranks' part and the tape.
    pub fn finish(self) -> Result<()> {
        self.inner.shutdown()?;
        self.tape.map_or(Ok(()), DraftTape::finish)
    }
}

impl<W: Write> StepExecutor for TapedExecutor<'_, '_, '_, '_, W> {
    fn execute(&mut self, plan: &StepPlan) -> Result<Vec<SampledRow>> {
        let Some(tape) = &mut self.tape else {
            return self.inner.execute(plan);
        };
        let mut verified = HashMap::new();
        for (id, n) in &plan.num_draft_tokens {
            let n = usize::try_from(*n).map_err(|_| Error::new(format!("{n} drafts")))?;
            // A request that enters with this step has a slot without drafts.
            let drafts = if plan.new.iter().any(|new| new.id == *id) {
                vec![0; n]
            } else {
                let mut drafts = self.inner.runner().next_drafts(id)?;
                drafts.truncate(n);
                drafts
            };
            verified.insert(id.as_str(), drafts);
        }
        let rows = self.inner.execute(plan)?;
        if !rows.is_empty() {
            let runner = self.inner.runner();
            let proposed = rows
                .iter()
                .map(|row| runner.next_drafts(&row.id))
                .collect::<Result<Vec<_>>>()?;
            tape.step(plan, &verified, &rows, &proposed)?;
        }
        Ok(rows)
    }
}

/// A request and the place it enters the scheduler.
#[derive(Debug, Clone, PartialEq)]
pub struct PlacedRequest {
    pub schedules: u64,
    pub updates: u64,
    pub request: EngineRequest,
}

/// What [`run_arrivals`] saw.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ArrivalRun {
    pub schedules: u64,
    pub updates: u64,
    /// Requests let in although their place had not come: the engine ran
    /// out of work before, so its schedule is not the tape's.
    pub forced: Vec<String>,
}

/// Runs `requests` (in arrival order) through `engine`, letting each in
/// between the same plans and outputs as on the tape, as
/// `parity/probes/rp_arrivals.py` does in the reference. Calls `on_done`
/// with a request's outputs when it finishes.
pub fn run_arrivals<E: StepExecutor, W: Write>(
    engine: &mut EngineCore<E>,
    requests: Vec<PlacedRequest>,
    tape: &mut TapeWriter<W>,
    mut on_done: impl FnMut(&str, &[RequestOutput], Instant) -> Result<()>,
) -> Result<ArrivalRun> {
    let mut run = ArrivalRun::default();
    let mut pending = requests.into_iter().peekable();
    let mut outputs: HashMap<String, (Instant, Vec<RequestOutput>)> = HashMap::new();
    loop {
        while let Some(next) = pending.peek() {
            let due = tape.schedules >= next.schedules && tape.updates >= next.updates;
            if !due && engine.has_work() {
                break;
            }
            let Some(next) = pending.next() else { break };
            if !due {
                run.forced.push(next.request.id.clone());
            }
            tape.add(&next.request);
            outputs.insert(next.request.id.clone(), (Instant::now(), Vec::new()));
            engine.add_request(next.request)?;
        }
        if !engine.has_work() {
            break;
        }
        let result = engine.step(tape)?;
        tape.check()?;
        for output in result.outputs {
            let id = output.request_id.clone();
            let done = output.finish_reason.is_some();
            let (_, list) = outputs
                .get_mut(&id)
                .ok_or_else(|| Error::new(format!("output of unknown request {id}")))?;
            list.push(output);
            if done {
                if let Some((start, list)) = outputs.remove(&id) {
                    on_done(&id, &list, start)?;
                }
            }
        }
    }
    if !outputs.is_empty() {
        let mut left: Vec<&String> = outputs.keys().collect();
        left.sort();
        return Err(Error::new(format!("requests without an end: {left:?}")));
    }
    run.schedules = tape.schedules;
    run.updates = tape.updates;
    Ok(run)
}

#[cfg(test)]
mod tests {
    use super::*;
    use vllm_model::sampler::SamplingParams;

    #[test]
    fn names_come_out_of_request_ids() {
        assert_eq!(
            request_name("cmpl-plain-000-short-haiku-0-1a2b3c4d"),
            Some("plain-000-short-haiku")
        );
        assert_eq!(request_name("cmpl-x-0-1a2b3c4"), None);
        assert_eq!(request_name("cmpl-x-a-1a2b3c4d"), None);
        assert_eq!(request_name("chatcmpl-x-0-1a2b3c4d"), None);
    }

    #[test]
    fn the_tape_gives_settings_and_arrivals() {
        let config = json!({"kind": "config", "num_blocks": 550, "prefix_caching": true,
            "max_model_len": 262_144, "max_num_seqs": 4, "max_num_batched_tokens": 4096,
            "long_prefill_token_threshold": 0});
        let add = json!({"kind": "add", "step": 3, "updates": 2, "req": "cmpl-a-0-00000000",
            "mm": false, "prompt": [5, 6]});
        let step = json!({"kind": "schedule", "step": 0});
        let tape =
            ScheduleTape::from_records(&[config.clone(), add.clone(), step.clone()]).unwrap();
        assert_eq!(tape.config.num_blocks, 550);
        assert_eq!(
            tape.arrivals,
            [Arrival {
                request_id: "cmpl-a-0-00000000".to_owned(),
                schedules: 3,
                updates: 2,
                prompt_token_ids: vec![5, 6],
            }]
        );
        // The shutdown of an idle server.
        let idle = json!({"kind": "finish", "reqs": []});
        assert!(ScheduleTape::from_records(&[config.clone(), idle]).is_ok());
        // A gap in the tape, an abort, a second scheduler, no settings.
        let abort = json!({"kind": "finish", "reqs": ["cmpl-a-0-00000000"]});
        for bad in [json!({"kind": "error"}), abort] {
            assert!(ScheduleTape::from_records(&[config.clone(), bad]).is_err());
        }
        assert!(ScheduleTape::from_records(&[config.clone(), config]).is_err());
        assert!(ScheduleTape::from_records(&[add]).is_err());
    }

    #[test]
    fn selections_are_read_in_order_and_gaps_are_errors() {
        let mut bytes = Vec::new();
        for v in [TOPK_MAGIC, 2, 3, 7, 8, 0, 1, 2, 3, 4, 5] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let mut tape = TopkTape::new(&bytes[..]);
        let s = tape.next_selection().unwrap().unwrap();
        assert_eq!((s.width, s.visible_blocks.as_slice()), (3, &[7, 8][..]));
        assert_eq!(s.block_indices, bytes[20..]);
        assert_eq!(tape.next_selection().unwrap(), None);
        assert_eq!(tape.calls(), 1);
        assert!(TopkTape::new(&bytes[..bytes.len() - 1])
            .next_selection()
            .is_err());
        assert!(TopkTape::new(&bytes[4..]).next_selection().is_err());
    }

    /// A step's plan, the drafts it verified, what it sampled and the drafts
    /// it proposed.
    type DraftedStep<'a> = (StepPlan, &'a [i64], &'a [i64], &'a [i64]);

    /// The lines of a drafts tape over `steps` of request `a`.
    fn drafts_tape(steps: &[DraftedStep<'_>]) -> Result<Vec<Json>> {
        let mut out = Vec::new();
        let mut tape = DraftTape::new(&mut out);
        for (plan, drafts, sampled, proposed) in steps {
            let verified = (!drafts.is_empty())
                .then(|| ("a", drafts.to_vec()))
                .into_iter()
                .collect();
            let row = SampledRow {
                id: "a".to_owned(),
                tokens: sampled.to_vec(),
                ..SampledRow::default()
            };
            tape.step(plan, &verified, &[row], &[proposed.to_vec()])?;
        }
        tape.finish()?;
        let text = String::from_utf8(out).unwrap();
        Ok(text
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect())
    }

    /// A step of `tokens` for request `a`, `computed` before it.
    fn plan_of_a(computed: i64, tokens: i64) -> StepPlan {
        StepPlan {
            cached: vec![crate::runner::CachedRequest {
                id: "a".to_owned(),
                num_computed_tokens: computed,
                new_block_ids: None,
            }],
            num_scheduled_tokens: vec![("a".to_owned(), tokens)],
            ..StepPlan::default()
        }
    }

    #[test]
    fn a_drafts_tape_gives_what_each_request_sampled() {
        let path =
            std::env::temp_dir().join(format!("rustport-drafts-{}.jsonl", std::process::id()));
        let read = |lines: &[Json]| {
            let text: String = lines.iter().map(|l| format!("{l}\n")).collect();
            std::fs::write(&path, text).unwrap();
            let read = sampled_tokens(&path);
            std::fs::remove_file(&path).unwrap();
            read
        };
        let sampled = read(&[
            json!({"reqs": ["a"], "sampled": [[]]}),
            json!({"reqs": ["b", "a"], "sampled": [[1, 2], [3]]}),
            json!({"reqs": ["a"], "sampled": [[4, 5]]}),
        ])
        .unwrap();
        let expected = [("a", vec![3, 4, 5]), ("b", vec![1, 2])];
        assert_eq!(
            sampled,
            expected.map(|(id, tokens)| (id.to_owned(), tokens)).into()
        );
        assert!(read(&[json!({"reqs": ["a", "b"], "sampled": [[1]]})]).is_err());
        assert!(read(&[json!({"reqs": ["a"], "sampled": [["1"]]})]).is_err());
    }

    #[test]
    fn the_drafts_tape_has_the_records_of_the_probe() {
        let steps = [
            // A chunk, the end of the prompt, a step that keeps one of two
            // drafts, one that keeps none.
            (plan_of_a(0, 4), &[][..], &[][..], &[8, 9][..]),
            (plan_of_a(4, 3), &[], &[50], &[51, 60]),
            (plan_of_a(7, 3), &[51, 60], &[51, 52], &[53, 54]),
            (plan_of_a(9, 3), &[53, 54], &[70], &[71, 72]),
        ];
        let lines = drafts_tape(&steps).unwrap();
        assert_eq!(
            lines,
            [
                json!({"step": 0, "reqs": ["a"], "computed": [0], "tokens": [4], "drafts": [0],
                    "input": [null], "sampled": [[]], "rejected": [0], "proposed": [[8, 9]]}),
                json!({"step": 1, "reqs": ["a"], "computed": [4], "tokens": [3], "drafts": [0],
                    "input": [null], "sampled": [[50]], "rejected": [0], "proposed": [[51, 60]]}),
                json!({"step": 2, "reqs": ["a"], "computed": [7], "tokens": [3], "drafts": [2],
                    "input": [[50, 51, 60]], "sampled": [[51, 52]], "rejected": [1],
                    "proposed": [[53, 54]]}),
                json!({"step": 3, "reqs": ["a"], "computed": [9], "tokens": [3], "drafts": [2],
                    "input": [[52, 53, 54]], "sampled": [[70]], "rejected": [2],
                    "proposed": [[71, 72]]}),
            ]
        );
        // A prompt that ends with a single token is computed with drafts.
        let single = |computed, tokens, prefill: &[i64]| {
            let new = crate::runner::NewRequest {
                id: "a".to_owned(),
                prefill_token_ids: prefill.to_vec(),
                prompt_len: prefill.len() as i64,
                images: Vec::new(),
                params: SamplingParams::default(),
                block_ids: Vec::new(),
                num_computed_tokens: computed,
                forced_output: None,
                record: false,
            };
            StepPlan {
                new: vec![new],
                cached: Vec::new(),
                ..plan_of_a(computed, tokens)
            }
        };
        let whole = drafts_tape(&[(single(0, 3, &[40]), &[0, 0], &[41], &[42, 43])]).unwrap();
        assert_eq!(whole[0]["input"], json!([[40, 0, 0]]));
        let chunks = drafts_tape(&[
            (single(0, 2, &[40, 41, 42]), &[], &[], &[8, 9]),
            (plan_of_a(2, 3), &[8, 9], &[43], &[44, 45]),
        ]);
        assert_eq!(chunks.unwrap()[1]["input"], json!([[42, 8, 9]]));
        // Drafts of a request that has no token yet or lost its own to a
        // preemption, and more tokens than drafts allow.
        let early = (plan_of_a(0, 3), &[1, 2][..], &[1][..], &[][..]);
        assert!(drafts_tape(&[early]).is_err());
        let (first, mut again) = (plan_of_a(4, 3), plan_of_a(7, 3));
        again.preempted = vec!["a".to_owned()];
        let gone = (again, &[51, 60][..], &[51][..], &[][..]);
        assert!(drafts_tape(&[(first, &[], &[50], &[51, 60]), gone]).is_err());
        assert!(drafts_tape(&[(plan_of_a(4, 3), &[], &[50, 51], &[])]).is_err());
    }

    #[test]
    fn prompt_logprobs_take_the_api_form() {
        // The prompt token is among the top tokens in the first row, not in
        // the second; the second row has a padding column.
        let p = PromptLogprobs {
            width: 3,
            token_ids: vec![9, 4, 9, 5, 6, 7],
            logprobs: vec![-0.5, -0.25, -0.5, -8.0, -0.125, f32::NEG_INFINITY],
            ranks: vec![2, 40],
        };
        assert_eq!(
            prompt_logprobs_json(&p),
            json!([
                null,
                [[9, -0.5, 2], [4, -0.25, 1]],
                [[5, -8.0, 40], [6, -0.125, 1], [7, -9999.0, 2]]
            ])
        );
    }
}
