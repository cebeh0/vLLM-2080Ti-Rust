// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The engine core of rank 0 (`EngineCore`, `v1/engine/core.py`): the
//! scheduler of `vllm-core` plans each step, every rank runs it, and the
//! scheduler takes the sampled tokens back.
//!
//! [`EngineCore::step`] is `step_with_batch_queue` with the reference's queue
//! of two steps (asynchronous scheduling): a step is planned while the one
//! before it has not reported back, and the engine only waits for the oldest
//! step when the queue is full or nothing else can be planned. In the
//! reference a planned step starts at once on the workers. Here rank 0 runs
//! it itself, so it starts with the next call of [`EngineCore::step`]: until
//! then the outputs of the step before it, which has ended, are on their way.
//! Plans, outputs and new requests follow each other as in the reference.
//!
//! Rank 0 hands each plan to the other ranks ([`RankExecutor`]), which run it
//! in [`serve_plans`]; the plans go down the process group's sockets, where an
//! idle rank blocks in its read instead of polling a shared-memory queue as
//! the reference's workers do. [`run_engine`] is the loop of
//! `run_busy_loop`: it waits for requests while there is no work, takes the
//! new ones before each step and sends each step's outputs on.
//!
//! [`kv_cache_config`] and [`scheduler_config`] derive what the scheduler
//! needs from the runner's KV layout and the route.

use std::collections::{HashMap, VecDeque};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::time::{Duration, Instant};

use vllm_core::kv::{
    GroupKind as CoreGroupKind, KvBlocks, KvCacheConfig, KvCacheGroup, ManagerConfig, NewBlockIds,
};
use vllm_core::{
    prefix_cache_hit_limit, DraftMetrics, EngineCoreOutput, FinishReason, ModelRunnerOutput,
    PrefillStats, PromptSpan, Request, RequestStatus, Scheduler, SchedulerConfig, SchedulerOutput,
    SchedulerTotals, SpecDecoding, StopParams, StopReason,
};
use vllm_media::processor::PromptImage;
use vllm_model::sampler::SamplingParams;
use vllm_sys::dist::ProcessGroup;
use vllm_sys::{Error, Result};
use vllm_text::logprobs::PromptLogprobRows;
use vllm_text::EngineOutput;

use crate::images::{patch_grid, EncodeImage, ImageSettings, RequestImage};
use crate::kv_cache::{GroupRole, KvLayout, KvPlan};
use crate::plan::{encode_shutdown, encode_step, RankMessage};
use crate::route::{PrefillPace, Route};
use crate::runner::{
    CachedRequest, NewRequest, PromptLogprobs, Runner, SampledRow, StepPlan, StepRecord, ZeroBlocks,
};
use crate::stop::stop_params;

/// `batch_queue_size` with asynchronous scheduling.
const BATCH_QUEUE_SIZE: usize = 2;

fn core_error(e: impl std::fmt::Display) -> Error {
    Error::new(format!("engine core: {e}"))
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

fn lcm(a: usize, b: usize) -> usize {
    a / gcd(a, b) * b
}

fn size(name: &str, v: i64) -> Result<usize> {
    usize::try_from(v)
        .ok()
        .filter(|&v| v > 0)
        .ok_or_else(|| Error::new(format!("{name} = {v}")))
}

/// The scheduler's view of the KV cache the runner planned
/// (`KVCacheConfig` with `resolve_kv_cache_block_sizes`), for the pools of
/// `plan`. The compact plan's aggregate count is the reference's: all
/// pools' blocks with one null block (`sum(capacities) - len + 1`).
///
/// Each runner group becomes the reference's group: GDN and PLE are Mamba
/// groups (`mamba_cache_mode` `align` with prefix caching, whose blocks are
/// the attention block, else `none` with one block of `max_model_len`),
/// the QSA ring a circular buffer of its rows (never cached, not split by
/// DCP), the QSA main keys full attention of `block_size * dcp_size`
/// tokens, Muse Glimmer's groups full attention or a sliding window, the
/// draft's KV a sliding window. The layout knows whether the route caches
/// prefixes (`prefix_caching`). The scheduler's block is the LCM
/// of the groups' blocks; the hash
/// block the GCD of the cacheable ones with prefix caching, else the
/// scheduler's. New attention blocks are reported for zeroing if the layout
/// wants it ([`KvLayout::zeroes_new_blocks`]), and no block spills
/// to host memory (`qsa_gpu_block_limit` 0 on the routes).
pub fn kv_cache_config(layout: &KvLayout, plan: KvPlan) -> Result<(KvCacheConfig, ManagerConfig)> {
    let prefix_caching = layout.prefix_caching;
    let block = size("block_size", layout.block_size)?;
    let dcp = size("dcp_size", layout.dcp_size)?;
    let max_model_len = size("max_model_len", layout.max_model_len)?;
    if prefix_caching && dcp > 1 {
        // No route caches with DCP, and the Mamba block of mode align
        // under DCP is not derived here.
        return Err(Error::new(
            "prefix caching with decode context parallelism is not supported",
        ));
    }
    let mamba_block = if prefix_caching { block } else { max_model_len };
    let mamba = |spec: &str| KvCacheGroup {
        kind: CoreGroupKind::Mamba {
            align: prefix_caching,
            speculative_blocks: layout.speculative_blocks(),
        },
        block_size: mamba_block,
        prefix_cacheable: true,
        spec: spec.to_owned(),
    };
    let window = |g: usize, spec: &str| -> Result<KvCacheGroup> {
        let window = (layout.window_of(g))
            .ok_or_else(|| Error::new(format!("KV group {g} has no sliding window")))?;
        Ok(KvCacheGroup {
            kind: CoreGroupKind::SlidingWindow {
                window: size("sliding_window", window)?,
                max_admission_blocks: layout.max_blocks_per_request(g),
            },
            block_size: block,
            prefix_cacheable: true,
            spec: spec.to_owned(),
        })
    };
    let full = |spec: &str| KvCacheGroup {
        kind: CoreGroupKind::FullAttention,
        block_size: block * dcp,
        prefix_cacheable: true,
        spec: spec.to_owned(),
    };
    let groups: Vec<KvCacheGroup> = layout
        .groups
        .iter()
        .enumerate()
        .map(|(g, role)| -> Result<KvCacheGroup> {
            Ok(match role {
                GroupRole::Gdn => mamba("gdn"),
                GroupRole::Ple => mamba("ple"),
                GroupRole::QsaRing => KvCacheGroup {
                    kind: CoreGroupKind::CircularBuffer,
                    block_size: size("ring_size", layout.qwen4()?.ring_size)?,
                    prefix_cacheable: false,
                    spec: "ring".to_owned(),
                },
                GroupRole::QsaMain => full("qsa"),
                GroupRole::Full => full("full"),
                GroupRole::Window => window(g, "window")?,
                GroupRole::Draft => window(g, "draft")?,
            })
        })
        .collect::<Result<_>>()?;
    let scheduler_block_size = groups.iter().map(|g| g.block_size).fold(1, lcm);
    let hash_block_size = if prefix_caching {
        groups
            .iter()
            .filter(|g| g.prefix_cacheable)
            .map(|g| g.block_size)
            .fold(0, gcd)
    } else {
        scheduler_block_size
    };
    let (num_blocks, num_blocks_per_group) = match plan {
        KvPlan::Shared { num_blocks } => (num_blocks, None),
        KvPlan::Compact { .. } => {
            let blocks: Vec<usize> = layout.pools(plan)?.iter().map(|p| p.blocks).collect();
            (
                blocks.iter().sum::<usize>() + 1 - blocks.len(),
                Some(blocks),
            )
        }
    };
    Ok((
        KvCacheConfig {
            num_blocks,
            num_blocks_per_group,
            groups,
            needs_kv_cache_zeroing: layout.zeroes_new_blocks(),
            gpu_block_limit: 0,
        },
        ManagerConfig {
            max_model_len,
            scheduler_block_size,
            hash_block_size,
            enable_caching: prefix_caching,
            watermark: 0.0,
        },
    ))
}

/// The scheduler settings of a route: its sequences and token budget,
/// chunked prefill, the reference's `scheduler_reserve_full_isl` (on), the
/// launcher's pace of prefills, the budget for the images of a server that
/// takes some, and the drafts of a route with speculative decoding.
pub fn scheduler_config(
    route: &Route,
    pace: PrefillPace,
    images: Option<&ImageSettings>,
    spec: Option<SpecDecoding>,
) -> Result<SchedulerConfig> {
    let max_num_batched_tokens = size("max_num_batched_tokens", route.max_num_batched_tokens)?;
    // `compute_mm_encoder_budget` returns the same number for both.
    let encoder = images.map_or(0, |images| images.encoder_budget(max_num_batched_tokens));
    Ok(SchedulerConfig {
        max_num_seqs: route.max_num_seqs,
        max_num_active_seqs: None,
        max_num_batched_tokens,
        max_num_scheduled_tokens: None,
        long_prefill_token_threshold: pace.token_threshold,
        prefill_schedule_interval: pace.schedule_interval,
        enable_chunked_prefill: true,
        scheduler_reserve_full_isl: true,
        max_num_encoder_input_tokens: encoder,
        encoder_cache_size: encoder,
        spec,
    })
}

/// A request for the engine.
#[derive(Debug, Clone, PartialEq)]
pub struct EngineRequest {
    pub id: String,
    pub prompt_token_ids: Vec<i64>,
    /// The images whose placeholders are in the prompt, in their order.
    pub images: Vec<PromptImage>,
    /// Finalized sampling parameters (eos applied, vocabulary checked).
    pub params: SamplingParams,
    /// What the engine core's stop check reads.
    pub stop: StopParams,
    /// `get_prefix_cache_hit_limit`: `Some(0)` reads nothing from the
    /// prefix cache.
    pub prefix_cache_hit_limit: Option<usize>,
    pub cache_salt: Option<String>,
    /// Teacher forcing (see [`NewRequest::forced_output`]).
    pub forced_output: Option<Vec<i64>>,
    /// Record each output position's [`StepRecord`].
    pub record: bool,
}

impl EngineRequest {
    /// A request of the API server: its stop checks and prefix-cache limit
    /// follow from its parameters (prompt logprobs skip prefix-cache
    /// reads, `skip_reading_prefix_cache` by default).
    pub fn new(
        id: impl Into<String>,
        prompt_token_ids: Vec<i64>,
        params: SamplingParams,
        max_model_len: usize,
        cache_salt: Option<String>,
    ) -> Result<Self> {
        let stop = stop_params(&params, prompt_token_ids.len(), max_model_len)?;
        Ok(Self {
            id: id.into(),
            prefix_cache_hit_limit: prefix_cache_hit_limit(
                params.prompt_logprobs.is_some(),
                None,
                None,
            ),
            prompt_token_ids,
            images: Vec::new(),
            params,
            stop,
            cache_salt,
            forced_output: None,
            record: false,
        })
    }
}

/// What a step gave one request (`EngineCoreOutput` with the worker's
/// logprobs).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RequestOutput {
    pub request_id: String,
    pub new_token_ids: Vec<i64>,
    pub finish_reason: Option<FinishReason>,
    pub stop_reason: Option<StopReason>,
    /// Where the prompt's tokens came from; with the first output only.
    pub prefill_stats: Option<PrefillStats>,
    /// The served top logprobs of each new token, for a request that wants
    /// them.
    pub logprobs: Vec<Vec<(i64, f64)>>,
    /// The prompt logprobs, with the request's first output.
    pub prompt_logprobs: Option<PromptLogprobs>,
    /// The new tokens' [`StepRecord`]s, for a request that asked for them.
    pub records: Vec<StepRecord>,
    /// The request's drafts, with its last output if the scheduler counts
    /// them.
    pub draft_metrics: Option<DraftMetrics>,
}

impl RequestOutput {
    /// For the text side's `OutputProcessor`.
    pub fn into_engine_output(self) -> Result<EngineOutput> {
        let id = |t: i64| u32::try_from(t).map_err(|_| Error::new(format!("token id {t}")));
        let ids = |tokens: Vec<i64>| tokens.into_iter().map(id).collect::<Result<Vec<u32>>>();
        let prompt_logprobs = self.prompt_logprobs.map(|p| -> Result<_> {
            Ok(PromptLogprobRows {
                width: p.width,
                token_ids: ids(p.token_ids)?,
                logprobs: p.logprobs,
                ranks: p.ranks,
            })
        });
        let logprobs = self.logprobs.into_iter().map(|row| {
            row.into_iter()
                .map(|(t, logprob)| Ok((id(t)?, logprob)))
                .collect()
        });
        Ok(EngineOutput {
            request_id: self.request_id,
            new_token_ids: ids(self.new_token_ids)?,
            finish_reason: self.finish_reason,
            stop_reason: self.stop_reason,
            logprobs: logprobs.collect::<Result<_>>()?,
            prompt_logprobs: prompt_logprobs.transpose()?,
            prefill_stats: self.prefill_stats,
            draft_metrics: self.draft_metrics,
        })
    }
}

/// Runs a plan on every rank and returns rank 0's rows.
pub trait StepExecutor {
    fn execute(&mut self, plan: &StepPlan) -> Result<Vec<SampledRow>>;
}

/// Rank 0's executor: sends each plan to the other ranks, then runs it.
#[derive(Debug)]
pub struct RankExecutor<'a, 'm, 'w, 'c> {
    runner: &'a mut Runner<'m, 'w, 'c>,
    group: &'a ProcessGroup,
}

impl<'a, 'm, 'w, 'c> RankExecutor<'a, 'm, 'w, 'c> {
    pub fn new(runner: &'a mut Runner<'m, 'w, 'c>, group: &'a ProcessGroup) -> Result<Self> {
        if group.rank() != 0 {
            return Err(Error::new(format!(
                "rank {} plans no steps; it serves rank 0's",
                group.rank()
            )));
        }
        Ok(Self { runner, group })
    }

    pub fn runner(&mut self) -> &mut Runner<'m, 'w, 'c> {
        self.runner
    }

    /// Ends [`serve_plans`] on the other ranks.
    pub fn shutdown(&self) -> Result<()> {
        if self.group.world_size() > 1 {
            self.group.broadcast(0, &encode_shutdown())?;
        }
        Ok(())
    }
}

impl StepExecutor for RankExecutor<'_, '_, '_, '_> {
    fn execute(&mut self, plan: &StepPlan) -> Result<Vec<SampledRow>> {
        if self.group.world_size() > 1 {
            self.group.broadcast(0, &encode_step(plan)?)?;
        }
        self.runner.step(plan)
    }
}

/// The ranks other than 0: run each plan rank 0 sends, until it ends the
/// run. Waiting for a plan blocks in the socket's read.
pub fn serve_plans(group: &ProcessGroup, runner: &mut Runner<'_, '_, '_>) -> Result<()> {
    if group.rank() == 0 {
        return Err(Error::new("rank 0 plans the steps; it serves none"));
    }
    loop {
        match RankMessage::decode(&group.broadcast(0, &[])?)? {
            RankMessage::Step(plan) => {
                runner.step(&plan)?;
            }
            RankMessage::Shutdown => return Ok(()),
        }
    }
}

/// What [`EngineCore::step`] lets its caller see and add.
pub trait StepHooks {
    /// `_process_aborts_queue`: requests aborted while the oldest step ran,
    /// aborted before the scheduler takes its output.
    fn early_aborts(&mut self) -> Vec<String> {
        Vec::new()
    }

    /// A step was planned.
    fn scheduled(&mut self, _step: u64, _plan: &SchedulerOutput, _scheduler: &Scheduler) {}

    /// Step `step`, planned before, ran on every rank.
    fn executed(&mut self, _step: u64, _plan: &SchedulerOutput, _output: &ModelRunnerOutput) {}

    /// The scheduler took the output of step `step`.
    fn updated(&mut self, _step: u64, _outputs: &[EngineCoreOutput], _scheduler: &Scheduler) {}
}

/// No hooks.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoHooks;

impl StepHooks for NoHooks {}

/// What one call of [`EngineCore::step`] did.
#[derive(Debug, Default)]
pub struct StepResult {
    pub outputs: Vec<RequestOutput>,
    /// Whether a step with tokens was planned.
    pub model_executed: bool,
}

/// What the engine keeps of an admitted request for the runner: a
/// preempted request is admitted again with them.
#[derive(Debug)]
struct Admitted {
    prompt_len: i64,
    images: Vec<PromptImage>,
    params: SamplingParams,
    forced_output: Option<Vec<i64>>,
    record: bool,
}

/// A step that has not reported back to the scheduler.
#[derive(Debug)]
struct InFlight {
    step: u64,
    plan: SchedulerOutput,
    /// The runner's plan, until the step runs.
    to_run: Option<StepPlan>,
    output: ModelRunnerOutput,
    rows: Vec<SampledRow>,
}

/// What the scheduler takes back of a step's rows.
fn runner_output(rows: &[SampledRow]) -> Result<ModelRunnerOutput> {
    let token =
        |&t: &i64| u32::try_from(t).map_err(|_| Error::new(format!("sampled token id {t}")));
    Ok(ModelRunnerOutput {
        req_ids: rows.iter().map(|r| r.id.clone()).collect(),
        sampled_token_ids: rows
            .iter()
            .map(|r| r.tokens.iter().map(token).collect())
            .collect::<Result<_>>()?,
    })
}

fn block_list(ids: &[usize]) -> Result<Vec<i32>> {
    ids.iter()
        .map(|&b| i32::try_from(b).map_err(|_| Error::new(format!("block id {b}"))))
        .collect()
}

fn block_lists(blocks: &KvBlocks) -> Result<Vec<Vec<i32>>> {
    blocks.iter().map(|ids| block_list(ids)).collect()
}

fn count(n: usize) -> Result<i64> {
    i64::try_from(n).map_err(|_| Error::new(format!("count {n}")))
}

/// The engine core of rank 0.
#[derive(Debug)]
pub struct EngineCore<E> {
    scheduler: Scheduler,
    executor: E,
    max_model_len: usize,
    requests: HashMap<String, Admitted>,
    /// The newest step first (`batch_queue.appendleft`).
    queue: VecDeque<InFlight>,
    next_step: u64,
}

impl<E: StepExecutor> EngineCore<E> {
    pub fn new(scheduler: Scheduler, executor: E, max_model_len: usize) -> Self {
        Self {
            scheduler,
            executor,
            max_model_len,
            requests: HashMap::new(),
            queue: VecDeque::new(),
            next_step: 0,
        }
    }

    pub fn scheduler(&self) -> &Scheduler {
        &self.scheduler
    }

    pub fn executor_mut(&mut self) -> &mut E {
        &mut self.executor
    }

    /// `has_work`: requests to plan, or steps that have not reported back.
    pub fn has_work(&self) -> bool {
        self.scheduler.has_requests() || !self.queue.is_empty()
    }

    /// `add_request`, with the input processor's length check: the prompt
    /// must leave room for one output token.
    pub fn add_request(&mut self, request: EngineRequest) -> Result<()> {
        let id = &request.id;
        let prompt_len = request.prompt_token_ids.len();
        if prompt_len == 0 || prompt_len >= self.max_model_len {
            return Err(Error::new(format!(
                "request {id}: a prompt of {prompt_len} tokens for max_model_len {}",
                self.max_model_len
            )));
        }
        if self.requests.contains_key(id) {
            return Err(Error::new(format!("request {id} is already running")));
        }
        let prompt = request
            .prompt_token_ids
            .iter()
            .map(|&t| {
                u32::try_from(t)
                    .ok()
                    .filter(|&t| i32::try_from(t).is_ok())
                    .ok_or_else(|| Error::new(format!("request {id}: token id {t}")))
            })
            .collect::<Result<Vec<_>>>()?;
        let images = request.images.iter().map(|image| PromptSpan {
            identifier: image.identifier.clone(),
            offset: image.offset,
            length: image.len(),
            frame: image.frame,
        });
        let images = images.collect();
        let core = Request::new(
            id.clone(),
            prompt,
            request.stop,
            request.cache_salt,
            request.prefix_cache_hit_limit,
            self.scheduler.kv_cache_manager().block_hasher(),
        )
        .with_images(images);
        self.scheduler.add_request(core).map_err(core_error)?;
        self.requests.insert(
            request.id,
            Admitted {
                prompt_len: count(prompt_len)?,
                images: request.images,
                params: request.params,
                forced_output: request.forced_output,
                record: request.record,
            },
        );
        Ok(())
    }

    /// `abort_requests`: the requests among `ids` that were still running.
    pub fn abort_requests(&mut self, ids: &[&str]) -> Result<Vec<String>> {
        let aborted = self
            .scheduler
            .finish_requests(ids, RequestStatus::FinishedAborted)
            .map_err(core_error)?;
        for id in &aborted {
            self.requests.remove(id);
        }
        Ok(aborted)
    }

    fn admitted(&self, id: &str) -> Result<&Admitted> {
        self.requests
            .get(id)
            .ok_or_else(|| Error::new(format!("the scheduler planned unknown request {id}")))
    }

    /// The runner's plan of a scheduler step.
    fn step_plan(&self, out: &SchedulerOutput) -> Result<StepPlan> {
        let new = out
            .scheduled_new_reqs
            .iter()
            .map(|n| {
                let a = self.admitted(&n.req_id)?;
                let images = a
                    .images
                    .iter()
                    .map(|image| {
                        Ok(RequestImage {
                            identifier: image.identifier.clone(),
                            offset: count(image.offset + image.frame)?,
                            grid: patch_grid(image.patches.grid)?,
                        })
                    })
                    .collect::<Result<_>>()?;
                Ok(NewRequest {
                    id: n.req_id.clone(),
                    prefill_token_ids: n.prefill_token_ids.iter().map(|&t| i64::from(t)).collect(),
                    prompt_len: a.prompt_len,
                    images,
                    params: a.params.clone(),
                    block_ids: block_lists(&n.block_ids)?,
                    num_computed_tokens: count(n.num_computed_tokens)?,
                    forced_output: a.forced_output.clone(),
                    record: a.record,
                })
            })
            .collect::<Result<_>>()?;
        let cached = out
            .scheduled_cached_reqs
            .iter()
            .map(|c| {
                Ok(CachedRequest {
                    id: c.req_id.clone(),
                    num_computed_tokens: count(c.num_computed_tokens)?,
                    new_block_ids: c.new_block_ids.as_ref().map(block_lists).transpose()?,
                })
            })
            .collect::<Result<_>>()?;
        let counts = |of: &[(String, usize)]| -> Result<Vec<(String, i64)>> {
            of.iter()
                .map(|(id, n)| Ok((id.clone(), count(*n)?)))
                .collect()
        };
        // An empty list when there is nothing to zero: the runner then does
        // not derive its own.
        let zero_block_ids = match &out.new_block_ids_to_zero {
            None => ZeroBlocks::Shared(Vec::new()),
            Some(NewBlockIds::Shared(ids)) => ZeroBlocks::Shared(block_list(ids)?),
            Some(NewBlockIds::PerGroup(groups)) => {
                let mut lists =
                    vec![Vec::new(); self.scheduler.kv_cache_manager().num_kv_cache_groups()];
                for (g, ids) in groups {
                    lists[*g] = block_list(ids)?;
                }
                ZeroBlocks::PerGroup(lists)
            }
        };
        let mut encode = Vec::new();
        for (id, inputs) in &out.scheduled_encoder_inputs {
            let images = &self.admitted(id)?.images;
            for &input in inputs {
                let image = images
                    .get(input)
                    .ok_or_else(|| Error::new(format!("request {id} has no image {input}")))?;
                encode.push(EncodeImage {
                    identifier: image.identifier.clone(),
                    patches: image.patches.clone(),
                });
            }
        }
        Ok(StepPlan {
            new,
            cached,
            num_scheduled_tokens: counts(&out.num_scheduled_tokens)?,
            num_draft_tokens: counts(&out.num_scheduled_drafts)?,
            skip_drafts: out.skip_drafts,
            finished: out.finished_req_ids.iter().cloned().collect(),
            preempted: out.preempted_req_ids.iter().cloned().collect(),
            zero_block_ids: Some(zero_block_ids),
            encode,
            free_images: out.free_encoder_mm_hashes.clone(),
        })
    }

    /// Plans a step and queues it; returns whether it has tokens
    /// (`model_executed`).
    fn schedule(&mut self, hooks: &mut dyn StepHooks) -> Result<bool> {
        let plan = self.scheduler.schedule().map_err(core_error)?;
        // Made now: the output of the step before may end requests of the plan.
        let to_run = Some(self.step_plan(&plan)?);
        let step = self.next_step;
        self.next_step += 1;
        hooks.scheduled(step, &plan, &self.scheduler);
        let has_tokens = plan.total_num_scheduled_tokens > 0;
        self.queue.push_front(InFlight {
            step,
            plan,
            to_run,
            output: ModelRunnerOutput::default(),
            rows: Vec::new(),
        });
        Ok(has_tokens)
    }

    /// Runs the queued steps that have not run on every rank, the oldest
    /// first.
    fn run_planned(&mut self, hooks: &mut dyn StepHooks) -> Result<()> {
        for queued in self.queue.iter_mut().rev() {
            let Some(plan) = queued.to_run.take() else {
                continue;
            };
            let rows = self.executor.execute(&plan)?;
            if queued.plan.total_num_scheduled_tokens > 0 {
                queued.output = runner_output(&rows)?;
            } else if !rows.is_empty() {
                return Err(Error::new("a step without tokens sampled rows"));
            }
            queued.rows = rows;
            hooks.executed(queued.step, &queued.plan, &queued.output);
        }
        Ok(())
    }

    /// The scheduler takes the oldest step's output.
    fn finish_oldest(&mut self, hooks: &mut dyn StepHooks) -> Result<Vec<RequestOutput>> {
        if self.queue.back().is_some_and(|q| q.to_run.is_some()) {
            self.run_planned(hooks)?;
        }
        let Some(mut done) = self.queue.pop_back() else {
            return Ok(Vec::new());
        };
        let early: Vec<String> = hooks.early_aborts();
        if !early.is_empty() {
            let ids: Vec<&str> = early.iter().map(String::as_str).collect();
            self.abort_requests(&ids)?;
        }
        let core_outputs = self
            .scheduler
            .update_from_output(&done.plan, &done.output)
            .map_err(core_error)?;
        hooks.updated(done.step, &core_outputs, &self.scheduler);
        let mut outputs = Vec::with_capacity(core_outputs.len());
        for o in core_outputs {
            let Some(row) = o.row else {
                // It ended without a step: an error of the request.
                self.requests.remove(&o.request_id);
                outputs.push(RequestOutput {
                    request_id: o.request_id,
                    finish_reason: o.finish_reason,
                    stop_reason: o.stop_reason,
                    prefill_stats: o.prefill_stats,
                    draft_metrics: o.draft_metrics,
                    ..RequestOutput::default()
                });
                continue;
            };
            let row = done.rows.get_mut(row).ok_or_else(|| {
                Error::new(format!("output of {} from missing row {row}", o.request_id))
            })?;
            if row.id != o.request_id {
                return Err(Error::new(format!(
                    "output of {} from the row of {}",
                    o.request_id, row.id
                )));
            }
            // A stop among a step's tokens leaves out those behind it.
            let kept = o.new_token_ids.len();
            row.top_logprobs.truncate(kept);
            row.records.truncate(kept);
            if o.finish_reason.is_some() {
                self.requests.remove(&o.request_id);
            }
            outputs.push(RequestOutput {
                request_id: o.request_id,
                new_token_ids: o.new_token_ids.iter().map(|&t| i64::from(t)).collect(),
                finish_reason: o.finish_reason,
                stop_reason: o.stop_reason,
                prefill_stats: o.prefill_stats,
                logprobs: std::mem::take(&mut row.top_logprobs),
                prompt_logprobs: row.prompt_logprobs.take(),
                records: std::mem::take(&mut row.records),
                draft_metrics: o.draft_metrics,
            });
        }
        Ok(outputs)
    }

    /// `step_with_batch_queue`: runs the step the last call planned, then
    /// plans one while the queue has room; takes the oldest step's output when
    /// the queue is full or nothing more can be planned, and returns it.
    pub fn step(&mut self, hooks: &mut dyn StepHooks) -> Result<StepResult> {
        self.run_planned(hooks)?;
        let mut model_executed = false;
        if self.scheduler.has_requests() {
            model_executed = self.schedule(hooks)?;
            if self.queue.len() < BATCH_QUEUE_SIZE
                && (model_executed || self.scheduler.has_requests())
            {
                return Ok(StepResult {
                    outputs: Vec::new(),
                    model_executed,
                });
            }
        } else if self.queue.is_empty() {
            return Ok(StepResult::default());
        }
        Ok(StepResult {
            outputs: self.finish_oldest(hooks)?,
            model_executed,
        })
    }

    pub fn into_executor(self) -> E {
        self.executor
    }
}

/// A command for [`run_engine`].
#[derive(Debug)]
pub enum EngineCommand {
    Add(Box<EngineRequest>),
    Abort(Vec<String>),
}

/// What [`run_engine`] sends back.
#[derive(Debug)]
pub enum EngineEvent {
    /// The outputs of a step.
    Outputs(Vec<RequestOutput>),
    /// The engine's state after a step, and when it has no more work.
    Stats(EngineStats),
    /// A request the engine did not admit.
    Rejected { request_id: String, error: String },
}

/// What the server's metrics show of the engine (`SchedulerStats`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EngineStats {
    pub running: usize,
    pub waiting: usize,
    /// The share of the KV cache's blocks in use, from 0 to 1.
    pub kv_cache_usage: f64,
    pub totals: SchedulerTotals,
    pub busy: Busy,
}

/// The time spent in steps since the start.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Busy {
    pub all: Duration,
    /// In those that brought a prompt forward
    /// ([`SchedulerTotals::prefill_tokens`]).
    pub prefill: Duration,
}

impl EngineStats {
    pub fn of(scheduler: &Scheduler, busy: Busy) -> Self {
        Self {
            running: scheduler.running().len(),
            waiting: scheduler.waiting().count(),
            kv_cache_usage: scheduler.kv_cache_manager().usage(),
            totals: scheduler.totals().clone(),
            busy,
        }
    }
}

/// The frontend's end of the engine's channels.
#[derive(Debug, Clone)]
pub struct EngineClient {
    commands: Sender<EngineCommand>,
    aborts: Sender<Vec<String>>,
}

impl EngineClient {
    /// Queues a request; false once the engine has stopped.
    pub fn add(&self, request: EngineRequest) -> bool {
        self.commands
            .send(EngineCommand::Add(Box::new(request)))
            .is_ok()
    }

    /// Aborts requests: before the oldest running step reports back if it
    /// is running, else with the next commands. False once the engine has
    /// stopped.
    pub fn abort(&self, ids: Vec<String>) -> bool {
        // Every abort also comes as a command, which aborts the requests
        // the early path missed (as in the reference).
        let _ = self.aborts.send(ids.clone());
        self.commands.send(EngineCommand::Abort(ids)).is_ok()
    }
}

/// The engine's end of its channels.
#[derive(Debug)]
pub struct EngineInbox {
    commands: Receiver<EngineCommand>,
    aborts: Receiver<Vec<String>>,
    events: Sender<EngineEvent>,
}

/// The channels between a frontend and [`run_engine`]: the client, the
/// engine's inbox and the receiver of its events.
pub fn engine_channels() -> (EngineClient, EngineInbox, Receiver<EngineEvent>) {
    let (commands_tx, commands) = mpsc::channel();
    let (aborts_tx, aborts) = mpsc::channel();
    let (events, events_rx) = mpsc::channel();
    (
        EngineClient {
            commands: commands_tx,
            aborts: aborts_tx,
        },
        EngineInbox {
            commands,
            aborts,
            events,
        },
        events_rx,
    )
}

impl EngineInbox {
    fn send_stats(&self, scheduler: &Scheduler, busy: Busy) -> bool {
        let stats = EngineStats::of(scheduler, busy);
        self.events.send(EngineEvent::Stats(stats)).is_ok()
    }

    /// The next command, if there is one: for a stand-in of [`run_engine`].
    pub fn try_command(&self) -> Option<EngineCommand> {
        self.commands.try_recv().ok()
    }
}

/// The early aborts of [`run_engine`]'s steps.
struct AbortQueue<'a>(&'a Receiver<Vec<String>>);

impl StepHooks for AbortQueue<'_> {
    fn early_aborts(&mut self) -> Vec<String> {
        self.0.try_iter().flatten().collect()
    }
}

/// `run_busy_loop` of rank 0: blocks while there is no work, takes every
/// queued command before each call of [`EngineCore::step`] and sends the
/// outputs it returns.
/// Returns when every client is gone (or no one receives the events) and
/// the engine has no work left; a failing step ends it with the error.
pub fn run_engine<E: StepExecutor>(engine: &mut EngineCore<E>, inbox: &EngineInbox) -> Result<()> {
    let mut connected = true;
    let mut busy = Busy::default();
    loop {
        if !engine.has_work() {
            if !connected {
                return Ok(());
            }
            // Idle: every abort also comes as a command.
            while inbox.aborts.try_recv().is_ok() {}
            // An abort may have changed the state since the last step.
            let _ = inbox.send_stats(engine.scheduler(), busy);
            match inbox.commands.recv() {
                Ok(command) => handle(engine, command, &inbox.events)?,
                Err(_) => return Ok(()),
            }
        }
        while connected {
            match inbox.commands.try_recv() {
                Ok(command) => handle(engine, command, &inbox.events)?,
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => connected = false,
            }
        }
        if !engine.has_work() {
            continue;
        }
        let begin = Instant::now();
        let prefilled = engine.scheduler().totals().prefill_tokens;
        let result = engine.step(&mut AbortQueue(&inbox.aborts))?;
        let took = begin.elapsed();
        busy.all += took;
        if engine.scheduler().totals().prefill_tokens > prefilled {
            busy.prefill += took;
        }
        if !result.outputs.is_empty()
            && inbox
                .events
                .send(EngineEvent::Outputs(result.outputs))
                .is_err()
        {
            // No one takes the outputs: the frontend is gone.
            connected = false;
        }
        let _ = inbox.send_stats(engine.scheduler(), busy);
    }
}

fn handle<E: StepExecutor>(
    engine: &mut EngineCore<E>,
    command: EngineCommand,
    events: &Sender<EngineEvent>,
) -> Result<()> {
    match command {
        EngineCommand::Add(request) => {
            let request_id = request.id.clone();
            if let Err(e) = engine.add_request(*request) {
                let _ = events.send(EngineEvent::Rejected {
                    request_id,
                    error: e.to_string(),
                });
            }
        }
        EngineCommand::Abort(ids) => {
            let ids: Vec<&str> = ids.iter().map(String::as_str).collect();
            engine.abort_requests(&ids)?;
        }
    }
    Ok(())
}
