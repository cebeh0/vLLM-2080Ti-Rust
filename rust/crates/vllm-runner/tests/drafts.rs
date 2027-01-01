// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Speculative decoding in the runner (Phase 6, building blocks 5 and 8): the
//! runner against tape runs of `parity/tape_multi.py` with DFlash2, where a
//! request that decodes computes its last token and seven drafts per step.
//!
//! The runner takes each step's plan from the tape and does the rest itself:
//! it verifies the drafts it proposed in the step before, moves the request
//! state on the GPU on and proposes the next drafts. Checked per step and
//! rank:
//! - each request verifies the reference's drafts and gets its tokens, in
//!   the end with its logprobs;
//! - every dumped module output is equal bit for bit: in a scenario with
//!   every module dumped every module of the target, else the text model and
//!   the logits. The text model's include the five states the draft model
//!   reads, and the logits have a row per draft and one more. The runs of
//!   building block 8 also dumped the draft model, from the inputs its kernel
//!   prepares to the candidates' scores;
//! - each scheduled request has the slot, the computed and the accepted
//!   tokens and the state column the reference gave it, on the GPU and on the
//!   host;
//! - the GDN and PLE states the next step starts from, and the state left at
//!   a block boundary for the prefix cache, have the reference's SHA-256.
//!
//! Runs, all in mode `safe`:
//! - `p6-b5-tape`: route fp8kv4x with 399 blocks, up to four requests per
//!   step (mode `align`). spec-short dumped every module; spec-medium
//!   decodes beside long prefills; the requests of spec-blocks pass the
//!   block boundary with every kind of accepted tokens; spec-prefix has
//!   chunks and a last chunk of one token.
//! - `p6-b5-tape-hit`: the same route; a request starts from a cached state.
//! - `p6-b5-tape-slots`: the same route; requests with one token to compute,
//!   filled up to eight rows, in a slot a longer prompt had before.
//! - `p6-b5-tape-nvfp4kv`: route nvfp4kv with one request (mode `none`).
//! - `p6-b8-tape`, `p6-b8-tape-1x`, `p6-b8-tape-nvfp4kv`: the scenarios of
//!   `tests/dflash.rs`, which gives the draft model the recorded steps, with
//!   several requests on fp8kv4x and with one on fp8kv1x and nvfp4kv.
//!
//! Runs in mode `fast` (Phase 6, building block 12): `p11-tape-fast`,
//! `p11-tape-fast-1x`, `p11-tape-fast-nvfp4kv`. The port captures its CUDA graphs
//! like the reference and runs the same steps in them, where neither side
//! sees module outputs. The prefills take the ways of `fast` with the state's
//! rows shared out over the ranks; fast-short and fast-alone dumped every
//! module of them.
//!
//! Runs in the modes with broken graphs (Phase 6, building block 16):
//! `p6-b16-tape-normal`, `p6-b16-tape-aggressive` and with one request
//! `p6-b16-tape-normal-1x`, `p6-b16-tape-aggressive-1x`. A step of up to
//! twice the tokens of a full step has the rows of its graph there. In
//! `normal` the port also runs the steps without graphs, in the same shapes.
//!
//! Past the indexer budget the reference selects blocks
//! nondeterministically, so the runner gets each step's recorded selections
//! and must use them all. spec-medium stays within the budget and was
//! recorded without them; there the runner selects for itself.
//!
//! The copies of a state to another block are also checked alone, for every
//! count of accepted tokens, against copies made on the host.
//!
//! The engine runs the requests of the tapes with one request at a time, too:
//! its own scheduler plans the steps, and each must schedule the tape's
//! tokens and drafts and give the tape's tokens.

#[path = "../../vllm-model/tests/common/mod.rs"]
mod common;
mod support;

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::ops::Range;
use std::path::Path;
use std::rc::Rc;

use serde_json::Value as Json;
use sha2::{Digest, Sha256};
use vllm_core::{
    DraftMetricsLevel, ModelRunnerOutput, Scheduler, SchedulerOutput, SpecDecoding, StopParams,
};
use vllm_loader::Checkpoint;
use vllm_model::gdn::TUNED_GDN_PREFILL;
use vllm_model::model::{MixerCache, EMBED_TOKENS};
use vllm_model::qsa_prefill::{CUBLAS_INDEXER, PAGED_WMMA, SHORT_PREFILL};
use vllm_model::{ops, ModelConfig, Runtime, TpRank};
use vllm_runner::align::{idx_mapping, AcceptedTokens, AlignStates};
use vllm_runner::engine::{
    kv_cache_config, scheduler_config, serve_plans, EngineCore, EngineRequest, RankExecutor,
    StepHooks,
};
use vllm_runner::kv_cache::{DraftKv, GroupRole, KvCache, KvLayout, KvSettings, SpecKv};
use vllm_runner::rank::{DraftSetup, KvBlockCount, RankSetup, DFLASH_DRAFTS};
use vllm_runner::route::{PrefillPace, Route, FP8_KV_1X, FP8_KV_4X, NVFP4_KV};
use vllm_runner::runner::{CachedRequest, NewRequest, Runner, SampledRow, StepPlan, ZeroBlocks};
use vllm_sys::dist::{run_ranks, test_args};
use vllm_sys::library::{load_reference_libraries, DEFAULT_SITE_PACKAGES};
use vllm_sys::{
    cuda, Arg, DType, Device, Error, Event, EventOptions, Result, Stream, Tensor, Value,
};

use support::draft::DraftDumps;
use support::tape::{block_lists, ints, param_differences, records, tape_steps};
use support::{replay_next, route_files, step_selections, Position, DEVICES, WORLD};

const NUM_SPEC: i64 = DFLASH_DRAFTS;

/// Clock cycles to keep a device busy before a step, about 40 ms: far longer
/// than the host takes to the embeddings of the step.
const BUSY_CYCLES: i64 = 60_000_000;

/// The K/V of the draft model Qwen4-35B-A3B-Dflash2 on one of two ranks (the
/// goldens of `tests/kv_draft.rs`).
fn spec_kv() -> SpecKv {
    SpecKv {
        num_tokens: NUM_SPEC,
        draft: DraftKv {
            num_layers: 5,
            num_kv_heads: 1,
            head_dim: 128,
            sliding_window: 2048,
        },
    }
}

/// Which models run in CUDA graphs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Graphs {
    None,
    Draft,
    /// All that the route's mode has.
    Both,
}

/// A tape run with DFlash2.
#[derive(Debug, Clone, Copy)]
struct DraftRun {
    tape: &'static str,
    route: Route,
    blocks: KvBlockCount,
    scenarios: &'static [&'static str],
    /// The scenario whose steps the run dumped every module of.
    full_dumps: Option<&'static str>,
    /// The scenario the run recorded no block selections of: its requests
    /// stay within the indexer budget, and the runner selects for itself.
    own_selections: Option<&'static str>,
    /// Whether the run dumped the draft model too.
    draft_dumps: bool,
    /// What runs in the CUDA graphs of the route. With `tape_drafts`
    /// [`Graphs::Both`] adds passes with fewer graphs, all in the same shapes.
    graphs: Graphs,
    /// The scenarios for the target's graphs: their contexts stay within the
    /// indexer's budget. Above it the selection of the blocks is not
    /// deterministic, and a graph cannot replay the recorded one.
    in_budget: &'static [&'static str],
    /// Whether the steps verify the tape's drafts whatever the runner
    /// proposed. Beside graphs the draft model follows a prompt in two parts,
    /// without them in one: its keys and values, and with them now and then a
    /// draft, differ from those of a tape of a mode without graphs.
    tape_drafts: bool,
}

impl DraftRun {
    /// Whether the tape's mode has graphs, too.
    fn tape_has_graphs(&self) -> bool {
        self.route.has_graphs() && !self.tape_drafts
    }
}

const SHARED_BLOCKS: KvBlockCount = KvBlockCount::Fixed(399);

const SEVERAL: DraftRun = DraftRun {
    tape: "p6-b5-tape",
    route: FP8_KV_4X,
    blocks: SHARED_BLOCKS,
    scenarios: &["spec-short", "spec-medium", "spec-blocks", "spec-prefix"],
    full_dumps: Some("spec-short"),
    own_selections: Some("spec-medium"),
    draft_dumps: false,
    graphs: Graphs::None,
    in_budget: &[],
    tape_drafts: false,
};

const HIT: DraftRun = DraftRun {
    tape: "p6-b5-tape-hit",
    route: FP8_KV_4X,
    blocks: SHARED_BLOCKS,
    scenarios: &["spec-hit"],
    full_dumps: None,
    own_selections: None,
    draft_dumps: false,
    graphs: Graphs::None,
    in_budget: &[],
    tape_drafts: false,
};

const SLOTS: DraftRun = DraftRun {
    tape: "p6-b5-tape-slots",
    route: FP8_KV_4X,
    blocks: SHARED_BLOCKS,
    scenarios: &["spec-slots"],
    full_dumps: None,
    own_selections: None,
    draft_dumps: false,
    graphs: Graphs::None,
    in_budget: &[],
    tape_drafts: false,
};

const MIXED: DraftRun = DraftRun {
    tape: "p6-b5-tape-mixed",
    route: FP8_KV_4X,
    blocks: SHARED_BLOCKS,
    scenarios: &["spec-mixed"],
    full_dumps: None,
    own_selections: None,
    draft_dumps: false,
    graphs: Graphs::None,
    in_budget: &[],
    tape_drafts: false,
};

const ALONE: DraftRun = DraftRun {
    tape: "p6-b5-tape-nvfp4kv",
    route: NVFP4_KV,
    blocks: KvBlockCount::Route,
    scenarios: &["spec-alone", "spec-alone-long"],
    full_dumps: Some("spec-alone"),
    own_selections: None,
    draft_dumps: false,
    graphs: Graphs::None,
    in_budget: &[],
    tape_drafts: false,
};

const DRAFTED: DraftRun = DraftRun {
    tape: "p6-b8-tape",
    route: FP8_KV_4X,
    blocks: SHARED_BLOCKS,
    scenarios: &["draft-short", "draft-window"],
    full_dumps: None,
    own_selections: None,
    draft_dumps: true,
    graphs: Graphs::None,
    in_budget: &[],
    tape_drafts: false,
};

const DRAFTED_ALONE: DraftRun = DraftRun {
    tape: "p6-b8-tape-1x",
    route: FP8_KV_1X,
    blocks: KvBlockCount::Fixed(510),
    scenarios: &["draft-alone"],
    ..DRAFTED
};

const DRAFTED_ALONE_NVFP4: DraftRun = DraftRun {
    tape: "p6-b8-tape-nvfp4kv",
    route: NVFP4_KV,
    blocks: KvBlockCount::Route,
    ..DRAFTED_ALONE
};

/// `route` in mode `fast`. Its tapes are of v0.3.10: since v0.3.9 the fork's
/// attention kernel for short steps is built without fast math.
const fn fast(route: Route) -> Route {
    Route {
        full_graphs: true,
        sm75_tuning: true,
        ..route
    }
}

const FAST: DraftRun = DraftRun {
    tape: "p11-tape-fast",
    route: fast(FP8_KV_4X),
    blocks: SHARED_BLOCKS,
    scenarios: &["fast-short", "spec-short", "fast-medium"],
    full_dumps: Some("fast-short"),
    own_selections: None,
    draft_dumps: false,
    graphs: Graphs::Both,
    in_budget: &["fast-short", "spec-short", "fast-medium"],
    tape_drafts: false,
};

const FAST_ALONE: DraftRun = DraftRun {
    tape: "p11-tape-fast-1x",
    route: fast(FP8_KV_1X),
    blocks: KvBlockCount::Fixed(510),
    scenarios: &["fast-alone", "fast-long"],
    full_dumps: Some("fast-alone"),
    in_budget: &["fast-alone", "fast-long"],
    ..FAST
};

const FAST_ALONE_NVFP4: DraftRun = DraftRun {
    tape: "p11-tape-fast-nvfp4kv",
    route: fast(NVFP4_KV),
    blocks: KvBlockCount::Route,
    ..FAST_ALONE
};

/// `route` in mode `normal`, or with full graphs in `aggressive`.
const fn broken(route: Route, full_graphs: bool) -> Route {
    Route {
        full_graphs,
        broken_graphs: true,
        ..route
    }
}

const NORMAL: DraftRun = DraftRun {
    tape: "p6-b16-tape-normal",
    route: broken(FP8_KV_4X, false),
    ..FAST
};

const NORMAL_ALONE: DraftRun = DraftRun {
    tape: "p6-b16-tape-normal-1x",
    route: broken(FP8_KV_1X, false),
    scenarios: &["fast-alone", "spec-alone"],
    in_budget: &["fast-alone", "spec-alone"],
    ..FAST_ALONE
};

const AGGRESSIVE: DraftRun = DraftRun {
    tape: "p6-b16-tape-aggressive",
    route: broken(FP8_KV_4X, true),
    ..FAST
};

const AGGRESSIVE_ALONE: DraftRun = DraftRun {
    tape: "p6-b16-tape-aggressive-1x",
    route: broken(FP8_KV_1X, true),
    ..NORMAL_ALONE
};

/// The tape runs in the full CUDA graphs of mode `fast`. The modes run the
/// same kernels in the target except for the PLE's: its results stay those of
/// the tape.
const SEVERAL_IN_GRAPHS: DraftRun = in_graphs(SEVERAL, &["spec-short", "spec-medium"]);

const DRAFTED_ALONE_IN_GRAPHS: DraftRun = in_graphs(DRAFTED_ALONE, &[]);

const ALONE_IN_GRAPHS: DraftRun = in_graphs(ALONE, &["spec-alone"]);

const fn in_graphs(run: DraftRun, in_budget: &'static [&'static str]) -> DraftRun {
    DraftRun {
        route: Route {
            full_graphs: true,
            ..run.route
        },
        graphs: Graphs::Both,
        in_budget,
        tape_drafts: true,
        ..run
    }
}

#[test]
fn runner_verifies_the_drafts_of_several_requests_in_graphs() {
    replay_tape(
        "runner_verifies_the_drafts_of_several_requests_in_graphs",
        SEVERAL_IN_GRAPHS,
    );
}

#[test]
fn runner_proposes_the_drafts_of_one_request_in_graphs() {
    replay_tape(
        "runner_proposes_the_drafts_of_one_request_in_graphs",
        DRAFTED_ALONE_IN_GRAPHS,
    );
}

#[test]
fn fast_steps_of_several_requests_match_the_reference_bitwise() {
    replay_tape(
        "fast_steps_of_several_requests_match_the_reference_bitwise",
        FAST,
    );
}

#[test]
fn fast_steps_of_one_request_match_the_reference_bitwise() {
    replay_tape(
        "fast_steps_of_one_request_match_the_reference_bitwise",
        FAST_ALONE,
    );
}

#[test]
fn fast_steps_over_nvfp4_kv_match_the_reference_bitwise() {
    replay_tape(
        "fast_steps_over_nvfp4_kv_match_the_reference_bitwise",
        FAST_ALONE_NVFP4,
    );
}

#[test]
fn normal_steps_of_several_requests_match_the_reference_bitwise() {
    replay_tape(
        "normal_steps_of_several_requests_match_the_reference_bitwise",
        NORMAL,
    );
}

#[test]
fn normal_steps_of_one_request_match_the_reference_bitwise() {
    replay_tape(
        "normal_steps_of_one_request_match_the_reference_bitwise",
        NORMAL_ALONE,
    );
}

#[test]
fn aggressive_steps_of_several_requests_match_the_reference_bitwise() {
    replay_tape(
        "aggressive_steps_of_several_requests_match_the_reference_bitwise",
        AGGRESSIVE,
    );
}

#[test]
fn aggressive_steps_of_one_request_match_the_reference_bitwise() {
    replay_tape(
        "aggressive_steps_of_one_request_match_the_reference_bitwise",
        AGGRESSIVE_ALONE,
    );
}

#[test]
fn runner_verifies_drafts_without_state_blocks_in_graphs() {
    replay_tape(
        "runner_verifies_drafts_without_state_blocks_in_graphs",
        ALONE_IN_GRAPHS,
    );
}

#[test]
fn runner_verifies_the_drafts_of_several_requests() {
    replay_tape("runner_verifies_the_drafts_of_several_requests", SEVERAL);
}

#[test]
fn runner_verifies_drafts_after_a_prefix_hit() {
    replay_tape("runner_verifies_drafts_after_a_prefix_hit", HIT);
}

#[test]
fn runner_fills_up_requests_in_slots_used_before() {
    replay_tape("runner_fills_up_requests_in_slots_used_before", SLOTS);
}

#[test]
fn runner_verifies_drafts_beside_a_prompt_of_one_token() {
    replay_tape("runner_verifies_drafts_beside_a_prompt_of_one_token", MIXED);
}

#[test]
fn runner_verifies_drafts_without_state_blocks() {
    replay_tape("runner_verifies_drafts_without_state_blocks", ALONE);
}

#[test]
fn runner_proposes_the_drafts_of_several_requests() {
    replay_tape("runner_proposes_the_drafts_of_several_requests", DRAFTED);
}

#[test]
fn runner_proposes_the_drafts_of_one_request() {
    replay_tape("runner_proposes_the_drafts_of_one_request", DRAFTED_ALONE);
}

#[test]
fn runner_proposes_the_drafts_of_one_request_with_pools_per_group() {
    replay_tape(
        "runner_proposes_the_drafts_of_one_request_with_pools_per_group",
        DRAFTED_ALONE_NVFP4,
    );
}

#[test]
fn engine_drafts_for_one_request() {
    run_engine_steps("engine_drafts_for_one_request", DRAFTED_ALONE);
}

#[test]
fn engine_drafts_for_one_request_with_pools_per_group() {
    run_engine_steps(
        "engine_drafts_for_one_request_with_pools_per_group",
        DRAFTED_ALONE_NVFP4,
    );
}

/// The event of kind `kind` a rank's step recorded with its sampling.
fn sample_event(run: &str, scenario: &str, rank: usize, step: usize, kind: &str) -> Option<Json> {
    let path = common::tape_run_trace_dir(run)
        .join("tape")
        .join(scenario)
        .join(format!("rank{rank}"))
        .join(format!("step{step}.sample.jsonl"));
    let text = std::fs::read_to_string(path).ok()?;
    // Only these lines are JSON for certain: launches of the sampler's
    // kernels list infinite logits.
    let kind_field = format!("\"k\": \"{kind}\"");
    let mut events = text
        .lines()
        .filter(|line| line.contains(&kind_field))
        .map(|line| serde_json::from_str::<Json>(line).unwrap());
    let event = events.next();
    assert!(
        events.next().is_none(),
        "{scenario} step{step}: two {kind} events"
    );
    event
}

/// Whether the extension for `VLLM_QWEN4_SM75_TUNING=1` computed the GDN
/// prefills of a rank's step in the reference.
fn recorded_tuned_gdn(run: &str, scenario: &str, rank: usize, step: usize) -> bool {
    let path = common::tape_run_trace_dir(run)
        .join("tape")
        .join(scenario)
        .join(format!("rank{rank}"))
        .join(format!("step{step}.jsonl"));
    // A step without modules, like one in a graph, has no such file.
    let text = std::fs::read_to_string(path).unwrap_or_default();
    text.contains("\"name\": \"qwen4_sm75_gdn.gdn_forward")
}

fn strings(v: &Json) -> Vec<String> {
    v.as_array()
        .unwrap_or_else(|| panic!("not a list: {v}"))
        .iter()
        .map(|s| s.as_str().unwrap().to_owned())
        .collect()
}

/// What a step of the reference did with a request.
#[derive(Debug)]
struct Accepted {
    id: String,
    drafts: Vec<i64>,
    /// The accepted drafts and the token after them; empty for a chunk that
    /// does not end its prompt.
    sampled: Vec<i64>,
}

/// The step's requests with their drafts and sampled tokens.
fn accepted_drafts(accept: &Json) -> Vec<Accepted> {
    let drafts = ints(&accept["drafts"]);
    let rejected = ints(&accept["rejected"]);
    strings(&accept["reqs"])
        .into_iter()
        .enumerate()
        .map(|(i, id)| {
            let input = ints(&accept["input"][i]);
            let sampled = ints(&accept["sampled"][i]);
            let n = drafts[i];
            if !sampled.is_empty() {
                assert_eq!(rejected[i], n + 1 - sampled.len() as i64, "{id}");
            }
            Accepted {
                id,
                drafts: input[input.len() - n as usize..].to_vec(),
                sampled,
            }
        })
        .collect()
}

/// `new_block_ids_to_zero` of a recorded plan.
fn zero_blocks(zero: &Json, groups: usize) -> ZeroBlocks {
    match zero {
        Json::Object(lists) => {
            let mut per_group = vec![Vec::new(); groups];
            for (g, ids) in lists {
                per_group[g.parse::<usize>().unwrap()] =
                    ints(ids).into_iter().map(|b| b as i32).collect();
            }
            ZeroBlocks::PerGroup(per_group)
        }
        Json::Null => ZeroBlocks::Shared(Vec::new()),
        ids => ZeroBlocks::Shared(ints(ids).into_iter().map(|b| b as i32).collect()),
    }
}

fn sha256(t: &Tensor) -> Result<String> {
    let bytes = ops::contiguous(t)?.to_bytes()?;
    Ok(Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

/// The digests of a request's GDN and PLE states as the tape made them
/// (`_states_event`): per layer the conv rows a step reads from token
/// `first` on in the block of `column`, and the SSM state `first` columns
/// further.
fn state_digests(
    runner: &Runner<'_, '_, '_>,
    blocks: &[Vec<i32>],
    column: usize,
    first: usize,
) -> Result<HashMap<String, Vec<String>>> {
    let kv = runner.kv_cache();
    let groups_of = |role: GroupRole| -> Vec<usize> {
        (0..kv.group_roles().len())
            .filter(|&g| kv.group_roles()[g] == role)
            .collect()
    };
    let (gdn, ple) = (groups_of(GroupRole::Gdn), groups_of(GroupRole::Ple));
    // The stored rows are the last dimension of the port's view.
    let conv_digest = |conv: &Tensor, block: i32| -> Result<String> {
        let rows = conv.sizes()?[2] - NUM_SPEC;
        let state = ops::select(conv, 0, i64::from(block))?;
        sha256(&ops::transpose(
            &ops::narrow(&state, 1, first as i64, rows)?,
            0,
            1,
        )?)
    };
    let mut digests = HashMap::new();
    for (l, layer) in kv.qwen4_caches()?.iter().enumerate() {
        let name = format!("language_model.model.layers.{l}");
        if let MixerCache::Gdn { state, group } = &layer.mixer {
            let row = &blocks[gdn[*group]];
            let ssm = ops::select(&state.ssm, 0, i64::from(row[column + first]))?;
            digests.insert(
                format!("{name}.linear_attn"),
                vec![conv_digest(&state.conv, row[column])?, sha256(&ssm)?],
            );
        }
        if let Some(state) = &layer.ple {
            let row = &blocks[ple[0]];
            digests.insert(
                format!("{name}.ple"),
                vec![conv_digest(&state.conv, row[column])?],
            );
        }
    }
    Ok(digests)
}

/// Where `ours` differs from the recorded digests.
fn digest_differences(what: &str, ours: &HashMap<String, Vec<String>>, tape: &Json) -> Vec<String> {
    let tape = tape.as_object().unwrap();
    let mut differing: Vec<&str> = tape
        .iter()
        .filter(|(layer, digests)| ours.get(*layer) != Some(&strings(digests)))
        .map(|(layer, _)| layer.as_str())
        .collect();
    differing.sort_unstable();
    let mut problems = Vec::new();
    if !differing.is_empty() {
        problems.push(format!(
            "{what}: {} of {} layers differ, first {:?}",
            differing.len(),
            tape.len(),
            &differing[..differing.len().min(3)]
        ));
    }
    if ours.len() != tape.len() {
        problems.push(format!(
            "{what}: {} layers with states, the reference's {}",
            ours.len(),
            tape.len()
        ));
    }
    problems
}

/// Compares the states a step left with the tape's; also returns how many
/// digests it compared.
fn state_differences(
    what: &str,
    runner: &Runner<'_, '_, '_>,
    states: &Json,
) -> Result<(usize, Vec<String>)> {
    let counters = runner.slot_counters()?;
    let (accepted, columns) = (counters.accepted, counters.columns);
    let block_size = runner.kv_cache().layout().block_size;
    let mut problems = Vec::new();
    let mut count = 0;
    for r in states["reqs"].as_array().unwrap() {
        let id = r["req"].as_str().unwrap();
        let what = format!("{what} {id}");
        let (Some(slot), Some(computed), Some(blocks)) = (
            runner.slot_of(id),
            runner.num_computed_tokens(id),
            runner.blocks_of(id),
        ) else {
            problems.push(format!("{what}: not running"));
            continue;
        };
        let column = columns.as_ref().map_or(0, |c| c[slot]);
        if i64::from(counters.computed[slot]) != computed {
            problems.push(format!(
                "{what}: {} computed tokens on the GPU, {computed} on the host",
                counters.computed[slot]
            ));
        }
        let ours = [
            slot as i64,
            computed,
            i64::from(column),
            i64::from(accepted[slot]),
        ];
        let theirs = ["slot", "computed", "column", "accepted"].map(|k| r[k].as_i64().unwrap());
        if ours != theirs {
            problems.push(format!(
                "{what}: slot, computed, column, accepted {ours:?}, the reference's {theirs:?}"
            ));
            continue;
        }
        let live = state_digests(runner, blocks, column as usize, accepted[slot] as usize - 1)?;
        problems.extend(digest_differences(&what, &live, &r["live"]));
        count += live.len();
        if !r["boundary"].is_null() {
            let column = (computed / block_size - 1) as usize;
            let boundary = state_digests(runner, blocks, column, 0)?;
            let what = format!("{what} boundary");
            problems.extend(digest_differences(&what, &boundary, &r["boundary"]));
            count += boundary.len();
        }
    }
    Ok((count, problems))
}

/// A request of a scenario as the runner played it.
#[derive(Debug)]
struct Played {
    /// Its place in the client's records.
    record: usize,
    tokens: Vec<i64>,
    top_logprobs: Vec<Vec<(i64, f64)>>,
}

impl Played {
    fn of(record: usize) -> Self {
        Self {
            record,
            tokens: Vec::new(),
            top_logprobs: Vec::new(),
        }
    }

    fn take(&mut self, row: SampledRow) {
        self.tokens.extend(row.tokens);
        self.top_logprobs.extend(row.top_logprobs);
    }
}

/// The requests of a step that a full CUDA graph can run: each with its last
/// token and seven drafts, and none with its whole prompt.
fn graph_requests(plan: &StepPlan) -> Option<usize> {
    let whole_prompt =
        |id: &str| (plan.new.iter()).any(|r| r.id == id && r.num_computed_tokens == 0);
    let runs = !plan.num_scheduled_tokens.is_empty()
        && plan.num_scheduled_tokens.iter().all(|(id, tokens)| {
            let drafts = plan.num_draft_tokens.iter().find(|(d, _)| d == id);
            *tokens == 1 + NUM_SPEC
                && drafts.is_some_and(|(_, n)| *n == NUM_SPEC)
                && !whole_prompt(id)
        });
    runs.then_some(plan.num_scheduled_tokens.len())
}

/// The rows of the smallest broken graph for the step: up to two steps of all
/// requests with all their drafts.
fn broken_graph_rows(plan: &StepPlan, route: &Route) -> Option<i64> {
    let tokens: i64 = plan.num_scheduled_tokens.iter().map(|(_, n)| n).sum();
    let most = 2 * route.max_num_seqs as i64 * (1 + NUM_SPEC);
    let rows = match tokens {
        0 => return None,
        1..=2 => tokens,
        3..=4 => 4,
        _ => (tokens + 7) / 8 * 8,
    };
    (route.broken_graphs && rows <= most).then_some(rows)
}

/// The tokens each scheduled request has behind it after the step.
fn context_lengths(plan: &StepPlan) -> HashMap<String, i64> {
    let new = plan.new.iter().map(|r| (&r.id, r.num_computed_tokens));
    let cached = plan.cached.iter().map(|r| (&r.id, r.num_computed_tokens));
    let computed: HashMap<&String, i64> = new.chain(cached).collect();
    (plan.num_scheduled_tokens.iter())
        .map(|(id, tokens)| (id.clone(), computed.get(id).copied().unwrap_or(0) + tokens))
        .collect()
}

const WAYS_OF_FAST: [&str; 4] = [SHORT_PREFILL, PAGED_WMMA, CUBLAS_INDEXER, TUNED_GDN_PREFILL];

/// The ways of `fast` that the QSA layers take in a step where a request has
/// more tokens than one that decodes: a prompt alone up to 4,096 tokens has a
/// prefill of its own, other steps the fork's CUDA kernel. From 16,384 tokens
/// on cuBLAS scores the blocks of a prompt.
fn ways_of_fast(
    plan: &StepPlan,
    route: &Route,
    lengths: &HashMap<String, i64>,
    decoding: &BTreeSet<String>,
) -> BTreeSet<String> {
    let mut ways = BTreeSet::new();
    if !route.sm75_tuning {
        return ways;
    }
    let scheduled = &plan.num_scheduled_tokens;
    if scheduled.iter().any(|&(_, rows)| rows > 1 + NUM_SPEC) {
        let alone = matches!(&scheduled[..], [(id, rows)] if *rows > 32 && lengths[id] <= 4096);
        ways.insert(if alone { SHORT_PREFILL } else { PAGED_WMMA }.to_owned());
    }
    if (scheduled.iter()).any(|(id, _)| !decoding.contains(id) && lengths[id] >= 16384) {
        ways.insert(CUBLAS_INDEXER.to_owned());
    }
    ways
}

/// The kernels whose variant depends on whether the mode has full CUDA
/// graphs, according to the recipes of the reference's routes
/// (`kernels-aot/routes`): the reference launches one variant in `fast` and
/// `aggressive` and another in `normal` and `safe`.
fn variant_differences(what: &str, route: &Route, launched: &[String]) -> Vec<String> {
    let recipe = Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "../../kernels-aot/routes/qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/\
         dflash2-fp8kv-4x262K-text-image/triton/specs.jsonl",
    );
    let recipe =
        std::fs::read_to_string(&recipe).unwrap_or_else(|e| panic!("{}: {e}", recipe.display()));
    let mut problems = Vec::new();
    let mut found = 0;
    for line in recipe.lines() {
        let spec: Json = serde_json::from_str(line).unwrap();
        let modes = strings(&spec["modes"]);
        let graphs = match &modes.iter().map(String::as_str).collect::<Vec<_>>()[..] {
            ["aggressive", "fast"] => true,
            ["normal", "safe"] => false,
            _ => continue,
        };
        let kernel = spec["qualname"].as_str().unwrap();
        let dir = spec["expected"]["cache_dir"].as_str().unwrap();
        let runs = launched.iter().any(|d| d == dir);
        found += 1;
        if runs != (graphs == route.full_graphs) {
            problems.push(format!(
                "{what}: variant {dir} of {kernel} for {modes:?}, launched: {runs}"
            ));
        }
    }
    if found == 0 {
        problems.push(format!("{what}: no kernels that depend on the mode"));
    }
    problems
}

/// Tensors of all the sizes a step's own tensors have. While they live, the
/// allocator has to put the next step's elsewhere: what lies in the same place
/// in every step then does so for a reason.
fn take_free_places(device: Device) -> Result<Vec<Tensor>> {
    (9..=21)
        .map(|power| ops::empty(&[1 << power], DType::I8, device))
        .collect()
}

/// What the draft model left for a request behind a step: its drafts, and the
/// digest of the keys and values it wrote for the step's tokens.
#[derive(Debug, PartialEq, Eq)]
struct Proposed {
    what: String,
    drafts: Vec<i64>,
    context: String,
}

impl Proposed {
    /// Behind a step that began with `computed` tokens of the request.
    fn read(runner: &Runner<'_, '_, '_>, what: String, id: &str, computed: i64) -> Result<Self> {
        let (Some(end), Some(blocks)) = (runner.num_computed_tokens(id), runner.blocks_of(id))
        else {
            return Err(Error::new(format!("{what}: not running")));
        };
        let kv = runner.kv_cache();
        let block_size = kv.layout().block_size;
        let group = (kv.group_roles().iter())
            .position(|&role| role == GroupRole::Draft)
            .ok_or_else(|| Error::new("no K/V of a draft model"))?;
        let column = (end - 1) / block_size;
        let block = i64::from(blocks[group][column as usize]);
        // Of a step over a boundary the part behind it.
        let first = (computed - column * block_size).max(0);
        let rows = end - column * block_size - first;
        let mut context = String::new();
        for layer in kv.draft_caches()? {
            for values in [&layer.key, &layer.value] {
                let of_block = ops::select(values, 0, block)?;
                context += &sha256(&ops::narrow(&of_block, 0, first, rows)?)?[..16];
            }
        }
        Ok(Self {
            what,
            drafts: runner.next_drafts(id)?,
            context,
        })
    }
}

/// Overwrites the first drafts a running request verifies next.
fn set_next_drafts(runner: &mut Runner<'_, '_, '_>, id: &str, drafts: &[i64]) -> Result<()> {
    let slot = runner
        .slot_of(id)
        .ok_or_else(|| Error::new(format!("{id} is not running")))? as i64;
    let device = runner.runtime().device();
    let n = drafts.len() as i64;
    let of_slot = ops::select(runner.sampler_mut().requests.draft_tokens(), 0, slot)?;
    ops::copy_(
        &ops::narrow(&of_slot, 0, 0, n)?,
        &Tensor::from_slice(drafts, &[n], device)?,
        false,
    )
}

fn replay_tape(name: &str, run: DraftRun) {
    let _gpus = support::gpus();
    let problems = run_ranks(WORLD, &test_args(name), |group| {
        load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES))?;
        let files = route_files(&run.route);
        let ckpt = Checkpoint::open(&files.model_dir)?;
        let config = ModelConfig::from_checkpoint(&files.model_dir)?;
        let draft = DraftSetup::open(&common::draft_model_dir(), NUM_SPEC)?;
        let setup = RankSetup {
            files: &files,
            ckpt: &ckpt,
            config: &config,
            group,
            devices: &DEVICES,
            route: run.route,
            images: None,
            draft: Some(&draft),
        };
        let rank = group.rank();
        let route = setup.route_sampling()?;
        let mut problems = Vec::new();
        let mut proposed_in = Vec::new();
        let passes: &[Graphs] = match run.graphs {
            // A tape of a mode with graphs is the reference for them. The
            // draft model's change its drafts, the target's nothing.
            Graphs::Both if !run.tape_drafts && !run.route.full_graphs => {
                &[Graphs::Both, Graphs::None]
            }
            Graphs::Both if !run.tape_drafts => &[Graphs::Both],
            Graphs::Both if run.in_budget.is_empty() => &[Graphs::Draft, Graphs::None],
            Graphs::Both => &[Graphs::Both, Graphs::Draft, Graphs::None],
            _ => &[Graphs::None],
        };
        for &graphs in passes {
            let scenarios = match graphs {
                Graphs::Both => run.in_budget,
                _ => run.scenarios,
            };
            let run = DraftRun {
                graphs,
                scenarios,
                ..run
            };
            let position = Rc::new(RefCell::new(Position::new(rank, run.tape, run.full_dumps)));
            let drafted = Rc::new(RefCell::new(DraftDumps::default()));
            let selections = Rc::new(RefCell::new(VecDeque::new()));
            let own_selections = Rc::new(Cell::new(false));
            // Whether the modules of the target and of the draft model run in the
            // step as in the tape, one by one and on the same tokens.
            let compares = Rc::new(Cell::new((true, run.draft_dumps)));
            // The ways of `fast` that the layers took in the step.
            let ways = Rc::new(RefCell::new(BTreeSet::new()));
            let (found, drafts) = setup.with_sized_runner(run.blocks, |runner, _| {
                if runner.has_graphs() != run.route.has_graphs() {
                    return Err(Error::new("the runner's graphs are not those of the route"));
                }
                match run.graphs {
                    Graphs::None => runner.release_graphs(),
                    Graphs::Draft => runner.release_target_graphs(),
                    Graphs::Both => {}
                }
                let (target, dumps) = (Rc::clone(&position), Rc::clone(&drafted));
                let compared = Rc::clone(&compares);
                // The models that ran module by module in the step.
                let ran = Rc::new(RefCell::new(BTreeSet::new()));
                let whole = Rc::clone(&ran);
                let taken_ways = Rc::clone(&ways);
                // What the device had to do before the step, and whether the host
                // waited for it before it had launched the embeddings.
                let before: Rc<RefCell<Option<Event>>> = Rc::default();
                let waited = Rc::new(Cell::new(false));
                let (busy, waits) = (Rc::clone(&before), Rc::clone(&waited));
                runner
                    .runtime()
                    .set_observer(Some(Box::new(move |module, outputs| {
                        if module == EMBED_TOKENS {
                            if let Some(event) = busy.borrow_mut().take() {
                                waits.set(event.query()?);
                            }
                        }
                        let (of_target, of_draft) = compared.get();
                        if ["language_model.model", "draft.model"].contains(&module) {
                            whole.borrow_mut().insert(module.to_owned());
                        }
                        if WAYS_OF_FAST.contains(&module) {
                            taken_ways.borrow_mut().insert(module.to_owned());
                        } else if !module.starts_with("draft.") {
                            if of_target {
                                target.borrow_mut().observe(module, outputs);
                            }
                        } else if of_draft {
                            dumps.borrow_mut().observe(module, outputs);
                        }
                        Ok(())
                    })));
                let (source, own) = (Rc::clone(&selections), Rc::clone(&own_selections));
                runner
                    .runtime()
                    .set_topk_replay(Some(Box::new(move |visible, out| {
                        Ok(!own.get() && replay_next(&source, visible, out)?)
                    })));
                let num_groups = runner.kv_cache().group_roles().len();
                let mut problems = Vec::new();
                let mut proposals = Vec::new();
                let mut running: BTreeSet<String> = BTreeSet::new();
                let mut graph_steps: BTreeMap<usize, usize> = BTreeMap::new();
                let mut broken_steps: BTreeMap<i64, usize> = BTreeMap::new();
                let mut ways_taken = BTreeSet::new();
                let mut taken = Vec::new();
                let mut first_step = true;
                for &scenario in run.scenarios {
                    own_selections.set(run.own_selections == Some(scenario));
                    let records = records(run.tape, scenario);
                    let mut requests: HashMap<String, Played> = HashMap::new();
                    let (mut proposed, mut kept, mut digests) = (0, 0, 0);
                    let steps = tape_steps(run.tape, scenario);
                    // Requests of the scenario before that ended in a step
                    // between the recordings.
                    let ends_here: BTreeSet<String> = steps
                        .iter()
                        .flat_map(|step| strings(&step.plan["finished"]))
                        .collect();
                    let finished: Vec<String> = running.difference(&ends_here).cloned().collect();
                    if !finished.is_empty() {
                        running.retain(|id| ends_here.contains(id));
                        let step_plan = StepPlan {
                            finished,
                            ..StepPlan::default()
                        };
                        runner.step(&step_plan)?;
                    }
                    for (k, step) in steps.iter().enumerate() {
                        let what = format!("rank {rank} {scenario} step{}", k + 1);
                        let plan = &step.plan;
                        let accept = sample_event(run.tape, scenario, rank, k + 1, "accept");
                        let finished = strings(&plan["finished"]);
                        for id in &finished {
                            if !running.remove(id) {
                                problems.push(format!("{what}: {id} finishes without running"));
                            }
                        }
                        let schedules = !plan["tokens"].as_array().unwrap().is_empty();
                        if schedules != accept.is_some() {
                            // The step in flight when the scenario's last request
                            // ended: the recording stopped before its sampling.
                            // Of its plan only the finished requests count for the
                            // next scenario.
                            if k + 1 != steps.len() || accept.is_some() {
                                problems.push(format!("{what}: no recorded sampling"));
                            }
                            let step_plan = StepPlan {
                                finished,
                                ..StepPlan::default()
                            };
                            runner.step(&step_plan)?;
                            break;
                        }
                        let mut new = Vec::new();
                        for n in plan["new"].as_array().unwrap() {
                            let id = n["req"].as_str().unwrap().to_owned();
                            let prompt = ints(&n["prompt"]);
                            let r = records
                                .iter()
                                .position(|r| r.prompt == prompt)
                                .unwrap_or_else(|| panic!("{what}: no record of {id}'s prompt"));
                            let params = route.params(&records[r].body, prompt.len())?;
                            problems.extend(param_differences(&id, &params, &n["params"]));
                            requests.insert(id.clone(), Played::of(r));
                            running.insert(id.clone());
                            new.push(NewRequest {
                                id,
                                prompt_len: prompt.len() as i64,
                                images: Vec::new(),
                                prefill_token_ids: prompt,
                                params,
                                block_ids: block_lists(&n["blocks"]),
                                num_computed_tokens: n["computed"].as_i64().unwrap(),
                                forced_output: None,
                                record: false,
                            });
                        }
                        let cached = plan["cached"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|c| CachedRequest {
                                id: c["req"].as_str().unwrap().to_owned(),
                                num_computed_tokens: c["computed"].as_i64().unwrap(),
                                new_block_ids: (!c["new_blocks"].is_null())
                                    .then(|| block_lists(&c["new_blocks"])),
                            })
                            .collect();
                        let accepted = accept.as_ref().map_or_else(Vec::new, accepted_drafts);
                        // The scheduler asks for no drafts when no request of the
                        // step can use them: after a chunk of a prompt, and when
                        // all reach their last token anyway. The tape's plan does
                        // not say so, the dumps do (the rule itself is checked in
                        // `vllm-core`'s tests).
                        let mut skip_drafts = accepted.iter().all(|a| a.sampled.is_empty());
                        if run.draft_dumps && schedules {
                            let step = format!("step{}.sample", k + 1);
                            let dumps = common::StepDumps::open_in(run.tape, scenario, rank, &step);
                            let mut drafted = drafted.borrow_mut();
                            drafted.begin(what.clone(), dumps);
                            if skip_drafts && drafted.has("draft.walk") {
                                problems.push(format!("{what}: drafts without a sampled token"));
                            }
                            skip_drafts = !drafted.has("draft.walk");
                        }
                        let step_plan = StepPlan {
                            new,
                            cached,
                            num_scheduled_tokens: plan["tokens"]
                                .as_array()
                                .unwrap()
                                .iter()
                                .map(|t| {
                                    (t[0].as_str().unwrap().to_owned(), t[1].as_i64().unwrap())
                                })
                                .collect(),
                            num_draft_tokens: plan["spec"]
                                .as_object()
                                .unwrap()
                                .iter()
                                .map(|(id, d)| (id.clone(), d.as_array().unwrap().len() as i64))
                                .collect(),
                            skip_drafts,
                            finished,
                            zero_block_ids: Some(zero_blocks(&plan["zero"], num_groups)),
                            ..StepPlan::default()
                        };
                        for a in &accepted {
                            proposed += a.drafts.len();
                            kept += a.sampled.len().saturating_sub(1);
                            // Before a request's first token its drafts are
                            // placeholders.
                            if requests.get(&a.id).is_some_and(|r| !r.tokens.is_empty()) {
                                if run.tape_drafts {
                                    set_next_drafts(runner, &a.id, &a.drafts)?;
                                    continue;
                                }
                                let ours = runner.next_drafts(&a.id)?;
                                if !ours.starts_with(&a.drafts) {
                                    problems.push(format!(
                                        "{what} {}: drafts {ours:?}, the reference's {:?}",
                                        a.id, a.drafts
                                    ));
                                }
                            }
                        }
                        let full = graph_requests(&step_plan).filter(|_| run.route.full_graphs);
                        let broken =
                            broken_graph_rows(&step_plan, &run.route).filter(|_| full.is_none());
                        if let Some(requests) = full {
                            *graph_steps.entry(requests).or_default() += 1;
                        }
                        if let Some(rows) = broken {
                            *broken_steps.entry(rows).or_default() += 1;
                        }
                        let for_graph = full.is_some() || broken.is_some();
                        if for_graph {
                            taken.push(take_free_places(runner.runtime().device())?);
                        }
                        // A graph runs without the modules' code.
                        let in_graph = run.graphs == Graphs::Both && for_graph;
                        let (of_target, of_draft) = (
                            !in_graph && !(run.tape_has_graphs() && for_graph),
                            run.draft_dumps && run.graphs == Graphs::None && !run.tape_drafts,
                        );
                        compares.set((of_target, of_draft));
                        if of_target {
                            position.borrow_mut().begin(scenario, k + 1);
                        }
                        let mut recorded = step_selections(run.tape, scenario, rank, k + 1);
                        if in_graph && full.is_some() {
                            recorded.clear();
                        }
                        let count = recorded.len();
                        *selections.borrow_mut() = recorded;
                        let computed: Vec<i64> = (accepted.iter())
                            .map(|a| runner.num_computed_tokens(&a.id).unwrap_or(0))
                            .collect();
                        let lengths = context_lengths(&step_plan);
                        let decoding: BTreeSet<String> = (requests.iter())
                            .filter(|(_, played)| !played.tokens.is_empty())
                            .map(|(id, _)| id.clone())
                            .collect();
                        cuda::sleep(BUSY_CYCLES)?;
                        let stream = Stream::current(DEVICES[rank])?;
                        *before.borrow_mut() = Some(stream.record_event(EventOptions::default())?);
                        let rows = runner.step(&step_plan).map_err(|e| {
                            Error::new(format!("{what}: {e}, after\n{}", problems.join("\n")))
                        })?;
                        // The first step may load its kernels.
                        let loads = std::mem::replace(&mut first_step, false);
                        if waited.take() && !loads {
                            problems.push(format!("{what}: waited for the step before"));
                        }
                        if rows.len() != accepted.len() {
                            problems.push(format!(
                                "{what}: {} rows for {} requests",
                                rows.len(),
                                accepted.len()
                            ));
                        }
                        for (row, a) in rows.into_iter().zip(&accepted) {
                            if row.id != a.id || row.tokens != a.sampled {
                                problems.push(format!(
                                    "{what}: {} got {:?}, the reference's {} {:?}",
                                    row.id, row.tokens, a.id, a.sampled
                                ));
                            }
                            requests
                                .get_mut(&row.id)
                                .unwrap_or_else(|| panic!("{what}: {} did not start", row.id))
                                .take(row);
                        }
                        if of_target {
                            problems.extend(position.borrow_mut().end());
                        }
                        if run.route.full_graphs && !skip_drafts {
                            for (a, computed) in accepted.iter().zip(computed) {
                                let what = format!("{what} {}", a.id);
                                proposals.push(Proposed::read(runner, what, &a.id, computed)?);
                            }
                        }
                        if of_draft && schedules {
                            // The proposed tokens are the walk's. In a step
                            // without drafts the reference hands on those of the
                            // pass before, which its runner then drops.
                            drafted.borrow_mut().end(&["draft.propose"]);
                            problems.append(&mut drafted.borrow_mut().problems);
                        }
                        let mut without_graph = BTreeSet::new();
                        if schedules && !in_graph {
                            without_graph.insert("language_model.model".to_owned());
                        }
                        if schedules
                            && !skip_drafts
                            && (run.graphs == Graphs::None || !run.route.full_graphs)
                        {
                            without_graph.insert("draft.model".to_owned());
                        }
                        let ways = std::mem::take(&mut *ways.borrow_mut());
                        let mut expected =
                            ways_of_fast(&step_plan, &run.route, &lengths, &decoding);
                        if recorded_tuned_gdn(run.tape, scenario, rank, k + 1) {
                            expected.insert(TUNED_GDN_PREFILL.to_owned());
                        }
                        if ways != expected {
                            problems.push(format!(
                                "{what}: the layers took {ways:?}, not {expected:?}"
                            ));
                        }
                        ways_taken.extend(ways);
                        let ran = std::mem::take(&mut *ran.borrow_mut());
                        if ran != without_graph {
                            problems.push(format!(
                                "{what}: without a graph ran {ran:?}, not {without_graph:?}"
                            ));
                        }
                        let left = selections.borrow().len();
                        if left != 0 {
                            problems.push(format!(
                                "{what}: {left} of {count} recorded block selections unused"
                            ));
                        }
                        for (id, slot) in &step.slots {
                            if runner.slot_of(id) != Some(*slot) {
                                problems.push(format!(
                                    "{what}: request {id} in slot {:?}, the reference's {slot}",
                                    runner.slot_of(id)
                                ));
                            }
                        }
                        match sample_event(run.tape, scenario, rank, k + 1, "states") {
                            Some(states) => {
                                let (n, differing) = state_differences(&what, runner, &states)?;
                                digests += n;
                                problems.extend(differing);
                            }
                            None if !accepted.is_empty() => {
                                problems.push(format!("{what}: no recorded states"));
                            }
                            None => {}
                        }
                    }
                    for played in requests.values() {
                        let record = &records[played.record];
                        let n = record.top_logprobs.len();
                        if !played.tokens.starts_with(&record.tokens)
                            || played.top_logprobs.get(..n) != Some(&record.top_logprobs[..])
                        {
                            problems.push(format!(
                                "{scenario} {}: sampled {:?}, served {:?}; their logprobs {:?}, \
                             served {:?}",
                                record.name,
                                played.tokens,
                                record.tokens,
                                played.top_logprobs,
                                record.top_logprobs
                            ));
                        }
                    }
                    if requests.len() != records.len()
                        || (proposed > 0 && kept == 0)
                        || digests == 0
                    {
                        problems.push(format!(
                        "{scenario}: {} of {} requests, {kept} accepted drafts, {digests} states",
                        requests.len(),
                        records.len()
                    ));
                    }
                    eprintln!(
                    "rank {rank} {scenario}: {} requests, {kept} of {proposed} drafts accepted, \
                     states of {digests} layers",
                    requests.len()
                );
                }
                runner.runtime().set_observer(None);
                runner.runtime().set_topk_replay(None);
                let expected = (graph_steps, broken_steps);
                eprintln!("rank {rank}: steps for full graphs and for broken ones {expected:?}");
                // A request alone fills the full graph in every step behind its
                // prompt.
                let broken = run.route.broken_graphs
                    && !(run.route.full_graphs && run.route.max_num_seqs == 1);
                if (!expected.0.is_empty(), !expected.1.is_empty())
                    != (run.route.full_graphs, broken)
                {
                    problems.push(format!("rank {rank}: not all kinds of steps for graphs"));
                }
                let steps = (runner.graph_steps(), runner.broken_graph_steps());
                if steps != expected {
                    problems.push(format!(
                        "rank {rank}: steps for graphs {steps:?}, in the tape {expected:?}"
                    ));
                }
                eprintln!("rank {rank}: ways of fast {ways_taken:?}");
                let backends = runner.all_reduce_backends();
                let by_pcie_ipc = backends.first() == Some(&"FLASHINFER_PCIE_IPC");
                if by_pcie_ipc != run.route.sm75_tuning {
                    problems.push(format!("rank {rank}: all-reduces by {backends:?}"));
                }
                problems.extend(variant_differences(
                    &format!("rank {rank}"),
                    &run.route,
                    &runner.runtime().launched_triton_variants(),
                ));
                Ok((problems, proposals))
            })?;
            problems.extend(found);
            proposed_in.push(drafts);
        }
        // Drafts that the tape does not give are compared between the passes.
        if let (true, Some((eager, in_graphs))) = (run.tape_drafts, proposed_in.split_last()) {
            if !in_graphs.is_empty() && eager.is_empty() {
                problems.push(format!("rank {rank}: no drafts"));
            }
            for (ours, graphs) in in_graphs.iter().zip(passes) {
                // The passes in the target's graphs play fewer scenarios.
                let whole = *graphs == Graphs::Draft;
                if ours.is_empty() || (whole && ours.len() != eager.len()) {
                    problems.push(format!(
                        "rank {rank}: drafts of {} requests in graphs of {graphs:?}, of {} without",
                        ours.len(),
                        eager.len()
                    ));
                }
                for ours in ours {
                    let without = eager.iter().find(|e| e.what == ours.what);
                    if without != Some(ours) {
                        problems.push(format!(
                            "in graphs of {graphs:?} {ours:?}, without {without:?}"
                        ));
                    }
                }
            }
        }
        group.all_gather_strings(&problems)
    })
    .unwrap();
    let problems: Vec<String> = problems.into_iter().flatten().collect();
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}

/// A step with tokens for one request.
#[derive(Debug, Clone, PartialEq, Eq)]
struct EngineStep {
    /// The request's place in the client's records.
    request: usize,
    num_tokens: i64,
    num_drafts: i64,
    /// What it sampled; `None` if the tape ends before.
    sampled: Option<Vec<i64>>,
}

/// The tape's steps with tokens, whose requests came one after the other.
fn taped_engine_steps(run: DraftRun, scenario: &str) -> Vec<EngineStep> {
    let mut ids: Vec<String> = Vec::new();
    let mut steps = Vec::new();
    for (k, step) in tape_steps(run.tape, scenario).iter().enumerate() {
        for new in step.plan["new"].as_array().unwrap() {
            ids.push(new["req"].as_str().unwrap().to_owned());
        }
        let tokens = step.plan["tokens"].as_array().unwrap();
        let [scheduled] = &tokens[..] else {
            assert!(tokens.is_empty(), "{scenario}: two requests in a step");
            continue;
        };
        let id = scheduled[0].as_str().unwrap();
        let drafts = &step.plan["spec"][id];
        steps.push(EngineStep {
            request: ids.iter().position(|i| i == id).unwrap(),
            num_tokens: scheduled[1].as_i64().unwrap(),
            num_drafts: drafts.as_array().map_or(0, |d| d.len() as i64),
            sampled: sample_event(run.tape, scenario, 0, k + 1, "accept")
                .map(|accept| accepted_drafts(&accept).remove(0).sampled),
        });
    }
    steps
}

/// The engine's steps with tokens, for requests named by their place.
#[derive(Debug, Default)]
struct EngineSteps(Vec<EngineStep>);

impl StepHooks for EngineSteps {
    fn executed(&mut self, _step: u64, plan: &SchedulerOutput, output: &ModelRunnerOutput) {
        for (id, n) in &plan.num_scheduled_tokens {
            let drafts = plan.num_scheduled_drafts.iter().find(|(r, _)| r == id);
            let row = output.req_ids.iter().position(|r| r == id).unwrap();
            let sampled = &output.sampled_token_ids[row];
            self.0.push(EngineStep {
                request: id.parse().unwrap(),
                num_tokens: *n as i64,
                num_drafts: drafts.map_or(0, |(_, n)| *n as i64),
                sampled: Some(sampled.iter().map(|&t| i64::from(t)).collect()),
            });
        }
    }
}

fn run_engine_steps(name: &str, run: DraftRun) {
    let _gpus = support::gpus();
    let problems = run_ranks(WORLD, &test_args(name), |group| {
        load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES))?;
        let files = route_files(&run.route);
        let ckpt = Checkpoint::open(&files.model_dir)?;
        let config = ModelConfig::from_checkpoint(&files.model_dir)?;
        let draft = DraftSetup::open(&common::draft_model_dir(), NUM_SPEC)?;
        let setup = RankSetup {
            files: &files,
            ckpt: &ckpt,
            config: &config,
            group,
            devices: &DEVICES,
            route: run.route,
            images: None,
            draft: Some(&draft),
        };
        let route = setup.route_sampling()?;
        let problems = setup.with_sized_runner(run.blocks, |runner, sizing| {
            // The steps come in the tape's order, so its selections do.
            let mut recorded = VecDeque::new();
            for scenario in run.scenarios {
                for k in 0..tape_steps(run.tape, scenario).len() {
                    recorded.extend(step_selections(run.tape, scenario, group.rank(), k + 1));
                }
            }
            let selections = Rc::new(RefCell::new(recorded));
            let source = Rc::clone(&selections);
            runner
                .runtime()
                .set_topk_replay(Some(Box::new(move |visible, out| {
                    replay_next(&source, visible, out)
                })));
            if group.rank() != 0 {
                serve_plans(group, runner)?;
                return Ok(Vec::new());
            }
            let (kv, settings) = kv_cache_config(runner.kv_cache().layout(), sizing.plan)?;
            let spec = SpecDecoding::dflash(NUM_SPEC as usize, DraftMetricsLevel::Detailed);
            let scheduler = Scheduler::new(
                scheduler_config(&run.route, PrefillPace::OFF, None, Some(spec))?,
                kv,
                &settings,
            )
            .map_err(|e| Error::new(e.to_string()))?;
            let max_model_len = run.route.max_model_len as usize;
            let executor = RankExecutor::new(runner, group)?;
            let mut engine = EngineCore::new(scheduler, executor, max_model_len);
            let mut problems = Vec::new();
            for scenario in run.scenarios {
                let mut steps = EngineSteps::default();
                for (i, record) in records(run.tape, scenario).into_iter().enumerate() {
                    let what = format!("{scenario} {}", record.name);
                    engine.add_request(EngineRequest {
                        id: i.to_string(),
                        images: Vec::new(),
                        params: route.params(&record.body, record.prompt.len())?,
                        prompt_token_ids: record.prompt,
                        stop: StopParams {
                            max_tokens: record.body["max_tokens"].as_u64().unwrap() as usize,
                            eos_token_id: None,
                            stop_token_ids: Vec::new(),
                            min_tokens: 0,
                            repetition: None,
                        },
                        prefix_cache_hit_limit: None,
                        cache_salt: None,
                        forced_output: None,
                        record: false,
                    })?;
                    let (mut tokens, mut top_logprobs) = (Vec::new(), Vec::new());
                    let mut drafts = None;
                    // The client sent the next request when it had this
                    // one's answer, so the step in flight behind it ran.
                    while engine.has_work() {
                        for output in engine.step(&mut steps)?.outputs {
                            if output.draft_metrics.is_some() != output.finish_reason.is_some() {
                                problems.push(format!("{what}: draft metrics before its end"));
                            }
                            tokens.extend(output.new_token_ids);
                            top_logprobs.extend(output.logprobs);
                            drafts = output.draft_metrics.or(drafts);
                        }
                    }
                    let n = record.top_logprobs.len();
                    if tokens != record.tokens
                        || top_logprobs.get(..n) != Some(&record.top_logprobs[..])
                    {
                        problems.push(format!(
                            "{what}: served {tokens:?}, the reference {:?}; logprobs \
                             {top_logprobs:?}, the reference's {:?}",
                            record.tokens, record.top_logprobs
                        ));
                    }
                    eprintln!("{what}: {} tokens, {drafts:?}", tokens.len());
                }
                let taped = taped_engine_steps(run, scenario);
                // The step in flight at the end is planned on both sides;
                // the tape has no sampling of it.
                if steps.0.len() != taped.len() {
                    problems.push(format!(
                        "{scenario}: {} steps, the reference's {}",
                        steps.0.len(),
                        taped.len()
                    ));
                }
                for (k, (mut ours, theirs)) in steps.0.into_iter().zip(taped).enumerate() {
                    if theirs.sampled.is_none() {
                        ours.sampled = None;
                    }
                    if ours != theirs {
                        problems.push(format!(
                            "{scenario} step {}: {ours:?}, the reference's {theirs:?}",
                            k + 1
                        ));
                    }
                }
            }
            let executor = engine.into_executor();
            executor.shutdown()?;
            let left = selections.borrow().len();
            if left > 0 {
                problems.push(format!("{left} recorded selections were not used"));
            }
            Ok(problems)
        })?;
        group.all_gather_strings(&problems)
    })
    .unwrap();
    let problems: Vec<String> = problems.into_iter().flatten().collect();
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}

/// One state of a layer in the KV buffer, by bytes from its start.
#[derive(Debug, Clone, Copy)]
struct HostState {
    /// The absolute KV-cache group.
    group: usize,
    /// Where the state of block 0 lies, and how far the next block's.
    base: usize,
    block_stride: usize,
    /// A conv state's rows of tokens; an SSM state is one row.
    rows: usize,
    row_bytes: usize,
}

impl HostState {
    /// `rows` rows of `block` from `row` on.
    fn at(&self, block: i32, row: usize, rows: usize) -> Range<usize> {
        let start =
            self.base + usize::try_from(block).unwrap() * self.block_stride + row * self.row_bytes;
        start..start + rows * self.row_bytes
    }

    /// Where the state `bias` tokens after the first of column `src` lies
    /// and where its copy in column `dst` goes: a conv state's rows from
    /// there to its end, an SSM state from the block `bias` columns on.
    fn copy(
        &self,
        row: &[i32],
        (src, dst, bias): (usize, usize, usize),
    ) -> (Range<usize>, Range<usize>) {
        if self.rows == 1 {
            return (self.at(row[src + bias], 0, 1), self.at(row[dst], 0, 1));
        }
        let rows = self.rows - bias;
        (self.at(row[src], bias, rows), self.at(row[dst], 0, rows))
    }
}

/// Every GDN and PLE state of `kv`.
fn host_states(kv: &KvCache) -> Result<Vec<HostState>> {
    let start = kv.buffer().data_ptr()?;
    let roles = kv.group_roles();
    let gdn: Vec<usize> = (0..roles.len())
        .filter(|&g| roles[g] == GroupRole::Gdn)
        .collect();
    let ple = roles.iter().position(|&r| r == GroupRole::Ple).unwrap();
    // The port's view of a conv state is [blocks, channels, rows].
    let conv = |t: &Tensor, group: usize| -> Result<HostState> {
        let (sizes, strides) = (t.sizes()?, t.strides()?);
        assert_eq!(strides[1], 1);
        assert_eq!(strides[2], sizes[1]);
        Ok(HostState {
            group,
            base: (t.data_ptr()? - start) as usize,
            block_stride: strides[0] as usize * t.dtype()?.size_in_bytes(),
            rows: sizes[2] as usize,
            row_bytes: sizes[1] as usize * t.dtype()?.size_in_bytes(),
        })
    };
    let mut states = Vec::new();
    for layer in kv.qwen4_caches()? {
        if let MixerCache::Gdn { state, group } = &layer.mixer {
            states.push(conv(&state.conv, gdn[*group])?);
            let (sizes, strides) = (state.ssm.sizes()?, state.ssm.strides()?);
            let bytes = state.ssm.dtype()?.size_in_bytes();
            states.push(HostState {
                group: gdn[*group],
                base: (state.ssm.data_ptr()? - start) as usize,
                block_stride: strides[0] as usize * bytes,
                rows: 1,
                row_bytes: sizes[1..].iter().product::<i64>() as usize * bytes,
            });
        }
        if let Some(state) = &layer.ple {
            states.push(conv(&state.conv, ple)?);
        }
    }
    Ok(states)
}

/// Bytes that repeat nowhere near.
fn pattern(len: usize) -> Vec<u8> {
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    let mut bytes = Vec::with_capacity(len + 8);
    while bytes.len() < len {
        // xorshift64
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        bytes.extend_from_slice(&x.to_le_bytes());
    }
    bytes.truncate(len);
    bytes
}

/// `torch.equal`.
fn equal(a: &Tensor, b: &Tensor) -> Result<bool> {
    match ops::op("aten::equal", "")?.call(&[Arg::Tensor(a), Arg::Tensor(b)])?[..] {
        [Value::Bool(equal)] => Ok(equal),
        ref other => Err(Error::new(format!("aten::equal returned {other:?}"))),
    }
}

/// The states of two requests in a small KV cache whose blocks are filled
/// with a pattern.
struct CopyBench {
    rt: Runtime,
    kv: KvCache,
    align: AlignStates,
    accepted: AcceptedTokens,
    states: Vec<HostState>,
    /// Per request each group's blocks by column.
    blocks: Vec<Vec<Vec<i32>>>,
    before: Vec<u8>,
    filled: Tensor,
}

/// The slots of the two requests, in batch order.
const COPY_SLOTS: [usize; 2] = [3, 1];
/// Columns of a request's state blocks: two of tokens and one per draft.
const COPY_COLUMNS: usize = 2 + NUM_SPEC as usize + 1;

impl CopyBench {
    fn new() -> Result<Self> {
        load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES))?;
        let files = route_files(&FP8_KV_4X);
        let config = ModelConfig::from_checkpoint(&files.model_dir)?;
        let layout = KvLayout::new(
            &config,
            TpRank::new(0, WORLD)?,
            &KvSettings {
                spec: Some(spec_kv()),
                ..FP8_KV_4X.kv_settings()
            },
        )?;
        let device = Device::Cuda(0);
        let rt = Runtime::new(0, &files.triton_aot)?;
        let groups = layout.groups.len();
        // Every column a block of its own, behind the null block.
        let mut next = 0..;
        let mut take = || next.next().map(|b: i32| b + 1).unwrap();
        let blocks: Vec<Vec<Vec<i32>>> = COPY_SLOTS
            .iter()
            .map(|_| {
                (0..groups)
                    .map(|g| match layout.groups[g] {
                        GroupRole::Gdn | GroupRole::Ple => {
                            (0..COPY_COLUMNS).map(|_| take()).collect()
                        }
                        _ => Vec::new(),
                    })
                    .collect()
            })
            .collect();
        let num_blocks = usize::try_from(take()).unwrap();
        let kv = KvCache::for_profile_run(&rt, layout, num_blocks)?;
        let align = AlignStates::new(&kv, FP8_KV_4X.max_model_len, FP8_KV_4X.max_num_seqs, device)?;
        for (&slot, blocks) in COPY_SLOTS.iter().zip(&blocks) {
            align.write_tables(slot, blocks)?;
        }
        let before = pattern(usize::try_from(kv.bytes()).unwrap());
        let filled = Tensor::from_bytes(&before, &[kv.bytes()], DType::U8, device)?;
        Ok(Self {
            accepted: AcceptedTokens::new(FP8_KV_4X.max_num_seqs, device)?,
            states: host_states(&kv)?,
            rt,
            kv,
            align,
            blocks,
            before,
            filled,
        })
    }

    /// Sets every slot's accepted tokens and state column as a step that
    /// ended `columns` further and kept `accepted` leaves them.
    fn set(&self, accepted: [i32; 2], columns: [i64; 2]) -> Result<Tensor> {
        ops::copy_(self.kv.buffer(), &self.filled, false)?;
        let mapping = idx_mapping(&COPY_SLOTS, self.rt.device())?;
        let counts = Tensor::from_slice(&accepted, &[2], self.rt.device())?;
        self.accepted.store(&self.rt, &mapping, &counts)?;
        let block_size = self.kv.layout().block_size;
        for (&slot, column) in COPY_SLOTS.iter().zip(columns) {
            // The column of a request that computed all of its tokens.
            self.align.add_request(slot, (column + 1) * block_size)?;
        }
        Ok(mapping)
    }

    /// int32 `[slots]` with the computed tokens of the two requests.
    fn of_slots(&self, computed: [i64; 2]) -> Result<Tensor> {
        let mut values = vec![0i32; FP8_KV_4X.max_num_seqs];
        for (&slot, computed) in COPY_SLOTS.iter().zip(computed) {
            values[slot] = computed as i32;
        }
        let len = values.len() as i64;
        Tensor::from_slice(&values, &[len], self.rt.device())
    }

    /// The whole buffer against the pattern with the `(src, dst, bias)`
    /// copies of the two requests made on the host, and the counters.
    fn check(
        &self,
        what: &str,
        copies: [Option<(usize, usize, usize)>; 2],
        accepted: [i32; 2],
        columns: [i64; 2],
    ) -> Result<()> {
        let expected = ops::clone(&self.filled)?;
        for (blocks, copy) in self.blocks.iter().zip(copies) {
            let Some(copy) = copy else {
                continue;
            };
            for state in &self.states {
                let (from, to) = state.copy(&blocks[state.group], copy);
                let len = to.len() as i64;
                let bytes = &self.before[from];
                ops::copy_(
                    &ops::narrow(&expected, 0, to.start as i64, len)?,
                    &Tensor::from_bytes(bytes, &[len], DType::U8, self.rt.device())?,
                    false,
                )?;
            }
        }
        let actual = self.kv.buffer();
        assert_eq!(
            equal(actual, &self.filled)?,
            copies.iter().all(Option::is_none),
            "{what}: whether anything was copied"
        );
        if !equal(actual, &expected)? {
            let (actual, expected) = (actual.to_bytes()?, expected.to_bytes()?);
            let mut differing = (0..actual.len()).filter(|&i| actual[i] != expected[i]);
            let first = differing.next();
            panic!(
                "{what}: {} bytes differ, first {first:?}",
                differing.count() + 1
            );
        }
        let (counts, all_columns) = (self.accepted.to_vec()?, self.align.state_columns()?);
        for (i, &slot) in COPY_SLOTS.iter().enumerate() {
            assert_eq!(counts[slot], accepted[i], "{what}: accepted of slot {slot}");
            assert_eq!(
                i64::from(all_columns[slot]),
                columns[i],
                "{what}: column of slot {slot}"
            );
        }
        // The slots outside the batch keep theirs.
        for slot in (0..counts.len()).filter(|s| !COPY_SLOTS.contains(s)) {
            assert_eq!((counts[slot], all_columns[slot]), (1, 0), "{what}: {slot}");
        }
        Ok(())
    }
}

/// `postprocess_state` for every step that can reach a block boundary: with
/// 0 to 7 drafts, every count of kept tokens and every place of the
/// boundary among them. The state at the boundary must arrive in the block
/// that ends there, from the block column of the step's end, and nothing
/// else may change.
#[test]
fn states_at_a_boundary_are_copied_for_every_count_of_accepted_tokens() {
    let _gpus = support::gpus();
    let bench = CopyBench::new().unwrap();
    let block_size = bench.kv.layout().block_size;
    // (tokens past the boundary, kept tokens, column of the step's end
    // relative to the boundary's)
    let mut cases = BTreeSet::new();
    for drafts in 0..=NUM_SPEC {
        for kept in 1..=drafts + 1 {
            for past in 0..kept {
                let end = past - kept + drafts + 1;
                cases.insert((past, kept, i64::from(end > 0)));
            }
        }
    }
    // Every bias from another column, and within the block when the step
    // ended at the boundary itself.
    assert_eq!(cases.len(), 35 + 8);
    // Steps that do not reach the boundary, or that began behind it.
    cases.extend([(-1, 3, 0), (3, 3, 1), (-1, 3, 1)]);
    let cases: Vec<_> = cases.into_iter().collect();
    // The two requests of a launch are at different cases and boundaries.
    let half = cases.len() / 2;
    for i in 0..cases.len() {
        let pair = [cases[i], cases[(i + half) % cases.len()]];
        let kept = pair.map(|(_, kept, _)| kept as i32);
        // Boundaries after the first and the second block.
        let ends = [0i64, 1];
        let columns = [ends[0] + pair[0].2, ends[1] + pair[1].2];
        let columns = columns.map(|c| c.min(1 + NUM_SPEC));
        let mapping = bench.set(kept, columns).unwrap();
        let computed = [
            (ends[0] + 1) * block_size + pair[0].0,
            (ends[1] + 1) * block_size + pair[1].0,
        ];
        bench
            .align
            .postprocess(
                &bench.rt,
                &bench.accepted,
                &bench.of_slots(computed).unwrap(),
                &mapping,
            )
            .unwrap();
        let mut copies = [None; 2];
        let mut accepted = kept;
        for r in 0..2 {
            let (past, kept, _) = pair[r];
            if (0..kept).contains(&past) {
                let bias = (kept - 1 - past) as usize;
                if columns[r] == ends[r] {
                    accepted[r] = 1;
                }
                if columns[r] != ends[r] || bias != 0 {
                    copies[r] = Some((columns[r] as usize, ends[r] as usize, bias));
                }
            }
        }
        let what = format!("cases {pair:?}");
        bench.check(&what, copies, accepted, columns).unwrap();
    }
}

/// `preprocess_state` after every count of kept tokens: a step that ends in
/// the next block takes the state behind the kept tokens along, one that
/// stays leaves it where it is.
#[test]
fn states_move_to_the_next_block_after_every_count_of_accepted_tokens() {
    let _gpus = support::gpus();
    let bench = CopyBench::new().unwrap();
    let block_size = bench.kv.layout().block_size;
    for kept in 1..=(NUM_SPEC as i32 + 1) {
        let kept = [kept, NUM_SPEC as i32 + 2 - kept];
        // The first request passes a boundary with eight more tokens, the
        // second stays short of its one.
        let mapping = bench.set(kept, [0, 1]).unwrap();
        let computed = [block_size - 3, 2 * block_size - 8];
        let starts = Tensor::from_slice(&[0i32, 8, 16, 16, 16], &[5], bench.rt.device()).unwrap();
        bench
            .align
            .preprocess(
                &bench.rt,
                &bench.accepted,
                &bench.of_slots(computed).unwrap(),
                &mapping,
                &starts,
            )
            .unwrap();
        let copy = Some((0, 1, kept[0] as usize - 1));
        bench
            .check(
                &format!("kept {kept:?}"),
                [copy, None],
                [1, kept[1]],
                [1, 1],
            )
            .unwrap();
    }
}
