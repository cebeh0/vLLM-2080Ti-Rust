// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The text model of Muse Glimmer 1.5 on both ranks against the tapes of its
//! routes without drafts (reference image with ordered partial sums): the
//! prefill and the decode steps of some prompts, each on the KV cache the
//! steps before left. The outputs of the modules that the tape has must agree
//! bit for bit, and the greedy tokens have to be the served ones for all
//! prompts. `raw-repeat-9k` takes several prefill steps and leaves the sliding
//! window behind.
//!
//! With NVFP4 weights this is `p8-b5-tape`, with INT4 ones `p10-tape-text`.
//! There the prompts reach every path of a layer: sums that the all-reduce
//! makes (few tokens), and an exchange of the products with the MLP whole and
//! in chunks.

mod common;

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::rc::Rc;

use serde_json::Value as Json;
use vllm_loader::Checkpoint;
use vllm_model::muse::attention::{
    AttentionDims, AttentionLimits, AttentionPages, AttentionPlanner, AttentionRequest,
    AttentionStep, FloatWorkspace,
};
use vllm_model::muse::model::{MUSE_LOGITS_PROCESSOR, MUSE_TEXT_MODEL};
use vllm_model::muse::{
    MuseConfig, MuseLayerCache, MuseLayerType, MuseModel, MuseStep, MuseWeights,
};
use vllm_model::{ops, Runtime, TpRank};
use vllm_sys::dist::{run_ranks, test_args, ProcessGroup, TpCommunicator};
use vllm_sys::library::{load_reference_libraries, load_sm75_muse, DEFAULT_SITE_PACKAGES};
use vllm_sys::{cuda, DType, Device, Tensor};

use common::MuseFiles;

const WORLD: usize = 2;
const DEVICES: [i32; WORLD] = [0, 1];

/// What the tape has of a prompt besides its tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Dumped {
    Nothing,
    /// The outputs of some modules, those of the layers among them.
    Some,
    /// Those of all modules.
    All,
}

/// A route's files and the prompts of its tape.
struct Tape {
    files: MuseFiles,
    prompts: &'static [(&'static str, Dumped)],
}

const NVFP4: Tape = Tape {
    files: common::MUSE_NVFP4,
    prompts: &[
        ("short-sky-blue", Dumped::All),
        ("medium-04", Dumped::Nothing),
        ("raw-repeat-9k", Dumped::Nothing),
    ],
};

const INT4: Tape = Tape {
    files: common::MUSE_INT4,
    prompts: &[
        ("short-sky-blue", Dumped::All),
        ("raw-story", Dumped::All),
        ("medium-10", Dumped::Some),
        ("medium-04", Dumped::Nothing),
        ("raw-repeat-9k", Dumped::Some),
    ],
};

/// The whole model, which returns what its text model does.
const ROOT: &str = "";

/// `_get_kv_cache_groups_uniform_page_size` of 39 sliding and 13 full layers:
/// three groups of sliding layers, taken in turns, then the full ones. Every
/// group has 13 layers, one behind the other in its blocks.
const SLIDING_GROUPS: usize = 3;
const LAYERS_PER_GROUP: i64 = 13;
const PAGE_SIZE: i64 = 64;
/// Blocks for the longest prompt and what the prompts before it left.
const NUM_BLOCKS: i64 = 1024;
const MAX_NUM_TOKENS: i64 = 2048;

/// The KV group of every layer and its place there.
fn placements(config: &MuseConfig) -> Vec<(usize, i64)> {
    let (mut sliding, mut full) = (0, 0);
    let place = |kind: &MuseLayerType| match kind {
        MuseLayerType::Sliding => {
            sliding += 1;
            let at = sliding - 1;
            (at % SLIDING_GROUPS, (at / SLIDING_GROUPS) as i64)
        }
        MuseLayerType::Full => {
            full += 1;
            (SLIDING_GROUPS, full - 1)
        }
    };
    config.layer_types.iter().map(place).collect()
}

/// One recorded step of a request.
struct TapeStep {
    query_len: i64,
    num_computed_tokens: i64,
    /// The blocks the step adds, per group.
    new_blocks: Vec<Vec<i32>>,
}

/// The plans of the steps of `prompt`, as the scheduler gave them to `rank`.
fn tape_steps(tape: &str, prompt: &str, rank: usize) -> Vec<TapeStep> {
    let dir = common::tape_run_trace_dir(tape)
        .join("tape")
        .join(prompt)
        .join(format!("rank{rank}"));
    let mut steps = Vec::new();
    while let Ok(text) = std::fs::read_to_string(dir.join(format!("step{}.jsonl", steps.len() + 1)))
    {
        let plan: Json = text
            .lines()
            .find(|line| line.contains("\"k\": \"plan\""))
            .map(|line| serde_json::from_str(line).unwrap())
            .expect("a step without the scheduler's plan");
        let (request, blocks) = match plan["new"].get(0) {
            Some(new) => (new, "blocks"),
            None => (&plan["cached"][0], "new_blocks"),
        };
        let groups = request[blocks].as_array().map_or(&[][..], Vec::as_slice);
        steps.push(TapeStep {
            query_len: plan["total"].as_i64().unwrap(),
            num_computed_tokens: request["computed"].as_i64().unwrap(),
            new_blocks: groups
                .iter()
                .map(|group| {
                    let ids = common::ids(group).into_iter();
                    ids.map(|id| i32::try_from(id).unwrap()).collect()
                })
                .collect(),
        });
    }
    steps
}

/// The first of the largest logits.
fn greedy(logits: &Tensor) -> i64 {
    let logits = ops::to_dtype(logits, DType::F32).unwrap();
    let logits = logits.to_vec::<f32>().unwrap();
    let mut best = 0;
    for (i, logit) in logits.iter().enumerate() {
        if *logit > logits[best] {
            best = i;
        }
    }
    best as i64
}

type Observed = Rc<RefCell<Vec<(String, Vec<Tensor>)>>>;

/// What a rank runs the steps with.
struct Rig<'a> {
    rank: usize,
    tape: &'static str,
    rt: &'a Runtime,
    comm: &'a TpCommunicator,
    model: &'a MuseModel<'a>,
    caches: &'a [MuseLayerCache],
    observed: Observed,
}

impl Rig<'_> {
    /// Runs the recorded steps of `prompt`: the greedy tokens, and the
    /// modules whose outputs differ from the dumps.
    fn run(
        &self,
        planners: &mut [AttentionPlanner],
        prompt: &str,
        dumped: Dumped,
    ) -> (Vec<i64>, Vec<String>) {
        let (rank, device) = (self.rank, self.rt.device());
        let served = common::served_record_in(self.tape, prompt);
        let mut ids = common::ids(&served["prompt_token_ids"]);
        let prompt_len = ids.len() as i64;
        ids.extend(common::ids(&served["output_token_ids"]));
        let mut blocks: Vec<Vec<i32>> = vec![Vec::new(); planners.len()];
        let (mut tokens, mut problems) = (Vec::new(), Vec::new());
        for (n, step) in tape_steps(self.tape, prompt, rank).iter().enumerate() {
            let (start, len) = (step.num_computed_tokens, step.query_len);
            let end = start + len;
            for (all, new) in blocks.iter_mut().zip(&step.new_blocks) {
                all.extend(new);
            }
            let attention: Vec<AttentionStep> = (planners.iter_mut().zip(&blocks))
                .map(|(planner, blocks)| {
                    let request = AttentionRequest {
                        query_len: len,
                        num_computed_tokens: start,
                        blocks,
                    };
                    planner.step(self.rt, &[request], false).unwrap()
                })
                .collect();
            let input: Vec<i32> = ids[start as usize..end as usize]
                .iter()
                .map(|&id| i32::try_from(id).unwrap())
                .collect();
            let input_ids = Tensor::from_slice(&input, &[len], device).unwrap();
            let positions: Vec<i64> = (start..end).collect();
            let positions = Tensor::from_slice(&positions, &[len], device).unwrap();
            let embeds = self.model.embed(self.rt, self.comm, &input_ids).unwrap();
            let inputs = MuseStep {
                embeds: &embeds,
                positions: &positions,
                planners,
                attention: &attention,
            };
            let hidden = (self.model)
                .forward(self.rt, self.comm, self.caches, &inputs)
                .unwrap()
                .hidden_states;
            // The reference computes logits after every step, dumped or not.
            if end >= prompt_len || dumped != Dumped::Nothing {
                let last = Tensor::from_slice(&[len - 1], &[1], device).unwrap();
                let logits = (self.model)
                    .compute_logits(self.rt, self.comm, &hidden, &last)
                    .unwrap();
                if end >= prompt_len {
                    tokens.push(greedy(&logits));
                }
            }
            let outputs = self.observed.borrow_mut().split_off(0);
            if dumped != Dumped::Nothing {
                let what = format!("rank {rank} {prompt} step{}", n + 1);
                let open = |step: &str| common::StepDumps::open_in(self.tape, prompt, rank, step);
                let dumps = [
                    open(&format!("step{}", n + 1)),
                    open(&format!("step{}.sample", n + 1)),
                ];
                problems.extend(compare_modules(&what, dumped, &dumps, outputs));
            }
        }
        (tokens, problems)
    }
}

/// The text model's `__call__` runs no hooks; what it returns the tape has as
/// the output of the whole model.
fn name_in_tape(module: &str) -> &str {
    match module {
        MUSE_TEXT_MODEL => ROOT,
        module => module,
    }
}

/// The modules whose outputs the tape has for `prompt`, whatever the step.
fn dumped_modules(tape: &str, prompt: &str, rank: usize) -> HashSet<String> {
    let steps = 1..=tape_steps(tape, prompt, rank).len();
    steps
        .flat_map(|n| [format!("step{n}"), format!("step{n}.sample")])
        .map(|step| common::StepDumps::open_in(tape, prompt, rank, &step))
        .flat_map(|dumps| dumps.files.into_iter().map(|(_, module, _)| module))
        .collect()
}

/// The differences between the observed outputs of a step and its dumps. A
/// module that runs several times has as many of both, in the same order.
fn compare_modules(
    what: &str,
    dumped: Dumped,
    dumps: &[common::StepDumps; 2],
    observed: Vec<(String, Vec<Tensor>)>,
) -> Vec<String> {
    let mut by_module: HashMap<&str, usize> = HashMap::new();
    let mut problems = Vec::new();
    for (module, outputs) in &observed {
        let module = name_in_tape(module);
        let files = dumps[usize::from(module == MUSE_LOGITS_PROCESSOR)].of(module);
        if files.is_empty() && dumped == Dumped::Some {
            continue;
        }
        let at = by_module.entry(module).or_default();
        let Some(file) = files.get(*at) else {
            problems.push(format!("{what} {module}: output {at} is not in the tape"));
            continue;
        };
        *at += 1;
        for (i, output) in outputs.iter().enumerate() {
            problems.extend(common::compare_with_dump(
                &format!("{what} {module} out.{i}"),
                output,
                file,
                &format!("out.{i}"),
            ));
        }
    }
    let mut missing: BTreeMap<&str, usize> = BTreeMap::new();
    for (_, module, _) in dumps.iter().flat_map(|d| &d.files) {
        *missing.entry(module).or_default() += 1;
    }
    for (module, count) in missing {
        let seen = by_module.get(module).copied().unwrap_or(0);
        if seen != count {
            problems.push(format!("{what} {module}: {seen} of {count} outputs seen"));
        }
    }
    let modules = by_module.values().sum::<usize>();
    eprintln!(
        "{what}: {modules} outputs compared, {} differ",
        problems.len()
    );
    problems
}

/// All prompts on one rank.
fn run_rank(
    group: &ProcessGroup,
    tape: &Tape,
    ckpt: &Checkpoint,
    config: &MuseConfig,
) -> Vec<String> {
    let files = &tape.files;
    let rank = group.rank();
    let device_index = DEVICES[rank];
    cuda::set_device(device_index).unwrap();
    let comm = TpCommunicator::new(group, &DEVICES).unwrap();
    let device = Device::Cuda(device_index);
    let tp = TpRank::new(rank, WORLD).unwrap();
    let humming = files.humming(device_index).unwrap();
    let repack = humming.as_ref().map(|h| &h.repack);
    if humming.is_none() {
        comm.set_up_exchange(group, &DEVICES, config.hidden_size)
            .unwrap();
    }
    let weights = MuseWeights::load(ckpt, config, tp, device, repack).unwrap();
    let rt = Runtime::new(device_index, &files.triton_aot()).unwrap();
    let dense = humming.as_ref().map(|h| &h.dispatch);
    let model = MuseModel::new(config, tp, &weights, dense, &rt).unwrap();

    let dims = AttentionDims {
        heads: config.num_attention_heads / WORLD as i64,
        kv_heads: config.num_key_value_heads / WORLD as i64,
        head_dim: config.head_dim,
        page_size: PAGE_SIZE,
    };
    let limits = AttentionLimits {
        max_num_reqs: 1,
        max_num_tokens: MAX_NUM_TOKENS,
        max_pages_per_req: NUM_BLOCKS,
        num_spec_tokens: 0,
    };
    let workspace = FloatWorkspace::new(&rt, &dims, MAX_NUM_TOKENS).unwrap();
    let mut planners: Vec<AttentionPlanner> = (0..=SLIDING_GROUPS)
        .map(|group| {
            let window = (group < SLIDING_GROUPS).then_some(config.sliding_window);
            AttentionPlanner::new(&rt, dims, limits, window, &workspace).unwrap()
        })
        .collect();
    let shape = [
        NUM_BLOCKS,
        LAYERS_PER_GROUP,
        dims.kv_heads,
        PAGE_SIZE,
        2 * dims.head_dim,
    ];
    let pages = ops::zeros(&shape, DType::U8, device).unwrap();
    let caches: Vec<MuseLayerCache> = placements(config)
        .into_iter()
        .map(|(group, at)| {
            let own = ops::select(&pages, 1, at).unwrap();
            let pages = AttentionPages::new(&own, &dims).unwrap();
            MuseLayerCache { pages, group }
        })
        .collect();

    let rig = Rig {
        rank,
        tape: files.tape,
        rt: &rt,
        comm: &comm,
        model: &model,
        caches: &caches,
        observed: Rc::default(),
    };
    let mut problems = Vec::new();
    for &(prompt, dumped) in tape.prompts {
        let sink = Rc::clone(&rig.observed);
        rt.set_observer((dumped != Dumped::Nothing).then(|| {
            // Copies of every output of a long step do not fit on the card.
            let wanted = (dumped == Dumped::Some).then(|| dumped_modules(files.tape, prompt, rank));
            let observer: vllm_model::runtime::Observer = Box::new(move |module, outputs| {
                if matches!(&wanted, Some(names) if !names.contains(name_in_tape(module))) {
                    return Ok(());
                }
                let copies = outputs.iter().map(|t| ops::clone(t));
                let copies = copies.collect::<vllm_sys::Result<Vec<_>>>()?;
                sink.borrow_mut().push((module.to_owned(), copies));
                Ok(())
            });
            observer
        }));
        let (tokens, differing) = rig.run(&mut planners, prompt, dumped);
        problems.extend(differing);
        let record = common::served_record_in(files.tape, prompt);
        let served = common::ids(&record["output_token_ids"]);
        eprintln!("rank {rank} {prompt}: tokens {tokens:?}");
        if tokens != served {
            problems.push(format!(
                "rank {rank} {prompt}: tokens {tokens:?}, served {served:?}"
            ));
        }
    }
    problems
}

fn compare(name: &str, tape: &Tape) {
    let problems = run_ranks(WORLD, &test_args(name), |group| {
        load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES))?;
        load_sm75_muse()?;
        let dir = tape.files.model_dir();
        let ckpt = Checkpoint::open(&dir)?;
        let config = MuseConfig::from_checkpoint(&dir)?;
        group.all_gather_strings(&run_rank(group, tape, &ckpt, &config))
    })
    .unwrap();
    let problems: Vec<String> = problems.into_iter().flatten().collect();
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}

#[test]
fn muse_text_model_matches_reference_on_both_ranks() {
    let name = "muse_text_model_matches_reference_on_both_ranks";
    compare(name, &NVFP4);
}

#[test]
fn muse_int4_text_model_matches_reference_on_both_ranks() {
    let name = "muse_int4_text_model_matches_reference_on_both_ranks";
    compare(name, &INT4);
}
