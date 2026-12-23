// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The vision tower on both TP2 ranks against the tape run `p5-tape-image`
//! (`rust/parity/tape_image.py`): from the picture files the reference was
//! sent, through the port's decoder and image processor, to the embeddings.
//!
//! In every step in which the reference ran its tower, the port runs its own
//! over the same pictures. Same kernels on the same inputs, so every dumped
//! module output of the tower must agree bit for bit: all of them for
//! `image-full`, the tower's stages for the other scenarios (two pictures in
//! one run, a picture that is already in the encoder cache, more pictures
//! than fit into one step, and many shapes).

mod common;

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;

use serde_json::Value as Json;
use vllm_loader::Checkpoint;
use vllm_media::image;
use vllm_media::processor::{Patches, Processor};
use vllm_model::vision::{VisionInput, VISUAL};
use vllm_model::{ops, Runtime, TextConfig, TpRank, VisionConfig, VisionTower, VisionWeights};
use vllm_sys::dist::{run_ranks, test_args, ProcessGroup, TpCommunicator};
use vllm_sys::library::{load_reference_libraries, DEFAULT_SITE_PACKAGES};
use vllm_sys::{cuda, Device, Tensor};

const RUN: &str = "p5-tape-image";
const WORLD: usize = 2;
const DEVICES: [i32; WORLD] = [0, 1];
/// `--mm-processor-kwargs` of the reference (the launcher's default).
const PIXELS: [u64; 2] = [65_536, 1_048_576];

/// The chats of the tape run, in order.
fn requests() -> Vec<Json> {
    let path = common::tape_run_trace_dir(RUN)
        .parent()
        .unwrap()
        .join("requests.jsonl");
    std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

/// The port's patches of the pictures of `request`.
fn patches(request: &Json, processor: &Processor) -> Vec<Arc<Patches>> {
    let dir = common::tape_run_trace_dir(RUN)
        .parent()
        .unwrap()
        .join("images");
    request["images"]
        .as_array()
        .unwrap()
        .iter()
        .map(|name| {
            let data = std::fs::read(dir.join(name.as_str().unwrap())).unwrap();
            let image = image::decode(&data).unwrap();
            Arc::new(processor.run(&image).unwrap())
        })
        .collect()
}

/// The first line of a recorded step: what the scheduler planned.
fn plan(label: &str, rank: usize, step: &str) -> Json {
    let path = common::tape_run_trace_dir(RUN)
        .join("tape")
        .join(label)
        .join(format!("rank{rank}"))
        .join(format!("{step}.jsonl"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let event: Json = serde_json::from_str(text.lines().next().unwrap()).unwrap();
    assert_eq!(event["k"], "plan", "{}", path.display());
    event
}

/// The tower's modules among the dumps of a step.
fn tower_dumps(dumps: &common::StepDumps) -> Vec<&str> {
    dumps
        .files
        .iter()
        .map(|(_, module, _)| module.as_str())
        .filter(|m| *m == VISUAL || m.starts_with("visual."))
        .collect()
}

type Observed = Rc<RefCell<Vec<(String, Tensor)>>>;

/// What one rank compared: module outputs per scenario, and the mismatches.
#[derive(Default)]
struct RankResult {
    compared: BTreeMap<String, usize>,
    runs: BTreeMap<String, Vec<usize>>,
    problems: Vec<String>,
}

fn run_rank(group: &ProcessGroup, requests: &[(Json, Vec<Arc<Patches>>)]) -> RankResult {
    let rank = group.rank();
    cuda::set_device(DEVICES[rank]).unwrap();
    let comm = TpCommunicator::new(group, &DEVICES).unwrap();
    let tp = TpRank::new(rank, WORLD).unwrap();
    let dir = common::model_dir();
    let ckpt = Checkpoint::open(&dir).unwrap();
    let text = TextConfig::from_checkpoint(&dir).unwrap();
    let config = VisionConfig::from_checkpoint(&dir, text.rms_norm_eps).unwrap();
    let weights = VisionWeights::load(&ckpt, &config, tp, Device::Cuda(DEVICES[rank])).unwrap();
    let tower = VisionTower::new(&config, tp, &weights).unwrap();
    let rt = Runtime::new(DEVICES[rank], &common::triton_aot_dir()).unwrap();

    let observed: Observed = Rc::default();
    let sink = Rc::clone(&observed);
    rt.set_observer(Some(Box::new(move |module, outputs| {
        assert_eq!(outputs.len(), 1, "{module}");
        sink.borrow_mut()
            .push((module.to_owned(), ops::clone(outputs[0])?));
        Ok(())
    })));

    let mut result = RankResult::default();
    for (request, patches) in requests {
        let label = request["label"].as_str().unwrap();
        for step in 1.. {
            let name = format!("step{step}");
            let tape = common::tape_run_trace_dir(RUN)
                .join("tape")
                .join(label)
                .join(format!("rank{rank}"));
            if !tape.join(format!("{name}.jsonl")).is_file() {
                assert!(step > 1, "{label}: no steps");
                break;
            }
            let plan = plan(label, rank, &name);
            let Some(encode) = plan["encoder"].as_array() else {
                // The last step, which has only finished requests, has no
                // dumps at all.
                let ran = tape.join(&name).is_dir()
                    && !tower_dumps(&common::StepDumps::open_in(RUN, label, rank, &name))
                        .is_empty();
                assert!(!ran, "{label} {name}: a run of the tower without a plan");
                continue;
            };
            let dumps = common::StepDumps::open_in(RUN, label, rank, &name);
            let mut expected = tower_dumps(&dumps);
            assert_eq!(encode.len(), 1, "one request at a time");
            let ids: Vec<usize> = encode[0][1]
                .as_array()
                .unwrap()
                .iter()
                .map(|i| i.as_u64().unwrap() as usize)
                .collect();
            let inputs: Vec<VisionInput<'_>> = ids
                .iter()
                .map(|&i| VisionInput {
                    grid: patches[i].grid.map(|n| n as i64),
                    pixels: &patches[i].pixels,
                })
                .collect();
            let embeds = tower.embed(&rt, &comm, &inputs).unwrap();
            for (input, embeds) in inputs.iter().zip(&embeds) {
                assert_eq!(
                    embeds.sizes().unwrap(),
                    [tower.tokens(input.grid), config.out_hidden_size]
                );
            }
            result
                .runs
                .entry(label.to_owned())
                .or_default()
                .push(ids.len());
            let mut seen: Vec<String> = Vec::new();
            for (module, output) in observed.borrow_mut().drain(..) {
                if !expected.contains(&module.as_str()) {
                    // Only its stages were dumped for this scenario.
                    assert_ne!(label, "image-full", "{module} is not in the tape");
                    continue;
                }
                // The blocks share their activation, a module that runs once
                // for each of them.
                let nth = seen.iter().filter(|m| **m == module).count();
                result.problems.extend(common::compare_with_dump(
                    &format!("rank {rank} {label} {name} {module}#{nth}"),
                    &output,
                    &dumps.of(&module)[nth],
                    "out.0",
                ));
                *result.compared.entry(label.to_owned()).or_default() += 1;
                seen.push(module);
            }
            seen.sort();
            expected.sort_unstable();
            assert_eq!(
                seen, expected,
                "rank {rank} {label} {name}: compared modules"
            );
        }
    }
    rt.set_observer(None);
    result
}

#[test]
fn vision_tower_matches_reference_on_both_ranks() {
    let name = "vision_tower_matches_reference_on_both_ranks";
    let problems = run_ranks(WORLD, &test_args(name), |group| {
        load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES))?;
        let config = common::model_dir().join("preprocessor_config.json");
        let config: Json = serde_json::from_str(&std::fs::read_to_string(config).unwrap()).unwrap();
        let options = serde_json::json!({
            "size": {"shortest_edge": PIXELS[0], "longest_edge": PIXELS[1]}
        });
        let processor = Processor::from_config(&config)
            .unwrap()
            .with_options(&options)
            .unwrap();
        let requests: Vec<_> = requests()
            .into_iter()
            .map(|request| {
                let patches = patches(&request, &processor);
                (request, patches)
            })
            .collect();
        assert_eq!(requests.len(), 17);
        let result = run_rank(group, &requests);
        let rank = group.rank();
        for (label, n) in &result.compared {
            eprintln!(
                "rank {rank} {label}: {n} outputs compared, images per run {:?}",
                result.runs[label]
            );
        }
        // The fifth picture has to wait, and the copy is embedded once.
        assert_eq!(result.runs["image-budget"], [4, 1]);
        assert_eq!(result.runs["image-repeat"], [2]);
        assert_eq!(result.runs["image-two"], [2]);
        assert_eq!(result.runs.len(), requests.len());
        group.all_gather_strings(&result.problems)
    })
    .unwrap();
    let problems: Vec<String> = problems.into_iter().flatten().collect();
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}
