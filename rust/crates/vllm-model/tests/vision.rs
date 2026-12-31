// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The vision towers of both models on both TP2 ranks against the tape runs
//! `p5-tape-image` and `p8-b9-tape` (`rust/parity/tape_image.py`): from the
//! picture files the reference was sent, through the port's decoder and image
//! processor, to the embeddings.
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
use vllm_model::muse::{MuseConfig, MuseVisionConfig, MuseVisionEncoder, MuseVisionWeights};
use vllm_model::vision::{VisionInput, VISUAL};
use vllm_model::{ops, Runtime, TextConfig, TpRank, VisionConfig, VisionTower, VisionWeights};
use vllm_sys::dist::{run_ranks, test_args, TpCommunicator};
use vllm_sys::library::{load_reference_libraries, DEFAULT_SITE_PACKAGES};
use vllm_sys::{cuda, Device, Result, Tensor};

use common::MuseFiles;

const RUN: &str = "p5-tape-image";
const WORLD: usize = 2;
const DEVICES: [i32; WORLD] = [0, 1];
/// `--mm-processor-kwargs` of the reference (the launcher's default).
const PIXELS: [u64; 2] = [65_536, 1_048_576];

/// The chats of the tape run, in order.
fn requests(run: &str) -> Vec<Json> {
    let path = common::tape_run_trace_dir(run)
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
fn patches(run: &str, request: &Json, processor: &Processor) -> Vec<Arc<Patches>> {
    let dir = common::tape_run_trace_dir(run)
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

/// The chats of the tape run `run` with their patches.
fn chats(run: &str, processor: &Processor) -> Vec<(Json, Vec<Arc<Patches>>)> {
    let requests = requests(run);
    (requests.into_iter())
        .map(|request| {
            let patches = patches(run, &request, processor);
            (request, patches)
        })
        .collect()
}

/// The first line of a recorded step: what the scheduler planned.
fn plan(run: &str, label: &str, rank: usize, step: &str) -> Json {
    let path = common::tape_run_trace_dir(run)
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
fn tower_dumps<'a>(tower: &dyn Tower, dumps: &'a common::StepDumps) -> Vec<&'a str> {
    dumps
        .files
        .iter()
        .map(|(_, module, _)| module.as_str())
        .filter(|m| tower.has(m))
        .collect()
}

/// The vision tower of one of the models.
trait Tower {
    /// Its tape run.
    fn run(&self) -> &'static str;
    /// Whether `module` of the reference is part of it.
    fn has(&self, module: &str) -> bool;
    fn embed(
        &self,
        rt: &Runtime,
        comm: &TpCommunicator,
        images: &[VisionInput<'_>],
    ) -> Result<Vec<Tensor>>;
    /// The shape of the embeddings of an image of `grid` patches.
    fn shape(&self, grid: [i64; 3]) -> [i64; 2];
}

impl Tower for VisionTower<'_> {
    fn run(&self) -> &'static str {
        RUN
    }

    fn has(&self, module: &str) -> bool {
        module == VISUAL || module.starts_with("visual.")
    }

    fn embed(
        &self,
        rt: &Runtime,
        comm: &TpCommunicator,
        images: &[VisionInput<'_>],
    ) -> Result<Vec<Tensor>> {
        VisionTower::embed(self, rt, comm, images)
    }

    fn shape(&self, grid: [i64; 3]) -> [i64; 2] {
        [self.tokens(grid), self.config().out_hidden_size]
    }
}

/// Muse Glimmer's, with the tape run of its checkpoint.
struct MuseTower<'a> {
    encoder: MuseVisionEncoder<'a>,
    run: &'static str,
}

impl Tower for MuseTower<'_> {
    fn run(&self) -> &'static str {
        self.run
    }

    fn has(&self, module: &str) -> bool {
        module.starts_with("vision_") || module == "perception_emb_norm"
    }

    fn embed(
        &self,
        rt: &Runtime,
        comm: &TpCommunicator,
        images: &[VisionInput<'_>],
    ) -> Result<Vec<Tensor>> {
        self.encoder.embed(rt, comm, images)
    }

    fn shape(&self, grid: [i64; 3]) -> [i64; 2] {
        let encoder = &self.encoder;
        [encoder.tokens(grid), encoder.config().text_hidden_size]
    }
}

type Observed = Rc<RefCell<Vec<(String, Tensor)>>>;

/// What one rank compared: module outputs per scenario, and the mismatches.
#[derive(Default)]
struct RankResult {
    compared: BTreeMap<String, usize>,
    runs: BTreeMap<String, Vec<usize>>,
    problems: Vec<String>,
}

fn run_rank(
    (rank, comm, rt): (usize, &TpCommunicator, &Runtime),
    tower: &dyn Tower,
    requests: &[(Json, Vec<Arc<Patches>>)],
) -> RankResult {
    let observed: Observed = Rc::default();
    let sink = Rc::clone(&observed);
    // The modules whose outputs are kept, None for all: those of several large
    // pictures do not fit on the card together.
    let wanted: Rc<RefCell<Option<Vec<String>>>> = Rc::default();
    let filter = Rc::clone(&wanted);
    rt.set_observer(Some(Box::new(move |module, outputs| {
        assert_eq!(outputs.len(), 1, "{module}");
        if (filter.borrow().as_ref()).map_or(true, |names| names.iter().any(|n| n == module)) {
            sink.borrow_mut()
                .push((module.to_owned(), ops::clone(outputs[0])?));
        }
        Ok(())
    })));

    let mut result = RankResult::default();
    for (request, patches) in requests {
        let label = request["label"].as_str().unwrap();
        for step in 1.. {
            let name = format!("step{step}");
            let tape = common::tape_run_trace_dir(tower.run())
                .join("tape")
                .join(label)
                .join(format!("rank{rank}"));
            if !tape.join(format!("{name}.jsonl")).is_file() {
                assert!(step > 1, "{label}: no steps");
                break;
            }
            let plan = plan(tower.run(), label, rank, &name);
            let Some(encode) = plan["encoder"].as_array() else {
                // The last step, which has only finished requests, has no
                // dumps at all.
                let ran = tape.join(&name).is_dir()
                    && !tower_dumps(
                        tower,
                        &common::StepDumps::open_in(tower.run(), label, rank, &name),
                    )
                    .is_empty();
                assert!(!ran, "{label} {name}: a run of the tower without a plan");
                continue;
            };
            let dumps = common::StepDumps::open_in(tower.run(), label, rank, &name);
            let mut expected = tower_dumps(tower, &dumps);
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
            // Only this scenario has the outputs of every module in the tape.
            *wanted.borrow_mut() = (label != "image-full")
                .then(|| expected.iter().map(|&module| module.to_owned()).collect());
            let embeds = tower.embed(rt, comm, &inputs).unwrap();
            for (input, embeds) in inputs.iter().zip(&embeds) {
                assert_eq!(embeds.sizes().unwrap(), tower.shape(input.grid));
            }
            result
                .runs
                .entry(label.to_owned())
                .or_default()
                .push(ids.len());
            let mut seen: Vec<String> = Vec::new();
            for (module, output) in observed.borrow_mut().drain(..) {
                assert!(
                    expected.contains(&module.as_str()),
                    "{module} is not in the tape"
                );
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

/// Compares the tower that `with_tower` hands on, on both ranks, and checks
/// the numbers of pictures the reference had in the runs of some scenarios.
fn compare(
    name: &str,
    [budget, repeat, two]: [&[usize]; 3],
    with_tower: impl Fn(TpRank, Device, &mut dyn FnMut(&Path, &Processor, &dyn Tower)),
) {
    let problems = run_ranks(WORLD, &test_args(name), |group| {
        load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES))?;
        let rank = group.rank();
        cuda::set_device(DEVICES[rank])?;
        let comm = TpCommunicator::new(group, &DEVICES)?;
        let mut result = RankResult::default();
        let mut chats_run = 0;
        with_tower(
            TpRank::new(rank, WORLD)?,
            Device::Cuda(DEVICES[rank]),
            &mut |triton, processor, tower| {
                let rt = Runtime::new(DEVICES[rank], triton).unwrap();
                let chats = chats(tower.run(), processor);
                chats_run = chats.len();
                result = run_rank((rank, &comm, &rt), tower, &chats);
            },
        );
        for (label, n) in &result.compared {
            eprintln!(
                "rank {rank} {label}: {n} outputs compared, images per run {:?}",
                result.runs[label]
            );
        }
        assert_eq!(chats_run, 17);
        // Some pictures have to wait, and the copy is embedded once.
        assert_eq!(result.runs["image-budget"], budget);
        assert_eq!(result.runs["image-repeat"], repeat);
        assert_eq!(result.runs["image-two"], two);
        assert_eq!(result.runs.len(), chats_run);
        group.all_gather_strings(&result.problems)
    })
    .unwrap();
    let problems: Vec<String> = problems.into_iter().flatten().collect();
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}

fn processor(config: &Path) -> Processor {
    let config: Json = serde_json::from_str(&std::fs::read_to_string(config).unwrap()).unwrap();
    Processor::from_config(&config).unwrap()
}

#[test]
fn vision_tower_matches_reference_on_both_ranks() {
    let name = "vision_tower_matches_reference_on_both_ranks";
    compare(name, [&[4, 1], &[2], &[2]], |tp, device, run| {
        let options = serde_json::json!({
            "size": {"shortest_edge": PIXELS[0], "longest_edge": PIXELS[1]}
        });
        let dir = common::model_dir();
        let processor = processor(&dir.join("preprocessor_config.json"));
        let processor = processor.with_options(&options).unwrap();
        let ckpt = Checkpoint::open(&dir).unwrap();
        let text = TextConfig::from_checkpoint(&dir).unwrap();
        let config = VisionConfig::from_checkpoint(&dir, text.rms_norm_eps).unwrap();
        let weights = VisionWeights::load(&ckpt, &config, tp, device).unwrap();
        let tower = VisionTower::new(&config, tp, &weights).unwrap();
        run(&common::triton_aot_dir(), &processor, &tower);
    });
}

/// Every value of a pixel against the reference's image processor (golden run
/// `p8-image`).
fn check_pixels(encoder: &MuseVisionEncoder<'_>, device: Device) {
    let path = common::golden_run_dir("p8-image").join("values.jsonl");
    let expected: Vec<u16> = (std::fs::read_to_string(&path).unwrap().lines())
        .enumerate()
        .map(|(value, line)| {
            let line: Json = serde_json::from_str(line).unwrap();
            assert_eq!(line["value"], value);
            u16::try_from(line["float16"].as_u64().unwrap()).unwrap()
        })
        .collect();
    let bytes: Vec<u8> = (0..=u8::MAX).collect();
    let pixels = encoder.normalize(&Tensor::from_slice(&bytes, &[256], device).unwrap());
    let pixels: Vec<u16> = (pixels.unwrap().to_bytes().unwrap().chunks_exact(2))
        .map(|b| u16::from_ne_bytes([b[0], b[1]]))
        .collect();
    assert_eq!(pixels, expected);
}

fn compare_muse(name: &str, files: &MuseFiles) {
    compare(name, [&[2, 2, 1], &[2], &[2]], |tp, device, run| {
        let dir = files.model_dir();
        let processor = processor(&dir.join("processor_config.json"));
        let ckpt = Checkpoint::open(&dir).unwrap();
        let text = MuseConfig::from_checkpoint(&dir).unwrap();
        let config = MuseVisionConfig::from_checkpoint(&dir, &text).unwrap();
        let weights = MuseVisionWeights::load(&ckpt, &config, tp, device).unwrap();
        let encoder = MuseVisionEncoder::new(&config, tp, &weights, device).unwrap();
        check_pixels(&encoder, device);
        let tower = MuseTower {
            encoder,
            run: files.image_tape,
        };
        run(&files.triton_aot(), &processor, &tower);
    });
}

#[test]
fn vision_encoder_of_muse_matches_reference_on_both_ranks() {
    let name = "vision_encoder_of_muse_matches_reference_on_both_ranks";
    compare_muse(name, &common::MUSE_NVFP4);
}

#[test]
fn vision_encoder_of_muse_int4_matches_reference_on_both_ranks() {
    let name = "vision_encoder_of_muse_int4_matches_reference_on_both_ranks";
    compare_muse(name, &common::MUSE_INT4);
}
