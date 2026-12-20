// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The end of the text model on both TP2 ranks against the dumps of the
//! tape run (prompt `short-sky-blue`): from the dumped output of the last
//! layer, the final hyper-connection mixer, then the logits of the last
//! token through each rank's LM-head rows and the all-gather. Prefill and
//! first decode step; every dumped output must agree bit for bit.

mod common;

use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;

use vllm_loader::Checkpoint;
use vllm_model::decoder::{HcState, Pending};
use vllm_model::hc::GatedResidual;
use vllm_model::model::{compute_logits, final_mix, FINAL_MIXER, LOGITS_PROCESSOR, TEXT_MODEL};
use vllm_model::{ops, Runtime, TextConfig, TpRank, WeightLoader};
use vllm_sys::dist::{ThreadGroup, TpCommunicator};
use vllm_sys::library::{load_reference_libraries, DEFAULT_SITE_PACKAGES};
use vllm_sys::{cuda, Device, Tensor};

const WORLD: usize = 2;
const DEVICES: [i32; WORLD] = [0, 1];
const PROMPT: &str = "short-sky-blue";

type Observed = Rc<RefCell<Vec<(String, Vec<Tensor>)>>>;

/// Runs the tail of both steps on one rank; returns the mismatches.
fn run_rank(
    group: &ThreadGroup,
    ckpt: &Checkpoint,
    config: &TextConfig,
    rank: usize,
) -> Vec<String> {
    cuda::set_device(DEVICES[rank]).unwrap();
    let comm = TpCommunicator::new(group, rank, &DEVICES).unwrap();
    let device_index = DEVICES[rank];
    let device = Device::Cuda(device_index);
    let tp = TpRank::new(rank, WORLD).unwrap();
    let loader = WeightLoader::new(ckpt, config, tp, device).unwrap();
    let rt = Runtime::new(device_index, &common::triton_aot_dir()).unwrap();
    let mixer = GatedResidual::new(
        FINAL_MIXER.to_owned(),
        config.hc_count,
        config.hc_lowrank,
        config.rms_norm_eps,
        false,
        loader.final_mixer().unwrap(),
    );
    let lm_head = loader.lm_head().unwrap();
    let last = format!("{TEXT_MODEL}.layers.{}", config.num_hidden_layers - 1);
    // The injection is a view into the last MLP mix's down+inject output,
    // padded to a multiple of 16 columns after the low-rank ones.
    let inject_width = (config.hc_lowrank + config.hc_count + 15) / 16 * 16;

    let observed: Observed = Rc::default();
    let sink = Rc::clone(&observed);
    rt.set_observer(Some(Box::new(move |module, outputs| {
        let copies = outputs
            .iter()
            .map(|t| ops::clone(t))
            .collect::<vllm_sys::Result<Vec<_>>>()?;
        sink.borrow_mut().push((module.to_owned(), copies));
        Ok(())
    })));

    let mut problems = Vec::new();
    for step in ["step1", "step2"] {
        let dumps = common::StepDumps::open(PROMPT, rank, step);
        let sample_dumps = common::StepDumps::open(PROMPT, rank, &format!("{step}.sample"));
        let layer = dumps.one(&last);
        let hidden_states = common::dump_tensor(&layer, "out.0", device);
        let block_output = common::dump_tensor(&layer, "out.1", device);
        let injection = common::dump_tensor(&layer, "out.2", device);
        let tokens = hidden_states.sizes().unwrap()[0];
        let gemm =
            Tensor::empty(&[tokens, inject_width], injection.dtype().unwrap(), device).unwrap();
        let view = ops::narrow(&gemm, 1, config.hc_lowrank, config.hc_count).unwrap();
        ops::copy_(&view, &injection, false).unwrap();

        let state = HcState {
            hidden_states,
            pending: Some(Pending {
                block_output,
                injection: Some(view),
            }),
        };
        let sample = final_mix(&rt, &mixer, state).unwrap();
        // The model runner's logits indices: the request's last token.
        let indices = Tensor::from_slice(&[tokens - 1], &[1], device).unwrap();
        compute_logits(&rt, &comm, &lm_head, &sample, &indices, config.vocab_size).unwrap();

        let mut modules = Vec::new();
        for (module, outputs) in observed.borrow_mut().drain(..) {
            let in_sample = module == LOGITS_PROCESSOR;
            let file = if in_sample {
                sample_dumps.one(&module)
            } else {
                dumps.one(&module)
            };
            for (i, t) in outputs.iter().enumerate() {
                problems.extend(common::compare_with_dump(
                    &format!("rank {rank} {step} {module} out.{i}"),
                    t,
                    &file,
                    &format!("out.{i}"),
                ));
            }
            modules.push(module);
        }
        modules.sort();
        let mut expected = vec![
            format!("{FINAL_MIXER}.input_mix_weight_down"),
            format!("{FINAL_MIXER}.input_mix_weight_up"),
            TEXT_MODEL.to_owned(),
            LOGITS_PROCESSOR.to_owned(),
        ];
        expected.sort();
        assert_eq!(modules, expected, "rank {rank} {step}");
    }
    rt.set_observer(None);
    problems
}

#[test]
fn model_tail_matches_reference_on_both_ranks() {
    load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES)).unwrap();
    let dir = common::model_dir();
    let ckpt = Checkpoint::open(&dir).unwrap();
    let config = TextConfig::from_checkpoint(&dir).unwrap();
    let group = ThreadGroup::new(WORLD).unwrap();
    let problems: Vec<String> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..WORLD)
            .map(|rank| {
                let (group, ckpt, config) = (&group, &ckpt, &config);
                s.spawn(move || run_rank(group, ckpt, config, rank))
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect()
    });
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}
