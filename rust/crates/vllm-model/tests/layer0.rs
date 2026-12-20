// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The first modules of decoder layer 0 on rank 0 against the module dumps
//! of the tape run (prompt `short-sky-blue`, prefill step): the attention
//! hyper-connection mix from the dumped embedding, then the GDN input
//! projections of its block input. Same kernels on the same inputs, so the
//! outputs must agree bit for bit.

mod common;

use std::cell::RefCell;
use std::rc::Rc;

use vllm_loader::Checkpoint;
use vllm_model::hc::GatedResidual;
use vllm_model::humming::{Fp4WeightRepack, HummingKernels};
use vllm_model::weights::{LayerWeights, MixerWeights};
use vllm_model::{ops, Runtime, TextConfig, TpRank, WeightLoader};
use vllm_sys::{Device, Tensor};

const PROMPT: &str = "short-sky-blue";
const PREFILL: &str = "step1";
const MODEL: &str = "language_model.model.";

#[test]
fn layer0_mix_and_projections_match_reference() {
    let dir = common::model_dir();
    let ckpt = Checkpoint::open(&dir).unwrap();
    let config = TextConfig::from_checkpoint(&dir).unwrap();
    let (rank, device) = (0, 0);
    let dumps = common::StepDumps::open(PROMPT, rank, PREFILL);
    let kernels = HummingKernels::open(&common::humming_aot_dir()).unwrap();
    let repack = Fp4WeightRepack::load(&kernels, device).unwrap();
    let loader = WeightLoader::new(
        &ckpt,
        &config,
        TpRank::new(rank, 2).unwrap(),
        Device::Cuda(device),
    )
    .unwrap();
    let LayerWeights { attn_hc, mixer, .. } = loader.layer(0, &repack).unwrap();
    let MixerWeights::Gdn(gdn) = mixer else {
        panic!("layer 0 of the route is a GDN layer")
    };
    let rt = Runtime::new(device, &common::triton_aot_dir()).unwrap();
    let observed: Rc<RefCell<Vec<(String, Tensor)>>> = Rc::default();
    let sink = Rc::clone(&observed);
    rt.set_observer(Some(Box::new(move |module, outputs| {
        sink.borrow_mut()
            .push((module.to_owned(), ops::contiguous(outputs[0])?));
        Ok(())
    })));

    let embed = common::dump_tensor(
        &dumps.one(&format!("{MODEL}embed_tokens")),
        "out.0",
        Device::Cuda(device),
    );
    // Qwen4ExpModel.forward: hidden_states = embeds.repeat(1, hc_count).
    let hidden = ops::repeat(&embed, &[1, config.hc_count]).unwrap();
    let hc = GatedResidual::new(
        format!("{MODEL}layers.0.attn_hyper_connection"),
        config.hc_count,
        config.hc_lowrank,
        config.rms_norm_eps,
        true,
        attn_hc,
    );
    let mixed = hc.mix(&rt, hidden).unwrap();
    let qkvz = ops::linear(&mixed.block_input, &gdn.in_proj_qkvz).unwrap();
    let ba = ops::linear(&mixed.block_input, &gdn.in_proj_ba).unwrap();
    rt.set_observer(None);

    let mut problems = Vec::new();
    let mut compared = Vec::new();
    for (module, t) in observed.borrow().iter() {
        compared.push(module.clone());
        problems.extend(common::compare_with_dump(
            module,
            t,
            &dumps.one(module),
            "out.0",
        ));
    }
    for (module, t) in [("in_proj_qkvz", &qkvz), ("in_proj_ba", &ba)] {
        let name = format!("{MODEL}layers.0.linear_attn.{module}");
        compared.push(name.clone());
        problems.extend(common::compare_with_dump(
            &name,
            t,
            &dumps.one(&name),
            "out.0",
        ));
    }
    eprintln!("compared: {compared:#?}");
    assert_eq!(
        compared.len(),
        4,
        "expected the down, up and two GDN projections"
    );
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}
