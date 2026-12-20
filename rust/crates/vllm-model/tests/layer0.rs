// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Decoder layer 0 on both TP2 ranks against the module dumps of the tape run
//! (prompt `short-sky-blue`): from the dumped embedding the attention
//! hyper-connection mix, the GDN linear attention with its state in KV-cache
//! pages laid out as the reference's, the MLP hyper-connection's
//! combine-and-mix and the MoE block (shared expert, router, routed NVFP4
//! experts through Humming). First the prefill step (28 tokens, FlashQLA),
//! then the first decode step (conv update and packed recurrent decode) on
//! the state the prefill left. Same kernels on the same inputs, so every
//! module output must agree bit for bit.

mod common;

use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;

use vllm_loader::Checkpoint;
use vllm_model::gdn::{GdnDims, GdnLayer, GdnMetadata, GdnRequest, GdnState};
use vllm_model::hc::GatedResidual;
use vllm_model::humming::{Fp4WeightRepack, HummingKernels, MoeDispatch, MoeTables};
use vllm_model::moe::MoeBlock;
use vllm_model::weights::{LayerWeights, MixerWeights};
use vllm_model::{ops, Runtime, TextConfig, TpRank, WeightLoader};
use vllm_sys::dist::{ThreadGroup, TpCommunicator};
use vllm_sys::library::{load_reference_libraries, DEFAULT_SITE_PACKAGES};
use vllm_sys::{cuda, DType, Device, Tensor};

const WORLD: usize = 2;
const DEVICES: [i32; WORLD] = [0, 1];
const PROMPT: &str = "short-sky-blue";
const MODEL: &str = "language_model.model.";

/// The KV cache of the tape run: 668 blocks of 12 165 120-byte pages (the
/// tape's conv state of layer 0 is float16 `[668, 3, 4096]` with a block
/// stride of 6 082 560 halves). Layer 0's states start each page; the
/// request's state sits in block 1 (`cache_indices` `[1]`).
const NUM_BLOCKS: i64 = 668;
const PAGE_BYTES: i64 = 12_165_120;
const LAYER0_OFFSET: i64 = 0;
const STATE_INDEX: i32 = 1;

type Observed = Rc<RefCell<Vec<(String, Vec<Tensor>)>>>;

/// Runs the two steps on one rank; returns the modules compared per step
/// and the mismatches.
fn run_rank(
    group: &ThreadGroup,
    ckpt: &Checkpoint,
    config: &TextConfig,
    rank: usize,
) -> (Vec<Vec<String>>, Vec<String>) {
    // The reference worker's torch.cuda.set_device, per rank thread here:
    // the FlashQLA prefill launches on the current device.
    cuda::set_device(DEVICES[rank]).unwrap();
    let comm = TpCommunicator::new(group, rank, &DEVICES).unwrap();
    let device_index = DEVICES[rank];
    let device = Device::Cuda(device_index);
    let tp = TpRank::new(rank, WORLD).unwrap();
    let kernels = HummingKernels::open(&common::humming_aot_dir()).unwrap();
    let repack = Fp4WeightRepack::load(&kernels, device_index).unwrap();
    let loader = WeightLoader::new(ckpt, config, tp, device).unwrap();
    let LayerWeights {
        attn_hc,
        mlp_hc,
        mixer,
        mlp,
        ..
    } = loader.layer(0, &repack).unwrap();
    let MixerWeights::Gdn(gdn_weights) = mixer else {
        panic!("layer 0 of the route is a GDN layer")
    };
    let hc = |part: &str, w| {
        GatedResidual::new(
            format!("{MODEL}layers.0.{part}"),
            config.hc_count,
            config.hc_lowrank,
            config.rms_norm_eps,
            true,
            w,
        )
    };
    let attn_hc = hc("attn_hyper_connection", attn_hc);
    let mlp_hc = hc("mlp_hyper_connection", mlp_hc);
    let gdn = GdnLayer::new(
        format!("{MODEL}layers.0.linear_attn"),
        config,
        tp,
        &gdn_weights,
    )
    .unwrap();
    let dims = GdnDims::new(config, tp).unwrap();
    let pages = Tensor::empty(&[NUM_BLOCKS * PAGE_BYTES], DType::U8, device).unwrap();
    let state = GdnState::in_pages(&pages, PAGE_BYTES, LAYER0_OFFSET, &dims).unwrap();

    let rt = Runtime::new(device_index, &common::triton_aot_dir()).unwrap();
    let tables = MoeTables::open(&common::humming_aot_dir()).unwrap();
    let dispatch = MoeDispatch::register(&kernels, &tables).unwrap();
    let moe = MoeBlock::new(
        format!("{MODEL}layers.0.mlp"),
        config,
        tp,
        &mlp,
        &dispatch,
        &rt,
    )
    .unwrap();
    let observed: Observed = Rc::default();
    let sink = Rc::clone(&observed);
    // Clones: the decode's conv update overwrites in_proj_qkvz in place.
    rt.set_observer(Some(Box::new(move |module, outputs| {
        let copies = outputs
            .iter()
            .map(|t| ops::clone(t))
            .collect::<vllm_sys::Result<Vec<_>>>()?;
        sink.borrow_mut().push((module.to_owned(), copies));
        Ok(())
    })));

    let prompt_len = common::step_input_ids(PROMPT, rank, "step1").len() as i64;
    let steps = [
        (
            "step1",
            GdnRequest {
                query_len: prompt_len,
                num_computed_tokens: 0,
                is_prefilling: true,
                state_index: STATE_INDEX,
            },
        ),
        (
            "step2",
            GdnRequest {
                query_len: 1,
                num_computed_tokens: prompt_len,
                is_prefilling: false,
                state_index: STATE_INDEX,
            },
        ),
    ];
    let mut compared = Vec::new();
    let mut problems = Vec::new();
    for (step, request) in steps {
        let dumps = common::StepDumps::open(PROMPT, rank, step);
        let embed =
            common::dump_tensor(&dumps.one(&format!("{MODEL}embed_tokens")), "out.0", device);
        // Qwen4ExpModel.forward: hidden_states = embeds.repeat(1, hc_count).
        let hidden = ops::repeat(&embed, &[1, config.hc_count]).unwrap();
        let mixed = attn_hc.mix(&rt, hidden).unwrap();
        let meta = GdnMetadata::new(&[request], device).unwrap();
        assert_eq!(meta.is_prefill(), step == "step1");
        let attn_out = gdn
            .forward(&rt, &comm, &mixed.block_input, &state, &meta)
            .unwrap();
        // Qwen4ExpDecoderLayer.forward after the mixer (no PLE in layer 0,
        // no HC sequence parallelism on the route).
        let mlp_mixed = mlp_hc
            .combine_and_mix(
                &rt,
                &mixed.hidden_states,
                &attn_out,
                mixed.injection.as_ref(),
            )
            .unwrap();
        let mlp_out = moe.forward(&rt, &comm, &mlp_mixed.block_input).unwrap();
        let injection = mlp_mixed
            .injection
            .as_ref()
            .expect("combine has an injection");
        rt.observe(
            &format!("{MODEL}layers.0"),
            &[&mlp_mixed.hidden_states, &mlp_out, injection],
        )
        .unwrap();

        let mut modules = Vec::new();
        for (module, outputs) in observed.borrow_mut().drain(..) {
            let file = dumps.one(&module);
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
        compared.push(modules);
    }
    rt.set_observer(None);
    (compared, problems)
}

#[test]
fn layer0_matches_reference_on_both_ranks() {
    load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES)).unwrap();
    let dir = common::model_dir();
    let ckpt = Checkpoint::open(&dir).unwrap();
    let config = TextConfig::from_checkpoint(&dir).unwrap();
    let group = ThreadGroup::new(WORLD).unwrap();
    let results: Vec<_> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..WORLD)
            .map(|rank| {
                let (group, ckpt, config) = (&group, &ckpt, &config);
                s.spawn(move || run_rank(group, ckpt, config, rank))
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let gdn = |part: &str| format!("{MODEL}layers.0.linear_attn{part}");
    let hc = |which: &str, part: &str| format!("{MODEL}layers.0.{which}_hyper_connection.{part}");
    let mlp = |part: &str| format!("{MODEL}layers.0.mlp{part}");
    let mut prefill = vec![
        hc("attn", "input_mix_weight_down_block_inject"),
        hc("attn", "input_mix_weight_up"),
        gdn(".in_proj_qkvz"),
        gdn(".in_proj_ba"),
        gdn(".chunk_gated_delta_rule"),
        gdn(".norm"),
        gdn(".out_proj"),
        gdn(""),
        hc("mlp", "input_mix_weight_down_block_inject"),
        hc("mlp", "input_mix_weight_up"),
        mlp(".shared_expert.gate_up_proj"),
        mlp(".shared_expert.act_fn"),
        mlp(".shared_expert.down_proj"),
        mlp(".shared_expert_gate"),
        mlp(".shared_expert"),
        mlp(".gate"),
        mlp(".experts"),
        mlp(""),
        format!("{MODEL}layers.0"),
    ];
    let mut decode: Vec<String> = prefill
        .iter()
        .filter(|m| !m.ends_with("chunk_gated_delta_rule"))
        .cloned()
        .collect();
    prefill.sort();
    decode.sort();
    let mut problems = Vec::new();
    for (rank, (mut compared, rank_problems)) in results.into_iter().enumerate() {
        for modules in &mut compared {
            modules.sort();
        }
        eprintln!("rank {rank} compared: {compared:#?}");
        assert_eq!(compared, [prefill.clone(), decode.clone()], "rank {rank}");
        problems.extend(rank_problems);
    }
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}
