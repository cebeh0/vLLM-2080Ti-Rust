// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The first decoder layers on both TP2 ranks against the module dumps of
//! the tape run (prompt `short-sky-blue`), chained as the reference chains
//! them: from the dumped embedding, layer after layer with the delayed
//! hyper-connection combine between them. The layers are GDN linear
//! attention with their state in KV-cache pages laid out as the reference's,
//! layer 1 with the PLE layer and its n-gram embedding (ids hashed on the
//! device, rows read from the checkpoint shards), each with the
//! hyper-connections and the MoE block. First the prefill step (28
//! tokens), then the first decode step on the states the prefill left. Same kernels on the same inputs, so every
//! dumped module output of these layers must agree bit for bit.

mod common;

use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;

use vllm_loader::Checkpoint;
use vllm_model::decoder::{DecoderLayer, HcState, Mixer, MixerStep, PleStep};
use vllm_model::gdn::{GdnDims, GdnLayer, GdnMetadata, GdnRequest, GdnState};
use vllm_model::hc::GatedResidual;
use vllm_model::humming::{Fp4WeightRepack, HummingKernels, MoeDispatch, MoeTables};
use vllm_model::moe::MoeBlock;
use vllm_model::ngram::{ngram_context, ngram_eos_token_id, NgramEmbedding, NgramTable};
use vllm_model::ple::{PleDims, PleLayer, PleMetadata, PleRequest, PleState};
use vllm_model::weights::{LayerWeights, MixerWeights};
use vllm_model::{ops, Runtime, TextConfig, TpRank, WeightLoader};
use vllm_sys::dist::{ThreadGroup, TpCommunicator};
use vllm_sys::library::{load_reference_libraries, DEFAULT_SITE_PACKAGES};
use vllm_sys::{cuda, DType, Device, Tensor};

const WORLD: usize = 2;
const DEVICES: [i32; WORLD] = [0, 1];
const PROMPT: &str = "short-sky-blue";
const MODEL: &str = "language_model.model.";
/// Layers 0 to 2: GDN, layer 1 with PLE.
const LAYERS: usize = 3;

/// The KV cache of the tape run: 668 pages of 12 165 120 bytes. Each GDN
/// layer group (layers 0, 4, …; 1, 5, …; 2, 6, …) holds one block per
/// request, and the layers of a group sit one after another in its page,
/// 1 081 344 bytes apart (conv state, then SSM state). The tape's state
/// indices of the request: block 1, 2 and 3 for the three GDN groups and
/// block 4 for the PLE group, whose conv state starts the page.
const NUM_BLOCKS: i64 = 668;
const PAGE_BYTES: i64 = 12_165_120;
const GDN_LAYER_BYTES: i64 = 1_081_344;
const PLE_OFFSET: i64 = 0;
const PLE_STATE_INDEX: i32 = 4;

/// The page offset and state index of GDN layer `layer`.
fn gdn_slot(layer: usize) -> (i64, i32) {
    let group = layer % 4;
    assert!(group < 3, "layer {layer} is not a GDN layer");
    ((layer / 4) as i64 * GDN_LAYER_BYTES, group as i32 + 1)
}

type Observed = Rc<RefCell<Vec<(String, Vec<Tensor>)>>>;

/// Whether `module` belongs to one of the first `LAYERS` layers.
fn in_tested_layers(module: &str) -> bool {
    (0..LAYERS).any(|layer| {
        let prefix = format!("{MODEL}layers.{layer}");
        module == prefix || module.starts_with(&format!("{prefix}."))
    })
}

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
    let rt = Runtime::new(device_index, &common::triton_aot_dir()).unwrap();
    let tables = MoeTables::open(&common::humming_aot_dir()).unwrap();
    let dispatch = MoeDispatch::register(&kernels, &tables).unwrap();

    // The hyper-connections own their weights; the other modules borrow.
    let mut hcs = Vec::new();
    let mut kept = Vec::new();
    for layer in 0..LAYERS {
        let LayerWeights {
            attn_hc,
            mlp_hc,
            mixer,
            ple,
            mlp,
        } = loader.layer(layer, &repack).unwrap();
        let name = format!("{MODEL}layers.{layer}");
        let hc = |part: &str, w| {
            GatedResidual::new(
                format!("{name}.{part}"),
                config.hc_count,
                config.hc_lowrank,
                config.rms_norm_eps,
                true,
                w,
            )
        };
        hcs.push((
            hc("attn_hyper_connection", attn_hc),
            hc("mlp_hyper_connection", mlp_hc),
        ));
        kept.push((mixer, ple, mlp));
    }
    let layers: Vec<DecoderLayer> = hcs
        .into_iter()
        .zip(&kept)
        .enumerate()
        .map(|(layer, ((attn_hc, mlp_hc), (mixer, ple, mlp)))| {
            let name = format!("{MODEL}layers.{layer}");
            let MixerWeights::Gdn(gdn) = mixer else {
                panic!("layer {layer} of the route is a GDN layer")
            };
            let mixer =
                Mixer::Gdn(GdnLayer::new(format!("{name}.linear_attn"), config, tp, gdn).unwrap());
            let ple = ple
                .as_ref()
                .map(|p| PleLayer::new(format!("{name}.ple"), config, p).unwrap());
            let moe =
                MoeBlock::new(format!("{name}.mlp"), config, tp, mlp, &dispatch, &rt).unwrap();
            DecoderLayer::new(name, attn_hc, mlp_hc, ple, mixer, moe)
        })
        .collect();
    assert_eq!(
        layers.iter().map(DecoderLayer::has_ple).collect::<Vec<_>>(),
        (0..LAYERS)
            .map(|l| config.ple_dense_layer_id(l).is_some())
            .collect::<Vec<_>>()
    );
    let ngrams: Vec<Option<NgramEmbedding>> = kept
        .iter()
        .enumerate()
        .map(|(layer, (_, ple, _))| {
            ple.as_ref().map(|w| {
                let table = NgramTable::open(ckpt, config, layer, w).unwrap();
                let name = format!("{MODEL}layers.{layer}.ple.ple_embedding");
                NgramEmbedding::new(name, config, w, table).unwrap()
            })
        })
        .collect();
    let eos = ngram_eos_token_id(config).unwrap();
    let context_len = (config.ngram_size - 1) as usize;

    let pages = Tensor::empty(&[NUM_BLOCKS * PAGE_BYTES], DType::U8, device).unwrap();
    let gdn_dims = GdnDims::new(config, tp).unwrap();
    let gdn_states: Vec<GdnState> = (0..LAYERS)
        .map(|layer| GdnState::in_pages(&pages, PAGE_BYTES, gdn_slot(layer).0, &gdn_dims).unwrap())
        .collect();
    let ple_dims = PleDims::new(config).unwrap();
    let ple_state = PleState::in_pages(&pages, PAGE_BYTES, PLE_OFFSET, &ple_dims).unwrap();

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

    let prompt = common::step_input_ids(PROMPT, rank, "step1");
    let prompt_len = prompt.len() as i64;
    // (step, query_len, num_computed_tokens)
    let steps = [("step1", prompt_len, 0), ("step2", 1, prompt_len)];
    let mut compared = Vec::new();
    let mut problems = Vec::new();
    for (step, query_len, num_computed_tokens) in steps {
        let dumps = common::StepDumps::open(PROMPT, rank, step);
        let gdn_meta: Vec<GdnMetadata> = (0..3)
            .map(|group| {
                let request = GdnRequest {
                    query_len,
                    num_computed_tokens,
                    is_prefilling: num_computed_tokens == 0,
                    state_index: gdn_slot(group).1,
                };
                GdnMetadata::new(&[request], device).unwrap()
            })
            .collect();
        let ple_meta = PleMetadata::new(
            &[PleRequest {
                query_len,
                num_computed_tokens,
                state_index: PLE_STATE_INDEX,
            }],
            device,
        )
        .unwrap();
        assert_eq!(ple_meta.is_decode(), step == "step2");
        // Qwen4ExpModelState.prepare_inputs: one request; its n-gram context
        // is the prompt tokens before the step.
        let ids: Vec<i32> = common::step_input_ids(PROMPT, rank, step)
            .iter()
            .map(|&t| i32::try_from(t).unwrap())
            .collect();
        assert_eq!(ids.len() as i64, query_len);
        let input_ids = Tensor::from_slice(&ids, &[query_len], device).unwrap();
        let query_start_loc = Tensor::from_slice(&[0, query_len as i32], &[2], device).unwrap();
        let context =
            ngram_context(&prompt, num_computed_tokens as usize, context_len, eos).unwrap();
        let context = Tensor::from_slice(&context, &[1, context_len as i64], device).unwrap();
        // stage_checkpoint_rows, before the model's forward.
        let ple_embeddings: Vec<Option<Tensor>> = ngrams
            .iter()
            .map(|ngram| {
                ngram.as_ref().map(|ngram| {
                    ngram
                        .lookup(&rt, &input_ids, &query_start_loc, &context)
                        .unwrap()
                })
            })
            .collect();

        let embed =
            common::dump_tensor(&dumps.one(&format!("{MODEL}embed_tokens")), "out.0", device);
        // Qwen4ExpModel.forward: hidden_states = embeds.repeat(1, hc_count).
        let mut state = HcState::new(ops::repeat(&embed, &[1, config.hc_count]).unwrap());
        for (layer, decoder) in layers.iter().enumerate() {
            let ple_step = ple_embeddings[layer].as_ref().map(|embeddings| PleStep {
                embeddings,
                state: &ple_state,
                meta: &ple_meta,
            });
            let mixer_step = MixerStep::Gdn {
                state: &gdn_states[layer],
                meta: &gdn_meta[layer % 4],
            };
            state = decoder
                .forward(&rt, &comm, state, mixer_step, ple_step)
                .unwrap();
        }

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
        modules.sort();
        let mut expected: Vec<String> = dumps
            .files
            .iter()
            .map(|(_, module, _)| module.clone())
            .filter(|m| in_tested_layers(m))
            .collect();
        expected.sort();
        assert_eq!(modules, expected, "rank {rank} {step}: compared modules");
        compared.push(modules);
    }
    rt.set_observer(None);
    (compared, problems)
}

#[test]
fn first_layers_match_reference_on_both_ranks() {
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

    let mut problems = Vec::new();
    for (rank, (compared, rank_problems)) in results.into_iter().enumerate() {
        for (step, modules) in compared.iter().enumerate() {
            eprintln!(
                "rank {rank} step {} compared {} modules",
                step + 1,
                modules.len()
            );
        }
        problems.extend(rank_problems);
    }
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}
