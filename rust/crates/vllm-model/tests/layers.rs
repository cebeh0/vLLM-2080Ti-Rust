// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The first decoder layers on both TP2 ranks against the module dumps of
//! the tape run (prompt `short-sky-blue`), chained as the reference chains
//! them: from the dumped embedding, layer after layer with the delayed
//! hyper-connection combine between them. Layers 0 to 2 are GDN linear
//! attention, layer 1 with the PLE layer and its n-gram embedding (ids
//! hashed on the device, rows read from the checkpoint shards); layer 3 is
//! QSA sparse attention with its indexer. Their states and caches sit in
//! KV-cache pages laid out as the reference's; each layer has the
//! hyper-connections and the MoE block. All four steps of the tape: the
//! prefill (28 tokens), then three decode steps, each on the states and
//! caches the steps before left. Same kernels on the same inputs, so every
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
use vllm_model::qsa::{
    text_rope_positions, QsaCache, QsaCacheLayout, QsaDims, QsaLayer, QsaMetadata, QsaRequest,
};
use vllm_model::weights::{LayerWeights, MixerWeights};
use vllm_model::{ops, LayerType, Runtime, TextConfig, TpRank, WeightLoader};
use vllm_sys::dist::{ThreadGroup, TpCommunicator};
use vllm_sys::library::{load_reference_libraries, DEFAULT_SITE_PACKAGES};
use vllm_sys::{cuda, DType, Device, Tensor};

const WORLD: usize = 2;
const DEVICES: [i32; WORLD] = [0, 1];
const PROMPT: &str = "short-sky-blue";
const MODEL: &str = "language_model.model.";
/// Layers 0 to 3: GDN, layer 1 with PLE, then QSA.
const LAYERS: usize = 4;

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

/// The QSA layers (3, 7, …) share a block group of 2112 tokens: a block
/// holds the compressed keys of all ten layers (135 168 bytes each), then
/// their main K/V rows (1 081 344 bytes each). Their raw-key rings share a
/// group of 4-row blocks, 1120 bytes per layer. The tape's request has
/// block 6 of the first and block 5 of the second; its block table rows
/// are 498 wide (`cdiv(max_model_len 1048576, 2112)`, aligned to 2).
const QSA_BLOCK_SIZE: i64 = 2112;
const QSA_RING_SIZE: i64 = 4;
const QSA_COMPRESSED_BYTES: i64 = 135_168;
const QSA_KV_START: i64 = 10 * QSA_COMPRESSED_BYTES;
const QSA_KV_BYTES: i64 = 1_081_344;
const QSA_RING_BYTES: i64 = 1120;
const QSA_BLOCKS: [i32; 1] = [6];
const QSA_RING_BLOCK: i32 = 5;
const QSA_TABLE_WIDTH: i64 = 498;
/// `max_num_batched_tokens`: the rope position buffer holds one more.
const MAX_NUM_TOKENS: i64 = 4096;

/// The cache layout of QSA layer `layer`.
fn qsa_layout(layer: usize) -> QsaCacheLayout {
    assert_eq!(layer % 4, 3, "layer {layer} is not a QSA layer");
    let j = (layer / 4) as i64;
    QsaCacheLayout {
        block_size: QSA_BLOCK_SIZE,
        ring_size: QSA_RING_SIZE,
        kv_offset: QSA_KV_START + j * QSA_KV_BYTES,
        compressed_offset: j * QSA_COMPRESSED_BYTES,
        ring_offset: j * QSA_RING_BYTES,
    }
}

/// A layer's state in the KV-cache pages.
enum LayerCache {
    Gdn(GdnState),
    Qsa(QsaCache),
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
    let cos_sin_cache = loader.rotary_cos_sin().unwrap();
    let layers: Vec<DecoderLayer> = hcs
        .into_iter()
        .zip(&kept)
        .enumerate()
        .map(|(layer, ((attn_hc, mlp_hc), (mixer, ple, mlp)))| {
            let name = format!("{MODEL}layers.{layer}");
            let mixer = match mixer {
                MixerWeights::Gdn(gdn) => Mixer::Gdn(
                    GdnLayer::new(format!("{name}.linear_attn"), config, tp, gdn).unwrap(),
                ),
                MixerWeights::Qsa(qsa) => Mixer::Qsa(
                    QsaLayer::new(format!("{name}.self_attn"), config, tp, qsa, &cos_sin_cache)
                        .unwrap(),
                ),
            };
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
    let qsa_dims = QsaDims::new(config, tp).unwrap();
    let caches: Vec<LayerCache> = (0..LAYERS)
        .map(|layer| match config.layer_types[layer] {
            LayerType::LinearAttention => LayerCache::Gdn(
                GdnState::in_pages(&pages, PAGE_BYTES, gdn_slot(layer).0, &gdn_dims).unwrap(),
            ),
            LayerType::IndexedAttention => LayerCache::Qsa(
                QsaCache::in_pages(&pages, PAGE_BYTES, &qsa_layout(layer), &qsa_dims).unwrap(),
            ),
        })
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

    // The request's tokens: the prompt, then each decode step's input (the
    // token the step before sampled).
    let step_names = ["step1", "step2", "step3", "step4"];
    let step_ids: Vec<Vec<i64>> = step_names
        .iter()
        .map(|step| common::step_input_ids(PROMPT, rank, step))
        .collect();
    let tokens: Vec<i64> = step_ids.concat();
    let mut compared = Vec::new();
    let mut problems = Vec::new();
    let mut num_computed_tokens = 0;
    for (step, ids) in step_names.into_iter().zip(&step_ids) {
        let query_len = ids.len() as i64;
        let decode = step != "step1";
        assert_eq!(query_len == 1, decode, "{step}: {query_len} tokens");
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
        assert_eq!(ple_meta.is_decode(), decode);
        let qsa_meta = QsaMetadata::new(
            &QsaRequest {
                query_len,
                num_computed_tokens,
                blocks: &QSA_BLOCKS,
                ring_block: QSA_RING_BLOCK,
            },
            &qsa_layout(3),
            &qsa_dims,
            QSA_TABLE_WIDTH,
            device,
        )
        .unwrap();
        assert_eq!(qsa_meta.is_decode(), decode);
        let positions =
            text_rope_positions(num_computed_tokens, query_len, MAX_NUM_TOKENS, device).unwrap();
        // Qwen4ExpModelState.prepare_inputs: one request; its n-gram context
        // is the request's tokens before the step.
        let ids: Vec<i32> = ids.iter().map(|&t| i32::try_from(t).unwrap()).collect();
        let input_ids = Tensor::from_slice(&ids, &[query_len], device).unwrap();
        let query_start_loc = Tensor::from_slice(&[0, query_len as i32], &[2], device).unwrap();
        let context =
            ngram_context(&tokens, num_computed_tokens as usize, context_len, eos).unwrap();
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
            let mixer_step = match &caches[layer] {
                LayerCache::Gdn(state) => MixerStep::Gdn {
                    state,
                    meta: &gdn_meta[layer % 4],
                },
                LayerCache::Qsa(cache) => MixerStep::Qsa {
                    cache,
                    meta: &qsa_meta,
                    positions: &positions,
                },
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
        num_computed_tokens += query_len;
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
