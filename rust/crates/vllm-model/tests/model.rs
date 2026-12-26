// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The whole text model on both TP2 ranks against the tape run (prompt
//! `short-sky-blue`): all four recorded steps, the prefill (28 tokens) and
//! three decode steps, each on the states and caches the steps before left.
//! From the token ids through the 40 decoder layers (GDN linear attention,
//! QSA sparse attention on every fourth layer, PLE on layer 1), the final
//! mixer and the LM head to the greedy token. The states and caches sit in
//! KV-cache pages laid out as the reference's. Same kernels on the same
//! inputs, so every dumped module output and the logits must agree bit for
//! bit, and each step's greedy token must be the served one.

mod common;

use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;

use vllm_loader::Checkpoint;
use vllm_model::gdn::{GdnDims, GdnMetadata, GdnRequest, GdnState};
use vllm_model::humming::{HummingDispatch, HummingKernels, WeightRepack};
use vllm_model::model::{
    LayerCache, MixerCache, ModelStep, StepTokens, TextModel, LOGITS_PROCESSOR, TEXT_MODEL,
};
use vllm_model::ngram::{ngram_context, ngram_eos_token_id};
use vllm_model::pages::Pages;
use vllm_model::ple::{PleDims, PleMetadata, PleRequest, PleState};
use vllm_model::qsa::{
    KvCacheDtype, QsaBuffers, QsaCache, QsaCacheLayout, QsaDims, QsaMetadata, QsaRequest,
};
use vllm_model::rope::RopeBuffer;
use vllm_model::sampler::gumbel_sample;
use vllm_model::{ops, LayerType, ModelWeights, Runtime, TextConfig, TpRank};
use vllm_sys::dist::{run_ranks, test_args, ProcessGroup, TpCommunicator};
use vllm_sys::library::{load_reference_libraries, DEFAULT_SITE_PACKAGES};
use vllm_sys::{cuda, DType, Device, Tensor};

const WORLD: usize = 2;
const DEVICES: [i32; WORLD] = [0, 1];
const PROMPT: &str = "short-sky-blue";
const STEPS: [&str; 4] = ["step1", "step2", "step3", "step4"];
/// Dumps the test does not compare with a module output: the recorded QSA
/// block selections (the A6 replay data; the `indexer` outputs cover them)
/// and the root module, compared with the forward's result.
const QSA_TOPK: &str = "qsa_topk";
const ROOT: &str = "";

/// The KV cache of the tape run: 668 pages of 12 165 120 bytes. Each GDN
/// layer group (layers 0, 4, …; 1, 5, …; 2, 6, …) holds one block per
/// request, and the layers of a group sit one after another in its page,
/// 1 081 344 bytes apart (conv state, then SSM state). The tape's request
/// has block 1, 2 and 3 in the three GDN groups and block 4 in the PLE
/// group, whose conv state starts the page.
const NUM_BLOCKS: i64 = 668;
const PAGE_BYTES: i64 = 12_165_120;
const GDN_LAYER_BYTES: i64 = 1_081_344;
const GDN_BLOCKS: [i32; 3] = [1, 2, 3];
const PLE_OFFSET: i64 = 0;
const PLE_BLOCK: i32 = 4;

/// The QSA layers (3, 7, …) share a block group of 2112 tokens: a block
/// holds the compressed keys of all ten layers (135 168 bytes each), then
/// their main K/V rows (1 081 344 bytes each). Their raw-key rings share a
/// group of 4-row blocks, 1120 bytes per layer. The tape's request has
/// block 6 of the first and block 5 of the second; its block table rows
/// are 498 wide (`cdiv(max_model_len 1048576, 2112)`, aligned to 2). The
/// tape's cache arguments of layers 35 to 39 confirm the offsets.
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
        dcp_size: 1,
        dcp_rank: 0,
        ring_size: QSA_RING_SIZE,
        kv_dtype: KvCacheDtype::Fp8,
        kv_offset: QSA_KV_START + j * QSA_KV_BYTES,
        compressed_offset: j * QSA_COMPRESSED_BYTES,
        ring_offset: j * QSA_RING_BYTES,
    }
}

/// The views of every layer's states and caches in `pages`, as the tape
/// run laid them out.
fn layer_caches(config: &TextConfig, tp: TpRank, pages: &Tensor) -> Vec<LayerCache> {
    let pages = Pages::whole(pages, PAGE_BYTES).unwrap();
    let gdn_dims = GdnDims::new(config, tp).unwrap();
    let qsa_dims = QsaDims::new(config, tp).unwrap();
    let ple_dims = PleDims::new(config).unwrap();
    let ple_layers = (0..config.layer_types.len())
        .filter(|&l| config.ple_dense_layer_id(l).is_some())
        .count();
    assert_eq!(ple_layers, 1, "the tape layout has one PLE layer");
    config
        .layer_types
        .iter()
        .enumerate()
        .map(|(layer, layer_type)| {
            let mixer = match layer_type {
                LayerType::LinearAttention => {
                    let group = layer % 4;
                    assert!(group < GDN_BLOCKS.len(), "layer {layer} is not a GDN layer");
                    let offset = (layer / 4) as i64 * GDN_LAYER_BYTES;
                    MixerCache::Gdn {
                        state: GdnState::in_pages(&pages, offset, &gdn_dims).unwrap(),
                        group,
                    }
                }
                LayerType::IndexedAttention => MixerCache::Qsa(
                    QsaCache::in_pages(&pages, &pages, &qsa_layout(layer), &qsa_dims).unwrap(),
                ),
            };
            let ple = config
                .ple_dense_layer_id(layer)
                .map(|_| PleState::in_pages(&pages, PLE_OFFSET, &ple_dims).unwrap());
            LayerCache { mixer, ple }
        })
        .collect()
}

type Observed = Rc<RefCell<Vec<(String, Vec<Tensor>)>>>;

/// What one rank produced: the modules compared per step, the greedy
/// tokens and the mismatches.
struct RankResult {
    compared: Vec<usize>,
    tokens: Vec<i64>,
    problems: Vec<String>,
}

/// Runs the four steps on one rank.
fn run_rank(group: &ProcessGroup, ckpt: &Checkpoint, config: &TextConfig) -> RankResult {
    let rank = group.rank();
    // The reference worker's torch.cuda.set_device: the FlashQLA prefill
    // launches on the current device.
    cuda::set_device(DEVICES[rank]).unwrap();
    let comm = TpCommunicator::new(group, &DEVICES).unwrap();
    let device_index = DEVICES[rank];
    let device = Device::Cuda(device_index);
    let tp = TpRank::new(rank, WORLD).unwrap();
    let kernels = HummingKernels::open(&common::humming_aot_dir()).unwrap();
    let repack = WeightRepack::for_checkpoint(&kernels, device_index, ckpt.dir()).unwrap();
    let weights = ModelWeights::load(ckpt, config, tp, device, &repack).unwrap();
    let rt = Runtime::new(device_index, &common::triton_aot_dir()).unwrap();
    let dispatch = HummingDispatch::open(&kernels, &common::humming_aot_dir()).unwrap();
    let model = TextModel::new(config, tp, &weights, ckpt, &dispatch, &rt).unwrap();
    assert_eq!(model.layers().len(), 40);

    let pages = Tensor::empty(&[NUM_BLOCKS * PAGE_BYTES], DType::U8, device).unwrap();
    let caches = layer_caches(config, tp, &pages);
    let eos = ngram_eos_token_id(config).unwrap();
    let context_len = (config.ngram_size - 1) as usize;
    // One request in state slot 0, greedy (temperature 0).
    let idx_mapping = Tensor::from_slice(&[0i64], &[1], device).unwrap();
    let temperature = Tensor::from_slice(&[0f32], &[1], device).unwrap();
    let seeds = Tensor::from_slice(&[0i64], &[1], device).unwrap();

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
    let step_ids: Vec<Vec<i64>> = STEPS
        .iter()
        .map(|step| common::step_input_ids(PROMPT, rank, step))
        .collect();
    let all_tokens: Vec<i64> = step_ids.concat();
    let mut result = RankResult {
        compared: Vec::new(),
        tokens: Vec::new(),
        problems: Vec::new(),
    };
    let embed_buffers = model.embed_buffers(MAX_NUM_TOKENS, device).unwrap();
    let rope = RopeBuffer::new(MAX_NUM_TOKENS, device).unwrap();
    let qsa_dims = QsaDims::new(config, tp).unwrap();
    let qsa_pages = qsa_layout(3)
        .compressed_pages(&qsa_dims, PAGE_BYTES)
        .unwrap();
    let qsa_buffers =
        QsaBuffers::new(1, MAX_NUM_TOKENS, QSA_TABLE_WIDTH, &qsa_pages, device).unwrap();
    let slot = |block: i32| Tensor::from_slice(&[block], &[1], device).unwrap();
    let mut num_computed_tokens = 0;
    for (step, ids) in STEPS.into_iter().zip(&step_ids) {
        let query_len = ids.len() as i64;
        let decode = step != "step1";
        assert_eq!(query_len == 1, decode, "{step}: {query_len} tokens");
        let dumps = common::StepDumps::open(PROMPT, rank, step);
        let sample_dumps = common::StepDumps::open(PROMPT, rank, &format!("{step}.sample"));

        let gdn_meta: Vec<GdnMetadata> = GDN_BLOCKS
            .iter()
            .map(|&block| {
                let request = GdnRequest {
                    query_len,
                    num_computed_tokens,
                    is_prefilling: num_computed_tokens == 0,
                };
                GdnMetadata::new(&[request], slot(block), device).unwrap()
            })
            .collect();
        let ple_meta = PleMetadata::new(
            &[PleRequest {
                query_len,
                num_computed_tokens,
            }],
            &slot(PLE_BLOCK),
            device,
        )
        .unwrap();
        assert_eq!(ple_meta.is_decode(), decode);
        let qsa_meta = QsaMetadata::new(
            &[QsaRequest {
                query_len,
                num_computed_tokens,
                blocks: &QSA_BLOCKS,
                ring_block: QSA_RING_BLOCK,
            }],
            &qsa_layout(3),
            &qsa_dims,
            &qsa_pages,
            &qsa_buffers,
        )
        .unwrap();
        assert_eq!(qsa_meta.is_decode(), decode);
        let positions = rope.put_text(num_computed_tokens, query_len).unwrap();
        // Qwen4ExpModelState.prepare_inputs: one request; its n-gram context
        // is the request's tokens before the step.
        let ids32: Vec<i32> = ids.iter().map(|&t| i32::try_from(t).unwrap()).collect();
        let input_ids = Tensor::from_slice(&ids32, &[query_len], device).unwrap();
        let query_start_loc = Tensor::from_slice(&[0, query_len as i32], &[2], device).unwrap();
        let context =
            ngram_context(&all_tokens, num_computed_tokens as usize, context_len, eos).unwrap();
        let ngram_context = Tensor::from_slice(&context, &[1, context_len as i64], device).unwrap();

        let tokens = StepTokens {
            input_ids: &input_ids,
            query_start_loc: &query_start_loc,
            ngram_context: &ngram_context,
            images: &[],
        };
        let embeds = model.embed(&rt, &comm, &tokens, &embed_buffers).unwrap();
        let inputs = ModelStep {
            embeds: &embeds,
            positions: &positions,
            padding: None,
            gdn: &gdn_meta,
            ple: Some(&ple_meta),
            qsa: Some(&qsa_meta),
            dcp: None,
        };
        let hidden = model
            .forward(&rt, &comm, &caches, &inputs)
            .unwrap()
            .hidden_states;
        result.problems.extend(common::compare_with_dump(
            &format!("rank {rank} {step} root out.0"),
            &hidden,
            &dumps.one(ROOT),
            "out.0",
        ));
        // The model runner's logits indices: the request's last token.
        let indices = Tensor::from_slice(&[query_len - 1], &[1], device).unwrap();
        let logits = model.compute_logits(&rt, &comm, &hidden, &indices).unwrap();
        let pos = Tensor::from_slice(&[num_computed_tokens + query_len - 1], &[1], device).unwrap();
        let sampled =
            gumbel_sample(&rt, &logits, &idx_mapping, &temperature, &seeds, &pos).unwrap();
        result.tokens.push(sampled.to_vec::<i64>().unwrap()[0]);

        let mut modules = Vec::new();
        for (module, outputs) in observed.borrow_mut().drain(..) {
            let file = if module == LOGITS_PROCESSOR {
                sample_dumps.one(&module)
            } else {
                dumps.one(&module)
            };
            for (i, t) in outputs.iter().enumerate() {
                result.problems.extend(common::compare_with_dump(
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
            .chain(&sample_dumps.files)
            .map(|(_, module, _)| module.clone())
            .filter(|m| m != QSA_TOPK && m != ROOT)
            .collect();
        expected.sort();
        assert_eq!(modules, expected, "rank {rank} {step}: compared modules");
        assert!(modules.iter().any(|m| m == TEXT_MODEL));
        result.compared.push(modules.len());
        num_computed_tokens += query_len;
    }
    rt.set_observer(None);
    result
}

#[test]
fn text_model_matches_reference_on_both_ranks() {
    let name = "text_model_matches_reference_on_both_ranks";
    let problems = run_ranks(WORLD, &test_args(name), |group| {
        load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES))?;
        let dir = common::model_dir();
        let ckpt = Checkpoint::open(&dir)?;
        let config = TextConfig::from_checkpoint(&dir)?;
        let served: Vec<i64> = common::served_record(PROMPT)["output_token_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t.as_i64().unwrap())
            .collect();
        assert_eq!(served.len(), STEPS.len());
        let rank = group.rank();
        let result = run_rank(group, &ckpt, &config);
        for (step, n) in result.compared.iter().enumerate() {
            eprintln!("rank {rank} step {} compared {n} modules", step + 1);
        }
        eprintln!("rank {rank} greedy tokens {:?}", result.tokens);
        let mut problems = result.problems;
        if result.tokens != served {
            problems.push(format!(
                "rank {rank}: greedy tokens {:?}, served {served:?}",
                result.tokens
            ));
        }
        group.all_gather_strings(&problems)
    })
    .unwrap();
    let problems: Vec<String> = problems.into_iter().flatten().collect();
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}
