// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The metadata of a step in fixed buffers (Phase 6, building block 10), built on
//! the host: steps of as many requests that all verify their drafts look the
//! same to a CUDA graph of the forward, whatever their requests hold, and no
//! other step passes for one.
//!
//! Needs the checkpoint's `config.json`; no GPU.

#[path = "../../vllm-model/tests/common/mod.rs"]
mod common;

use std::path::Path;

use vllm_model::model::{ModelStep, StepEmbeds};
use vllm_model::ops;
use vllm_model::rope::RopeBuffer;
use vllm_model::step_buffer::{StepBuffer, StepSignature};
use vllm_model::{ModelConfig, TpRank};
use vllm_runner::kv_cache::{DraftKv, GroupRole, KvLayout, KvSettings, SpecKv};
use vllm_runner::route::{
    Route, FP8_KV_1X, FP8_KV_2X, FP8_KV_3X, FP8_KV_4X, INT4_ALIGN, NVFP4_KV_1X,
};
use vllm_runner::step_metadata::{full_graph_requests, DraftTables, MetadataBuffers, StepRequest};
use vllm_sys::library::{load_reference_libraries, DEFAULT_SITE_PACKAGES};
use vllm_sys::{DType, Device, Result, Tensor};

const NUM_SPEC: i64 = 7;
const MAX_NUM_TOKENS: i64 = 4096;
const HIDDEN: i64 = 16;
const ROUTES: [Route; 6] = [
    FP8_KV_1X,
    FP8_KV_2X,
    FP8_KV_3X,
    FP8_KV_4X,
    INT4_ALIGN,
    NVFP4_KV_1X,
];

fn layout(config: &ModelConfig, route: &Route) -> KvLayout {
    let settings = KvSettings {
        spec: Some(SpecKv {
            num_tokens: NUM_SPEC,
            draft: DraftKv {
                num_layers: 5,
                num_kv_heads: 1,
                head_dim: 128,
                sliding_window: 2048,
            },
        }),
        ..route.kv_settings()
    };
    KvLayout::new(config, TpRank::new(0, 2).unwrap(), &settings).unwrap()
}

/// A request after `computed` tokens with `query_len` more.
struct Request {
    query_len: i64,
    computed: i64,
    is_prefilling: bool,
    blocks: Vec<Vec<i32>>,
}

impl Request {
    /// Its blocks start at `first` in every group.
    fn new(layout: &KvLayout, query_len: i64, computed: i64, first: i32) -> Self {
        let blocks = (0..layout.groups.len())
            .map(|g| {
                let n = match layout.groups[g] {
                    GroupRole::QsaRing => 1,
                    _ => layout.table_width_of(g),
                };
                (first..first + n as i32).collect()
            })
            .collect();
        Self {
            query_len,
            computed,
            is_prefilling: false,
            blocks,
        }
    }
}

/// The runner's buffers of one layout on the host.
struct Buffers {
    query_start_loc: StepBuffer,
    embeds: StepBuffer,
    rope: RopeBuffer,
    metadata: MetadataBuffers,
    full_graphs: bool,
}

impl Buffers {
    fn new(layout: &KvLayout, max_num_reqs: usize, full_graphs: bool) -> Self {
        let buffer = |len, dtype| StepBuffer::new(len, dtype, Device::Cpu).unwrap();
        Self {
            query_start_loc: buffer(max_num_reqs as i64 + 1, DType::I32),
            embeds: buffer(MAX_NUM_TOKENS * HIDDEN, DType::F16),
            rope: RopeBuffer::new(MAX_NUM_TOKENS, Device::Cpu).unwrap(),
            metadata: MetadataBuffers::new(
                layout,
                max_num_reqs,
                MAX_NUM_TOKENS,
                full_graphs,
                Device::Cpu,
            )
            .unwrap(),
            full_graphs,
        }
    }

    /// What a graph would keep of a step of `requests`, and whether the
    /// runner takes it for one a graph can run.
    fn step(
        &self,
        layout: &KvLayout,
        requests: &[Request],
    ) -> Result<(Option<usize>, Option<StepSignature>)> {
        let requests: Vec<StepRequest<'_>> = requests
            .iter()
            .map(|r| StepRequest {
                query_len: r.query_len,
                num_computed_tokens: r.computed,
                planned_computed_tokens: r.computed,
                is_prefilling: r.is_prefilling,
                blocks: &r.blocks,
            })
            .collect();
        let n = requests.len() as i64;
        let mut starts = vec![0i32];
        for r in &requests {
            starts.push(starts[starts.len() - 1] + r.query_len as i32);
        }
        let tokens = i64::from(starts[starts.len() - 1]);
        let starts = self.query_start_loc.put(&starts, &[n + 1])?;
        let accepted: Vec<i32> = (0..n as i32).map(|i| 1 + i).collect();
        let accepted = Tensor::from_slice(&accepted, &[n], Device::Cpu)?;
        let meta = (self.metadata).build(layout, &requests, &starts, Some(&accepted))?;
        let embeds = StepEmbeds {
            embeds: self.embeds.front(&[tokens, HIDDEN])?,
            ngrams: Vec::new(),
        };
        let positions = self
            .rope
            .put_text(requests[0].num_computed_tokens, tokens)?;
        let step = ModelStep {
            embeds: &embeds,
            positions: &positions,
            padding: None,
            gdn: &meta.gdn,
            ple: meta.ple.as_ref(),
            qsa: meta.qsa.as_ref(),
        };
        let graph = (self.full_graphs)
            .then(|| full_graph_requests(requests.iter(), NUM_SPEC))
            .flatten();
        Ok((graph, step.signature()?))
    }
}

#[test]
fn verifying_steps_of_as_many_requests_look_the_same_to_a_graph() {
    load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES)).unwrap();
    let config = ModelConfig::from_checkpoint(&common::model_dir()).unwrap();
    for route in ROUTES {
        let layout = layout(&config, &route);
        let max = route.max_num_seqs;
        let buffers = Buffers::new(&layout, max, true);
        let of = |n: usize, computed: i64, first: i32| -> Vec<Request> {
            (0..n)
                .map(|i| Request::new(&layout, 8, computed + 17 * i as i64, first + i as i32))
                .collect()
        };
        let mut signatures = Vec::new();
        for n in 1..=max {
            let what = format!("{}: {n} requests", route.name);
            let (graph, first) = buffers.step(&layout, &of(n, 40, 1)).unwrap();
            assert_eq!(graph, Some(n), "{what}");
            let first = first.unwrap_or_else(|| panic!("{what}: no signature"));
            // Embeddings, positions, three of each GDN group and of the PLE,
            // ten of the QSA.
            let gdn = (layout.groups.iter())
                .filter(|&&r| r == GroupRole::Gdn)
                .count();
            assert_eq!(first.num_tensors(), 2 + 3 * (gdn + 1) + 10, "{what}");
            signatures.push((what, first));
        }
        // The same again, after all the others and a step of another kind,
        // for requests with other blocks across a block boundary.
        let prompt = Request {
            is_prefilling: true,
            ..Request::new(&layout, 1500, 0, 90)
        };
        buffers.step(&layout, &[prompt]).unwrap();
        let boundary = layout.block_size - 3;
        for (n, (what, first)) in (1..=max).zip(&signatures) {
            let (_, second) = buffers.step(&layout, &of(n, boundary, 77)).unwrap();
            let differences = first.differences(&second.unwrap());
            assert!(differences.is_empty(), "{what}: {}", differences.join("\n"));
        }
        for pair in signatures.windows(2) {
            assert!(!pair[0].1.differences(&pair[1].1).is_empty());
        }
    }
}

#[test]
fn other_steps_do_not_pass_for_a_graph() {
    load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES)).unwrap();
    let config = ModelConfig::from_checkpoint(&common::model_dir()).unwrap();
    let layout = layout(&config, &FP8_KV_4X);
    let verifying = |query_len, first| Request::new(&layout, query_len, 100, first);
    let prefilling = |query_len, computed, first| Request {
        is_prefilling: true,
        ..Request::new(&layout, query_len, computed, first)
    };
    let buffers = Buffers::new(&layout, 4, true);
    // A prompt beside verifying requests, and alone: with one of eight
    // tokens the step has the shape of a verifying one.
    for requests in [
        vec![verifying(8, 1), prefilling(100, 0, 2)],
        vec![verifying(8, 1), prefilling(8, 0, 2)],
        vec![prefilling(8, 0, 2)],
        vec![prefilling(8, 2304, 2)],
    ] {
        let (graph, signature) = buffers.step(&layout, &requests).unwrap();
        assert_eq!(graph, None);
        assert!(signature.is_none(), "{signature:?}");
    }
    // Fewer drafts than the step can verify: no batch of its own, but not
    // the graph's shape.
    let (graph, short) = buffers.step(&layout, &[verifying(5, 1)]).unwrap();
    assert_eq!(graph, None);
    let (_, full) = buffers.step(&layout, &[verifying(8, 1)]).unwrap();
    assert!(!full.unwrap().differences(&short.unwrap()).is_empty());
    // Without full graphs no step is one, and the PLE reads its slots in
    // another stride.
    let without = Buffers::new(&layout, 4, false);
    let (graph, _) = without.step(&layout, &[verifying(8, 1)]).unwrap();
    assert_eq!(graph, None);
}

#[test]
fn a_step_needs_a_state_block_for_each_of_its_tokens() {
    load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES)).unwrap();
    let config = ModelConfig::from_checkpoint(&common::model_dir()).unwrap();
    for route in [FP8_KV_4X, NVFP4_KV_1X] {
        let layout = layout(&config, &route);
        let buffers = Buffers::new(&layout, route.max_num_seqs, true);
        for (g, role) in layout.groups.iter().enumerate() {
            let short = |keep: usize| {
                let mut request = Request::new(&layout, 8, 100, 1);
                request.blocks[g].truncate(keep);
                buffers.step(&layout, &[request])
            };
            match role {
                GroupRole::Gdn | GroupRole::Ple => {
                    assert!(short(8).is_ok(), "{} group {g}", route.name);
                    assert!(short(7).is_err(), "{} group {g}", route.name);
                }
                GroupRole::QsaRing => assert!(short(0).is_err()),
                GroupRole::QsaMain | GroupRole::Draft => {}
                GroupRole::Window | GroupRole::Full => unreachable!("not Qwen4's"),
            }
        }
    }
}

#[test]
fn each_state_group_keeps_the_slots_of_its_own_blocks() {
    load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES)).unwrap();
    let config = ModelConfig::from_checkpoint(&common::model_dir()).unwrap();
    for route in ROUTES {
        let layout = layout(&config, &route);
        let max = route.max_num_seqs;
        let buffers = Buffers::new(&layout, max, true);
        // No block belongs to two groups or requests.
        let first = |g: usize, r: usize| (1 + 1000 * g + 100 * r) as i32;
        let requests: Vec<Request> = (0..max)
            .map(|r| {
                let mut request = Request::new(&layout, 8, 40, 0);
                for (g, blocks) in request.blocks.iter_mut().enumerate() {
                    blocks.iter_mut().for_each(|b| *b += first(g, r));
                }
                request
            })
            .collect();
        buffers.step(&layout, &requests).unwrap();
        let slots = buffers.metadata.state_slots(max).unwrap();
        let state_groups: Vec<usize> = (0..layout.groups.len())
            .filter(|&g| matches!(layout.groups[g], GroupRole::Gdn | GroupRole::Ple))
            .collect();
        assert_eq!(slots.len(), state_groups.len(), "{}", route.name);
        for (&g, slots) in state_groups.iter().zip(&slots) {
            let expected: Vec<i32> = (0..max)
                .flat_map(|r| (0..8).map(move |i| first(g, r) + i))
                .collect();
            let slots = ops::contiguous(slots).unwrap().to_vec::<i32>().unwrap();
            assert_eq!(slots, expected, "{} group {g}", route.name);
        }
    }
}

#[test]
fn the_draft_table_pads_each_request_with_null_blocks() {
    load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES)).unwrap();
    let config = ModelConfig::from_checkpoint(&common::model_dir()).unwrap();
    let layout = layout(&config, &FP8_KV_4X);
    let draft = DraftTables::new(&layout, 4, Device::Cpu).unwrap().unwrap();
    let group = layout.draft_groups().next().unwrap();
    let width = layout.table_width_of(group);
    let of = |blocks: &[i32]| {
        let mut all = vec![Vec::new(); layout.groups.len()];
        all[group] = blocks.to_vec();
        all
    };
    let (a, b) = (of(&[5, 6, 7]), of(&[9]));
    let put = |requests: &[&[Vec<i32>]]| -> Tensor {
        let mut tables = draft.put(requests).unwrap();
        assert_eq!(tables.len(), 1);
        tables.remove(0)
    };
    let table = put(&[&a, &b]);
    assert_eq!(table.sizes().unwrap(), [2, width as i64]);
    let mut expected = vec![0; 2 * width];
    expected[..3].copy_from_slice(&[5, 6, 7]);
    expected[width] = 9;
    assert_eq!(table.to_vec::<i32>().unwrap(), expected);
    // The next step writes to the same place, with nothing left of this one.
    let again = put(&[&b, &b]);
    assert_eq!(again.data_ptr().unwrap(), table.data_ptr().unwrap());
    expected[..3].copy_from_slice(&[9, 0, 0]);
    assert_eq!(again.to_vec::<i32>().unwrap(), expected);
    assert!(draft.put(&[&of(&vec![1; width + 1])]).is_err());
}
