// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The vocabulary-parallel embedding on both TP2 ranks (fused `_C` kernel,
//! then the all-reduce) against the `embed_tokens` dumps of the tape run's
//! prefill step: bit for bit.

mod common;

use std::path::Path;

use vllm_loader::Checkpoint;
use vllm_model::embedding::{vocab_parallel_embedding, VocabShard, DEFAULT_VOCAB_PADDING_SIZE};
use vllm_model::{TextConfig, TpRank, WeightLoader};
use vllm_sys::dist::{ThreadGroup, TpCommunicator};
use vllm_sys::library::{load_reference_libraries, DEFAULT_SITE_PACKAGES};
use vllm_sys::{cuda, DType, Device, Tensor};

const WORLD: usize = 2;
const DEVICES: [i32; WORLD] = [0, 1];
const PROMPT: &str = "short-sky-blue";
const PREFILL: &str = "step1";

fn run_rank(
    group: &ThreadGroup,
    ckpt: &Checkpoint,
    config: &TextConfig,
    rank: usize,
) -> Option<String> {
    // The reference worker's torch.cuda.set_device, per rank thread here.
    cuda::set_device(DEVICES[rank]).unwrap();
    let comm = TpCommunicator::new(group, rank, &DEVICES).unwrap();
    let device = Device::Cuda(DEVICES[rank]);
    let loader =
        WeightLoader::new(ckpt, config, TpRank::new(rank, WORLD).unwrap(), device).unwrap();
    let weight = loader.embed_tokens().unwrap();
    let shard = VocabShard::new(
        config.vocab_size,
        DEFAULT_VOCAB_PADDING_SIZE,
        rank as i64,
        WORLD as i64,
    )
    .unwrap();
    // The runner passes int32 ids (`input_ids` buffer of the model runner).
    let ids: Vec<i32> = common::step_input_ids(PROMPT, rank, PREFILL)
        .into_iter()
        .map(|i| i32::try_from(i).unwrap())
        .collect();
    let ids = Tensor::from_slice(&ids, &[ids.len() as i64], device).unwrap();
    assert_eq!(ids.dtype().unwrap(), DType::I32);
    let out = vocab_parallel_embedding(&comm, &ids, &weight, &shard).unwrap();
    let dumps = common::StepDumps::open(PROMPT, rank, PREFILL);
    common::compare_with_dump(
        &format!("rank {rank} embed_tokens"),
        &out,
        &dumps.one("language_model.model.embed_tokens"),
        "out.0",
    )
}

#[test]
fn embedding_matches_reference_on_both_ranks() {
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
            .filter_map(|h| h.join().unwrap())
            .collect()
    });
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}
