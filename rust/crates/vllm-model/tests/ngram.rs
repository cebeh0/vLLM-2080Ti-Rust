// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The rows of the checkpoint's n-gram table on both TP2 ranks: those that a
//! kernel reads from the ranks' shares in page-locked host memory and an
//! all-reduce brings together, against those the host reads from the files.
//! Bit for bit, for ids from all over the table. The test loads the whole
//! table (19 GiB of RAM for the checkpoint of the route).

mod common;

use std::path::Path;

use vllm_loader::Checkpoint;
use vllm_model::ngram::{NgramEmbedding, NgramTable};
use vllm_model::weights::PleWeights;
use vllm_model::{ops, Runtime, TextConfig};
use vllm_sys::dist::{run_ranks, test_args, ProcessGroup, TpCommunicator};
use vllm_sys::library::{load_reference_libraries, DEFAULT_SITE_PACKAGES};
use vllm_sys::{cuda, DType, Device, Tensor};

const WORLD: usize = 2;
const DEVICES: [i32; WORLD] = [0, 1];
/// The layer with PLE.
const LAYER: usize = 1;
/// `max_num_batched_tokens` of the route.
const MAX_NUM_TOKENS: i64 = 4096;

/// What the n-gram embedding needs of the layer's weights.
fn weights(ckpt: &Checkpoint, config: &TextConfig, device: Device) -> PleWeights {
    let buffer = |name: &str| {
        let name = format!("model.language_model.layers.{LAYER}.ple.ple_embedding.{name}");
        let (file, info) = ckpt.info(&name).unwrap();
        assert_eq!(info.dtype, DType::I64, "{name}");
        let values: Vec<i64> = (file.read(&name).unwrap().chunks_exact(8))
            .map(|bytes| i64::from_le_bytes(bytes.try_into().unwrap()))
            .collect();
        Tensor::from_slice(&values, &[values.len() as i64], device).unwrap()
    };
    let none = || Tensor::empty(&[0], DType::F16, device).unwrap();
    let head_dim = config.ple_embed_dim / config.ngram_heads();
    PleWeights {
        kv_proj: none(),
        norm_key: none(),
        norm_query: none(),
        norm_conv: none(),
        conv1d: none(),
        ngram_weight: Tensor::empty(&[0, head_dim], DType::F8E4M3, device).unwrap(),
        ngram_weight_scale: none(),
        layer_multipliers: buffer("layer_multipliers"),
        ngram_heads_vocab_sizes: buffer("ngram_heads_vocab_sizes"),
        ngram_heads_offsets: buffer("ngram_heads_offsets"),
    }
}

fn run_rank(group: &ProcessGroup, ckpt: &Checkpoint, config: &TextConfig) -> Vec<String> {
    let rank = group.rank();
    let device_index = DEVICES[rank];
    cuda::set_device(device_index).unwrap();
    let device = Device::Cuda(device_index);
    let comm = TpCommunicator::new(group, &DEVICES).unwrap();
    let rt = Runtime::new(device_index, &common::triton_aot_dir()).unwrap();
    let w = weights(ckpt, config, device);
    let embedding = || {
        let table = NgramTable::open(ckpt, config, LAYER, &w).unwrap();
        NgramEmbedding::new("ple_embedding".into(), config, &w, table).unwrap()
    };
    let (file, mut memory) = (embedding(), embedding());
    memory.load(&comm).unwrap();

    // The padded size of the table.
    let last = |t: &Tensor| *t.to_vec::<i64>().unwrap().last().unwrap();
    let divisor = config.make_ngram_vocab_size_divisible_by;
    let used = last(&w.ngram_heads_offsets) + last(&w.ngram_heads_vocab_sizes);
    let rows = (used + divisor - 1) / divisor * divisor;
    let heads = config.ngram_heads();
    let buffers = [(); 2].map(|()| file.buffer(MAX_NUM_TOKENS, device).unwrap());

    let mut problems = Vec::new();
    // The ends of the table and of the ranks' shares, then rows from all
    // over the table.
    let edges = [0, 1, rows / 2 - 1, rows / 2, rows - 1, 0, rows - 2, 7];
    let mut state = 1u64;
    for tokens in [1, 8, 129, MAX_NUM_TOKENS] {
        let ids: Vec<i64> = (edges.into_iter())
            .chain(std::iter::repeat_with(|| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                ((state >> 20) % rows as u64) as i64
            }))
            .take((tokens * heads) as usize)
            .collect();
        let ids = Tensor::from_slice(&ids, &[tokens, heads], device).unwrap();
        let [from_file, from_memory] =
            [(&file, &buffers[0]), (&memory, &buffers[1])].map(|(embedding, buffer)| {
                let rows = embedding.stage(&rt, &comm, &ids, buffer).unwrap();
                assert_eq!(rows.dtype().unwrap(), DType::F8E4M3);
                assert_eq!(rows.sizes().unwrap(), [tokens, config.ple_embed_dim]);
                let bytes = ops::view_dtype(&rows, DType::U8).unwrap();
                bytes.to_vec::<u8>().unwrap()
            });
        let zeros = from_file.iter().filter(|&&byte| byte == 0).count();
        assert!(
            zeros < from_file.len() / 2,
            "{zeros} zeros in {tokens} tokens"
        );
        let differ = from_file.iter().zip(&from_memory).filter(|(a, b)| a != b);
        let differ = differ.count();
        if differ > 0 {
            problems.push(format!(
                "rank {rank}, {tokens} tokens: {differ} of {} bytes differ",
                from_file.len()
            ));
        }
    }
    problems
}

#[test]
fn rows_from_host_memory_are_those_of_the_files() {
    let name = "rows_from_host_memory_are_those_of_the_files";
    let problems = run_ranks(WORLD, &test_args(name), |group| {
        load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES))?;
        let dir = common::model_dir();
        let ckpt = Checkpoint::open(&dir)?;
        let config = TextConfig::from_checkpoint(&dir)?;
        group.all_gather_strings(&run_rank(group, &ckpt, &config))
    })
    .unwrap();
    let problems: Vec<String> = problems.into_iter().flatten().collect();
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}
