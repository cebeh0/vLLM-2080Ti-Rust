// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Speculative decoding's sampler against the reference's own rejection
//! sampler on the golden data of `rust/parity/rejection_golden.py` (run
//! `p11-rejection` under `RUSTPORT_PARITY_DIR`): per case and step the drafts
//! as verified, the logits they were verified on, the accepted tokens, the
//! counts and the logprobs of every row must equal the reference's bit for
//! bit. The cases run on the kernels of every route that can meet their
//! number of requests, which shows that none of them lacks a variant.

mod common;

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use serde_json::Value as Json;
use sha2::{Digest, Sha256};
use vllm_loader::SafetensorsFile;
use vllm_model::input_batch::{InputBatch, StepResult};
use vllm_model::sampler::{ReasoningMarkers, Sampler, SamplerConfig, VerifiedOutput};
use vllm_model::{ops, Runtime};
use vllm_sys::library::{load_reference_libraries, DEFAULT_SITE_PACKAGES};
use vllm_sys::{cuda, DType, Device, Tensor};

/// The routes' kernel sets (`common::kernels`) and how many
/// requests each serves at a time.
const ROUTES: [(&str, usize); 7] = [
    ("fp8kv1x", 1),
    ("fp8kv2x", 2),
    ("fp8kv3x", 3),
    ("fp8kv4x", 4),
    ("int4align", 1),
    ("nvfp4kv1x", 1),
    ("nvfp4kv2x", 2),
];

struct Golden {
    index: Json,
    file: SafetensorsFile,
    /// The rows the steps' logits are made of, float16 bits.
    bank: Vec<Vec<u16>>,
    vocab: usize,
}

impl Golden {
    fn open() -> Self {
        let parity = std::env::var("RUSTPORT_PARITY_DIR")
            .expect("RUSTPORT_PARITY_DIR (run through scripts/cargo-in-reference.sh)");
        let dir = PathBuf::from(parity).join("p11-rejection");
        let text = std::fs::read_to_string(dir.join("cases.json")).unwrap();
        let index: Json = serde_json::from_str(&text).unwrap();
        let file = SafetensorsFile::open(&dir.join("golden.safetensors")).unwrap();
        let vocab = usize::try_from(index["vocab_size"].as_u64().unwrap()).unwrap();
        let bits: Vec<u16> = (file.read("bank").unwrap().chunks_exact(2))
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
            .collect();
        Self {
            bank: bits.chunks_exact(vocab).map(<[u16]>::to_vec).collect(),
            index,
            file,
            vocab,
        }
    }

    /// The step's logits: rows of the bank, rotated, with some tokens set.
    fn logits(&self, step: &Json, device: Device) -> Tensor {
        let rows = step["rows"].as_array().unwrap();
        let mut bytes = Vec::with_capacity(rows.len() * self.vocab * 2);
        for row in rows {
            let number = |key: &str| usize::try_from(row[key].as_u64().unwrap()).unwrap();
            // np.roll(row, roll)
            let mut values = self.bank[number("bank")].clone();
            values.rotate_right(number("roll"));
            for set in row["set"].as_array().unwrap() {
                let token = usize::try_from(set[0].as_u64().unwrap()).unwrap();
                values[token] = u16::try_from(set[1].as_u64().unwrap()).unwrap();
            }
            bytes.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        }
        let sizes = [rows.len() as i64, self.vocab as i64];
        Tensor::from_bytes(&bytes, &sizes, DType::F16, device).unwrap()
    }

    fn sampler_config(&self) -> SamplerConfig {
        let number = |key: &str| usize::try_from(self.index[key].as_u64().unwrap()).unwrap();
        let thinking = common::ids(&self.index["thinking"]);
        SamplerConfig {
            max_num_reqs: number("max_num_reqs"),
            max_model_len: number("max_model_len"),
            vocab_size: self.vocab as i64,
            engine_seed: 0,
            use_flashinfer: true,
            reasoning: Some(ReasoningMarkers {
                start: vec![thinking[0]],
                end: vec![thinking[1]],
                natural_end: vec![thinking[1]],
            }),
            num_spec_tokens: number("num_speculative_tokens"),
        }
    }
}

fn ints32(v: &Json) -> Vec<i32> {
    (common::ids(v).into_iter())
        .map(|t| i32::try_from(t).unwrap())
        .collect()
}

/// What the test found: differences, and the golden tensors it compared.
#[derive(Default)]
struct Report {
    problems: Vec<String>,
    compared: BTreeSet<String>,
}

impl Report {
    fn tensor(&mut self, golden: &Golden, actual: &Tensor, key: &str) {
        self.compared.insert(key.to_owned());
        self.problems
            .extend(common::compare_with_dump(key, actual, &golden.file, key));
    }

    fn check(&mut self, ok: bool, problem: impl FnOnce() -> String) {
        if !ok {
            self.problems.push(problem());
        }
    }
}

/// Holds the port's output of a step against the reference's.
fn compare_step(
    golden: &Golden,
    key: &str,
    step: &Json,
    out: &VerifiedOutput,
    report: &mut Report,
) {
    let mut tensor = |actual: &Tensor, name: &str| {
        report.tensor(golden, actual, &format!("{key}.{name}"));
    };
    tensor(&out.draft_sampled, "draft_sampled");
    tensor(&out.pos, "pos");
    tensor(&out.num_sampled, "num_sampled");
    tensor(&out.num_rejected, "num_rejected");
    if let Some(lp) = &out.logprobs {
        tensor(&lp.token_ids, "lp_token_ids");
        tensor(&lp.logprobs, "lp");
        tensor(&lp.ranks, "lp_ranks");
    }
    let wanted = golden.file.info(&format!("{key}.lp")).is_ok();
    report.check(out.logprobs.is_some() == wanted, || {
        format!("{key}: reference has logprobs: {wanted}")
    });

    // The tokens behind num_sampled are undefined; the reference's are
    // stored as -1.
    let counts = out.num_sampled.to_vec::<i32>().unwrap();
    let width = usize::try_from(out.sampled.sizes().unwrap()[1]).unwrap();
    let sampled = out.sampled.to_vec::<i64>().unwrap();
    let tokens: Vec<Vec<i64>> = (sampled.chunks_exact(width).zip(&counts))
        .map(|(row, &n)| row[..usize::try_from(n).unwrap()].to_vec())
        .collect();
    let padded: Vec<i64> = (tokens.iter())
        .flat_map(|t| (0..width).map(|i| t.get(i).copied().unwrap_or(-1)))
        .collect();
    let sizes = [counts.len() as i64, width as i64];
    let padded = Tensor::from_slice(&padded, &sizes, Device::Cpu).unwrap();
    report.tensor(golden, &padded, &format!("{key}.sampled"));

    // A request's logprobs are those of its own tokens.
    if let Some(lp) = &out.logprobs {
        let columns = usize::try_from(lp.token_ids.sizes().unwrap()[1]).unwrap();
        let ids = lp.token_ids.to_vec::<i64>().unwrap();
        for (r, tokens) in tokens.iter().enumerate() {
            let rows = lp.rows_of(r, tokens.len()).unwrap();
            let scored: Vec<i64> = rows.map(|row| ids[row * columns]).collect();
            report.check(scored == *tokens, || {
                format!("{key}: request {r} got {tokens:?}, its logprobs are of {scored:?}")
            });
        }
    }

    // The logits the drafts were verified on, row by row.
    let dtype = match step["processed_dtype"].as_str().unwrap() {
        "float16" => DType::F16,
        "float32" => DType::F32,
        other => panic!("processed logits of type {other}"),
    };
    let actual = out.processed_logits.dtype().unwrap();
    report.check(actual == dtype, || {
        format!("{key}: processed logits {actual:?}, reference {dtype:?}")
    });
    let bytes = (ops::contiguous(&out.processed_logits).unwrap())
        .to_bytes()
        .unwrap();
    let hashes = step["processed"].as_array().unwrap();
    for (row, (bytes, hash)) in bytes
        .chunks_exact(bytes.len() / hashes.len())
        .zip(hashes)
        .enumerate()
    {
        let own: String = (Sha256::digest(bytes).iter())
            .map(|b| format!("{b:02x}"))
            .collect();
        report.check(hash.as_str() == Some(own.as_str()), || {
            format!("{key}: processed logits of row {row} differ")
        });
    }
    let may_mask = step["may_mask"].as_bool().unwrap();
    report.check(out.may_mask == may_mask, || {
        format!("{key}: reference skips masked blocks: {may_mask}")
    });
}

fn run_case(rt: &Runtime, golden: &Golden, case: &Json, report: &mut Report) {
    let device = rt.device();
    let label = case["label"].as_str().unwrap();
    let mut sampler = Sampler::new(&golden.sampler_config(), device).unwrap();
    let mut slots = Vec::new();
    for request in case["requests"].as_array().unwrap() {
        let slot = usize::try_from(request["slot"].as_u64().unwrap()).unwrap();
        let prompt = common::ids(&request["prompt"]);
        let params = common::sampling_params_of(request, &golden.index);
        sampler
            .add_request(slot, &params, prompt.len(), &prompt, 0)
            .unwrap();
        // The reference's numpy draw for unseeded requests (or the request's
        // own seed).
        sampler.states.seeds.host[slot] = request["seed"].as_i64().unwrap();
        slots.push(slot);
    }
    sampler.apply_staged_writes(rt).unwrap();
    let ids32 = |v: &Json| {
        let v = ints32(v);
        Tensor::from_slice(&v, &[v.len() as i64], device).unwrap()
    };
    let ids64 = |v: &[i64]| Tensor::from_slice(v, &[v.len() as i64], device).unwrap();
    let idx: Vec<i64> = slots.iter().map(|&s| s as i64).collect();
    for (number, step) in case["steps"].as_array().unwrap().iter().enumerate() {
        let logits = golden.logits(step, device);
        let raw = logits.to_bytes().unwrap();
        let cu_num_logits = ints32(&step["cu_num_logits"]);
        let batch = InputBatch {
            slots: slots.clone(),
            idx_mapping: ids64(&idx),
            input_ids: ids32(&step["input_ids"]),
            positions: ids64(&common::ids(&step["positions"])),
            // Of the tokens the test only reads those of the logits rows.
            query_start_loc: ids32(&step["cu_num_logits"]),
            logits_indices: ids64(&common::ids(&step["logits_indices"])),
            num_drafts: logits.sizes().unwrap()[0] - slots.len() as i64,
            cu_num_logits,
            cu_num_logits_gpu: ids32(&step["cu_num_logits"]),
            seq_lens: ids32(&step["seq_lens"]),
        };
        let key = format!("{label}.{number}");
        let out = match sampler.verify(rt, &logits, &batch, &[]) {
            Ok(out) => out,
            Err(e) => {
                // A missing kernel variant, for one. The case ends here.
                report.problems.push(format!("{key}: {e}"));
                return;
            }
        };
        assert_eq!(logits.to_bytes().unwrap(), raw, "{key}: raw logits changed");
        compare_step(golden, &key, step, &out, report);
        let step = StepResult {
            idx_mapping: &batch.idx_mapping,
            query_start_loc: &batch.query_start_loc,
            sampled: &out.sampled,
            num_sampled: &out.num_sampled,
            num_rejected: &out.num_rejected,
        };
        sampler.post_update(rt, &step).unwrap();
    }
}

#[test]
fn drafts_are_verified_as_by_the_reference() {
    load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES)).unwrap();
    cuda::set_device(0).unwrap();
    let golden = Golden::open();
    let cases = golden.index["cases"].as_array().unwrap();
    let mut compared = BTreeSet::new();
    let mut problems = Vec::new();
    for (route, max_requests) in ROUTES {
        let rt = Runtime::new(0, &common::kernels(route).join("triton")).unwrap();
        let mut report = Report::default();
        let mut count = 0;
        for case in cases {
            if case["requests"].as_array().unwrap().len() <= max_requests {
                run_case(&rt, &golden, case, &mut report);
                count += 1;
            }
        }
        eprintln!(
            "{route}: {count} cases, {} reference tensors",
            report.compared.len()
        );
        compared.append(&mut report.compared);
        problems.extend((report.problems.iter()).map(|p| format!("{route}: {p}")));
    }
    assert!(
        problems.is_empty(),
        "{} problems:\n{}",
        problems.len(),
        problems[..problems.len().min(40)].join("\n")
    );
    // Everything the reference recorded was compared.
    let unchecked: Vec<&String> = (golden.file.tensors().keys())
        .filter(|k| *k != "bank" && !compared.contains(*k))
        .collect();
    assert!(unchecked.is_empty(), "not compared: {unchecked:?}");
}
