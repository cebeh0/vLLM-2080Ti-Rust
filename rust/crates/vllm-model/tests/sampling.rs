// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The sampler against the reference's own sampler on the golden data of
//! `rust/parity/sampling_golden.py` (run `p3-golden` under
//! `RUSTPORT_PARITY_DIR`): per case and step, the logits after processing,
//! the logits the token was drawn from, the token, the logprobs and the
//! FlashInfer generator offset must equal the reference's bit for bit. The
//! port draws unseeded requests' Gumbel seeds differently, so each case
//! takes the reference's seed, and FlashInfer steps start from the
//! reference's generator state (`docs/rust-port/FINDINGS-PHASE3.md`,
//! decision 1). Also the chunked prompt logprobs and the next prompt
//! tokens of a prefill. A second test holds the prompt logprobs gathered in
//! pieces against whole chunks of logits with many ties.

mod common;

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde_json::Value as Json;
use vllm_loader::SafetensorsFile;
use vllm_model::input_batch::StepResult;
use vllm_model::ops;
use vllm_model::sampler::flashinfer::PhiloxGenerator;
use vllm_model::sampler::logprob::{
    compute_prompt_logprobs_with_chunking, compute_topk_scores, prompt_logprobs_token_ids,
};
use vllm_model::sampler::requests::RequestTokens;
use vllm_model::sampler::{ReasoningMarkers, Sampler, SamplerConfig, StepRows};
use vllm_model::Runtime;
use vllm_sys::library::{load_reference_libraries, DEFAULT_SITE_PACKAGES};
use vllm_sys::{cuda, Arg, Device, Tensor};

fn golden_dir() -> PathBuf {
    let parity = std::env::var("RUSTPORT_PARITY_DIR")
        .expect("RUSTPORT_PARITY_DIR (run through scripts/cargo-in-reference.sh)");
    Path::new(&parity).join("p3-golden")
}

/// The golden tensors compared so far, so the test can show that it
/// checked every output the reference recorded.
static COMPARED: Mutex<BTreeSet<String>> = Mutex::new(BTreeSet::new());

fn compare(
    problems: &mut Vec<String>,
    what: &str,
    actual: &Tensor,
    file: &SafetensorsFile,
    key: &str,
) {
    COMPARED.lock().unwrap().insert(key.to_owned());
    if let Some(problem) = common::compare_with_dump(what, actual, file, key) {
        problems.push(problem);
    }
}

fn generator(v: &Json) -> PhiloxGenerator {
    PhiloxGenerator {
        seed: v[0].as_i64().unwrap(),
        offset: v[1].as_i64().unwrap(),
    }
}

fn run_case(
    rt: &Runtime,
    device: Device,
    golden: &Json,
    file: &SafetensorsFile,
    case: &Json,
    problems: &mut Vec<String>,
) {
    let label = case["label"].as_str().unwrap();
    let thinking = common::ids(&golden["thinking"]);
    let config = SamplerConfig {
        max_num_reqs: golden["max_num_reqs"].as_u64().unwrap() as usize,
        max_model_len: golden["max_model_len"].as_u64().unwrap() as usize,
        vocab_size: golden["vocab_size"].as_i64().unwrap(),
        engine_seed: 0,
        use_flashinfer: case["use_flashinfer"].as_bool().unwrap(),
        reasoning: Some(ReasoningMarkers {
            start: vec![thinking[0]],
            end: vec![thinking[1]],
            natural_end: vec![thinking[1]],
        }),
        num_spec_tokens: 0,
    };
    let params = common::sampling_params_of(case, golden);
    let slot = case["slot"].as_u64().unwrap() as usize;
    let prompt = common::ids(&case["prompt"]);
    let mut sampler = Sampler::new(&config, device).unwrap();
    sampler
        .add_request(slot, &params, prompt.len(), &prompt, 0)
        .unwrap();
    // The reference's numpy draw for unseeded requests (or the request's
    // own seed).
    sampler.states.seeds.host[slot] = case["seed"].as_i64().unwrap();
    sampler.apply_staged_writes(rt).unwrap();
    for (step, record) in case["steps"].as_array().unwrap().iter().enumerate() {
        let key = format!("{label}.{step}");
        let what = |stage: &str| format!("{label} step {step} {stage}");
        let logits = common::dump_tensor(file, &format!("{key}.logits"), device);
        let rows = StepRows::new(
            vec![slot],
            &[record["pos"].as_i64().unwrap()],
            &[record["input_id"].as_i64().unwrap()],
            device,
        )
        .unwrap();
        if let Some(g) = sampler.flashinfer_generator() {
            *g = generator(&record["generator_before"]);
        }
        // The stages before top-k/top-p on their own (the thinking-budget
        // cache scan finds nothing new when sample() repeats it).
        let processed = sampler.apply_sampling_params(rt, &logits, &rows).unwrap();
        compare(
            problems,
            &what("processed"),
            &processed,
            file,
            &format!("{key}.processed"),
        );
        let out = sampler.sample(rt, &logits, &rows, &[]).unwrap();
        compare(
            problems,
            &what("drawn from"),
            &out.processed_logits,
            file,
            &format!("{key}.drawn_from"),
        );
        compare(
            problems,
            &what("sampled"),
            &out.sampled,
            file,
            &format!("{key}.sampled"),
        );
        let has_logprobs = file.info(&format!("{key}.lp")).is_ok();
        match (&out.logprobs, has_logprobs) {
            (Some(lp), true) => {
                compare(
                    problems,
                    &what("logprob token ids"),
                    &lp.token_ids,
                    file,
                    &format!("{key}.lp_token_ids"),
                );
                compare(
                    problems,
                    &what("logprobs"),
                    &lp.logprobs,
                    file,
                    &format!("{key}.lp"),
                );
                compare(
                    problems,
                    &what("ranks"),
                    &lp.ranks,
                    file,
                    &format!("{key}.lp_ranks"),
                );
            }
            (None, false) => {}
            (port, _) => problems.push(format!(
                "{}: port logprobs {}, reference {has_logprobs}",
                what("logprobs"),
                port.is_some()
            )),
        }
        if let Some(g) = sampler.flashinfer_generator() {
            let expected = generator(&record["generator_after"]);
            if *g != expected {
                problems.push(format!(
                    "{}: {g:?}, reference {expected:?}",
                    what("generator")
                ));
            }
        }
        let one = Tensor::from_slice(&[1i32], &[1], device).unwrap();
        let none = Tensor::from_slice(&[0i32], &[1], device).unwrap();
        let step = StepResult {
            idx_mapping: &rows.idx_mapping,
            query_start_loc: &Tensor::from_slice(&[0i32, 1], &[2], device).unwrap(),
            sampled: &ops::view(&out.sampled, &[-1, 1]).unwrap(),
            num_sampled: &one,
            num_rejected: &none,
        };
        sampler.post_update(rt, &step).unwrap();
    }
}

fn prompt_logprobs(
    rt: &Runtime,
    device: Device,
    golden: &Json,
    file: &SafetensorsFile,
    problems: &mut Vec<String>,
) {
    let hidden = common::dump_tensor(file, "prompt.hidden", device);
    let base = common::dump_tensor(file, "prompt.base", device);
    let targets = common::dump_tensor(file, "prompt.targets", device);
    let mut local_fn =
        |h: &Tensor| ops::call_tensor("aten::mul", "Tensor", &[Arg::Tensor(h), Arg::Tensor(&base)]);
    let mut gather_fn = |rows: &Tensor| rows.shallow_clone();
    let (token_ids, logprobs, ranks) = compute_prompt_logprobs_with_chunking(
        rt,
        &targets,
        &hidden,
        &mut local_fn,
        &mut gather_fn,
        20,
    )
    .unwrap();
    compare(
        problems,
        "prompt logprob token ids",
        &token_ids,
        file,
        "prompt.token_ids",
    );
    compare(
        problems,
        "prompt logprobs",
        &logprobs,
        file,
        "prompt.logprobs",
    );
    compare(problems, "prompt ranks", &ranks, file, "prompt.ranks");

    let p = &golden["prompt_logprobs"];
    let slot = p["slot"].as_u64().unwrap() as usize;
    let prompt = common::ids(&p["prompt"]);
    let slots = golden["max_num_reqs"].as_u64().unwrap() as usize;
    let mut requests = RequestTokens::new(
        slots,
        golden["max_model_len"].as_u64().unwrap() as usize,
        0,
        device,
    )
    .unwrap();
    let computed = p["num_computed_tokens"].as_u64().unwrap() as usize;
    requests
        .add_request(slot, prompt.len(), &prompt, computed)
        .unwrap();
    requests.apply_staged_writes().unwrap();
    let num_tokens = p["num_tokens"].as_i64().unwrap();
    let query_start_loc = Tensor::from_slice(&[0i32, num_tokens as i32], &[2], device).unwrap();
    let idx_mapping = Tensor::from_slice(&[slot as i64], &[1], device).unwrap();
    let next = prompt_logprobs_token_ids(rt, num_tokens, &query_start_loc, &idx_mapping, &requests)
        .unwrap();
    compare(
        problems,
        "next prompt tokens",
        &next,
        file,
        "prompt.next_ids",
    );
}

/// Prompt logprobs gathered in pieces equal those of the reference's whole
/// blocks of up to 1024 rows, also where `torch.topk` has to order equal
/// logits and the last piece has only a few rows.
#[test]
fn prompt_logprobs_in_pieces_keep_the_order_of_ties() {
    load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES)).unwrap();
    let file = SafetensorsFile::open(&golden_dir().join("golden.safetensors")).unwrap();
    cuda::set_device(0).unwrap();
    let device = Device::Cuda(0);
    let rt = Runtime::new(0, &common::triton_aot_dir()).unwrap();
    let hidden = common::dump_tensor(&file, "prompt.hidden", device);
    let targets = common::dump_tensor(&file, "prompt.targets", device);
    // Whole numbers: a row's logits take a few dozen values.
    let base = common::dump_tensor(&file, "prompt.base", device);
    let base = ops::call_tensor("aten::round", "", &[Arg::Tensor(&base)]).unwrap();
    let logits_of =
        |h: &Tensor| ops::call_tensor("aten::mul", "Tensor", &[Arg::Tensor(h), Arg::Tensor(&base)]);
    let mut problems = Vec::new();
    for rows in [1, 10, 11, 128, 129, 135, 138, 139, 260, 1024, 1029, 1100] {
        let hidden = ops::slice(&hidden, 0, Some(0), Some(rows)).unwrap();
        let targets = ops::slice(&targets, 0, Some(0), Some(rows)).unwrap();
        let (token_ids, logprobs, ranks) = compute_prompt_logprobs_with_chunking(
            &rt,
            &targets,
            &hidden,
            &mut |h| logits_of(h),
            &mut |rows| rows.shallow_clone(),
            20,
        )
        .unwrap();
        let mut whole = (Vec::new(), Vec::new(), Vec::new());
        for start in (0..rows).step_by(1024) {
            let end = (start + 1024).min(rows);
            let part = |t: &Tensor| ops::slice(t, 0, Some(start), Some(end)).unwrap();
            let logits = logits_of(&part(&hidden)).unwrap();
            let scores = compute_topk_scores(&rt, &logits, 20, &part(&targets), None).unwrap();
            whole.0.extend(scores.token_ids.to_vec::<i64>().unwrap());
            whole.1.extend(scores.logprobs.to_vec::<f32>().unwrap());
            whole.2.extend(scores.ranks.to_vec::<i64>().unwrap());
        }
        let ids = token_ids.to_vec::<i32>().unwrap();
        let differ = (ids.iter().zip(&whole.0))
            .filter(|(&port, &whole)| i64::from(port) != whole)
            .count();
        if ids.len() != whole.0.len() || differ > 0 {
            problems.push(format!("{rows} rows: {differ} of {} token ids", ids.len()));
        }
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        if bits(&logprobs.to_vec::<f32>().unwrap()) != bits(&whole.1) {
            problems.push(format!("{rows} rows: logprobs"));
        }
        if ranks.to_vec::<i64>().unwrap() != whole.2 {
            problems.push(format!("{rows} rows: ranks"));
        }
    }
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}

#[test]
fn sampler_stages_match_the_reference_sampler() {
    load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES)).unwrap();
    let dir = golden_dir();
    let golden: Json =
        serde_json::from_str(&std::fs::read_to_string(dir.join("cases.json")).unwrap()).unwrap();
    let file = SafetensorsFile::open(&dir.join("golden.safetensors")).unwrap();
    cuda::set_device(0).unwrap();
    let device = Device::Cuda(0);
    let rt = Runtime::new(0, &common::triton_aot_dir()).unwrap();
    let mut problems = Vec::new();
    let cases = golden["cases"].as_array().unwrap();
    for case in cases {
        run_case(&rt, device, &golden, &file, case, &mut problems);
    }
    prompt_logprobs(&rt, device, &golden, &file, &mut problems);
    // Everything but the inputs was compared.
    let inputs = [".logits", "prompt.hidden", "prompt.base", "prompt.targets"];
    let compared = COMPARED.lock().unwrap();
    let unchecked: Vec<&String> = file
        .tensors()
        .keys()
        .filter(|k| !inputs.iter().any(|i| k.ends_with(i)) && !compared.contains(*k))
        .collect();
    assert!(unchecked.is_empty(), "not compared: {unchecked:?}");
    eprintln!("{} reference tensors compared", compared.len());
    assert!(
        problems.is_empty(),
        "{} problems in {} cases:\n{}",
        problems.len(),
        cases.len(),
        problems.join("\n")
    );
}
