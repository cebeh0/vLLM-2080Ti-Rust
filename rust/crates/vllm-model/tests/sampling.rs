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
//! reference's generator state (`docs/rust-port/BEFUND-PHASE3.md`,
//! decision 1). Also the chunked prompt logprobs and the next prompt
//! tokens of a prefill.

mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde_json::Value as Json;
use vllm_loader::SafetensorsFile;
use vllm_model::ops;
use vllm_model::sampler::flashinfer::PhiloxGenerator;
use vllm_model::sampler::logprob::{
    compute_prompt_logprobs_with_chunking, prompt_logprobs_token_ids,
};
use vllm_model::sampler::requests::RequestTokens;
use vllm_model::sampler::{ReasoningMarkers, Sampler, SamplerConfig, SamplingParams, StepRows};
use vllm_model::Runtime;
use vllm_sys::library::{load_reference_libraries, DEFAULT_SITE_PACKAGES};
use vllm_sys::{cuda, Arg, Device, Tensor};

fn golden_dir() -> PathBuf {
    let parity = std::env::var("RUSTPORT_PARITY_DIR")
        .expect("RUSTPORT_PARITY_DIR (run through scripts/cargo-in-reference.sh)");
    Path::new(&parity).join("p3-golden")
}

fn ids(v: &Json) -> Vec<i64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|t| t.as_i64().unwrap())
        .collect()
}

/// The case's `SamplingParams`, as the golden script built them.
fn params_of(case: &Json, golden: &Json) -> SamplingParams {
    let mut p = SamplingParams::default();
    for (key, value) in case["params"].as_object().unwrap() {
        let f = || value.as_f64().unwrap();
        let i = || value.as_i64().unwrap();
        match key.as_str() {
            "temperature" => p.temperature = f(),
            "top_k" => p.top_k = i(),
            "top_p" => p.top_p = f(),
            "min_p" => p.min_p = f(),
            "presence_penalty" => p.presence_penalty = f(),
            "frequency_penalty" => p.frequency_penalty = f(),
            "repetition_penalty" => p.repetition_penalty = f(),
            "seed" => p.seed = Some(i()),
            "logprobs" => p.logprobs = Some(i()),
            "min_tokens" => p.min_tokens = i(),
            "thinking_token_budget" => p.thinking_token_budget = Some(i()),
            "allowed_token_ids" => p.allowed_token_ids = Some(ids(value)),
            "logprob_token_ids" => p.logprob_token_ids = Some(ids(value)),
            "bad_words" => {
                p.bad_words = value
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|w| w.as_str().unwrap().to_owned())
                    .collect();
            }
            "logit_bias" => {
                p.logit_bias = value
                    .as_object()
                    .unwrap()
                    .iter()
                    .map(|(t, b)| (t.parse().unwrap(), b.as_f64().unwrap()))
                    .collect();
            }
            other => panic!("unknown sampling parameter {other}"),
        }
    }
    p.max_tokens = Some(case["max_tokens"].as_i64().unwrap());
    let mut p = p.finalize().unwrap();
    p.update_from_generation_config(&golden["generation_config"], golden["eos"].as_i64())
        .unwrap();
    let words: BTreeMap<String, Vec<i64>> = golden["bad_word_tokens"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(text, t)| (text.clone(), ids(t)))
        .collect();
    let vocab = golden["vocab_size"].as_i64().unwrap();
    p.update_from_tokenizer(|text| Ok(words[text].clone()), vocab - 1)
        .unwrap();
    let expected: Vec<Vec<i64>> = case["bad_words_token_ids"]
        .as_array()
        .map(|w| w.iter().map(ids).collect())
        .unwrap_or_default();
    assert_eq!(p.bad_words_token_ids(), expected, "bad words token ids");
    p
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
    let thinking = ids(&golden["thinking"]);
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
    };
    let params = params_of(case, golden);
    let slot = case["slot"].as_u64().unwrap() as usize;
    let prompt = ids(&case["prompt"]);
    let mut sampler = Sampler::new(&config, device).unwrap();
    sampler
        .add_request(slot, &params, prompt.len(), &prompt)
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
        let out = sampler.sample(rt, &logits, &rows).unwrap();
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
        let token = out.sampled.to_vec::<i64>().unwrap()[0];
        sampler.commit(slot, token).unwrap();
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
    let mut logits_fn =
        |h: &Tensor| ops::call_tensor("aten::mul", "Tensor", &[Arg::Tensor(h), Arg::Tensor(&base)]);
    let (token_ids, logprobs, ranks) =
        compute_prompt_logprobs_with_chunking(rt, &targets, &hidden, &mut logits_fn, 20).unwrap();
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
    let prompt = ids(&p["prompt"]);
    let slots = golden["max_num_reqs"].as_u64().unwrap() as usize;
    let mut requests = RequestTokens::new(
        slots,
        golden["max_model_len"].as_u64().unwrap() as usize,
        device,
    )
    .unwrap();
    requests.add_request(slot, prompt.len(), &prompt).unwrap();
    requests.apply_staged_writes().unwrap();
    let num_tokens = p["num_tokens"].as_i64().unwrap();
    let mut computed = vec![0i32; slots];
    computed[slot] = p["num_computed_tokens"].as_i64().unwrap() as i32;
    let num_computed = Tensor::from_slice(&computed, &[slots as i64], device).unwrap();
    let query_start_loc = Tensor::from_slice(&[0i32, num_tokens as i32], &[2], device).unwrap();
    let idx_mapping = Tensor::from_slice(&[slot as i64], &[1], device).unwrap();
    let next = prompt_logprobs_token_ids(
        rt,
        num_tokens,
        &query_start_loc,
        &idx_mapping,
        &num_computed,
        &requests,
    )
    .unwrap();
    compare(
        problems,
        "next prompt tokens",
        &next,
        file,
        "prompt.next_ids",
    );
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
