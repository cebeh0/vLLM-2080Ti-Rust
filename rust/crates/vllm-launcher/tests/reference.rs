// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Replays the launches of `kernels-aot/golden/launcher.sh` (runs
//! `p7-launcher` of Qwen4, `p8-launcher` of Muse Glimmer, `p10-launcher` of
//! Qwen4's profiles with NVFP4 KV for 2 x 22 GB and `p10-launcher-museint4` of
//! Muse Glimmer with INT4 weights): what the reference's launcher makes of the
//! same options, environment, profile and cards.
//!
//! The reference's command line is translated into the port's. Where that
//! works, both have to agree; where it does not, the port has to refuse the
//! launch. [`STRICTER`] and the lists after it have the launches the port
//! refuses all the same.
//!
//! Needs `RUSTPORT_GOLDEN_DIR` and the checkpoints
//! (`scripts/cargo-in-reference.sh` mounts them where the goldens saw them).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use serde_json::{json, Value};
use vllm_launcher::checkpoint::Family;
use vllm_launcher::keys::{Rule, KEYS};
use vllm_launcher::profile::{resolve, today};
use vllm_launcher::routes::{of, Release, Route, ROUTES};
use vllm_launcher::settings::{home, profile_dirs, NEW_KERNELS};
use vllm_launcher::{scales, table, Cards, Options, Settings};
use vllm_server::args::ServerArgs;

/// Launches the reference starts and the port refuses, although their
/// command line would translate: by the start of the case's name, with a
/// part of the port's message.
const STRICTER: &[(&str, &str)] = &[
    // No effect in the reference; the port says so instead of dropping it.
    ("set/*/REASONING_MODE/on", "REASONING_MODE=on"),
    ("export/REASONING_MODE/on", "REASONING_MODE=on"),
    (
        "set/*/VLLM_LOGGING_LEVEL/",
        "VLLM_LOGGING_LEVEL: the launcher has no such setting",
    ),
    (
        "unset/VLLM_LOGGING_LEVEL",
        "VLLM_LOGGING_LEVEL: the launcher has no such setting",
    ),
    // The reference overwrites these two if they come from the environment.
    ("export/LANGUAGE_MODEL_ONLY/1", "LANGUAGE_MODEL_ONLY=1"),
    ("export/MTP_K/3", "MTP_K=3"),
    (
        "set/*/CUDA_DEVICE_ORDER/",
        "CUDA_DEVICE_ORDER=FASTEST_FIRST",
    ),
    (
        "export/CUDA_DEVICE_ORDER/",
        "CUDA_DEVICE_ORDER=FASTEST_FIRST",
    ),
    // Values no server starts with, or that mean something else than they say.
    ("set/*/PORT/", "PORT="),
    ("export/PORT/", "PORT="),
    ("set/*/SERVICE_SCOPE/wan", "SERVICE_SCOPE=wan"),
    ("export/SERVICE_SCOPE/wan", "SERVICE_SCOPE=wan"),
    ("set/*/GPU_UTIL/1.5", "GPU_UTIL=1.5"),
    ("set/*/GPU_UTIL/high", "GPU_UTIL=high"),
    ("export/GPU_UTIL/1.5", "GPU_UTIL=1.5"),
    ("export/GPU_UTIL/high", "GPU_UTIL=high"),
    ("set/*/SPECULATIVE_TOKENS/", "SPECULATIVE_TOKENS="),
    ("export/SPECULATIVE_TOKENS/", "SPECULATIVE_TOKENS="),
    ("set/*/SKIP_MM_PROFILING/true", "SKIP_MM_PROFILING=true"),
    ("export/SKIP_MM_PROFILING/true", "SKIP_MM_PROFILING=true"),
];

/// Those of Qwen4 only.
const STRICTER_QWEN4: &[(&str, &str)] = &[
    // No effect in the reference; the port says so instead of dropping it.
    ("set/*/KV_CACHE_MIB/4096", "KV_CACHE_MIB=4096"),
    ("export/KV_CACHE_MIB/4096", "KV_CACHE_MIB=4096"),
    ("option/REASONING_MODE", "REASONING_MODE=on"),
    ("option/KV_CACHE_MIB", "KV_CACHE_MIB=4096"),
    (
        "line/set-unknown",
        "NO_SUCH_KEY: the launcher has no such setting",
    ),
    (
        "unset-export/VLLM_LOGGING_LEVEL",
        "VLLM_LOGGING_LEVEL: the launcher has no such setting",
    ),
    // The reference overwrites these two if they come from the environment.
    (
        "option/CUDA_DEVICE_ORDER",
        "CUDA_DEVICE_ORDER=FASTEST_FIRST",
    ),
    ("set/1x/MODEL_VARIANT/", "MODEL_VARIANT"),
    ("set/4x/MODEL_VARIANT/", "MODEL_VARIANT"),
    ("export/MODEL_VARIANT/", "MODEL_VARIANT"),
    // Values no server starts with, or that mean something else than they say.
    (
        "set/*/API_ALLOWED_ORIGINS/nonsense",
        "API_ALLOWED_ORIGINS=nonsense",
    ),
    (
        "export/API_ALLOWED_ORIGINS/nonsense",
        "API_ALLOWED_ORIGINS=nonsense",
    ),
    (
        "both/images-limit-json",
        "MM_IMAGE_LIMIT=3: MM_LIMIT_JSON is given, too",
    ),
    // The configuration the routes have anyway.
    ("set/*/ADDITIONAL_CONFIG_JSON/", "ADDITIONAL_CONFIG_JSON={"),
    ("export/ADDITIONAL_CONFIG_JSON/", "ADDITIONAL_CONFIG_JSON={"),
    // Checkpoints the server fails with later.
    ("model/", "MODEL_DIR="),
    ("draft/", "SPECULATIVE_MODEL="),
];

/// Those of Muse Glimmer only.
const STRICTER_MUSE: &[(&str, &str)] = &[
    // The profile's name of the draft model is one to download.
    (
        "nodraft/missing",
        "SPECULATIVE_MODEL=meta-models/Muse-Glimmer-1.5-30B-",
    ),
    // Cards the port has no kernels for or has not been run on.
    ("cards/2ti-nop2p", "no direct access"),
    ("cards/3090+2ti", "compute capability 8.6"),
    // No effect in the reference.
    ("set/*/PLE_PLACEMENT/", "PLE_PLACEMENT="),
    ("export/PLE_PLACEMENT/", "PLE_PLACEMENT="),
    (
        "set/*/VLLM_SM75_PREFER_HUMMING/0",
        "VLLM_SM75_PREFER_HUMMING=0",
    ),
    (
        "export/VLLM_SM75_PREFER_HUMMING/0",
        "VLLM_SM75_PREFER_HUMMING=0",
    ),
    (
        "set/*/VLLM_SPARSE_INDEXER_MAX_LOGITS_MB/",
        "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=64",
    ),
    (
        "export/VLLM_SPARSE_INDEXER_MAX_LOGITS_MB/",
        "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=64",
    ),
    // A checkpoint of Qwen4 the server would start with.
    ("model/qwen4", "a checkpoint of qwen4_moe"),
];

/// Those of Muse Glimmer with INT4 weights, besides [`STRICTER_MUSE`].
const STRICTER_MUSE_INT4: &[(&str, &str)] = &[
    // No effect in the reference, which goes by QUANTIZATION here.
    ("set/*/MODEL_VARIANT/", "MODEL_VARIANT"),
    ("export/MODEL_VARIANT/", "MODEL_VARIANT"),
    // The server fails later with the models of the profile for NVFP4 weights.
    ("model/other-format", "SPECULATIVE_MODEL="),
    ("draft/other-format", "SPECULATIVE_MODEL="),
];

/// Those of the profiles with NVFP4 KV for 2 x 22 GB only.
const STRICTER_NVFP4_KV: &[(&str, &str)] = &[
    // No effect in the reference.
    ("set/*/KV_CACHE_MIB/4096", "KV_CACHE_MIB=4096"),
    ("export/KV_CACHE_MIB/4096", "KV_CACHE_MIB=4096"),
    ("set/*/MODEL_VARIANT/", "MODEL_VARIANT"),
    ("export/MODEL_VARIANT/", "MODEL_VARIANT"),
    // The configuration the routes have anyway.
    ("set/*/ADDITIONAL_CONFIG_JSON/", "ADDITIONAL_CONFIG_JSON={"),
    ("export/ADDITIONAL_CONFIG_JSON/", "ADDITIONAL_CONFIG_JSON={"),
    // The reference overwrites these.
    ("set/*/MM_PROCESSOR_KWARGS/", "MM_PROCESSOR_KWARGS="),
    ("export/MM_PROCESSOR_KWARGS/", "MM_PROCESSOR_KWARGS="),
    ("set/*/SKIP_MM_PROFILING/", "SKIP_MM_PROFILING="),
    ("export/SKIP_MM_PROFILING/", "SKIP_MM_PROFILING="),
    // A checkpoint the server fails with later.
    ("model/int4", "MODEL_DIR="),
];

/// Launches the port runs in another way than the reference, which drops the
/// tuning of `fast` over the blanks and commas in `GPU_DEVICES`.
const TUNED_ALL_THE_SAME: &[&str] = &["gpus/0, 1", "gpus/0,1,", "gpus-only/0, 1", "gpus-only/0,1,"];

/// Launches the reference runs without the kernels of the route, because it
/// does not look into the checkpoint for the format.
const ON_THE_ROUTE_ALL_THE_SAME: &[&str] = &[
    "set/*/QUANTIZATION/empty",
    "export/QUANTIZATION/empty",
    "unset/QUANTIZATION",
    "set/*/MODEL_VARIANT/empty",
    "export/MODEL_VARIANT/empty",
    "unset/MODEL_VARIANT",
];

/// What v0.3.5-post8 would start without prefix caching is a profile of v0.3.8
/// (`nvfp4kv1x`), which the port runs as that release does.
const A_PROFILE_OF_V0_3_8: &[&str] =
    &["set/1x/KV_CACHE_DTYPE/nvfp4", "export/KV_CACHE_DTYPE/nvfp4"];

/// The other way round: with FP8 KV these are profiles the port runs as
/// v0.3.5-post8 does.
const PROFILES_OF_V0_3_5_POST8: &[&str] =
    &["set/*/KV_CACHE_DTYPE/fp8", "export/KV_CACHE_DTYPE/fp8"];

/// Those of v0.3.10's launcher, for Qwen4 and for Muse Glimmer.
const STRICTER_V0310: &[(&str, &str)] = &[
    // No effect in the reference; the port says so instead of dropping it.
    ("set/*/KV_CACHE_MIB/4096", "KV_CACHE_MIB=4096"),
    ("export/KV_CACHE_MIB/4096", "KV_CACHE_MIB=4096"),
    // The reference starts this checkpoint with the kernels of another format.
    ("set/*/MODEL_VARIANT/w4a16", "MODEL_VARIANT=w4a16"),
    ("export/MODEL_VARIANT/w4a16", "MODEL_VARIANT=w4a16"),
    // The reference warns and goes on without it.
    ("set/*/ENFORCE_EAGER/1", "ENFORCE_EAGER=1"),
    ("export/ENFORCE_EAGER/1", "ENFORCE_EAGER=1"),
    // The reference takes these from options only.
    (
        "export/PER_REQUEST_SPEC_DECODE_METRICS/full",
        "PER_REQUEST_SPEC_DECODE_METRICS=full",
    ),
    (
        "export/SPECULATIVE_ATTENTION_BACKEND/",
        "SPECULATIVE_ATTENTION_BACKEND=",
    ),
    (
        "export/SPECULATIVE_KV_CACHE_DTYPE/",
        "SPECULATIVE_KV_CACHE_DTYPE=",
    ),
    // Another way to compute the recurrent layers, and one without the
    // configuration the routes have.
    ("set/*/ADDITIONAL_CONFIG_JSON/", "ADDITIONAL_CONFIG_JSON={"),
    ("export/ADDITIONAL_CONFIG_JSON/", "ADDITIONAL_CONFIG_JSON={"),
    // A kernel of v0.3.10 that is off without being told.
    (
        "set/*/QWEN4_QSA_INDEXER_DECODE_WMMA/1",
        "QWEN4_QSA_INDEXER_DECODE_WMMA=1",
    ),
    (
        "export/QWEN4_QSA_INDEXER_DECODE_WMMA/1",
        "QWEN4_QSA_INDEXER_DECODE_WMMA=1",
    ),
    // NVFP4 KV: up to v0.3.8 the reference had it for `fast` only, too.
    ("mode/kv1x/", "KV_CACHE_DTYPE=nvfp4"),
    ("mode/kv2x/", "KV_CACHE_DTYPE=nvfp4"),
    // With it the reference overwrites these.
    ("set/*/MM_PROCESSOR_KWARGS/", "MM_PROCESSOR_KWARGS="),
    ("set/*/SKIP_MM_PROFILING/0", "SKIP_MM_PROFILING=0"),
];
const STRICTER_V0310_MUSE: &[(&str, &str)] = &[
    // The profile's name of the draft model is one to download.
    (
        "nodraft/missing",
        "SPECULATIVE_MODEL=meta-models/Muse-Glimmer-1.5-30B-",
    ),
    // Cards the port has not been run on.
    ("cards/2ti-nop2p", "no direct access"),
    // No effect in the reference.
    ("set/*/PLE_PLACEMENT/", "PLE_PLACEMENT="),
    ("export/PLE_PLACEMENT/", "PLE_PLACEMENT="),
    (
        "set/*/VLLM_SM75_PREFER_HUMMING/0",
        "VLLM_SM75_PREFER_HUMMING=0",
    ),
    (
        "export/VLLM_SM75_PREFER_HUMMING/0",
        "VLLM_SM75_PREFER_HUMMING=0",
    ),
    (
        "set/*/VLLM_SPARSE_INDEXER_MAX_LOGITS_MB/",
        "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=64",
    ),
    (
        "export/VLLM_SPARSE_INDEXER_MAX_LOGITS_MB/",
        "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=64",
    ),
    (
        "set/*/ADDITIONAL_CONFIG_JSON/{}",
        "ADDITIONAL_CONFIG_JSON={}",
    ),
    (
        "export/ADDITIONAL_CONFIG_JSON/{}",
        "ADDITIONAL_CONFIG_JSON={}",
    ),
    // The reference warns and goes on without it.
    ("set/*/ENFORCE_EAGER/1", "ENFORCE_EAGER=1"),
    ("export/ENFORCE_EAGER/1", "ENFORCE_EAGER=1"),
    // The reference takes these from options only.
    (
        "export/PER_REQUEST_SPEC_DECODE_METRICS/full",
        "PER_REQUEST_SPEC_DECODE_METRICS=full",
    ),
    (
        "export/SPECULATIVE_ATTENTION_BACKEND/",
        "SPECULATIVE_ATTENTION_BACKEND=",
    ),
    (
        "export/SPECULATIVE_KV_CACHE_DTYPE/",
        "SPECULATIVE_KV_CACHE_DTYPE=",
    ),
];

/// Those with INT4 weights, besides [`STRICTER_V0310_MUSE`].
const STRICTER_V0310_MUSE_INT4: &[(&str, &str)] = &[
    // No effect in the reference, which goes by QUANTIZATION here.
    ("set/*/MODEL_VARIANT/w4a16", "MODEL_VARIANT=w4a16"),
    ("export/MODEL_VARIANT/w4a16", "MODEL_VARIANT=w4a16"),
    // The server fails later with the models of the profile for NVFP4 weights.
    ("model/other-format", "SPECULATIVE_MODEL="),
    ("draft/other-format", "SPECULATIVE_MODEL="),
];

/// Launches of v0.3.10 the port runs in its own way.
const V0310_ALL_THE_SAME: &[&str] = &[
    // The reference drops the variable and takes what the mode has.
    "export/PER_REQUEST_SPEC_DECODE_METRICS/",
];
/// Those of Muse Glimmer.
const V0310_MUSE_ALL_THE_SAME: &[&str] = &[
    "export/PER_REQUEST_SPEC_DECODE_METRICS/",
    // As up to v0.3.8; the reference has no such mode for Muse any more.
    "mode/aggressive",
    // With an empty value the reference does not ask the checkpoint.
    "set/*/MODEL_VARIANT/empty",
    "export/MODEL_VARIANT/empty",
    "unset/MODEL_VARIANT",
];

const KV_SCALES: &str = "VLLM_SM75_KV_SCALE_FILE";

/// The golden runs of the launches.
const QWEN4_RUN: &str = "p7-launcher";
const MUSE_RUN: &str = "p8-launcher";
const MUSE_INT4_RUN: &str = "p10-launcher-museint4";
const NVFP4_KV_RUN: &str = "p10-launcher";
/// Those of v0.3.10's launcher.
const V0310_RUN: &str = "p11-launcher";
const V0310_MUSE_RUN: &str = "p11-launcher-muse";
const V0310_MUSE_INT4_RUN: &str = "p11-launcher-museint4";

fn golden(run: &str) -> PathBuf {
    let base = std::env::var_os("RUSTPORT_GOLDEN_DIR");
    let base = base.expect("RUSTPORT_GOLDEN_DIR (run through scripts/cargo-in-reference.sh)");
    PathBuf::from(base).join(run).join("out")
}

/// The recordings have the profiles under the names of v0.3.5-post8.
fn repository() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn text(value: &Value) -> &str {
    value.as_str().unwrap()
}

fn texts(value: &Value) -> Vec<String> {
    let list = value.as_array().unwrap();
    list.iter().map(|v| text(v).to_owned()).collect()
}

/// The answers of nvidia-smi for a set of cards.
fn cards(set: &Value) -> Cards {
    let names = texts(&set[0]);
    let list = names.iter().enumerate().map(|(i, card)| {
        let (name, capability) = card.split_once('|').unwrap();
        format!("{i}, GPU-00000000-0000-0000-0000-00000000000{i}, {capability}, {name}\n")
    });
    let row = |i: usize| {
        let cell = |j: usize| if i == j { "X" } else { text(&set[2]) };
        let cells: Vec<&str> = (0..names.len()).map(cell).collect();
        format!("GPU{i}\t{}\n", cells.join("\t"))
    };
    let table: String = (0..names.len()).map(row).collect();
    Cards::parse(&list.collect::<String>(), &[table.clone(), table]).unwrap()
}

fn options(case: &Value) -> Result<Options, String> {
    let env = case["env"].as_object().unwrap().iter();
    let env: Vec<_> = env.map(|(k, v)| (k.clone(), text(v).to_owned())).collect();
    Options::parse(texts(&case["args"]), env)
}

fn derive(case: &Value, sets: &Value, run: &str) -> Result<Settings, Vec<String>> {
    let options = options(case).map_err(|problem| vec![problem])?;
    let is_muse = [MUSE_RUN, MUSE_INT4_RUN, V0310_MUSE_RUN, V0310_MUSE_INT4_RUN].contains(&run);
    let ram = (!is_muse).then(|| {
        let engram: Value = serde_json::from_str(&read(run, "engram.json")).unwrap();
        engram["available"].as_u64().unwrap()
    });
    Settings::derive(
        &options,
        &golden(run),
        &cards(&sets[text(&case["cards"])]),
        ram,
    )
}

/// Flags with their values.
fn flags(args: &[String]) -> BTreeMap<String, String> {
    let mut flags = BTreeMap::new();
    let mut args = args.iter().peekable();
    while let Some(flag) = args.next() {
        assert!(flag.starts_with("--"), "{flag}");
        if let Some((flag, name)) = flag.split_once("=--") {
            flags.insert(flag.to_owned(), format!("--{name}"));
            continue;
        }
        // A served name may look like a flag.
        let has_value = flag == "--served-model-name";
        let value = args.next_if(|next| has_value || !next.starts_with("--"));
        let value = value.cloned().unwrap_or_default();
        assert!(flags.insert(flag.clone(), value).is_none(), "{flag} twice");
    }
    flags
}

/// The variables of `docker create --env`.
fn environment(docker: &[String]) -> BTreeMap<String, Option<String>> {
    let given = docker.windows(2).filter(|pair| pair[0] == "--env");
    let given = given.map(|pair| match pair[1].split_once('=') {
        Some((name, value)) => (name.to_owned(), Some(value.to_owned())),
        None => (pair[1].clone(), None),
    });
    given.collect()
}

/// What the port's launcher should make of a launch of the reference's:
/// the server's flags and the names of the variables it hands on. `Err`: the
/// port has no way to run it.
type Launch = (BTreeMap<String, String>, BTreeSet<String>);

fn translate(case: &Value, tuned_all_the_same: bool, family: Family) -> Result<Launch, String> {
    let is_muse = family == Family::Muse;
    let mut flags = flags(&texts(&case["server"]));
    let int4 = flags
        .get("--quantization")
        .is_some_and(|q| q == "fractional_q4");
    let docker = texts(&case["docker"]);
    let mut env = environment(&docker);
    let mode = text(&case["settings"]["MODE"]).to_owned();
    if !["safe", "normal", "fast", "aggressive"].contains(&mode.as_str()) {
        return Err(format!("mode {mode}"));
    }
    let fast = mode == "fast";

    // What the port does without being told; a flag without a value is "".
    let mut fixed = vec![
        ("--dtype", "half"),
        ("--tensor-parallel-size", "2"),
        ("--generation-config", "auto"),
        ("--enable-chunked-prefill", ""),
        ("--no-enable-extensible-kv-cache", ""),
        ("--kv-cache-dtype", "fp8"),
    ];
    if is_muse && !int4 {
        let humming =
            r#"{"linear_backend_per_quant":{"nvfp4_w4a16":"humming","nvfp4_w4a4":"humming"}}"#;
        fixed.push(("--kernel-config", humming));
    } else if !is_muse {
        fixed.extend([
            ("--trust-remote-code", ""),
            ("--kernel-config.enable_jit_warmup=false", ""),
        ]);
    }
    match mode.as_str() {
        "safe" => fixed.push(("--enforce-eager", "")),
        _ if is_muse => {
            let graphs = r#"{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1]}"#;
            fixed.push(("--compilation-config", graphs));
        }
        "normal" => fixed.push(("--compilation-config", r#"{"cudagraph_mode":"PIECEWISE"}"#)),
        "fast" => {
            let graphs = r#"{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}"#;
            fixed.push(("--compilation-config", graphs));
            if !tuned_all_the_same {
                fixed.push(("--enable-hc-sp", ""));
            }
        }
        _ => {}
    }
    let nvfp4_kv = env.remove("VLLM_QWEN4_NVFP4_KV").is_some();
    if flags.contains_key("--no-enable-prefix-caching") {
        return Err("no prefix caching".into());
    }
    fixed.push(("--enable-prefix-caching", ""));
    if !is_muse {
        fixed.push(("--mamba-cache-mode", "align"));
    }
    let mut take = |flag: &str| flags.remove(flag);
    for (flag, wanted) in fixed {
        let value = take(flag).ok_or_else(|| format!("no {flag}"))?;
        if value != wanted {
            return Err(format!("{flag} {value}"));
        }
    }
    if take("--pipeline-parallel-size").is_some_and(|size| size != "1") {
        return Err("pipeline parallelism".into());
    }
    // The launcher of v0.3.10 writes the JSON with a space in it.
    let config = take("--additional-config").unwrap_or_default();
    let config = config.replace(' ', "");
    let own = match family {
        Family::Qwen4 => r#"{"gdn_prefill_backend":"flashqla_legacy"}"#,
        Family::Muse => "",
    };
    if config != own {
        return Err(format!("--additional-config {config}"));
    }
    let route: Vec<Option<String>> = [
        "--quantization",
        "--max-model-len",
        "--max-num-batched-tokens",
        "--max-num-seqs",
    ]
    .map(&mut take)
    .into();
    let is_it = |route_of: &&Route| {
        let own = [
            route_of.quantization.to_owned(),
            route_of.max_model_len.to_string(),
            route_of.max_batched_tokens.to_string(),
            route_of.max_num_seqs.to_string(),
        ];
        own.iter().eq(route.iter().flatten())
            && route_of.has_nvfp4_kv() == nvfp4_kv
            && route_of.family == family
    };
    let route = ROUTES.iter().find(is_it).ok_or(format!("{route:?}"))?;

    if let Some(config) = flags.get_mut("--speculative-config") {
        let mut given: Value = serde_json::from_str(config).unwrap();
        let ranks = given
            .as_object_mut()
            .unwrap()
            .shift_remove("draft_tensor_parallel_size");
        if ranks.is_some_and(|ranks| ranks != 2) {
            return Err("a draft model on one card".into());
        }
        *config = given.to_string();
        let model = given["model"].as_str().unwrap_or_default();
        let own = format!(
            r#"{{"method":"dflash","num_speculative_tokens":7,"model":"{model}","attention_backend":"TRITON_ATTN","kv_cache_dtype":"float16","draft_sample_method":"greedy"}}"#
        );
        if *config != own {
            return Err(format!("--speculative-config {config}"));
        }
    } else if mode != "safe" {
        return Err(format!("{mode} without drafts"));
    }
    if !is_muse && !flags.contains_key("--engram-config") {
        return Err("not Qwen4-35B-A3B".into());
    }

    // Every other flag the server has to know.
    const SAME: [&str; 19] = [
        "--engram-config",
        "--host",
        "--port",
        "--model",
        "--served-model-name",
        "--gpu-memory-utilization",
        "--allowed-origins",
        "--long-prefill-token-threshold",
        "--prefill-schedule-interval",
        "--reasoning-parser",
        "--default-chat-template-kwargs",
        "--tool-call-parser",
        "--enable-auto-tool-choice",
        "--limit-mm-per-prompt",
        "--mm-processor-kwargs",
        "--per-request-spec-decode-metrics",
        "--speculative-config",
        "--enable-prompt-tokens-details",
        "--disable-log-stats",
    ];
    for (flag, value) in &flags {
        let known = SAME.contains(&flag.as_str()) || flag == "--skip-mm-profiling";
        let is_parser = matches!(flag.as_str(), "--reasoning-parser" | "--tool-call-parser");
        let bad_level = flag == "--per-request-spec-decode-metrics"
            && !["summary", "detailed"].contains(&value.as_str());
        // What v0.3.8 takes for the tools of Muse if nobody says otherwise; it
        // does not know their format.
        let is_default = is_muse && value == "qwen3_xml" && !says(case, "TOOL_CALL_PARSER");
        if !known || (is_parser && value != family.parser() && !is_default) || bad_level {
            return Err(format!("{flag} {value}"));
        }
    }
    if let Some(parser) = flags.get_mut("--tool-call-parser") {
        *parser = family.parser().into();
    }
    flags.insert("--route".into(), route.name.into());
    flags.insert("--mode".into(), mode);

    // The variables docker_runtime.sh sets for route and mode.
    let mut own = match family {
        Family::Qwen4 => vec![
            ("VLLM_SM75_PREFER_HUMMING", "1"),
            ("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "32"),
            ("VLLM_KV_CACHE_LAYOUT", "BLNHC"),
        ],
        Family::Muse if int4 => vec![("VLLM_KV_CACHE_LAYOUT", "BLHNC")],
        Family::Muse => vec![
            ("SM75_MUSE_TP2", "1"),
            ("VLLM_USE_FLASHINFER_SAMPLER", "0"),
            ("VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE", "67108864"),
            ("VLLM_KV_CACHE_LAYOUT", "BLHNC"),
        ],
    };
    if nvfp4_kv {
        own.extend([
            ("VLLM_QWEN_AUDIT_COMPACT_KV", "1"),
            ("VLLM_USE_V2_MODEL_RUNNER", "1"),
            ("VLLM_USE_FLASHINFER_SAMPLER", "0"),
        ]);
    }
    if fast && !is_muse && !tuned_all_the_same {
        own.extend([
            ("VLLM_QWEN4_SM75_TUNING", "1"),
            ("VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC", "1"),
            ("VLLM_SM75_QSA_INDEXER_CUBLAS", "1"),
            ("VLLM_SM75_QSA_ATTN_CUDA", "1"),
        ]);
        if env.get("VLLM_QWEN4_SM75_GDN_WARPS") == Some(&Some("2".into())) {
            env.remove("VLLM_QWEN4_SM75_GDN_WARPS");
        }
    }
    // Without a draft model v0.3.8 leaves Muse the attention backend's layout;
    // the port has one, and the results are the same.
    let is_auto = |name: &str| {
        is_muse && name == "VLLM_KV_CACHE_LAYOUT" && !flags.contains_key("--speculative-config")
    };
    let settings = &case["settings"];
    for (name, wanted) in own {
        if is_auto(name) && !env.contains_key(name) {
            continue;
        }
        // An exported variable goes by name; the case has its value.
        let value = match env.remove(name) {
            Some(Some(value)) => value,
            Some(None) => settings[name]
                .as_str()
                .or(case["env"][name].as_str())
                .map(str::to_owned)
                .or_else(|| from_set(case, name))
                .unwrap_or_default(),
            None => return Err(format!("no {name}")),
        };
        if value != wanted {
            return Err(format!("{name}={value}"));
        }
    }
    let mut handed_on = BTreeSet::new();
    for (name, value) in env {
        let is_own = [
            "HOME",
            "XDG_CACHE_HOME",
            "PYTHONUNBUFFERED",
            "CUDA_DEVICE_ORDER",
        ];
        if name.starts_with("HF_") || name.ends_with("CACHE_DIR") || is_own.contains(&name.as_str())
        {
            continue;
        }
        match (name.as_str(), value.as_deref()) {
            ("VLLM_CACHE_ROOT" | "FLASHINFER_WORKSPACE_BASE", _) => {}
            // It is Qwen4's.
            ("VLLM_SM75_PREFER_HUMMING", _) if is_muse => {}
            // Compared with the cards.
            ("CUDA_VISIBLE_DEVICES", _) => {}
            ("NCCL_P2P_DISABLE", Some("0")) => {}
            ("NCCL_P2P_DISABLE", _) => return Err("no direct access".into()),
            // Outside fast it changes nothing for this model on two cards.
            ("VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC", Some("1")) => {}
            ("VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC", _) => return Err("no IPC".into()),
            _ => {
                handed_on.insert(name);
            }
        }
    }
    Ok((flags, handed_on))
}

/// The value a case gives a setting, empty ones aside.
fn says_what(case: &Value, name: &str) -> Option<String> {
    let value = from_set(case, name).or(case["env"][name].as_str().map(str::to_owned));
    value.filter(|value| !value.is_empty())
}

fn says(case: &Value, name: &str) -> bool {
    says_what(case, name).is_some()
}

/// The value of `--set NAME=...` or `--name ...` in a case.
fn from_set(case: &Value, name: &str) -> Option<String> {
    let args = texts(&case["args"]);
    let flag = format!("--{}", name.to_lowercase().replace('_', "-"));
    let mut values = args.iter().enumerate().filter_map(|(at, arg)| {
        let set = arg
            .strip_prefix(name)
            .and_then(|rest| rest.strip_prefix('='));
        let inline = arg
            .strip_prefix(&flag)
            .and_then(|rest| rest.strip_prefix('='));
        let next = args.get(at + 1).filter(|_| *arg == flag);
        let next = next.map(String::as_str);
        set.or(inline).or(next).map(str::to_owned)
    });
    values.next()
}

fn matches(pattern: &str, name: &str) -> bool {
    match pattern.split_once('*') {
        None => name.starts_with(pattern),
        Some((before, after)) => {
            let rest = name.strip_prefix(before);
            let rest = rest.and_then(|rest| rest.split_once('/'));
            rest.is_some_and(|(_, rest)| format!("/{rest}").starts_with(after))
        }
    }
}

fn read(run: &str, file: &str) -> String {
    let path = golden(run).join(file);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

#[test]
fn launches() {
    replay(QWEN4_RUN, STRICTER_QWEN4);
}

#[test]
fn launches_of_muse() {
    replay(MUSE_RUN, STRICTER_MUSE);
}

#[test]
fn launches_of_muse_int4() {
    replay(MUSE_INT4_RUN, &[STRICTER_MUSE, STRICTER_MUSE_INT4].concat());
}

#[test]
fn launches_with_nvfp4_kv() {
    replay(NVFP4_KV_RUN, STRICTER_NVFP4_KV);
}

#[test]
fn launches_of_v0_3_10() {
    replay(V0310_RUN, STRICTER_V0310);
}

#[test]
fn launches_of_v0_3_10_of_muse() {
    replay(V0310_MUSE_RUN, STRICTER_V0310_MUSE);
}

#[test]
fn launches_of_v0_3_10_of_muse_int4() {
    let own = [STRICTER_V0310_MUSE, STRICTER_V0310_MUSE_INT4].concat();
    replay(V0310_MUSE_INT4_RUN, &own);
}

/// A launch of v0.3.10's launcher as one of v0.3.8's: with the mode its graphs
/// and kernels are those of. `Err`: the port has no such mode.
fn with_its_mode(case: &Value, family: Family) -> Result<Value, String> {
    let server = flags(&texts(&case["server"]));
    let docker = environment(&texts(&case["docker"]));
    let graphs = server.get("--compilation-config").map(String::as_str);
    let graphs = match (server.contains_key("--enforce-eager"), graphs) {
        (true, None) => "none",
        (false, Some(config)) if config.contains("FULL_DECODE_ONLY") => "decode",
        (false, Some(config)) if config.contains("PIECEWISE") => "pieces",
        other => return Err(format!("graphs {other:?}")),
    };
    let tuned = docker.get("VLLM_QWEN4_SM75_TUNING") == Some(&Some("1".into()));
    let mode = match (family, graphs, tuned, server.contains_key("--enable-hc-sp")) {
        (Family::Muse, "none", ..) | (_, "none", false, false) => "safe",
        // One command line for both there.
        (Family::Muse, "decode", ..) if case["settings"]["GRAPH_POLICY"] == "default" => "normal",
        (Family::Muse, "decode", ..) | (_, "decode", true, true) => "fast",
        (Family::Qwen4, "pieces", false, false) => "normal",
        other => return Err(format!("{other:?}")),
    };
    let mut case = case.clone();
    case["settings"]["MODE"] = mode.into();
    Ok(case)
}

/// What v0.3.10 sets without being told and the port does not: the routes of
/// v0.3.5-post8 keep their pace of long prompts and the statistics stay off.
fn set_without_being_told(case: &Value, route: &Route) -> Vec<&'static str> {
    let quiet = ["LIVE_METRICS", "DISABLE_LOG_STATS"];
    let mut flags = Vec::new();
    if !quiet.iter().any(|name| says(case, name)) {
        flags.push("--disable-log-stats");
    }
    let paced = [
        ("API_ALLOWED_ORIGINS", "--allowed-origins"),
        (
            "LONG_PREFILL_TOKEN_THRESHOLD",
            "--long-prefill-token-threshold",
        ),
        ("PREFILL_SCHEDULE_INTERVAL", "--prefill-schedule-interval"),
    ];
    if route.release == Release::V0_3_5Post8 {
        let unsaid = paced.iter().filter(|(name, _)| !says(case, name));
        flags.extend(unsaid.map(|(_, flag)| flag));
    }
    flags
}

/// The scales of the reference's launch: the file in its image or the given
/// one, which has to be mounted.
fn scales_of(case: &Value) -> Option<String> {
    const IMAGE: &str = "/opt/qwen4-kv-scales/";
    let docker = texts(&case["docker"]);
    let file = match environment(&docker).remove("VLLM_SM75_KV_SCALE_FILE")? {
        Some(file) => file.strip_prefix(IMAGE).unwrap().to_owned(),
        None => {
            let file = says_what(case, "VLLM_SM75_KV_SCALE_FILE").unwrap();
            let mounted = format!("\"target={file}\"");
            assert!(
                docker.iter().any(|option| option.contains(&mounted)),
                "{file}"
            );
            file
        }
    };
    Some(file)
}

fn replay(run: &str, own: &[(&str, &str)]) {
    let family = match run {
        MUSE_RUN | MUSE_INT4_RUN | V0310_MUSE_RUN | V0310_MUSE_INT4_RUN => Family::Muse,
        _ => Family::Qwen4,
    };
    let is_v0310 = [V0310_RUN, V0310_MUSE_RUN, V0310_MUSE_INT4_RUN].contains(&run);
    let stricter_than = [STRICTER, own].concat();
    let runs_all_the_same = match run {
        MUSE_RUN | MUSE_INT4_RUN => ON_THE_ROUTE_ALL_THE_SAME,
        V0310_RUN => V0310_ALL_THE_SAME,
        _ if is_v0310 => V0310_MUSE_ALL_THE_SAME,
        QWEN4_RUN => A_PROFILE_OF_V0_3_8,
        _ => PROFILES_OF_V0_3_5_POST8,
    };
    let runs_all_the_same = |name: &str| {
        runs_all_the_same
            .iter()
            .any(|pattern| matches(pattern, name))
    };
    let sets: Value = serde_json::from_str(&read(run, "cards.json")).unwrap();
    let (mut same, mut refused, mut stricter, mut its_own) = (0, 0, 0, 0);
    let mut other_cards = 0;
    let mut used = BTreeSet::new();
    let mut wrong = Vec::new();
    let cases = read(run, "cases.jsonl");
    let cases: Vec<Value> = cases
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    // Every case reads the headers of the checkpoint.
    let ports: Vec<_> = std::thread::scope(|scope| {
        let parts = cases.chunks(cases.len().div_ceil(8)).map(|part| {
            let derive = |case| derive(case, &sets, run);
            scope.spawn(move || part.iter().map(derive).collect::<Vec<_>>())
        });
        let parts: Vec<_> = parts.collect();
        let parts = parts.into_iter().flat_map(|part| part.join().unwrap());
        parts.collect()
    });
    assert_eq!(ports.len(), cases.len());
    for (case, port) in cases.iter().zip(ports) {
        let name = text(&case["name"]);
        // The port has no profiles for T10 cards.
        let is_t10 = says_what(case, "PROFILE").is_some_and(|profile| profile.contains("T10/"));
        let no_route = |problem: &String| problem.contains("no kernels for this");
        if is_t10 && (port.as_ref()).is_err_and(|problems| problems.iter().any(no_route)) {
            other_cards += 1;
            continue;
        }
        let tuned = TUNED_ALL_THE_SAME.contains(&name);
        let reference = match case["exit"].as_i64() {
            // Its `safe` is another thing: an FP16 KV cache and no drafts.
            Some(0) if is_v0310 && case["settings"]["SAFETY_DIAGNOSTICS"] == "1" => {
                match port {
                    Ok(port) if port.mode == "safe" && port.kv_scales.is_none() => its_own += 1,
                    // The port's `safe` keeps the KV cache of the profile.
                    Err(problems)
                        if problems.len() == 1
                            && problems[0].starts_with("KV_CACHE_DTYPE=nvfp4: the port has it") =>
                    {
                        its_own += 1;
                    }
                    Err(problems) if says(case, "SAFETY_DIAGNOSTICS") => {
                        assert!(
                            problems[0].contains("FP16 KV cache"),
                            "{name}: {problems:?}"
                        );
                        its_own += 1;
                    }
                    other => wrong.push(format!("{name}: {other:?}")),
                }
                continue;
            }
            Some(0) if is_v0310 => {
                with_its_mode(case, family).and_then(|case| translate(&case, tuned, family))
            }
            Some(0) => translate(case, tuned, family),
            _ => Err(text(&case["stderr"]).to_owned()),
        };
        match (port, reference) {
            (Ok(_), Ok(_)) if (run == NVFP4_KV_RUN || is_v0310) && runs_all_the_same(name) => {}
            (Ok(port), Ok((mut flags_, mut handed_on))) => {
                let mut own = flags(&port.server_args());
                if is_v0310 {
                    for flag in set_without_being_told(case, port.route) {
                        own.remove(flag);
                        flags_.remove(flag);
                    }
                    let scales = port
                        .kv_scales
                        .as_ref()
                        .map(|file| match says(case, KV_SCALES) {
                            true => file.to_string_lossy().into_owned(),
                            false => file.file_name().unwrap().to_string_lossy().into_owned(),
                        });
                    if scales != scales_of(case) {
                        wrong.push(format!(
                            "{name}: {scales:?}, reference {:?}",
                            scales_of(case)
                        ));
                    }
                    if scales.is_some() {
                        handed_on.insert(KV_SCALES.into());
                    }
                    // `fast` under another name there.
                    if port.mode == "aggressive" {
                        flags_.insert("--mode".into(), "aggressive".into());
                    }
                }
                if own != flags_ {
                    wrong.push(format!("{name}: port {own:?}\n    reference {flags_:?}"));
                }
                let kernels = ["--triton-aot", "/t", "--humming-aot", "/h"].map(str::to_owned);
                let server =
                    ServerArgs::parse(port.server_args().into_iter().chain(kernels), |name| {
                        let mut given = port.environment.iter();
                        Some(given.find(|(own, _)| *own == name)?.1.clone())
                    });
                match server {
                    Ok(server) => {
                        assert_eq!(server.served_model_names.concat(), port.served_name);
                        assert_eq!(server.model, port.model_dir.to_str().unwrap());
                        assert_eq!(server.draft.is_some(), port.draft.is_some());
                    }
                    Err(why) => wrong.push(format!("{name}: the server does not take this: {why}")),
                }
                let names = port.environment.iter().map(|(name, _)| (*name).to_owned());
                let unknown = options(case).unwrap().unknown_variables;
                let names: BTreeSet<String> = names.chain(unknown).collect();
                if names != handed_on {
                    wrong.push(format!(
                        "{name}: port hands on {names:?}, reference {handed_on:?}"
                    ));
                }
                let uuids: Vec<&str> = port.cards.iter().map(|card| card.uuid.as_str()).collect();
                let env = environment(&texts(&case["docker"]));
                assert_eq!(env["CUDA_VISIBLE_DEVICES"], Some(uuids.join(",")), "{name}");
                let mut reference = text(&case["summary"]).to_owned();
                if is_v0310 {
                    let unsaid = set_without_being_told(case, port.route);
                    for (label, flag) in [
                        ("API CORS origins:", "--allowed-origins"),
                        ("Prefill threshold:", "--long-prefill-token-threshold"),
                        ("Prefill interval:", "--prefill-schedule-interval"),
                    ] {
                        if unsaid.contains(&flag) {
                            let lines = reference.lines();
                            let rest = lines.filter(|line| !line.trim().starts_with(label));
                            reference = rest.collect::<Vec<_>>().join("\n");
                        }
                    }
                }
                wrong.extend(summary(name, &port, &reference));
                same += 1;
            }
            (Err(problems), Err(why)) => {
                let mut parts = name.split('/');
                let setting = match parts.next() {
                    Some("set") => parts.nth(1),
                    Some("export" | "unset" | "unset-export") => parts.next(),
                    _ => None,
                };
                let says =
                    |problem: &String| setting.map_or(!problem.is_empty(), |s| problem.contains(s));
                if !problems.iter().any(says) {
                    wrong.push(format!(
                        "{name}: the port's message lacks the setting: {problems:?}"
                    ));
                }
                println!("both refuse {name}: {problems:?} | {}", why.trim());
                refused += 1;
            }
            (Err(problems), Ok(_)) => {
                let known = stricter_than
                    .iter()
                    .enumerate()
                    .find(|(_, (pattern, part))| {
                        matches(pattern, name)
                            && problems.iter().all(|problem| problem.contains(part))
                    });
                match known {
                    Some((at, _)) => {
                        used.insert(at);
                        stricter += 1;
                    }
                    None => wrong.push(format!("{name}: the port refuses: {problems:?}")),
                }
            }
            (Ok(_), Err(_)) if runs_all_the_same(name) => {}
            (Ok(_), Err(why)) => {
                wrong.push(format!("{name}: the port starts, the reference: {why}"))
            }
        }
    }
    println!(
        "{same} the same, {refused} refused by both, {stricter} by the port only, {its_own} safe, \
         {other_cards} for other cards"
    );
    for (at, (pattern, _)) in stricter_than.iter().enumerate() {
        if !used.contains(&at) {
            wrong.push(format!("{pattern} is among the stricter ones for nothing"));
        }
    }
    assert!(
        wrong.is_empty(),
        "{} wrong:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

/// The lines both summaries have.
fn summary(name: &str, port: &Settings, reference: &str) -> Vec<String> {
    let lines = |text: &str| -> BTreeMap<String, String> {
        let lines = text.lines().filter_map(|line| line.trim().split_once(':'));
        lines
            .map(|(label, value)| (label.to_owned(), value.trim().to_owned()))
            .collect()
    };
    let own = lines(&port.summary());
    let reference = lines(reference);
    let mut wrong = Vec::new();
    for (label, value) in own {
        let Some(other) = reference.get(&label) else {
            continue;
        };
        let parser = |line: &str| {
            let (what, parser) = line.split_once(" / parser=").unwrap_or((line, "off"));
            let off = ["none", "disabled", "disable"].contains(&parser);
            (what.to_owned(), if off { "off" } else { parser }.to_owned())
        };
        let same = match label.as_str() {
            // What v0.3.8 takes for Muse if nobody says otherwise.
            "Tool calling" if other == "auto / parser=qwen3_xml" => {
                value == "auto / parser=muse_glimmer"
            }
            "Reasoning default" | "Tool calling" => parser(other) == parser(&value),
            // The reference names a draft model it does not load.
            "Draft model" if port.draft.is_none() => true,
            "GPU devices" => other.replace(' ', "").trim_end_matches(',') == value,
            // v0.3.8 names data parallelism, too.
            "Parallel layout" => other.strip_prefix("DP1 x ").unwrap_or(other) == value,
            // The port has one layout, with a draft model and without.
            "KV page layout" if port.draft.is_none() && other == "auto" => true,
            _ => *other == value,
        };
        if !same {
            wrong.push(format!(
                "{name}: {label}: port {value:?}, reference {other:?}"
            ));
        }
    }
    wrong
}

/// What the recording has no case for.
#[test]
fn beside_the_recording() {
    let sets: Value = serde_json::from_str(&read(QWEN4_RUN, "cards.json")).unwrap();
    let model = std::env::var("RUSTPORT_MODEL_DIR").expect("RUSTPORT_MODEL_DIR");
    let draft = std::env::var("RUSTPORT_MODEL_DIR_DRAFT").expect("RUSTPORT_MODEL_DIR_DRAFT");
    let derive_on = |sets: &Value, set: &str, model: &str, more: &[&str], env: &[(&str, &str)]| {
        let args = ["--model-dir", model, "--speculative-model", &draft];
        let args = args
            .iter()
            .chain(&["--profile", ROUTES[0].profile])
            .chain(more);
        let env = env.iter().map(|(k, v)| ((*k).to_owned(), (*v).to_owned()));
        let options = Options::parse(args.map(|arg| (*arg).to_owned()), env).unwrap();
        Settings::derive(&options, &repository(), &cards(&sets[set]), None)
    };
    let derive = |set: &str, model: &str, more: &[&str], env: &[(&str, &str)]| {
        derive_on(&sets, set, model, more, env)
    };

    // The API key goes to the server and is shown nowhere.
    let settings = derive("2ti", &model, &[], &[("VLLM_API_KEY", "secret")]).unwrap();
    assert_eq!(
        settings.environment,
        [("VLLM_API_KEY", "secret".to_owned())]
    );
    let summary = settings.summary();
    assert!(
        summary.contains("VLLM_API_KEY") && !summary.contains("secret"),
        "{summary}"
    );
    assert!(!settings.server_args().concat().contains("secret"));

    // v0.3.9's scales for the FP8 KV cache, which the mode safe drops.
    let file = repository()
        .join(scales::DIRECTORY)
        .join("qwen4-35b-a3b-nvfp4-radixark.json");
    let scales = [
        ("VLLM_SM75_KV_SCALE_FILE", file.to_str().unwrap()),
        ("VLLM_SM75_KV_SCALE_EXPECT_LAYERS", "8"),
    ];
    let given = derive("2ti", &model, &[], &scales).unwrap();
    assert_eq!(
        given.environment,
        scales.map(|(name, value)| (name, value.to_owned()))
    );
    assert_eq!(given.kv_scales.as_ref(), Some(&file));
    let given = derive("2ti", &model, &["--mode", "safe"], &scales).unwrap();
    assert_eq!((given.environment, given.kv_scales), (vec![], None));
    let dropped = (given.notes.iter()).filter(|note| note.contains("not used in the mode safe"));
    assert_eq!(dropped.count(), 2);

    // The table is as large as the reference finds it.
    let engram: Value = serde_json::from_str(&read(QWEN4_RUN, "engram.json")).unwrap();
    let tables = engram["tables"].as_object().unwrap();
    assert_eq!(tables.len(), 2);
    for (dir, bytes) in tables {
        assert_eq!(table::bytes(Path::new(dir)), bytes.as_u64(), "{dir}");
    }

    // What auto means is decided anew when RAM becomes free.
    let settings = derive("2ti", &model, &[], &[]).unwrap();
    let engram = |settings: &Settings| flags(&settings.server_args())["--engram-config"].clone();
    assert_eq!(engram(&settings), r#"{"disk_offload":true}"#);
    assert!(settings.summary().contains(" auto (ssd)\n"));
    let settings = settings.place_table(Some(60 << 30));
    assert!(engram(&settings).contains(r#""cpu_offload":true"#));
    assert!(settings.summary().contains(" auto (ram)\n"));
    let settings = derive("2ti", &model, &["--ple-placement", "ssd"], &[]).unwrap();
    assert!(!settings.place_table(Some(60 << 30)).table_in_ram);

    // The status page is the port's own: on unless somebody says otherwise.
    for (more, env, on) in [
        (&[][..], &[][..], true),
        (&["--dashboard", "0"], &[], false),
        (&["--set", "DASHBOARD=0"], &[], false),
        (&[], &[("DASHBOARD", "0")], false),
        (&["--dashboard"], &[("DASHBOARD", "0")], true),
    ] {
        let settings = derive("2ti", &model, more, env).unwrap();
        let args = settings.server_args();
        let off = args.iter().any(|arg| arg == "--disable-dashboard");
        assert_eq!((settings.dashboard, off), (on, !on), "{more:?} {env:?}");
        let word = if on { "/dashboard" } else { "disabled" };
        let line = format!("  {:<21} {word}\n", "Status page:");
        assert!(settings.summary().contains(&line));
    }
    let problems = derive("2ti", &model, &["--dashboard", "maybe"], &[]).unwrap_err();
    assert!(problems[0].contains("DASHBOARD=maybe"), "{problems:?}");

    // So are its GPU kernels.
    let settings = derive("2ti", &model, &[], &[]).unwrap();
    assert!(!flags(&settings.server_args()).contains_key("--new-kernels"));
    assert!(settings.summary().contains("New GPU kernels:      all\n"));
    for list in ["none", "all", "expert-block,gated-delta-net"] {
        for (more, env) in [
            (&["--new-kernels", list][..], &[][..]),
            (&[], &[("NEW_KERNELS", list)]),
        ] {
            let settings = derive("2ti", &model, more, env).unwrap();
            assert_eq!(flags(&settings.server_args())["--new-kernels"], list);
            assert!(settings.summary().contains(&format!(" {list}\n")));
        }
    }
    let problems = derive("2ti", &model, &["--new-kernels", "expert_block"], &[]).unwrap_err();
    assert!(
        problems[0].contains("NEW_KERNELS=expert_block"),
        "{problems:?}"
    );

    // Directories are the same in the container.
    let here = std::env::current_dir().unwrap();
    let up = "../".repeat(here.components().count() - 1);
    let settings = derive("2ti", &format!("{up}{}", &model[1..]), &[], &[]).unwrap();
    assert!(settings.model_dir.is_absolute() && settings.model_dir.is_dir());

    // Not only fast needs the direct access.
    for mode in vllm_launcher::settings::MODES {
        let problems = derive("2ti-nop2p", &model, &["--mode", mode], &[]).unwrap_err();
        assert!(problems[0].contains("no direct access"), "{problems:?}");
    }

    // The first two 2080 Ti, wherever they are.
    let mut three = json!([["NVIDIA GeForce RTX 3090|8.6"], "PHB", "OK"]);
    let name = json!("NVIDIA GeForce RTX 2080 Ti|7.5");
    three[0]
        .as_array_mut()
        .unwrap()
        .extend([name.clone(), name.clone(), name]);
    let three = json!({ "3090+3ti": three });
    let settings = derive_on(&three, "3090+3ti", &model, &[], &[]).unwrap();
    let devices: Vec<u32> = settings.cards.iter().map(|card| card.index).collect();
    assert_eq!(devices, [1, 2]);
    let problems = derive("2ti", &model, &["--gpu-devices", "0,0"], &[]).unwrap_err();
    assert!(problems[0].contains("twice"), "{problems:?}");

    // All that is wrong is said at once.
    let more = ["--port", "0", "--mode", "turbo", "--gpu-util", "2"];
    let problems = derive("2ti", &model, &more, &[]).unwrap_err();
    let problems: Vec<&str> = problems
        .iter()
        .filter_map(|p| p.split('=').next())
        .collect();
    assert_eq!(problems, ["MODE", "PORT", "GPU_UTIL"]);
}

/// The settings of the first profile of a model on two 2080 Ti.
fn of_family(family: Family, more: &[&str]) -> Result<Settings, Vec<String>> {
    let (run, model, draft) = match family {
        Family::Muse => (
            MUSE_RUN,
            "RUSTPORT_MODEL_DIR_MUSE",
            "RUSTPORT_MODEL_DIR_MUSE_DRAFT",
        ),
        Family::Qwen4 => (QWEN4_RUN, "RUSTPORT_MODEL_DIR", "RUSTPORT_MODEL_DIR_DRAFT"),
    };
    let sets: Value = serde_json::from_str(&read(run, "cards.json")).unwrap();
    let dir = |name: &str| std::env::var(name).unwrap_or_else(|_| panic!("{name}"));
    let (model, draft) = (dir(model), dir(draft));
    let route = ROUTES.iter().find(|route| route.family == family).unwrap();
    let args = ["--model-dir", &model, "--speculative-model", &draft];
    let profile = ["--profile", route.profile];
    let args = args.iter().chain(&profile).chain(more);
    let options = Options::parse(args.map(|arg| (*arg).to_owned()), None).unwrap();
    Settings::derive(&options, &repository(), &cards(&sets["2ti"]), None)
}

/// The fields v0.3.9 has in the place of the modes. What each leads to there
/// is from its own command lines (`FINDINGS-V039.md`, section 5).
#[test]
fn runtime_policy() {
    let of = |family: Family, more: &str| {
        let more: Vec<&str> = more.split(' ').filter(|arg| !arg.is_empty()).collect();
        let more: Vec<&str> = more.iter().flat_map(|set| ["--set", set]).collect();
        of_family(family, &more)
    };
    let both_off = "QWEN4_SM75_TUNING=0 QWEN4_HC_SP=0";
    for (family, more, mode) in [
        (Family::Qwen4, "", "fast"),
        (Family::Qwen4, "GRAPH_POLICY=auto", "fast"),
        (Family::Qwen4, "GRAPH_POLICY=full_decode_only", "fast"),
        (Family::Qwen4, "QWEN4_SM75_TUNING=1 QWEN4_HC_SP=1", "fast"),
        (Family::Qwen4, "MODE=normal GRAPH_POLICY=default", "normal"),
        (
            Family::Qwen4,
            "MODE=normal GRAPH_POLICY=piecewise",
            "normal",
        ),
        (Family::Qwen4, "MODE=normal GRAPH_POLICY=eager", "safe"),
        (Family::Qwen4, "MODE=safe GRAPH_POLICY=default", "safe"),
        (Family::Qwen4, "MODE=safe QWEN4_HC_SP=on", "safe"),
        (
            Family::Qwen4,
            "MODE=safe SAFETY_DIAGNOSTICS=0 GRAPH_POLICY=default",
            "normal",
        ),
        (Family::Qwen4, "MODE=aggressive", "aggressive"),
        (Family::Qwen4, "MODE=aggressive QWEN4_HC_SP=1", "fast"),
        (Family::Qwen4, "MODE=safe SAFETY_DIAGNOSTICS=0", "safe"),
        (Family::Muse, "GRAPH_POLICY=auto", "fast"),
        (Family::Muse, "GRAPH_POLICY=full_decode_only", "fast"),
        (Family::Muse, "GRAPH_POLICY=default", "normal"),
        (Family::Muse, "GRAPH_POLICY=eager", "safe"),
        (Family::Muse, "QWEN4_SM75_TUNING=0 QWEN4_HC_SP=auto", "fast"),
    ] {
        let settings = of(family, more).unwrap_or_else(|why| panic!("{more}: {why:?}"));
        assert_eq!(settings.mode, mode, "{family:?} {more}");
    }
    let normal = of(Family::Qwen4, &format!("GRAPH_POLICY=default {both_off}")).unwrap();
    assert_eq!(normal.mode, "normal");
    let safe = of(Family::Qwen4, &format!("GRAPH_POLICY=eager {both_off}")).unwrap();
    assert_eq!(safe.mode, "safe");

    for (family, more, named) in [
        (Family::Qwen4, "GRAPH_POLICY=eager", "MODE=safe"),
        (Family::Qwen4, "GRAPH_POLICY=default", "MODE=normal"),
        (Family::Qwen4, both_off, "MODE=fast"),
        (Family::Qwen4, "QWEN4_HC_SP=0", "MODE=fast"),
        (
            Family::Qwen4,
            "MODE=normal QWEN4_SM75_TUNING=1",
            "MODE=fast",
        ),
        (
            Family::Qwen4,
            "GRAPH_POLICY=full_and_piecewise",
            "full_decode_only",
        ),
        (Family::Qwen4, "GRAPH_POLICY=or", "full_decode_only"),
        (Family::Qwen4, "QWEN4_SM75_TUNING=yes", "auto, 0 or 1"),
        (Family::Qwen4, "SAFETY_DIAGNOSTICS=1", "FP16 KV cache"),
        (Family::Muse, "GRAPH_POLICY=piecewise", "no such graphs"),
        (Family::Muse, "QWEN4_HC_SP=1", "only Qwen4"),
        (Family::Muse, "QWEN4_SM75_TUNING=1", "only Qwen4"),
    ] {
        let problems = of(family, more).map(|s| s.mode).unwrap_err();
        assert_eq!(problems.len(), 1, "{more}: {problems:?}");
        assert!(problems[0].contains(named), "{more}: {problems:?}");
    }

    // The statistics in the log, under the new name and the old one.
    for (more, quiet) in [
        ("", true),
        ("MODE=safe", false),
        ("LIVE_METRICS=1", false),
        ("LIVE_METRICS=0", true),
        ("MODE=safe LIVE_METRICS=0", true),
        ("DISABLE_LOG_STATS=0", false),
        ("DISABLE_LOG_STATS=0 LIVE_METRICS=1", false),
        ("DISABLE_LOG_STATS=1 LIVE_METRICS=0", true),
    ] {
        let args = of(Family::Qwen4, more).unwrap().server_args();
        let given = args.iter().any(|arg| arg == "--disable-log-stats");
        assert_eq!(given, quiet, "{more}");
    }
    let problems = of(Family::Qwen4, "DISABLE_LOG_STATS=1 LIVE_METRICS=1").unwrap_err();
    assert!(problems[0].contains("opposite"), "{problems:?}");
}

/// Only Muse Glimmer has kernels that add up in FP16, and they are off.
#[test]
fn sums_in_fp16() {
    for (more, on) in [
        (&[][..], false),
        (&["--fp16-sums", "0"], false),
        (&["--fp16-sums"], true),
        (&["--set", "FP16_SUMS=1"], true),
    ] {
        let settings = of_family(Family::Muse, more).unwrap();
        let given = settings.server_args().iter().any(|a| a == "--fp16-sums");
        assert_eq!(given, on, "{more:?}");
        let line = format!("  {:<21} {}\n", "Sums in FP16:", u8::from(on));
        assert!(settings.summary().contains(&line), "{}", settings.summary());
    }
    let settings = of_family(Family::Qwen4, &["--fp16-sums", "0"]).unwrap();
    assert!(!settings.summary().contains("Sums in FP16"));
    let problems = of_family(Family::Qwen4, &["--fp16-sums"]).unwrap_err();
    assert!(problems[0].contains("FP16_SUMS=1"), "{problems:?}");
}

/// Every profile the fork ships leads to its route or is refused.
#[test]
fn profiles() {
    let fork = repository().join("profiles");
    let own = repository().join("rust/profiles");
    let model = PathBuf::from(std::env::var_os("RUSTPORT_MODEL_DIR").expect("RUSTPORT_MODEL_DIR"));
    let int4 = std::env::var("RUSTPORT_MODEL_DIR_INT4").expect("RUSTPORT_MODEL_DIR_INT4");
    let draft = std::env::var("RUSTPORT_MODEL_DIR_DRAFT").expect("RUSTPORT_MODEL_DIR_DRAFT");
    let muse = std::env::var("RUSTPORT_MODEL_DIR_MUSE").expect("RUSTPORT_MODEL_DIR_MUSE");
    let muse_draft =
        std::env::var("RUSTPORT_MODEL_DIR_MUSE_DRAFT").expect("RUSTPORT_MODEL_DIR_MUSE_DRAFT");
    let muse_int4 =
        std::env::var("RUSTPORT_MODEL_DIR_MUSE_INT4").expect("RUSTPORT_MODEL_DIR_MUSE_INT4");
    let muse_int4_draft = std::env::var("RUSTPORT_MODEL_DIR_MUSE_INT4_DRAFT")
        .expect("RUSTPORT_MODEL_DIR_MUSE_INT4_DRAFT");
    let sets: Value = serde_json::from_str(&read(QWEN4_RUN, "cards.json")).unwrap();
    let cards = cards(&sets["2ti"]);
    let golden = golden(QWEN4_RUN).join("profiles");
    let of_qwen4 = Some(Family::Qwen4);
    for (dir, count, family) in [
        (golden, 76, of_qwen4),
        (fork, 127, of_qwen4),
        (own, 2, Some(Family::Muse)),
    ] {
        let mut files = Vec::new();
        let mut dirs = vec![dir.clone()];
        while let Some(dir) = dirs.pop() {
            for entry in std::fs::read_dir(&dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    dirs.push(path);
                } else if path.extension().is_some_and(|ext| ext == "env") {
                    files.push(path);
                }
            }
        }
        assert_eq!(files.len(), count, "{}", dir.display());
        let mut found = BTreeSet::new();
        for file in files {
            let name = file.strip_prefix(&dir).unwrap().to_str().unwrap();
            let (model, draft) = match family {
                Some(Family::Muse) if name.contains("/int4") => {
                    (muse_int4.as_str(), &muse_int4_draft)
                }
                Some(Family::Muse) => (muse.as_str(), &muse_draft),
                _ if name.contains("/int4") => (int4.as_str(), &draft),
                _ => (model.to_str().unwrap(), &draft),
            };
            let args = [
                ["--profile-dir", dir.to_str().unwrap()],
                ["--profile", name],
                ["--model-dir", model],
                ["--speculative-model", draft],
            ];
            let args = args.concat().into_iter().map(str::to_owned);
            let options = Options::parse(args, []).unwrap();
            match Settings::derive(&options, Path::new(""), &cards, None) {
                Ok(settings) => {
                    assert_eq!(settings.route.profile, format!("{}.env", today(name)));
                    found.insert(settings.route.name);
                }
                Err(problems) => println!("{name}: {}", problems[0].lines().next().unwrap()),
            }
        }
        // The recordings are of a release without the two of 2 x 22 GB.
        let later = |route: &&Route| count == 76 && route.name.starts_with("nvfp4kv");
        let wanted = of(family).filter(|route| !later(route)).count();
        assert_eq!(found.len(), wanted, "{found:?}");
    }
}

/// The program finds the profiles of both models where cargo puts it, and its
/// own ones where a user copies it.
#[test]
fn home_has_the_profiles() {
    let rust = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let rust = rust.canonicalize().unwrap();
    let repository = rust.parent().unwrap();
    let built = rust.join("target/release/rustport-launcher");
    let found = home(&built).unwrap();
    assert_eq!(found, repository);
    let dirs = profile_dirs(&Options::default(), found);
    for route in &ROUTES {
        assert!(resolve(&dirs, route.profile).is_ok(), "{}", route.profile);
    }

    let top = std::env::temp_dir().join(format!("launcher-home-{}", std::process::id()));
    let copied = top.join("rust/bin/rustport-launcher");
    std::fs::create_dir_all(top.join("rust/profiles")).unwrap();
    assert_eq!(home(&copied), Some(&*top.join("rust")));
    std::fs::remove_dir_all(&top).unwrap();
}

/// `image/kernels.sh` builds and `image/build.sh` packs the kernels of every
/// route, from the recipe of its profile.
#[test]
fn kernels_of_every_route() {
    let rust = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let list = |script: &str| -> Vec<String> {
        let text = std::fs::read_to_string(rust.join("image").join(script)).unwrap();
        let (_, rest) = text.split_once("\nroutes=(").expect(script);
        let routes = rest.split_once(')').unwrap().0;
        routes.split_whitespace().map(str::to_owned).collect()
    };
    let recipe = |route: &Route| route.profile.strip_suffix(".env").unwrap();
    let named = ROUTES.iter().map(|r| format!("{}={}", r.name, recipe(r)));
    assert_eq!(list("kernels.sh"), named.collect::<Vec<_>>());
    let names: Vec<_> = ROUTES.iter().map(|r| r.name).collect();
    assert_eq!(list("build.sh"), names);
    for route in &ROUTES {
        let recipe = rust.join("kernels-aot/routes").join(recipe(route));
        assert!(recipe.is_dir(), "{}", recipe.display());
    }
}

/// `setup.sh` offers routes under their own names and profiles, and its lists of
/// the models' files name a hash and a size for each.
#[test]
fn setup_script() {
    let rust = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let text = std::fs::read_to_string(rust.join("setup.sh")).unwrap();
    let offered = text.lines().filter_map(|line| {
        let case = line.trim().strip_suffix(" ;;")?;
        case.split_once(") profile=")
    });
    let mut names = Vec::new();
    for (case, profile) in offered {
        let (_, name) = case.split_once(':').expect(case);
        let route = ROUTES.iter().find(|r| r.name == name).expect(name);
        assert_eq!(route.profile.strip_suffix(".env"), Some(profile));
        names.push(name);
    }
    let own = [
        "fp8kv1x",
        "fp8kv2x",
        "fp8kv3x",
        "nvfp4kv1x",
        "nvfp4kv2x",
        "muse",
        "museint4",
    ];
    assert_eq!(names, own);

    for model in [
        "qwen4",
        "qwen4-draft",
        "muse",
        "muse-draft",
        "museint4",
        "museint4-draft",
    ] {
        let list = std::fs::read_to_string(rust.join(format!("models/{model}.txt"))).unwrap();
        let (head, files) = list.split_once('\n').unwrap();
        assert!(head.starts_with("# https://huggingface.co/"), "{head}");
        let revision = head.rsplit_once("/resolve/").unwrap().1;
        assert_eq!(revision.len(), 40, "{revision}");
        for file in files.lines() {
            let fields: Vec<&str> = file.split(' ').collect();
            let [hash, size, name] = fields[..] else {
                panic!("{model}: {file}");
            };
            let digits = match hash.split_once(':') {
                Some(("sha256", digest)) if digest.len() == 64 => digest,
                // git's own name of a small file
                Some(("git", digest)) if digest.len() == 40 => digest,
                _ => panic!("{model}: {file}"),
            };
            assert!(digits.bytes().all(|c| c.is_ascii_hexdigit()), "{file}");
            assert!(size.parse::<u64>().is_ok(), "{file}");
            assert!(!name.starts_with('/') && !name.contains(".."), "{file}");
        }
    }
}

/// The lists of settings in the documentation are the program's.
#[test]
fn documented() {
    let file =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../docs/rust-port/LAUNCHER.md");
    let text = std::fs::read_to_string(&file).unwrap();
    let list = |title: &str| -> BTreeSet<String> {
        let (_, rest) = text.split_once(&format!("### {title}\n")).expect(title);
        let rows = rest.split("\n#").next().unwrap().lines();
        let rows = rows.filter_map(|row| row.strip_prefix("| `")?.split_once('|'));
        let rows = rows.map(|(name, rest)| {
            let value = rest.split('|').next().unwrap().trim();
            match title {
                "Only one value" => format!(
                    "{}={}",
                    name.trim_end_matches("` "),
                    value.trim_matches('`')
                ),
                _ => name.trim_end_matches("` ").to_owned(),
            }
        });
        rows.collect()
    };
    let own = |title: &str| -> BTreeSet<String> {
        let keys = KEYS.iter().filter_map(|key| match (title, key.rule) {
            ("Used", Rule::Used) | ("Handed to the server", Rule::Passed) => Some(key.name.into()),
            ("Only one value", Rule::Only(value, _)) => Some(format!("{}={value}", key.name)),
            ("Refused", Rule::Refused(_)) => Some(key.name.into()),
            _ => None,
        });
        keys.collect()
    };
    for title in ["Used", "Handed to the server", "Only one value", "Refused"] {
        assert_eq!(list(title), own(title), "{title}");
    }
}

/// The launcher's tables are the server's.
#[test]
fn routes() {
    let args = ["--route", "fp8kv1x", "--model", "m", "--triton-aot", "t"];
    let args = args
        .into_iter()
        .chain(["--humming-aot", "h", "--new-kernels", "all"]);
    let all = ServerArgs::parse(args.map(str::to_owned), |_| None).unwrap();
    assert_eq!(all.files.new_kernels.to_string(), NEW_KERNELS.join(","));
    for route in ROUTES {
        let server = vllm_runner::route::Route::named(route.name).unwrap();
        assert_eq!(server.max_model_len, route.max_model_len);
        assert_eq!(server.max_num_batched_tokens, route.max_batched_tokens);
        assert_eq!(server.max_num_seqs, route.max_num_seqs);
        assert!(server.prefix_caching);
        let kv = format!("{:?}", server.kv_cache_dtype).to_lowercase();
        assert_eq!(kv, route.kv_cache_dtype);
    }
}
