// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The command line of `rustport-server`: the flags of the reference's
//! `vllm serve` that the launcher sets and the port has a use for, with
//! their names and defaults, and what only the port needs (the route, its
//! precompiled kernels, the devices).

use std::path::PathBuf;

use vllm_core::DraftMetricsLevel;
use vllm_media::load::Settings;
use vllm_model::ngram::NgramRows;
use vllm_model::{KvScales, NewKernels};
use vllm_runner::rank::{RouteFiles, DFLASH_DRAFTS, KV_SCALES_VARIABLE};
use vllm_runner::route::{Mode, PrefillPace, Route, MUSE};
use vllm_text::parser::ParserConfig;
use vllm_text::pyjson::{loads, Dict, Value};
use vllm_text::{ChatFormat, MediaLimits};

pub const USAGE: &str = "usage: rustport-server --route ROUTE [--mode safe|fast|normal|aggressive]
    [--model DIR] [--triton-aot DIR] [--humming-aot DIR] [--devices 0,1]
    [--host ADDRESS] [--port 8000] [--served-model-name NAME...] [--api-key KEY...]
    [--allowed-origins JSON] [--gpu-memory-utilization 0.92 | --kv-cache-memory-bytes N]
    [--long-prefill-token-threshold 0] [--prefill-schedule-interval 1]
    [--reasoning-parser qwen4|muse_glimmer]
    [--tool-call-parser qwen4|muse_glimmer --enable-auto-tool-choice]
    [--enable-prompt-tokens-details]
    [--default-chat-template-kwargs JSON] [--limit-mm-per-prompt JSON]
    [--mm-processor-kwargs JSON] [--skip-mm-profiling] [--allowed-media-domains DOMAIN...]
    [--speculative-config JSON] [--per-request-spec-decode-metrics none|summary|detailed]
    [--engram-config JSON] [--disable-log-stats] [--allow-tight-kv] [--disable-dashboard]
    [--new-kernels all|none|NAME,...] [--fp16-sums]
ROUTE is fp8kv1x, fp8kv2x, fp8kv3x, fp8kv4x, nvfp4kv1x, nvfp4kv2x, int4align, nvfp4kv, muse
or museint4, set up as the launcher does; fp8kv and int4 are fp8kv1x and int4align without
prefix caching.
The mode is MODE of the launcher, safe by default; the others need a speculative config.
The speculative config is the launcher's for DFlash2, {\"method\":\"dflash\",\"model\":DIR,
\"num_speculative_tokens\":7,...}; the kernels must be those of the route with drafts.
The engram config says where the N-gram table is: {\"disk_offload\":true} reads its rows from
the checkpoint, {\"cpu_offload\":true} loads it into RAM (about 19 GiB) before the start.
Without it they come from the checkpoint; the reference would load the table.
A route with more than one request at a time starts only if the KV cache holds all of them at
full length, unless --allow-tight-kv is given.
GPU kernels of this port take the place of the original's: draft-attention (Muse), decoder-layer
(Muse with NVFP4 weights), expert-block, hyper-connection, gated-delta-net and sparse-attention
(Qwen4). They are faster and round differently; --new-kernels none gives the answers of the
original bit for bit.
Their cubins are in the directory own next to that of the Triton kernels.
With --fp16-sums, the matrix products of Muse with NVFP4 weights add up in FP16: a prompt is
read in about three quarters of the time, a little less exactly. The kernels for it are in the
directory humming-fp16-sums next to humming.
The status page of the server and the cards is at /dashboard, unless --disable-dashboard is
given.
The directories default to RUSTPORT_MODEL_DIR, RUSTPORT_TRITON_AOT and RUSTPORT_HUMMING_AOT.
Without the last two, RUSTPORT_KERNELS names the kernels of all routes; those of this one are
in ROUTE/triton and ROUTE/humming below it. The key defaults to VLLM_API_KEY. The limits for
loading images are the reference's variables (VLLM_IMAGE_FETCH_TIMEOUT, VLLM_MAX_IMAGE_PIXELS
and so on). VLLM_SM75_KV_SCALE_FILE names a file with scales for the FP8 KV cache of Qwen4.
Unless PYTORCH_ALLOC_CONF or PYTORCH_CUDA_ALLOC_CONF says otherwise, the GPU memory is in
expandable segments.";

/// The parsers, for reasoning and for tools, by the model they belong to.
const PARSERS: [(&str, ChatFormat); 2] = [
    ("qwen4", ChatFormat::Qwen4),
    ("muse_glimmer", ChatFormat::Muse),
];

/// How large the KV cache of a rank gets.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum KvMemory {
    /// `--gpu-memory-utilization`: what it leaves of the memory.
    Utilization(f64),
    /// `--kv-cache-memory-bytes`, which goes before the utilization.
    Bytes(u64),
}

/// `--speculative-config` of the routes with DFlash2.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DraftArgs {
    pub model_dir: PathBuf,
    /// `num_speculative_tokens`.
    pub num_tokens: usize,
    /// `--per-request-spec-decode-metrics`.
    pub metrics: DraftMetricsLevel,
}

#[derive(Debug, Clone)]
pub struct ServerArgs {
    pub route: Route,
    pub files: RouteFiles,
    pub devices: Vec<i32>,
    /// Empty: every address of the machine.
    pub host: String,
    pub port: u16,
    /// `--model` as it was given, the `root` of `/v1/models`.
    pub model: String,
    pub served_model_names: Vec<String>,
    pub api_keys: Vec<String>,
    pub allowed_origins: Vec<String>,
    pub kv_memory: KvMemory,
    pub prefill_pace: PrefillPace,
    pub draft: Option<DraftArgs>,
    /// `--disable-log-stats`.
    pub disable_log_stats: bool,
    /// The server starts even if its KV cache cannot hold every request at
    /// full length.
    pub allow_tight_kv: bool,
    /// Without `--disable-dashboard`.
    pub dashboard: bool,
    pub parsers: ParserConfig,
    pub enable_prompt_tokens_details: bool,
    pub default_chat_template_kwargs: Dict,
    pub limit_mm_per_prompt: MediaLimits,
    pub mm_processor_kwargs: serde_json::Value,
    /// The memory profile leaves the vision tower out.
    pub skip_mm_profiling: bool,
    pub allowed_media_domains: Vec<String>,
    /// From the environment.
    pub media_loading: Settings,
}

impl ServerArgs {
    /// Whether the route's kernels are there: an image may have those of some
    /// routes only.
    pub fn check_kernels(&self) -> Result<(), String> {
        let own = self.files.own_kernels();
        if self.files.new_kernels != NewKernels::NONE && !own.is_dir() {
            return Err(format!(
                "no kernels of this port: there is no directory {}. rust/kernels/build.sh builds \
                 them, --new-kernels none (NEW_KERNELS=none) does without",
                own.display()
            ));
        }
        for dir in [&self.files.triton_aot, &self.files.humming_aot] {
            if !dir.is_dir() {
                return Err(format!(
                    "no kernels of route {}: there is no directory {}. rust/image/kernels.sh \
                     builds them, rust/image/build.sh puts them into the image",
                    self.route.name,
                    dir.display()
                ));
            }
        }
        Ok(())
    }

    /// Reads the arguments after the program's name; `env` looks up an
    /// environment variable.
    pub fn parse(
        args: impl IntoIterator<Item = String>,
        env: impl Fn(&str) -> Option<String>,
    ) -> Result<Self, String> {
        let mut given = Given::default();
        let mut args = args.into_iter().peekable();
        while let Some(arg) = args.next() {
            // `--flag value` or `--flag=value`.
            let (flag, mut inline) = match arg.split_once('=') {
                Some((flag, value)) if flag.starts_with("--") => {
                    (flag.to_owned(), Some(value.to_owned()))
                }
                _ => (arg, None),
            };
            if given.switch(&flag) {
                if inline.is_some() {
                    return Err(format!("{flag} takes no value"));
                }
                continue;
            }
            let mut values = Vec::new();
            if let Some(value) = inline.take() {
                values.push(value);
            } else {
                let many = matches!(
                    flag.as_str(),
                    "--served-model-name" | "--api-key" | "--allowed-media-domains"
                );
                while (values.is_empty() || many)
                    && args.peek().is_some_and(|next| !next.starts_with("--"))
                {
                    values.extend(args.next());
                }
            }
            given.values(&flag, values)?;
        }
        given.finish(env)
    }
}

/// The arguments so far.
#[derive(Debug, Default)]
struct Given {
    route: Option<Route>,
    mode: Mode,
    model: Option<String>,
    triton_aot: Option<String>,
    humming_aot: Option<String>,
    /// Without the option all of them.
    new_kernels: Option<NewKernels>,
    fp16_sums: bool,
    devices: Option<Vec<i32>>,
    host: String,
    port: Option<u16>,
    served_model_names: Vec<String>,
    api_keys: Vec<String>,
    allowed_origins: Option<Vec<String>>,
    utilization: Option<f64>,
    kv_bytes: Option<u64>,
    long_prefill_token_threshold: Option<usize>,
    prefill_schedule_interval: Option<usize>,
    spec: Option<SpecConfig>,
    ngram_rows: Option<NgramRows>,
    draft_metrics: DraftMetricsLevel,
    disable_log_stats: bool,
    allow_tight_kv: bool,
    disable_dashboard: bool,
    reasoning_parser: Option<ChatFormat>,
    tool_parser: Option<ChatFormat>,
    auto_tool_choice: bool,
    prompt_tokens_details: bool,
    skip_mm_profiling: bool,
    template_kwargs: Dict,
    media_limits: MediaLimits,
    processor_kwargs: Option<serde_json::Value>,
    media_domains: Vec<String>,
}

impl Given {
    /// A flag without a value.
    fn switch(&mut self, flag: &str) -> bool {
        match flag {
            "--enable-auto-tool-choice" => self.auto_tool_choice = true,
            "--enable-prompt-tokens-details" => self.prompt_tokens_details = true,
            "--skip-mm-profiling" => self.skip_mm_profiling = true,
            "--disable-log-stats" => self.disable_log_stats = true,
            "--allow-tight-kv" => self.allow_tight_kv = true,
            "--disable-dashboard" => self.disable_dashboard = true,
            "--fp16-sums" => self.fp16_sums = true,
            _ => return false,
        }
        true
    }

    fn values(&mut self, flag: &str, values: Vec<String>) -> Result<(), String> {
        let first = || {
            let first = values.first().cloned();
            first.ok_or_else(|| format!("{flag} needs a value"))
        };
        match flag {
            "--route" => self.route = Some(Route::named(&first()?).map_err(|e| e.to_string())?),
            "--mode" => self.mode = Mode::named(&first()?).map_err(|e| e.to_string())?,
            "--model" => self.model = Some(first()?),
            "--triton-aot" => self.triton_aot = Some(first()?),
            "--humming-aot" => self.humming_aot = Some(first()?),
            "--new-kernels" => {
                let kernels = first()?.parse();
                self.new_kernels = Some(kernels.map_err(|e: vllm_sys::Error| e.to_string())?);
            }
            "--devices" => {
                let text = first()?;
                let devices = text.split(',').map(|device| number(flag, device.trim()));
                self.devices = Some(devices.collect::<Result<_, _>>()?);
            }
            "--host" => self.host = first()?,
            "--port" => self.port = Some(number(flag, &first()?)?),
            "--served-model-name" => {
                first()?;
                self.served_model_names = values;
            }
            "--api-key" => self.api_keys = values,
            "--allowed-origins" => self.allowed_origins = Some(origins(&first()?)?),
            "--gpu-memory-utilization" => {
                let share: f64 = number(flag, &first()?)?;
                if !(share > 0.0 && share <= 1.0) {
                    return Err(format!("{flag} {share}: more than 0 and at most 1"));
                }
                self.utilization = Some(share);
            }
            "--kv-cache-memory-bytes" => self.kv_bytes = Some(byte_count(flag, &first()?)?),
            "--long-prefill-token-threshold" => {
                self.long_prefill_token_threshold = Some(number(flag, &first()?)?);
            }
            "--prefill-schedule-interval" => {
                let steps = number(flag, &first()?)?;
                if steps == 0 {
                    return Err(format!("{flag} 0: at least 1"));
                }
                self.prefill_schedule_interval = Some(steps);
            }
            "--speculative-config" => self.spec = Some(SpecConfig::parse(&first()?)?),
            "--engram-config" => self.ngram_rows = Some(ngram_rows(&first()?)?),
            "--per-request-spec-decode-metrics" => {
                self.draft_metrics = match first()?.as_str() {
                    "none" => DraftMetricsLevel::None,
                    "summary" => DraftMetricsLevel::Summary,
                    "detailed" => DraftMetricsLevel::Detailed,
                    other => return Err(format!("{flag} {other:?}: none, summary or detailed")),
                };
            }
            "--reasoning-parser" => self.reasoning_parser = Some(parser(flag, &first()?)?),
            "--tool-call-parser" => self.tool_parser = Some(parser(flag, &first()?)?),
            "--default-chat-template-kwargs" => {
                let text = first()?;
                match loads(&text) {
                    Ok(Value::Dict(kwargs)) => self.template_kwargs = kwargs,
                    _ => return Err(format!("{flag} is not a JSON object: {text}")),
                }
            }
            "--limit-mm-per-prompt" => self.media_limits = media_limits(&first()?)?,
            "--mm-processor-kwargs" => {
                let text = first()?;
                let kwargs = serde_json::from_str(&text).ok();
                let kwargs = kwargs.filter(serde_json::Value::is_object);
                self.processor_kwargs =
                    Some(kwargs.ok_or_else(|| format!("{flag} is not a JSON object: {text}"))?);
            }
            "--allowed-media-domains" => {
                first()?;
                self.media_domains = values;
            }
            _ => return Err(format!("unknown argument {flag:?}\n{USAGE}")),
        }
        Ok(())
    }

    fn finish(self, env: impl Fn(&str) -> Option<String>) -> Result<ServerArgs, String> {
        let need = |value: Option<String>, flag: &str, name: &str| {
            let value = value.or_else(|| env(name));
            value.ok_or_else(|| format!("{flag} (or {name}) is required\n{USAGE}"))
        };
        let mut route = self
            .route
            .ok_or_else(|| format!("--route is required\n{USAGE}"))?
            .in_mode(self.mode, self.spec.is_some())
            .map_err(|e| match self.spec {
                Some(_) => e.to_string(),
                None => format!("{e} (--speculative-config)"),
            })?;
        if let Some(rows) = self.ngram_rows {
            route.ngram_rows = rows;
        }
        if self.auto_tool_choice && self.tool_parser.is_none() {
            return Err("--enable-auto-tool-choice requires --tool-call-parser".into());
        }
        // Without `--enable-auto-tool-choice` the reference does not look at
        // the tool parser.
        let tool_parser = self.tool_parser.filter(|_| self.auto_tool_choice);
        let formats = [self.reasoning_parser, tool_parser];
        let mut formats = formats.into_iter().flatten();
        let format = formats.next().unwrap_or(ChatFormat::Qwen4);
        if formats.any(|other| other != format) {
            return Err("--reasoning-parser and --tool-call-parser are of two models".into());
        }
        let model = need(self.model, "--model", "RUSTPORT_MODEL_DIR")?;
        let kernels = env("RUSTPORT_KERNELS").filter(|dir| !dir.is_empty());
        let of_route = |part: &str| {
            let dir = kernels.as_ref()?;
            Some(format!("{dir}/{}/{part}", route.name))
        };
        let kernels_in = |value: Option<String>, part: &str| {
            let name = format!("RUSTPORT_{}_AOT", part.to_uppercase());
            let value = value.or_else(|| env(&name)).or_else(|| of_route(part));
            value.ok_or_else(|| {
                format!("--{part}-aot (or {name}, or RUSTPORT_KERNELS) is required\n{USAGE}")
            })
        };
        let triton_aot = kernels_in(self.triton_aot, "triton")?;
        let mut humming_aot = PathBuf::from(kernels_in(self.humming_aot, "humming")?);
        if self.fp16_sums {
            if route.name != MUSE.name {
                return Err(format!(
                    "--fp16-sums is for Muse Glimmer with NVFP4 weights, not for route {}",
                    route.name
                ));
            }
            humming_aot.set_file_name("humming-fp16-sums");
        }
        let mut served_model_names = self.served_model_names;
        if served_model_names.is_empty() {
            served_model_names.push(model.clone());
        }
        // `--api-key` goes before the variable; an empty key is none.
        let mut api_keys = self.api_keys;
        if api_keys.is_empty() {
            api_keys.extend(env("VLLM_API_KEY"));
        }
        api_keys.retain(|key| !key.is_empty());
        let devices = self.devices.unwrap_or_else(|| vec![0, 1]);
        let draft = match self.spec {
            None => None,
            Some(spec) => {
                if spec.tp_size.is_some_and(|size| size != devices.len()) {
                    return Err(format!(
                        "--speculative-config: the draft model runs on the target's {} devices",
                        devices.len()
                    ));
                }
                Some(DraftArgs {
                    model_dir: spec.model,
                    num_tokens: spec.num_tokens,
                    metrics: self.draft_metrics,
                })
            }
        };
        let strict = env("VLLM_ENFORCE_STRICT_TOOL_CALLING");
        let strict_tools = strict.map_or(true, |on| {
            matches!(on.to_lowercase().as_str(), "true" | "1")
        });
        Ok(ServerArgs {
            route,
            files: RouteFiles {
                model_dir: PathBuf::from(&model),
                triton_aot: triton_aot.into(),
                humming_aot,
                new_kernels: self.new_kernels.unwrap_or(NewKernels::ALL),
                kv_scales: kv_scales(&env)?,
            },
            devices,
            host: self.host,
            port: self.port.unwrap_or(8000),
            model,
            served_model_names,
            api_keys,
            allowed_origins: self.allowed_origins.unwrap_or_else(|| vec!["*".into()]),
            kv_memory: match self.kv_bytes {
                Some(bytes) => KvMemory::Bytes(bytes),
                // `resolved_gpu_memory_utilization`.
                None => KvMemory::Utilization(self.utilization.unwrap_or(0.92)),
            },
            prefill_pace: PrefillPace {
                token_threshold: (self.long_prefill_token_threshold)
                    .unwrap_or(PrefillPace::OFF.token_threshold),
                schedule_interval: (self.prefill_schedule_interval)
                    .unwrap_or(PrefillPace::OFF.schedule_interval),
            },
            draft,
            disable_log_stats: self.disable_log_stats,
            dashboard: !self.disable_dashboard,
            allow_tight_kv: self.allow_tight_kv,
            parsers: ParserConfig {
                format,
                reasoning: self.reasoning_parser.is_some(),
                tools: tool_parser.is_some(),
                strict_tools,
            },
            enable_prompt_tokens_details: self.prompt_tokens_details,
            skip_mm_profiling: self.skip_mm_profiling,
            default_chat_template_kwargs: self.template_kwargs,
            limit_mm_per_prompt: self.media_limits,
            mm_processor_kwargs: self
                .processor_kwargs
                .unwrap_or_else(|| serde_json::json!({})),
            allowed_media_domains: self.media_domains,
            media_loading: Settings::from_env(&env)?,
        })
    }
}

/// What `--speculative-config` says.
#[derive(Debug)]
struct SpecConfig {
    model: PathBuf,
    num_tokens: usize,
    /// `draft_tensor_parallel_size`; the draft runs on all ranks of the
    /// target.
    tp_size: Option<usize>,
}

impl SpecConfig {
    /// The launcher's config for DFlash2 (`build_generated_speculative_config`).
    /// The port has one way to draft: another value than the launcher's is
    /// refused.
    fn parse(text: &str) -> Result<Self, String> {
        let fail = |what: String| format!("--speculative-config: {what}");
        let given: serde_json::Map<String, serde_json::Value> =
            serde_json::from_str(text).map_err(|_| fail(format!("not a JSON object: {text}")))?;
        let only = [
            ("method", serde_json::json!("dflash")),
            ("num_speculative_tokens", serde_json::json!(DFLASH_DRAFTS)),
            ("draft_decode_context_parallel_size", serde_json::json!(1)),
            (
                "draft_load_config",
                serde_json::json!({"load_format": "safetensors"}),
            ),
            ("attention_backend", serde_json::json!("TRITON_ATTN")),
            ("kv_cache_dtype", serde_json::json!("float16")),
            ("draft_sample_method", serde_json::json!("greedy")),
        ];
        let (mut model, mut tp_size) = (None, None);
        for (key, value) in &given {
            match key.as_str() {
                "model" => model = value.as_str().map(PathBuf::from),
                "draft_tensor_parallel_size" => {
                    let size = value.as_u64().and_then(|n| usize::try_from(n).ok());
                    tp_size = Some(size.ok_or_else(|| fail(format!("{key} is {value}")))?);
                }
                _ => match only.iter().find(|(own, _)| own == key) {
                    Some((_, own)) if own == value => {}
                    Some((_, own)) => {
                        return Err(fail(format!("{key} is {value}, the routes have {own}")))
                    }
                    None => return Err(fail(format!("unknown field {key:?}"))),
                },
            }
        }
        for needed in ["method", "num_speculative_tokens"] {
            if !given.contains_key(needed) {
                return Err(fail(format!("{needed} is missing")));
            }
        }
        Ok(Self {
            model: model.ok_or_else(|| fail("no directory of a draft model".into()))?,
            num_tokens: DFLASH_DRAFTS as usize,
            tp_size,
        })
    }
}

/// The number of layers the file of KV scales has to have, if it is set.
const KV_SCALE_LAYERS: &str = "VLLM_SM75_KV_SCALE_EXPECT_LAYERS";

/// `resolve_fp8_kv_scales`: the file of the KV cache's scales. Each rank reads
/// it again; here only its number of layers is compared with the expected one.
fn kv_scales(env: &impl Fn(&str) -> Option<String>) -> Result<Option<PathBuf>, String> {
    let given = |name: &str| env(name).filter(|value| !value.is_empty());
    let file = given(KV_SCALES_VARIABLE).map(PathBuf::from);
    let Some(layers) = given(KV_SCALE_LAYERS) else {
        return Ok(file);
    };
    let Some(path) = &file else {
        return Err(format!("{KV_SCALE_LAYERS} needs {KV_SCALES_VARIABLE}"));
    };
    let layers: usize = number(KV_SCALE_LAYERS, &layers)?;
    let found = KvScales::read(path).map_err(|e| e.to_string())?;
    if found.num_layers() != layers {
        return Err(format!(
            "{KV_SCALE_LAYERS} is {layers}, but {} has {}",
            path.display(),
            found.num_layers()
        ));
    }
    Ok(file)
}

/// `EngramConfig`: `disk_offload` goes before `cpu_offload`, which is on by
/// default. The table does not fit on the GPUs of the routes, and its other
/// fields are for ways the port has not.
fn ngram_rows(text: &str) -> Result<NgramRows, String> {
    let fail = |what: String| format!("--engram-config: {what}");
    let given: serde_json::Map<String, serde_json::Value> =
        serde_json::from_str(text).map_err(|_| fail(format!("not a JSON object: {text}")))?;
    let (mut memory, mut file) = (true, false);
    for (key, value) in &given {
        let on = match (key.as_str(), value) {
            ("dp_shared_memory", serde_json::Value::Null) => false,
            (_, serde_json::Value::Bool(on)) => *on,
            _ => return Err(fail(format!("{key} is {value}"))),
        };
        match key.as_str() {
            "cpu_offload" => memory = on,
            "disk_offload" => file = on,
            "embedding_across_dp" | "dp_shared_memory" | "use_thp" if !on => {}
            "embedding_across_dp" | "dp_shared_memory" | "use_thp" => {
                return Err(fail(format!("{key} is not ported")))
            }
            _ => return Err(fail(format!("unknown field {key:?}"))),
        }
    }
    match (file, memory) {
        (true, _) => Ok(NgramRows::File),
        (false, true) => Ok(NgramRows::Memory),
        (false, false) => Err(fail(
            "the N-gram table in GPU memory (neither disk_offload nor cpu_offload) is not ported"
                .into(),
        )),
    }
}

fn number<T: std::str::FromStr>(flag: &str, text: &str) -> Result<T, String> {
    let number = text.parse();
    number.map_err(|_| format!("{flag}: {text:?} is not a number it takes"))
}

/// The launcher's way to turn a parser off leaves the flag out.
fn parser(flag: &str, name: &str) -> Result<ChatFormat, String> {
    let known = PARSERS.iter().find(|(known, _)| *known == name);
    known.map(|&(_, format)| format).ok_or_else(|| {
        let names = PARSERS.map(|(name, _)| name).join(" and ");
        format!("{flag} {name:?}: the port has {names} only")
    })
}

fn origins(text: &str) -> Result<Vec<String>, String> {
    let list = match loads(text) {
        Ok(Value::List(list)) => list.into_iter().map(|origin| match origin {
            Value::Str(origin) => Some(origin),
            _ => None,
        }),
        _ => return Err(format!("--allowed-origins is not a JSON array: {text}")),
    };
    list.collect::<Option<_>>()
        .ok_or_else(|| format!("--allowed-origins holds more than strings: {text}"))
}

/// The number of items per modality. The model has no audio, so its number
/// limits nothing.
fn media_limits(text: &str) -> Result<MediaLimits, String> {
    let fail =
        || format!("--limit-mm-per-prompt is not a JSON object with a number per modality: {text}");
    let mut limits = MediaLimits::default();
    let given: serde_json::Map<String, serde_json::Value> =
        serde_json::from_str(text).map_err(|_| fail())?;
    for (modality, limit) in given {
        // `{"count": N}` with options for the warm-up, which the port has not.
        let count = limit.get("count").unwrap_or(&limit);
        let count = count.as_u64().and_then(|n| usize::try_from(n).ok());
        let count = count.ok_or_else(fail)?;
        match modality.as_str() {
            "image" => limits.image = count,
            "video" => limits.video = count,
            "audio" => {}
            _ => return Err(fail()),
        }
    }
    Ok(limits)
}

/// `human_readable_int`: `25.6k` is 25,600 and `1K` is 1,024.
fn byte_count(flag: &str, text: &str) -> Result<u64, String> {
    let text = text.trim();
    let (digits, power) = match text.char_indices().last() {
        Some((at, suffix)) => match "kmgt".find(suffix.to_ascii_lowercase()) {
            Some(power) => (&text[..at], power as u32 + 1),
            None => (text, 0),
        },
        None => (text, 0),
    };
    let decimal = text.ends_with(|c: char| c.is_ascii_lowercase());
    let bytes = if decimal {
        let number: f64 = number(flag, digits)?;
        // `int(float(number) * mult)`; out of range it is no count either.
        Some((number * 1000f64.powi(power as i32)) as u64)
    } else {
        number::<u64>(flag, digits)?.checked_mul(1 << (10 * power))
    };
    match bytes {
        Some(bytes) if bytes > 0 => Ok(bytes),
        _ => Err(format!("{flag}: {text:?} is not a number of bytes")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &str, env: &[(&str, &str)]) -> Result<ServerArgs, String> {
        let env = |name: &str| {
            let found = env.iter().find(|(own, _)| *own == name);
            found.map(|(_, value)| (*value).to_owned())
        };
        ServerArgs::parse(args.split_whitespace().map(str::to_owned), env)
    }

    #[test]
    fn the_table_lies_where_the_engram_config_says() {
        let rows = |config: &str| {
            let args = parse(&format!("{DIRS} --engram-config {config}"), &[]);
            args.map(|args| args.route.ngram_rows)
        };
        assert_eq!(parse(DIRS, &[]).unwrap().route.ngram_rows, NgramRows::File);
        // The two the launcher sets, then the defaults of the fields.
        assert_eq!(rows(r#"{"disk_offload":true}"#), Ok(NgramRows::File));
        assert_eq!(
            rows(r#"{"cpu_offload":true,"disk_offload":false}"#),
            Ok(NgramRows::Memory)
        );
        assert_eq!(rows("{}"), Ok(NgramRows::Memory));
        assert_eq!(rows(r#"{"use_thp":false}"#), Ok(NgramRows::Memory));
        for config in [
            "[]",
            r#"{"cpu_offload":false}"#,
            r#"{"cpu_offload":1}"#,
            r#"{"use_thp":true}"#,
            r#"{"offload":true}"#,
        ] {
            assert!(rows(config).is_err(), "{config}");
        }
    }

    const DIRS: &str = "--route fp8kv4x --model /m --triton-aot /t --humming-aot /h";

    #[test]
    fn the_expected_layers_need_a_file_with_as_many() {
        let given = |env: &[(&str, &str)]| parse(DIRS, env).map(|args| args.files.kv_scales);
        assert_eq!(given(&[(KV_SCALE_LAYERS, "")]).unwrap(), None);
        assert!(given(&[(KV_SCALE_LAYERS, "1")]).is_err());

        let path = std::env::temp_dir().join(format!("kv-scales-{}.json", std::process::id()));
        let layer = r#"{"a": {"k_scale": 0.5, "v_scale": 0.5}}"#;
        let head =
            r#""schema": "qwen4_fp8_kv_scales_v1", "kv_cache_dtype": "fp8", "expected_layers": 1"#;
        std::fs::write(&path, format!("{{{head}, \"layers\": {layer}}}")).unwrap();
        let file = path.to_str().unwrap();
        let with = |layers| given(&[(KV_SCALES_VARIABLE, file), (KV_SCALE_LAYERS, layers)]);
        assert_eq!(with("1").unwrap(), Some(path.clone()));
        for wrong in ["2", "0", "one"] {
            assert!(with(wrong).is_err(), "{wrong}");
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn the_scales_of_the_kv_cache_come_from_the_originals_variable() {
        let given = |file| {
            let args = parse(DIRS, &[("VLLM_SM75_KV_SCALE_FILE", file)]);
            args.unwrap().files.kv_scales
        };
        assert_eq!(given("/scales.json"), Some("/scales.json".into()));
        assert_eq!(given(""), None);
        assert_eq!(parse(DIRS, &[]).unwrap().files.kv_scales, None);
    }

    #[test]
    fn defaults_are_those_of_the_reference() {
        let args = parse(DIRS, &[]).unwrap();
        assert_eq!(args.route.name, "fp8kv4x");
        assert_eq!((args.host.as_str(), args.port), ("", 8000));
        assert_eq!(args.devices, [0, 1]);
        assert_eq!(args.served_model_names, ["/m"]);
        assert_eq!(args.allowed_origins, ["*"]);
        assert_eq!(args.kv_memory, KvMemory::Utilization(0.92));
        assert_eq!(args.prefill_pace, PrefillPace::OFF);
        assert_eq!(args.draft, None);
        assert!(!args.disable_log_stats && !args.allow_tight_kv && args.dashboard);
        assert_eq!(args.files.new_kernels, NewKernels::ALL);
        assert!(args.api_keys.is_empty());
        assert!(!args.parsers.reasoning && !args.parsers.tools);
        assert!(args.parsers.strict_tools);
        assert!(!args.enable_prompt_tokens_details);
        assert!(!args.skip_mm_profiling);
        assert!(args.default_chat_template_kwargs.is_empty());
        let limits = args.limit_mm_per_prompt;
        assert_eq!((limits.image, limits.video), (999, 999));
        assert_eq!(args.mm_processor_kwargs, serde_json::json!({}));
        assert!(args.allowed_media_domains.is_empty());
        assert_eq!(args.media_loading.tries, 3);
    }

    #[test]
    fn takes_what_the_launcher_sets() {
        let line = format!(
            "{DIRS} --devices 1,0 --host 127.0.0.1 --port 8123 --served-model-name a b \
             --gpu-memory-utilization 0.95 --allowed-origins [\"http://x\"] \
             --long-prefill-token-threshold 128 --prefill-schedule-interval 4 --enable-prompt-tokens-details \
             --reasoning-parser qwen4 --tool-call-parser qwen4 --enable-auto-tool-choice \
             --default-chat-template-kwargs={{\"enable_thinking\":false}} --api-key k1 k2 \
             --limit-mm-per-prompt {{\"image\":4,\"video\":0,\"audio\":0}} \
             --mm-processor-kwargs {{\"size\":{{\"longest_edge\":1048576}}}} \
             --skip-mm-profiling --allowed-media-domains a.test b.test"
        );
        let args = parse(&line, &[("VLLM_API_KEY", "other")]).unwrap();
        assert_eq!(args.devices, [1, 0]);
        assert_eq!((args.host.as_str(), args.port), ("127.0.0.1", 8123));
        assert_eq!(args.served_model_names, ["a", "b"]);
        assert_eq!(args.kv_memory, KvMemory::Utilization(0.95));
        assert_eq!(args.allowed_origins, ["http://x"]);
        assert_eq!(args.prefill_pace, PrefillPace::V0_3_8);
        assert_eq!(args.api_keys, ["k1", "k2"]);
        assert!(args.enable_prompt_tokens_details);
        assert!(args.skip_mm_profiling);
        assert!(args.parsers.reasoning && args.parsers.tools);
        let kwargs = &args.default_chat_template_kwargs;
        assert_eq!(kwargs.get("enable_thinking"), Some(&Value::Bool(false)));
        let limits = args.limit_mm_per_prompt;
        assert_eq!((limits.image, limits.video), (4, 0));
        let size = &args.mm_processor_kwargs["size"];
        assert_eq!(size["longest_edge"], 1_048_576);
        assert_eq!(args.allowed_media_domains, ["a.test", "b.test"]);
    }

    #[test]
    fn a_mode_sets_the_graphs_of_the_route() {
        let draft =
            r#"--speculative-config {"method":"dflash","model":"/d","num_speculative_tokens":7}"#;
        for (option, mode) in [
            ("", Mode::Safe),
            ("--mode safe", Mode::Safe),
            ("--mode fast", Mode::Fast),
            ("--mode normal", Mode::Normal),
            ("--mode aggressive", Mode::Aggressive),
        ] {
            let args = parse(&format!("{DIRS} {option} {draft}"), &[]).unwrap();
            assert_eq!(args.route.mode(), mode, "{option}");
        }
        for (mode, error) in [
            ("fast", "needs a draft model"),
            ("normal", "needs a draft model"),
            ("turbo", "unknown mode"),
        ] {
            let refused = parse(&format!("{DIRS} --mode {mode}"), &[]).unwrap_err();
            assert!(refused.contains(error), "{refused}");
        }
        // Without a recipe the server ends here, not at the first kernel.
        for mode in ["normal", "aggressive"] {
            let line = format!("{DIRS} --route nvfp4kv --mode {mode} {draft}");
            let refused = parse(&line, &[]).unwrap_err();
            assert!(
                refused.starts_with("route nvfp4kv: no kernels"),
                "{refused}"
            );
        }
    }

    #[test]
    fn takes_the_launchers_draft_model() {
        // What the launcher makes of a DFlash2 profile.
        let config = "{\"method\":\"dflash\",\"num_speculative_tokens\":7,\
                      \"draft_tensor_parallel_size\":2,\"draft_decode_context_parallel_size\":1,\
                      \"draft_load_config\":{\"load_format\":\"safetensors\"},\"model\":\"/d\",\
                      \"attention_backend\":\"TRITON_ATTN\",\"kv_cache_dtype\":\"float16\",\
                      \"draft_sample_method\":\"greedy\"}";
        let line = format!(
            "{DIRS} --speculative-config {config} --per-request-spec-decode-metrics detailed \
             --disable-log-stats --allow-tight-kv --disable-dashboard"
        );
        let args = parse(&line, &[]).unwrap();
        let expected = DraftArgs {
            model_dir: "/d".into(),
            num_tokens: 7,
            metrics: DraftMetricsLevel::Detailed,
        };
        assert_eq!(args.draft, Some(expected));
        assert!(args.disable_log_stats && args.allow_tight_kv && !args.dashboard);
        for (from, to) in [
            ("dflash", "mtp"),
            (":7", ":5"),
            ("size\":2", "size\":1"),
            ("size\":1", "size\":2"),
            ("TRITON_ATTN", "FLASH_ATTN"),
            ("float16", "int8"),
            ("greedy", "sample"),
            ("safetensors", "dummy"),
            ("\"model\":\"/d\",", ""),
            ("\"method\":\"dflash\",", ""),
            ("\"model\"", "\"max_model_len\":1,\"model\""),
        ] {
            let other = config.replacen(from, to, 1);
            assert_ne!(other, config);
            assert!(
                parse(&format!("{DIRS} --speculative-config {other}"), &[]).is_err(),
                "{other}"
            );
        }
    }

    #[test]
    fn the_environment_fills_in() {
        let env = [
            ("RUSTPORT_MODEL_DIR", "/m"),
            ("RUSTPORT_TRITON_AOT", "/t"),
            ("RUSTPORT_HUMMING_AOT", "/h"),
            ("VLLM_API_KEY", "key"),
            ("VLLM_ENFORCE_STRICT_TOOL_CALLING", "False"),
            ("VLLM_MEDIA_FETCH_MAX_RETRIES", "1"),
        ];
        let args = parse("--route fp8kv", &env).unwrap();
        assert_eq!(args.files.humming_aot, PathBuf::from("/h"));
        assert_eq!(args.api_keys, ["key"]);
        assert!(!args.parsers.strict_tools);
        assert_eq!(args.media_loading.tries, 1);
        assert!(parse(DIRS, &[("VLLM_MAX_IMAGE_PIXELS", "x")]).is_err());
        assert!(parse("--route fp8kv", &env[1..]).is_err());
        assert!(parse("--route fp8kv", &env[..2]).is_err());
        let no_key = [("VLLM_API_KEY", "")];
        assert!(parse(DIRS, &no_key).unwrap().api_keys.is_empty());
    }

    #[test]
    fn the_kernels_of_all_routes_in_one_directory() {
        let env = [
            ("RUSTPORT_MODEL_DIR", "/m"),
            ("RUSTPORT_KERNELS", "/k"),
            ("RUSTPORT_HUMMING_AOT", "/h"),
        ];
        let files = parse("--route fp8kv3x", &env[..2]).unwrap().files;
        assert_eq!(files.triton_aot, PathBuf::from("/k/fp8kv3x/triton"));
        assert_eq!(files.humming_aot, PathBuf::from("/k/fp8kv3x/humming"));
        // A directory for one of the two goes before it, given either way.
        let files = parse("--route nvfp4kv --triton-aot /t", &env)
            .unwrap()
            .files;
        assert_eq!(files.triton_aot, PathBuf::from("/t"));
        assert_eq!(files.humming_aot, PathBuf::from("/h"));
        let nothing = [("RUSTPORT_MODEL_DIR", "/m"), ("RUSTPORT_KERNELS", "")];
        assert!(parse("--route fp8kv3x", &nothing).is_err());
    }

    #[test]
    fn sums_in_fp16_are_a_directory_of_their_own() {
        let env = [("RUSTPORT_MODEL_DIR", "/m"), ("RUSTPORT_KERNELS", "/k")];
        let of = |line: &str| parse(line, &env).map(|args| args.files.humming_aot);
        let muse = "--route muse --fp16-sums";
        assert_eq!(of("--route muse"), Ok("/k/muse/humming".into()));
        assert_eq!(of(muse), Ok("/k/muse/humming-fp16-sums".into()));
        let beside = of(&format!("{muse} --humming-aot /h/humming"));
        assert_eq!(beside, Ok("/h/humming-fp16-sums".into()));
        assert!(of("--route fp8kv1x --fp16-sums").is_err());
        assert!(of("--route museint4 --fp16-sums").is_err());
    }

    #[test]
    fn a_route_without_kernels_is_named() {
        let here = env!("CARGO_MANIFEST_DIR");
        let there =
            format!("{DIRS} --triton-aot {here}/src --humming-aot {here}/tests --new-kernels none");
        assert_eq!(parse(&there, &[]).unwrap().check_kernels(), Ok(()));
        let own = parse(&there.replace(" --new-kernels none", ""), &[]).unwrap();
        let refused = own.check_kernels().unwrap_err();
        assert!(refused.starts_with("no kernels of this port"), "{refused}");
        assert!(refused.contains("/own"), "{refused}");
        let part = there.replace("/tests", "/none");
        let refused = parse(&part, &[]).unwrap().check_kernels().unwrap_err();
        assert!(refused.starts_with("no kernels of route "), "{refused}");
        assert!(refused.contains("/none"), "{refused}");
    }

    #[test]
    fn the_tool_parser_needs_auto_tool_choice() {
        let args = parse(&format!("{DIRS} --tool-call-parser qwen4"), &[]).unwrap();
        assert!(!args.parsers.tools);
        assert!(parse(&format!("{DIRS} --enable-auto-tool-choice"), &[]).is_err());
    }

    #[test]
    fn both_parsers_are_of_one_model() {
        let line = |tools: &str| {
            format!(
                "{DIRS} --reasoning-parser muse_glimmer --tool-call-parser {tools} \
                 --enable-auto-tool-choice"
            )
        };
        let args = parse(&line("muse_glimmer"), &[]).unwrap();
        assert_eq!(args.parsers.format, ChatFormat::Muse);
        assert!(args.parsers.reasoning && args.parsers.tools);
        assert!(parse(&line("qwen4"), &[]).is_err());
    }

    #[test]
    fn byte_counts_have_units() {
        let bytes = |text: &str| byte_count("--x", text).ok();
        assert_eq!(bytes("4644454400"), Some(4_644_454_400));
        assert_eq!(bytes("1k"), Some(1000));
        assert_eq!(bytes("1K"), Some(1024));
        assert_eq!(bytes("25.6k"), Some(25_600));
        assert_eq!(bytes(" 4G\n"), Some(4 << 30));
        assert_eq!(bytes("1"), Some(1));
        for wrong in ["", "0", "-1", "1.5G", "x", "G", "20000000T", "é"] {
            assert_eq!(bytes(wrong), None, "{wrong:?}");
        }
        let line = format!("{DIRS} --gpu-memory-utilization 0.9 --kv-cache-memory-bytes 2G");
        let args = parse(&line, &[]).unwrap();
        assert_eq!(args.kv_memory, KvMemory::Bytes(2 << 30));
        let all = parse(&format!("{DIRS} --gpu-memory-utilization 1"), &[]).unwrap();
        assert_eq!(all.kv_memory, KvMemory::Utilization(1.0));
    }

    #[test]
    fn refuses_what_it_does_not_have() {
        for wrong in [
            "--route other",
            "--port 70000",
            "--port",
            "--devices 0,x",
            "--gpu-memory-utilization 1.5",
            "--gpu-memory-utilization 0",
            "--reasoning-parser qwen3",
            "--tool-call-parser hermes",
            "--allowed-origins *",
            "--allowed-origins [1]",
            "--default-chat-template-kwargs []",
            "--enable-prompt-tokens-details=1",
            "--served-model-name --port 1",
            "--speculative-config {}",
            "--speculative-config 7",
            "--per-request-spec-decode-metrics all",
            "--limit-mm-per-prompt 4",
            "--limit-mm-per-prompt {\"image\":-1}",
            "--limit-mm-per-prompt {\"smell\":1}",
            "--mm-processor-kwargs []",
            "--allowed-media-domains",
            "stray",
        ] {
            assert!(parse(&format!("{DIRS} {wrong}"), &[]).is_err(), "{wrong}");
        }
    }
}
