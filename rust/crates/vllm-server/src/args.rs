// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The command line of `rustport-server`: the flags of the reference's
//! `vllm serve` that the launcher sets and the port has a use for, with
//! their names and defaults, and what only the port needs (the route, its
//! precompiled kernels, the devices).

use std::path::PathBuf;

use vllm_media::load::Settings;
use vllm_runner::rank::RouteFiles;
use vllm_runner::route::Route;
use vllm_text::parser::ParserConfig;
use vllm_text::pyjson::{loads, Dict, Value};
use vllm_text::MediaLimits;

pub const USAGE: &str = "usage: rustport-server --route ROUTE
    [--model DIR] [--triton-aot DIR] [--humming-aot DIR] [--devices 0,1]
    [--host ADDRESS] [--port 8000] [--served-model-name NAME...] [--api-key KEY...]
    [--allowed-origins JSON] [--gpu-memory-utilization 0.92 | --kv-cache-memory-bytes N]
    [--long-prefill-token-threshold 0] [--reasoning-parser qwen4]
    [--tool-call-parser qwen4 --enable-auto-tool-choice] [--enable-prompt-tokens-details]
    [--default-chat-template-kwargs JSON] [--limit-mm-per-prompt JSON]
    [--mm-processor-kwargs JSON] [--skip-mm-profiling] [--allowed-media-domains DOMAIN...]
ROUTE is fp8kv1x, fp8kv2x, fp8kv3x, fp8kv4x, int4align or nvfp4kv, set up as the launcher
does; fp8kv and int4 are fp8kv1x and int4align without prefix caching.
The directories default to RUSTPORT_MODEL_DIR, RUSTPORT_TRITON_AOT and RUSTPORT_HUMMING_AOT,
the key to VLLM_API_KEY. The limits for loading images are the reference's variables
(VLLM_IMAGE_FETCH_TIMEOUT, VLLM_MAX_IMAGE_PIXELS and so on). Unless PYTORCH_ALLOC_CONF or
PYTORCH_CUDA_ALLOC_CONF says otherwise, the GPU memory is in expandable segments.";

/// The parser of the route's model, for reasoning and for tools.
const PARSER: &str = "qwen4";

/// How large the KV cache of a rank gets.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum KvMemory {
    /// `--gpu-memory-utilization`: what it leaves of the memory.
    Utilization(f64),
    /// `--kv-cache-memory-bytes`, which goes before the utilization.
    Bytes(u64),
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
    pub long_prefill_token_threshold: usize,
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
    model: Option<String>,
    triton_aot: Option<String>,
    humming_aot: Option<String>,
    devices: Option<Vec<i32>>,
    host: String,
    port: Option<u16>,
    served_model_names: Vec<String>,
    api_keys: Vec<String>,
    allowed_origins: Option<Vec<String>>,
    utilization: Option<f64>,
    kv_bytes: Option<u64>,
    long_prefill_token_threshold: usize,
    reasoning_parser: bool,
    tool_parser: bool,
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
            "--model" => self.model = Some(first()?),
            "--triton-aot" => self.triton_aot = Some(first()?),
            "--humming-aot" => self.humming_aot = Some(first()?),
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
                self.long_prefill_token_threshold = number(flag, &first()?)?;
            }
            "--reasoning-parser" => self.reasoning_parser = known_parser(flag, &first()?)?,
            "--tool-call-parser" => self.tool_parser = known_parser(flag, &first()?)?,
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
        let route = self
            .route
            .ok_or_else(|| format!("--route is required\n{USAGE}"))?;
        if self.auto_tool_choice && !self.tool_parser {
            return Err("--enable-auto-tool-choice requires --tool-call-parser".into());
        }
        let model = need(self.model, "--model", "RUSTPORT_MODEL_DIR")?;
        let triton_aot = need(self.triton_aot, "--triton-aot", "RUSTPORT_TRITON_AOT")?;
        let humming_aot = need(self.humming_aot, "--humming-aot", "RUSTPORT_HUMMING_AOT")?;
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
        let strict = env("VLLM_ENFORCE_STRICT_TOOL_CALLING");
        let strict_tools = strict.map_or(true, |on| {
            matches!(on.to_lowercase().as_str(), "true" | "1")
        });
        Ok(ServerArgs {
            route,
            files: RouteFiles {
                model_dir: PathBuf::from(&model),
                triton_aot: triton_aot.into(),
                humming_aot: humming_aot.into(),
            },
            devices: self.devices.unwrap_or_else(|| vec![0, 1]),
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
            long_prefill_token_threshold: self.long_prefill_token_threshold,
            parsers: ParserConfig {
                reasoning: self.reasoning_parser,
                // Without `--enable-auto-tool-choice` the reference does not
                // look at the tool parser.
                tools: self.tool_parser && self.auto_tool_choice,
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

fn number<T: std::str::FromStr>(flag: &str, text: &str) -> Result<T, String> {
    let number = text.parse();
    number.map_err(|_| format!("{flag}: {text:?} is not a number it takes"))
}

fn known_parser(flag: &str, name: &str) -> Result<bool, String> {
    match name {
        PARSER => Ok(true),
        // The launcher's way to turn it off leaves the flag out.
        other => Err(format!("{flag} {other:?}: the route has {PARSER:?} only")),
    }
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

    const DIRS: &str = "--route fp8kv4x --model /m --triton-aot /t --humming-aot /h";

    #[test]
    fn defaults_are_those_of_the_reference() {
        let args = parse(DIRS, &[]).unwrap();
        assert_eq!(args.route.name, "fp8kv4x");
        assert_eq!((args.host.as_str(), args.port), ("", 8000));
        assert_eq!(args.devices, [0, 1]);
        assert_eq!(args.served_model_names, ["/m"]);
        assert_eq!(args.allowed_origins, ["*"]);
        assert_eq!(args.kv_memory, KvMemory::Utilization(0.92));
        assert_eq!(args.long_prefill_token_threshold, 0);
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
             --long-prefill-token-threshold 2048 --enable-prompt-tokens-details \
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
        assert_eq!(args.long_prefill_token_threshold, 2048);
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
        let no_key = [("VLLM_API_KEY", "")];
        assert!(parse(DIRS, &no_key).unwrap().api_keys.is_empty());
    }

    #[test]
    fn the_tool_parser_needs_auto_tool_choice() {
        let args = parse(&format!("{DIRS} --tool-call-parser qwen4"), &[]).unwrap();
        assert!(!args.parsers.tools);
        assert!(parse(&format!("{DIRS} --enable-auto-tool-choice"), &[]).is_err());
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
