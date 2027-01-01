// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! What the golden tests share. Not every test uses all of it.
#![allow(dead_code)]

use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::{Arc, OnceLock};
use std::task::{Context, Poll};

use axum::body::{Body, HttpBody};
use axum::http::Request;
use axum::response::Response;
use fancy_regex::{Regex, RegexBuilder};
use futures_util::task::noop_waker;
use serde_json::{json, Value as Json};
use vllm_media::load::Settings;
use vllm_runner::engine::{engine_channels, EngineInbox};
use vllm_runner::request::RouteSampling;
use vllm_server::{handle, image_processor, Frontend, MediaConfig, ServerConfig, Service};
use vllm_text::parser::ParserConfig;
use vllm_text::pyjson::{Dict, Value};
use vllm_text::{ChatFormat, MediaLimits};

pub fn env(name: &str) -> PathBuf {
    std::env::var(name)
        .unwrap_or_else(|_| panic!("{name} (run through scripts/cargo-in-reference.sh)"))
        .into()
}

/// The lines of a golden of the reference's HTTP server.
pub fn lines(file: &str, count: usize) -> Vec<Json> {
    let path = env("RUSTPORT_GOLDEN_DIR").join("p5-http/out").join(file);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let cases: Vec<Json> = text
        .lines()
        .map(|line| {
            // Python writes `-Infinity` for a logprob.
            serde_json::from_str(line).unwrap_or_else(|_| {
                serde_json::from_str(&line.replace(", -Infinity]", ", \"-inf\"]")).unwrap()
            })
        })
        .collect();
    // Other cases than the tests' own (`GOLDEN_SEED`) are as many as they are.
    let other = std::env::var_os("RUSTPORT_DAMAGE_GOLDENS").is_some();
    assert!(
        other || cases.len() == count,
        "{file}: {} cases",
        cases.len()
    );
    cases
}

/// Splits `items` over the cores and runs `check` on each part.
pub fn in_parallel<T: Sync>(items: &[T], check: impl Fn(&[T]) + Sync) {
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    std::thread::scope(|scope| {
        for part in items.chunks(items.len().div_ceil(threads)) {
            scope.spawn(|| check(part));
        }
    });
}

/// The bytes of a request; the goldens hold them as Latin-1.
pub fn body(case: &Json) -> Vec<u8> {
    let text = case["body"].as_str().unwrap();
    text.chars().map(|c| u8::try_from(c).unwrap()).collect()
}

/// The headers of a golden's request or response.
pub fn headers_of(pairs: &Json) -> Vec<(&str, &str)> {
    let pairs = pairs.as_array().unwrap();
    pairs
        .iter()
        .map(|pair| (pair[0].as_str().unwrap(), pair[1].as_str().unwrap()))
        .collect()
}

/// Without the time and the random ids, as the goldens are.
pub fn normal(text: &str) -> String {
    static PATTERNS: OnceLock<[(Regex, &str); 2]> = OnceLock::new();
    let patterns = PATTERNS.get_or_init(|| {
        [
            (r#""created":( ?)\d{10}"#, r#""created":${1}0"#),
            (
                r"\b(cmpl|chatcmpl|chatcmpl-tool|modelperm)-[0-9a-f]{16}\b",
                "${1}-R",
            ),
        ]
        .map(|(pattern, with)| {
            // Some answers have megabytes.
            let mut pattern = RegexBuilder::new(pattern);
            (pattern.backtrack_limit(usize::MAX).build().unwrap(), with)
        })
    });
    patterns
        .iter()
        .fold(text.to_owned(), |text, (pattern, with)| {
            pattern.replace_all(&text, *with).into_owned()
        })
}

/// The route's settings for requests, from the checkpoint.
pub fn route() -> RouteSampling {
    let model = env("RUSTPORT_MODEL_DIR");
    RouteSampling::from_model_dir(&model, 248_320, 262_144).unwrap()
}

/// The settings of a golden, whose first line is `first`.
pub fn config_of(config: &str, first: &Json) -> ServerConfig {
    let mut defaults = Dict::new();
    if config == "plain" {
        defaults.insert("enable_thinking", Value::Bool(false));
    }
    ServerConfig {
        served_model_names: texts(&first["names"]),
        model: first["root"].as_str().unwrap().to_owned(),
        system_fingerprint: first["fingerprint"].as_str().unwrap().to_owned(),
        chat_format: ChatFormat::Qwen4,
        parsers: ParserConfig {
            format: ChatFormat::Qwen4,
            reasoning: config != "plain",
            tools: config == "tools",
            strict_tools: true,
        },
        default_chat_template_kwargs: defaults,
        enable_prompt_tokens_details: config != "plain",
        speculative_decoding: config == "drafts",
        log_stats: true,
        allowed_origins: vec!["*".into()],
        api_keys: Vec::new(),
        media: media(),
        dashboard: None,
    }
}

/// The server of Muse Glimmer.
pub fn muse_config() -> ServerConfig {
    let model = env("RUSTPORT_MODEL_DIR_MUSE");
    ServerConfig {
        served_model_names: vec!["muse".to_owned()],
        model: model.to_str().unwrap().to_owned(),
        system_fingerprint: "F".to_owned(),
        chat_format: ChatFormat::Muse,
        parsers: ParserConfig {
            format: ChatFormat::Muse,
            reasoning: true,
            tools: true,
            strict_tools: true,
        },
        default_chat_template_kwargs: Dict::new(),
        enable_prompt_tokens_details: true,
        speculative_decoding: false,
        log_stats: true,
        allowed_origins: vec!["*".into()],
        api_keys: Vec::new(),
        media: MediaConfig {
            processor: image_processor(&model, &json!({})).unwrap(),
            ..media()
        },
        dashboard: None,
    }
}

pub fn muse_route() -> RouteSampling {
    let model = env("RUSTPORT_MODEL_DIR_MUSE");
    RouteSampling::from_model_dir(&model, 202_048, 262_144).unwrap()
}

/// What the goldens' server does with images: the launcher's options, and one
/// try per download.
pub fn media() -> MediaConfig {
    let options = json!({"size": {"shortest_edge": 65536, "longest_edge": 1_048_576}});
    let only_once = |name: &str| (name == "VLLM_MEDIA_FETCH_MAX_RETRIES").then(|| "1".to_owned());
    MediaConfig {
        limits: MediaLimits {
            image: 64,
            video: 0,
        },
        processor: image_processor(&env("RUSTPORT_MODEL_DIR"), &options).unwrap(),
        loading: Settings::from_env(only_once).unwrap(),
        allowed_domains: Vec::new(),
        encoder_cache_size: 4096,
    }
}

pub fn texts(v: &Json) -> Vec<String> {
    let list = v.as_array().unwrap();
    list.iter()
        .map(|v| v.as_str().unwrap().to_owned())
        .collect()
}

/// A server, and the engine's end of its channel.
pub fn start(config: ServerConfig, route: &RouteSampling) -> (Arc<Service>, EngineInbox) {
    let (client, inbox, _events) = engine_channels();
    let name = config.served_model_names[0].clone();
    let frontend = Frontend::new(route.tokenizer().clone(), client, 262_144, &name);
    (Service::new(config, route.clone(), frontend), inbox)
}

/// A request to the server and what came back, driven without a runtime: it
/// runs as far as it can whenever it is polled.
pub struct Exchange {
    answer: Option<Pin<Box<dyn Future<Output = Response>>>>,
    body: Option<Body>,
    pub status: u16,
    pub headers: Vec<(String, String)>,
    /// The pieces of the body with the step they came with.
    pub pieces: Vec<(u64, String)>,
}

impl Exchange {
    /// Sends the request of a golden and runs it as far as it goes without
    /// the engine.
    pub fn new(service: &Arc<Service>, method: &str, case: &Json) -> Self {
        let uri = case["path"].as_str().unwrap();
        let mut request = Request::builder().method(method).uri(uri);
        for (name, value) in headers_of(&case["sent_headers"]) {
            request = request.header(name, value);
        }
        let request = request.body(Body::from(body(case))).unwrap();
        let mut exchange = Self {
            answer: Some(Box::pin(handle(service.clone(), request))),
            body: None,
            status: 0,
            headers: Vec::new(),
            pieces: Vec::new(),
        };
        exchange.poll(0);
        exchange
    }

    pub fn poll(&mut self, step: u64) {
        let waker = noop_waker();
        let mut context = Context::from_waker(&waker);
        if let Some(answer) = &mut self.answer {
            let Poll::Ready(response) = answer.as_mut().poll(&mut context) else {
                return;
            };
            self.answer = None;
            self.status = response.status().as_u16();
            self.headers = response
                .headers()
                .iter()
                .map(|(name, value)| (name.to_string(), value.to_str().unwrap().to_owned()))
                .collect();
            self.body = Some(response.into_body());
        }
        while let Some(body) = &mut self.body {
            match Pin::new(body).poll_frame(&mut context) {
                Poll::Pending => return,
                Poll::Ready(None) => self.body = None,
                Poll::Ready(Some(frame)) => {
                    let data = frame.unwrap().into_data().unwrap();
                    if !data.is_empty() {
                        let text = String::from_utf8(data.to_vec()).unwrap();
                        self.pieces.push((step, text));
                    }
                }
            }
        }
    }

    /// The client closes the connection.
    pub fn leave(&mut self) {
        self.answer = None;
        self.body = None;
    }

    pub fn is_over(&self) -> bool {
        self.answer.is_none() && self.body.is_none()
    }

    pub fn text(&self) -> String {
        self.pieces.iter().map(|(_, text)| text.as_str()).collect()
    }

    pub fn header(&self, name: &str) -> Option<&str> {
        let own = self.headers.iter().find(|(own, _)| own == name);
        own.map(|(_, value)| value.as_str())
    }

    pub fn failed_in_stream(&self) -> bool {
        let text = self.text();
        text.contains("data: {\"error\":") && text.ends_with("data: [DONE]\n\n")
    }

    /// The difference to the response of a golden.
    pub fn differs(&self, case: &Json) -> Option<String> {
        if !self.is_over() {
            return Some(format!("does not end\ngot  {}", self.text()));
        }
        if Some(u64::from(self.status)) != case["status"].as_u64() {
            return Some(format!(
                "status {}, want {}\ngot  {}\nwant {}",
                self.status,
                case["status"],
                self.text(),
                case["chunks"]
            ));
        }
        for (name, want) in headers_of(&case["headers"]) {
            if self.header(&name.to_lowercase()) != Some(want) {
                return Some(format!(
                    "header {name}: got {:?}, want {want}",
                    self.header(name)
                ));
            }
        }
        let want = case["chunks"].as_array().unwrap();
        for (i, want) in want.iter().enumerate() {
            let (step, text) = (want[0].as_u64().unwrap(), want[1].as_str().unwrap());
            let got = self.pieces.get(i).map(|(step, text)| (*step, normal(text)));
            if got.as_ref().map(|(step, text)| (*step, text.as_str())) != Some((step, text)) {
                return Some(match got {
                    Some((own, got)) => {
                        difference(&format!("piece {i}, step {own} for {step}"), &got, text)
                    }
                    None => format!("piece {i} is missing: {text}"),
                });
            }
        }
        (self.pieces.len() > want.len())
            .then(|| format!("{} pieces, want {}", self.pieces.len(), want.len()))
    }
}

/// Two texts from shortly before the place where they differ.
fn difference(what: &str, got: &str, want: &str) -> String {
    let common = got.chars().zip(want.chars()).take_while(|(a, b)| a == b);
    let skip = common.count().saturating_sub(60);
    let cut = |text: &str| -> String { text.chars().skip(skip).take(300).collect() };
    format!("{what}\ngot  {}\nwant {}", cut(got), cut(want))
}
