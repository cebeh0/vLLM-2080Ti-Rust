// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Whole exchanges with requests that nobody has recorded, and an engine
//! that answers with any tokens (see `vllm-text/tests/common/damage.rs`).
//! Which answer is the right one, `requests.rs` and `serve.rs` know.

mod common;
#[path = "../../vllm-text/tests/common/damage.rs"]
mod damage;

use std::sync::{Arc, LazyLock};
use std::time::Duration;

use common::{config_of, env, muse_config, muse_route, route, start, Exchange};
use damage::Random;
use serde_json::{json, Map, Value as Json};
use vllm_core::{FinishReason, PrefillStats, StopReason};
use vllm_runner::engine::{EngineCommand, EngineEvent, EngineInbox, EngineRequest, RequestOutput};
use vllm_runner::request::RouteSampling;
use vllm_runner::runner::PromptLogprobs;
use vllm_server::{ServerConfig, Service};
use vllm_text::Tokenizer;

const MODEL: &str = "Qwen4-35B-A3B-UNCENSORED-NVFP4";

const CONFIGS: [&str; 5] = ["launcher", "drafts", "plain", "tools", "muse"];

const PATHS: [&str; 4] = [
    "/v1/chat/completions",
    "/v1/completions",
    "/tokenize",
    "/detokenize",
];

const OTHER_PATHS: [&str; 12] = [
    "/",
    "/health",
    "/metrics",
    "/v1/models",
    "/v1/models/",
    "/version",
    "/ping",
    "/dashboard",
    "/v1/chat/completions/",
    "/v1//completions",
    "/%00",
    "/tokenize?a=%ff&b",
];

const CONTENT_TYPES: [&str; 8] = [
    "application/json",
    "application/json; charset=utf-8",
    "text/plain",
    "",
    ";",
    "application/",
    "application/vnd.api+json",
    "multipart/form-data",
];

/// Text a model may write.
const ANSWER: &str = "<think>\nI see, \u{1f600} na\u{ef}ve.\n</think>\n\nHello <tool_call>\n\
    <function=get_weather>\n<parameter=city>\nK\u{f6}ln\n</parameter>\n<parameter=days>\n3\n\
    </parameter>\n</function>\n</tool_call> and {\"name\": \"a\", \"arguments\": {\"b\": [1, \
    null]}} \\n \"quoted\"\n";

/// The bodies of recorded requests by path, which serde_json can read.
static BODIES: LazyLock<Vec<(&str, Vec<Json>)>> = LazyLock::new(|| {
    let files = [
        (PATHS[0], "serve-launcher.jsonl", 3),
        (PATHS[0], "serve-tools.jsonl", 3),
        (PATHS[0], "check-chat.jsonl", 9),
        (PATHS[0], "check-chat2.jsonl", 9),
        (PATHS[0], "images.jsonl", 3),
        (PATHS[1], "serve-drafts.jsonl", 3),
        (PATHS[1], "serve-plain.jsonl", 3),
        (PATHS[1], "check-completion.jsonl", 9),
        (PATHS[2], "check-tokenize.jsonl", 9),
        (PATHS[3], "check-detokenize.jsonl", 2),
    ];
    let dir = env("RUSTPORT_GOLDEN_DIR").join("p5-http/out");
    let read = |(path, file, step)| {
        let text = std::fs::read_to_string(dir.join(file)).unwrap();
        let bodies = text.lines().skip(1).step_by(step).filter_map(|line: &str| {
            // Python writes `-Infinity` for a logprob.
            let case: Json = serde_json::from_str(&line.replace(", -Infinity]", ", 0]")).ok()?;
            if case.get("path").is_some_and(|own| own != path) {
                return None;
            }
            let body: Vec<u8> = case["body"].as_str()?.chars().map(|c| c as u8).collect();
            serde_json::from_slice(&body).ok()
        });
        (path, bodies.collect())
    };
    files.map(read).into()
});

struct Model {
    route: RouteSampling,
    config: ServerConfig,
}

/// The servers of [`CONFIGS`]. They ask nobody for images.
static MODELS: LazyLock<Vec<Model>> = LazyLock::new(|| {
    vllm_sys::library::load_reference_libraries(std::path::Path::new(
        vllm_sys::library::DEFAULT_SITE_PACKAGES,
    ))
    .unwrap();
    let first = json!({"names": [MODEL], "root": MODEL, "fingerprint": "F"});
    let own = route();
    CONFIGS
        .map(|name| {
            let (mut config, route) = match name {
                "muse" => (muse_config(), muse_route()),
                name => (config_of(name, &first), own.clone()),
            };
            config.served_model_names = vec![MODEL.to_owned()];
            config.media.allowed_domains = vec!["nowhere.invalid".to_owned()];
            Model { route, config }
        })
        .into()
});

/// Adds a list about as long as the sampler has room for.
fn long_list(random: &mut Random, body: &mut Map<String, Json>) {
    let ids = |random: &mut Random, room: usize| {
        let count = room - 3 + random.below(7);
        (0..count as i64).map(|n| 100 + n).collect::<Vec<_>>()
    };
    match random.below(4) {
        0 => body.insert("allowed_token_ids".into(), json!(ids(random, 1024))),
        1 => {
            let ids = ids(random, 1024);
            let bias: Map<_, _> = ids.iter().map(|id| (id.to_string(), json!(1))).collect();
            body.insert("logit_bias".into(), bias.into())
        }
        2 => {
            body.insert("min_tokens".into(), random.below(2).into());
            body.insert("stop_token_ids".into(), json!(ids(random, 128)))
        }
        _ => {
            let words = (0..1 + random.below(70))
                .map(|n| format!("{n} {}", "a b ".repeat(random.size(300))))
                .collect::<Vec<_>>();
            body.insert("bad_words".into(), json!(words))
        }
    };
}

/// Panics if the workers would fail on the request, which would end the
/// server.
fn check_for_the_workers(request: &EngineRequest) {
    let params = &request.params;
    params.verify_sampler_limits().unwrap();
    let fits = |n: i64| i32::try_from(n).unwrap();
    let len = request.prompt_token_ids.len() as i64;
    fits(len + params.min_tokens);
    fits(len + params.max_tokens.unwrap());
    for ids in [
        &request.prompt_token_ids,
        &params.stop_token_ids,
        params.allowed_token_ids.as_ref().unwrap_or(&Vec::new()),
    ] {
        assert!(ids.iter().all(|&id| fits(id) >= 0));
    }
}

#[derive(Debug)]
struct Case {
    config: usize,
    method: &'static str,
    path: String,
    headers: Vec<(&'static str, &'static str)>,
    body: String,
    /// What the engine does follows from it.
    engine: u64,
}

fn case(random: &mut Random) -> Case {
    let (path, bodies) = random.pick(&BODIES);
    let mut body = random.pick(bodies).clone();
    if random.percent(85) {
        damage::json(random, &mut body, bodies);
    }
    // Few ask for something the engine refuses, so that it gets to work.
    if let Some(body) = body.as_object_mut().filter(|_| random.percent(90)) {
        body.remove("model");
        body.remove("truncate_prompt_tokens");
        if random.percent(50) {
            body.insert("stream".into(), random.percent(70).into());
        }
        if random.percent(30) {
            body.insert(
                "logprobs".into(),
                if *path == PATHS[0] {
                    json!(true)
                } else {
                    json!(3)
                },
            );
        }
        if random.percent(4) {
            long_list(random, body);
        }
    }
    let text = body.to_string().into_bytes();
    let text = if random.percent(8) {
        damage::bytes(random, &text, &[])
    } else {
        text
    };
    let path = match random.below(40) {
        0 => *random.pick(&OTHER_PATHS),
        1 => *random.pick(&PATHS),
        _ => path,
    };
    Case {
        config: random.below(CONFIGS.len()),
        method: if random.percent(97) {
            "POST"
        } else {
            random.pick(&["GET", "PUT", "OPTIONS"])
        },
        path: path.to_owned(),
        headers: if random.percent(95) {
            vec![("content-type", "application/json")]
        } else {
            vec![
                ("content-type", *random.pick(&CONTENT_TYPES)),
                ("x-request-id", "a\"b"),
            ]
        },
        body: text.into_iter().map(char::from).collect(),
        engine: random.next(),
    }
}

/// A request in the engine, and the tokens it still writes.
struct Running {
    request: EngineRequest,
    left: Vec<i64>,
    started: bool,
}

fn log(random: &mut Random) -> f64 {
    match random.below(6) {
        0 => f64::NEG_INFINITY,
        1 => 0.0,
        _ => -(random.below(20_000) as f64) / 977.0,
    }
}

impl Running {
    fn new(request: EngineRequest, tokenizer: &Tokenizer, random: &mut Random) -> Self {
        let text = damage::text(random, ANSWER, &["</think>", "<tool_call>", "\n"]);
        let mut left: Vec<i64> = tokenizer
            .encode(&text, true)
            .unwrap()
            .into_iter()
            .map(i64::from)
            .collect();
        for _ in 0..random.size(4) {
            left.insert(
                random.below(left.len() + 1),
                random.below(tokenizer.vocab_size()) as i64,
            );
        }
        left.truncate(
            request
                .params
                .max_tokens
                .map_or(usize::MAX, |most| most as usize)
                .max(1),
        );
        if left.is_empty() {
            left.push(0);
        }
        left.reverse();
        Self {
            request,
            left,
            started: false,
        }
    }

    /// The output of a step.
    fn step(&mut self, random: &mut Random) -> RequestOutput {
        let count = (1 + random.size(8)).min(self.left.len());
        let tokens: Vec<i64> = self
            .left
            .split_off(self.left.len() - count)
            .into_iter()
            .rev()
            .collect();
        let params = &self.request.params;
        let others: Option<Vec<i64>> = match (&params.logprob_token_ids, params.logprobs) {
            (Some(ids), _) => Some(ids.clone()),
            (None, top) => top.map(|top| (0..top).map(|id| id * 31).collect()),
        };
        let logprobs = others.map_or_else(Vec::new, |others| {
            let row = |&token: &i64| {
                let row = std::iter::once(&token).chain(&others);
                row.map(|&id| (id, log(random))).collect()
            };
            tokens.iter().map(row).collect()
        });
        let prompt = self.request.prompt_token_ids.clone();
        let first = !std::mem::replace(&mut self.started, true);
        let finish = self.left.is_empty().then(|| {
            *random.pick(&[
                FinishReason::Stop,
                FinishReason::Stop,
                FinishReason::Length,
                FinishReason::Abort,
            ])
        });
        RequestOutput {
            request_id: self.request.id.clone(),
            stop_reason: (finish == Some(FinishReason::Stop) && random.percent(30))
                .then(|| StopReason::Token(tokens[tokens.len() - 1] as u32)),
            new_token_ids: tokens,
            finish_reason: finish,
            prefill_stats: first.then_some(PrefillStats {
                num_prompt_tokens: prompt.len(),
                num_cached_tokens: prompt.len() / 2,
                num_cache_creation_tokens: 0,
            }),
            logprobs,
            prompt_logprobs: params.prompt_logprobs.filter(|_| first).map(|top| {
                let width = 1 + top as usize;
                let rows = prompt.len().saturating_sub(1);
                let row = |&token: &i64| {
                    std::iter::once(token).chain((1..width as i64).map(|id| id * 17))
                };
                PromptLogprobs {
                    width,
                    token_ids: prompt.iter().skip(1).flat_map(row).collect(),
                    logprobs: (0..rows * width).map(|_| log(random) as f32).collect(),
                    ranks: vec![1; rows],
                }
            }),
            records: Vec::new(),
            draft_metrics: None,
        }
    }
}

/// Polls until `exchange` waits for the engine or is over. Images are read
/// by other threads.
fn settle(
    exchange: &mut Exchange,
    inbox: &EngineInbox,
    running: &mut Vec<Running>,
    model: &Model,
    random: &mut Random,
) {
    loop {
        exchange.poll(0);
        let before = running.len();
        while let Some(command) = inbox.try_command() {
            match command {
                EngineCommand::Add(request) => {
                    check_for_the_workers(&request);
                    running.push(Running::new(*request, model.route.tokenizer(), random));
                }
                EngineCommand::Abort(ids) => running.retain(|own| !ids.contains(&own.request.id)),
            }
        }
        if exchange.is_over() || (!running.is_empty() && running.len() == before) {
            return;
        }
        if running.is_empty() {
            std::thread::sleep(Duration::from_micros(200));
        }
    }
}

fn play(case: &Case) -> Result<&'static str, String> {
    let model = &MODELS[case.config];
    let (service, inbox): (Arc<Service>, EngineInbox) = start(model.config.clone(), &model.route);
    let random = &mut Random::new(case.engine, 0);
    let request = json!({
        "path": case.path, "sent_headers": case.headers, "body": case.body,
    });
    let mut exchange = Exchange::new(&service, case.method, &request);
    let mut running = Vec::new();
    settle(&mut exchange, &inbox, &mut running, model, random);
    let asked = !running.is_empty();
    while !running.is_empty() {
        // Some get no token in a step.
        let all = random.percent(50);
        let mut outputs = Vec::new();
        for own in &mut running {
            if all || random.percent(50) {
                outputs.push(own.step(random));
            }
        }
        running.retain(|own| !own.left.is_empty());
        service.frontend().handle(EngineEvent::Outputs(outputs));
        exchange.poll(1);
        while let Some(command) = inbox.try_command() {
            if let EngineCommand::Abort(ids) = command {
                running.retain(|own| !ids.contains(&own.request.id));
            }
        }
    }
    exchange.poll(2);
    if !exchange.is_over() {
        return Err("does not end".into());
    }
    if !service.frontend().is_idle() {
        return Err("something is left of the request".into());
    }
    let text = exchange.text();
    let page = json!({"path": "/metrics", "sent_headers": [], "body": ""});
    if random.percent(5) && Exchange::new(&service, "GET", &page).status != 200 {
        return Err("no metrics afterwards".into());
    }
    // The reference has no better answer to these.
    const ERRORS: [&str; 8] = [
        "\"'Invalid token for decoding: ",
        "object has no attribute 'get'\"",
        "\"'function'\"",
        "\"'name'\"",
        // An echo of no message.
        "\"list index out of range\"",
        // An echo of a message with an image.
        "\"'text'\"",
        "\"Failed to apply prompt replacement for mm_items['image'][",
        "\"Only base64 data URLs are supported for now.\"",
    ];
    if exchange.status >= 500 && ERRORS.iter().any(|error| text.contains(error)) {
        return Ok("error of the server");
    }
    if exchange.status >= 500 {
        return Err(format!("status {}: {text}", exchange.status));
    }
    let kind = exchange.header("content-type").unwrap_or_default();
    if kind.starts_with("text/event-stream") {
        let Some(events) = text.strip_suffix("data: [DONE]\n\n") else {
            return Err("the stream has no end".into());
        };
        for event in events.split_terminator("\n\n") {
            let data = event
                .strip_prefix("data: ")
                .ok_or("something else than an event")?;
            serde_json::from_str::<Json>(data).map_err(|e| format!("event: {e}"))?;
        }
        return Ok(if exchange.failed_in_stream() {
            "stream with an error"
        } else {
            "stream"
        });
    }
    if kind.starts_with("application/json") {
        serde_json::from_str::<Json>(&text).map_err(|e| format!("answer: {e}"))?;
    }
    Ok(match (exchange.status, asked) {
        (200, true) => "answer",
        (200, false) => "answer without the engine",
        _ => "refused",
    })
}

/// Every request gets an answer that can be read, and leaves nothing behind.
#[test]
fn requests() {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .build()
        .unwrap();
    LazyLock::force(&MODELS);
    damage::run("requests", 3000, case, |case| {
        let _context = runtime.enter();
        play(case)
    });
}
