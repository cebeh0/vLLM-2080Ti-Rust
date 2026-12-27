// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! What stands around the answers, against the reference's server: the small
//! routes, wrong methods and paths, CORS, API keys, the metrics page, prompts
//! at the limit of the context and an engine that stopped
//! (`kernels-aot/golden/http_server.py`, parts `misc` and `long`).

mod common;

use std::sync::Arc;
use std::time::Duration;

use axum::body::{to_bytes, Body};
use axum::http::{HeaderMap, Request};
use common::{config_of, headers_of, lines, normal, route, start, texts, Exchange};
use fancy_regex::Regex;
use serde_json::{json, Value as Json};
use vllm_core::FinishReason;
use vllm_runner::engine::{
    Busy, EngineCommand, EngineEvent, EngineInbox, EngineStats, RequestOutput,
};
use vllm_server::{handle, DashboardConfig, Service};

fn json_type() -> Json {
    json!([["content-type", "application/json"]])
}

fn service(origins: &[String], key: Option<&str>) -> (Arc<Service>, EngineInbox) {
    let first = &lines("serve-launcher.jsonl", 2501)[0];
    let mut config = config_of("launcher", first);
    config.allowed_origins = origins.to_vec();
    config.media.limits.video = 1;
    config.api_keys = key.map(str::to_owned).into_iter().collect();
    start(config, &route())
}

/// Every header, with the names as they are sent over the wire in the port.
fn sorted_headers<'a>(headers: impl Iterator<Item = (&'a str, &'a str)>) -> Vec<(String, String)> {
    let mut headers: Vec<_> = headers
        .map(|(name, value)| (name.to_lowercase(), value.to_owned()))
        .collect();
    headers.sort();
    headers
}

/// Status, all headers, body.
fn compare(got: &Exchange, want: &Json) {
    let differs = got.differs(want);
    assert_eq!(differs, None);
    let got = got.headers.iter().map(|(n, v)| (n.as_str(), v.as_str()));
    let want = headers_of(&want["headers"]);
    assert_eq!(sorted_headers(got), sorted_headers(want.into_iter()));
}

#[test]
fn routes_and_middleware() {
    let cases = lines("misc.jsonl", 461);
    let mut servers: Vec<(Json, Arc<Service>, EngineInbox)> = Vec::new();
    let mut checked = 0;
    for (number, case) in (1..).zip(&cases) {
        if case.get("dead").is_some() {
            continue;
        }
        let settings = json!([case["origins"], case["key"]]);
        if servers.last().map(|(own, ..)| own) != Some(&settings) {
            let (service, inbox) = service(&texts(&case["origins"]), case["key"].as_str());
            servers.push((settings, service, inbox));
        }
        let mut case = case.clone();
        // Where the redirects go; the test client of the goldens had the
        // address of the server instead.
        let sent = case["sent_headers"].as_array_mut().unwrap();
        sent.push(json!(["host", "127.0.0.1:8000"]));
        let method = case["method"].as_str().unwrap();
        let got = Exchange::new(&servers.last().unwrap().1, method, &case);
        eprintln!(
            "case {number}: {method} {} {}",
            case["path"], case["sent_headers"]
        );
        if case["path"] == "/metrics" {
            metrics_like(&got, &case);
        } else {
            compare(&got, &case);
        }
        checked += 1;
    }
    assert_eq!((servers.len(), checked), (4, 445));
}

/// Each line of the port's page is one of the reference's. That one has more
/// of them, and is sent without its length.
fn metrics_like(got: &Exchange, want: &Json) {
    assert_eq!(got.status, 200);
    for (name, value) in headers_of(&want["headers"]) {
        assert_eq!(got.header(&name.to_lowercase()), Some(value));
    }
    let time = Regex::new(r"(_created\{.*\}) .*").unwrap();
    let page = |text: &str| time.replace_all(text, "$1 0").into_owned();
    let want = page(want["chunks"][0][1].as_str().unwrap());
    let want: Vec<&str> = want.lines().collect();
    let got = page(&got.text());
    assert!(got.lines().count() > 40);
    for line in got.lines() {
        assert!(want.contains(&line), "{line}");
    }
}

/// The longest prompts, and those that are too long.
#[test]
fn prompts_at_the_limit_of_the_context() {
    let (service, inbox) = service(&["*".into()], None);
    for case in lines("long.jsonl", 73) {
        let count = case["count"].as_u64().unwrap() as usize;
        let mut body = case["fields"].clone();
        if case["text"] == true {
            body["prompt"] = json!("x".repeat(count));
        } else if case["path"] == "/v1/completions" {
            body["prompt"] = json!(vec![5; count]);
        } else {
            let ids = vec![5; count];
            body["messages"] = json!([{"role": "user", "content": "x"}]);
            body["kv_transfer_params"] = json!({"prompt_token_ids": ids});
        }
        let request = json!({
            "path": case["path"], "body": body.to_string(), "sent_headers": json_type(),
        });
        let got = Exchange::new(&service, "POST", &request);
        let what = format!("{} {} {}", case["path"], case["count"], case["fields"]);
        let sent = match inbox.try_command() {
            Some(EngineCommand::Add(request)) => {
                json!([request.prompt_token_ids.len(), request.stop.max_tokens])
            }
            Some(_) => panic!("{what}: another command"),
            None => Json::Null,
        };
        assert_eq!(sent, case["accepted"], "{what}");
        if sent.is_null() {
            assert_eq!(got.differs(&case), None, "{what}");
        } else {
            drop(got);
            assert!(
                matches!(inbox.try_command(), Some(EngineCommand::Abort(_))),
                "{what}"
            );
        }
    }
}

/// The answer to a GET, run with a runtime: the sensors are read on a thread
/// of their own.
fn get(service: &Arc<Service>, path: &str, key: Option<&str>) -> (u16, HeaderMap, String) {
    let mut request = Request::builder().uri(path);
    if let Some(key) = key {
        request = request.header("authorization", format!("Bearer {key}"));
    }
    let request = request.body(Body::empty()).unwrap();
    let runtime = tokio::runtime::Builder::new_current_thread().build();
    runtime.unwrap().block_on(async {
        let response = handle(service.clone(), request).await;
        let (parts, body) = response.into_parts();
        let body = to_bytes(body, usize::MAX).await.unwrap();
        let body = String::from_utf8(body.to_vec()).unwrap();
        (parts.status.as_u16(), parts.headers, body)
    })
}

/// The port's own page: there only if the server has it, and its data only
/// with the key.
#[test]
fn the_status_page() {
    let (without, _inbox) = service(&["*".into()], None);
    for path in ["/dashboard", "/dashboard/", "/dashboard/data"] {
        let (status, _, body) = get(&without, path, None);
        assert_eq!((status, body.as_str()), (404, r#"{"detail":"Not Found"}"#));
    }

    let first = &lines("serve-launcher.jsonl", 2501)[0];
    let mut config = config_of("launcher", first);
    config.api_keys = vec!["sesame".into()];
    config.dashboard = Some(DashboardConfig {
        route: "fp8kv1x".into(),
        mode: "fast".into(),
        cards: vec![0, 1],
    });
    let (service, _inbox) = start(config, &route());
    let (status, headers, page) = get(&service, "/dashboard", None);
    assert_eq!(status, 200);
    assert_eq!(headers["content-type"], "text/html; charset=utf-8");
    let policy = headers["content-security-policy"].to_str().unwrap();
    assert!(policy.starts_with("default-src 'none';"), "{policy}");
    assert!(page.starts_with("<!DOCTYPE html>"));
    assert_eq!(get(&service, "/dashboard/", None).0, 307);
    for key in [None, Some("other")] {
        for path in ["/dashboard/data", "/dashboard/data/"] {
            let (status, _, body) = get(&service, path, key);
            assert_eq!(
                (status, body.as_str()),
                (401, r#"{"error":"Unauthorized"}"#)
            );
        }
    }

    let mut stats = EngineStats {
        running: 1,
        waiting: 2,
        kv_cache_usage: 0.0625,
        busy: Busy {
            all: Duration::from_millis(1500),
            prefill: Duration::from_millis(500),
        },
        ..EngineStats::default()
    };
    stats.totals.prefill_tokens = 4096;
    stats.totals.prefix_cache_queries = 5000;
    stats.totals.prefix_cache_hits = 904;
    stats.totals.preemptions = 3;
    stats.totals.drafts.num_draft_tokens = 70;
    stats.totals.drafts.num_accepted_tokens = 35;
    service.frontend().handle(EngineEvent::Stats(stats));
    let (status, headers, data) = get(&service, "/dashboard/data", Some("sesame"));
    assert_eq!(status, 200);
    assert_eq!(headers["cache-control"], "no-store");
    let data: Json = serde_json::from_str(&data).unwrap();
    let engine = json!({
        "running": 1, "waiting": 2, "kv_cache_usage": 0.0625, "busy_seconds": 1.5,
        "prefill_seconds": 0.5, "prefill_tokens": 4096, "generation_tokens": 0, "prefix_cache_queries": 5000,
        "prefix_cache_hits": 904, "preemptions": 3, "draft_tokens": 70,
        "accepted_draft_tokens": 35,
    });
    assert_eq!(data["engine"], engine);
    assert_eq!(data["model"], first["names"][0]);
    assert_eq!(
        (&data["route"], &data["mode"]),
        (&json!("fp8kv1x"), &json!("fast"))
    );
    assert_eq!(
        (&data["alive"], &data["max_model_len"]),
        (&json!(true), &json!(262_144))
    );
    assert!(data["uptime"].as_f64().unwrap() >= 0.0);
    let machine = &data["machine"];
    assert!(machine["cpu_threads"].as_u64().unwrap() > 0);
    assert!(machine["cpu_busy_ticks"].as_u64() < machine["cpu_ticks"].as_u64());
    assert!(machine["memory_available_bytes"].as_u64() < machine["memory_total_bytes"].as_u64());
    // These tests run without the cards as well as with them.
    let cards = data["cards"].as_array().unwrap();
    match data["cards_error"].as_str() {
        Some(error) => assert!(cards.is_empty() && !error.is_empty()),
        None => {
            assert_eq!(cards.len(), 2);
            for (index, card) in cards.iter().enumerate() {
                assert_eq!(card["index"], index);
                assert!(card["name"].as_str().unwrap().contains("2080 Ti"), "{card}");
                assert!(
                    (10..100).contains(&card["temperature"].as_u64().unwrap()),
                    "{card}"
                );
                assert!(
                    card["memory_total_bytes"].as_u64().unwrap() > 20 << 30,
                    "{card}"
                );
                for value in [
                    "fan",
                    "power_watts",
                    "power_limit_watts",
                    "clock_mhz",
                    "load",
                ] {
                    assert!(card[value].is_number(), "{value} of {card}");
                }
            }
        }
    }

    service.frontend().engine_stopped();
    let (_, _, data) = get(&service, "/dashboard/data", Some("sesame"));
    assert!(data.contains(r#""alive":false"#));
}

#[test]
fn an_engine_that_stops() {
    let (service, _inbox) = service(&["*".into()], None);
    let ask = |path: &str, body: &str| {
        let case = json!({"path": path, "body": body, "sent_headers": json_type()});
        Exchange::new(&service, "POST", &case)
    };
    let mut running = [
        ask("/v1/completions", r#"{"prompt": [1, 2]}"#),
        ask("/v1/completions", r#"{"prompt": [1], "stream": true}"#),
        ask(
            "/v1/chat/completions",
            r#"{"messages": [{"role": "user", "content": "x"}], "stream": true}"#,
        ),
    ];
    assert!(!running[0].is_over());
    service.frontend().engine_stopped();
    for exchange in &mut running {
        exchange.poll(0);
    }

    let cases = lines("misc.jsonl", 461);
    let dead = cases.iter().filter(|case| case.get("dead").is_some());
    let mut running = running.into_iter();
    let mut checked = 0;
    for case in dead {
        let got = match case.get("method") {
            None => running.next().unwrap(),
            Some(method) => {
                let mut case = case.clone();
                case["sent_headers"] = json_type();
                Exchange::new(&service, method.as_str().unwrap(), &case)
            }
        };
        let mut want = case.clone();
        if case["status"] == 500 {
            // The app of the goldens was not run by a server, which its
            // handler of this error wants to stop.
            let message = "The server had an error while processing your request.";
            let body = json!({"error": {
                "message": message, "type": "InternalServerError", "param": null, "code": 500,
            }});
            let body = body.to_string();
            want["headers"] = json!([
                ["content-length", body.len().to_string()],
                ["content-type", "application/json"],
                ["vary", "Origin"],
            ]);
            assert_eq!(
                serde_json::from_str::<Json>(&got.text()).unwrap()["error"]["message"],
                message
            );
            want["chunks"] = json!([[0, normal(&got.text())]]);
        }
        compare(&got, &want);
        checked += 1;
    }
    assert_eq!(checked, 16);
}

/// A token below 0 ends the server's trust in its engine.
#[test]
fn an_engine_that_returns_nonsense() {
    let (service, inbox) = service(&["*".into()], None);
    let ask = |method: &str, path: &str, body: &str| {
        let case = json!({"path": path, "body": body, "sent_headers": json_type()});
        Exchange::new(&service, method, &case)
    };
    let mut running = ask("POST", "/v1/completions", r#"{"prompt": [1, 2]}"#);
    let Some(EngineCommand::Add(request)) = inbox.try_command() else {
        panic!("no request for the engine");
    };
    assert_eq!(ask("GET", "/health", "").status, 200);
    let output = RequestOutput {
        request_id: request.id.clone(),
        new_token_ids: vec![5, -1],
        ..RequestOutput::default()
    };
    service
        .frontend()
        .handle(EngineEvent::Outputs(vec![output]));
    running.poll(0);
    assert!(running.is_over());
    assert_eq!(running.status, 500);
    assert_eq!(ask("GET", "/health", "").status, 503);
}

/// The scheduler ends a request with an error, before it has a token (a
/// `uuid` that stands for images of different sizes). The next one is fine.
#[test]
fn a_request_that_the_engine_gives_up() {
    let (service, inbox) = service(&["*".into()], None);
    for (reason, status) in [(FinishReason::Error, 500), (FinishReason::Length, 200)] {
        let case = json!({
            "path": "/v1/chat/completions",
            "body": r#"{"messages": [{"role": "user", "content": "a"}]}"#,
            "sent_headers": json_type(),
        });
        let mut running = Exchange::new(&service, "POST", &case);
        let Some(EngineCommand::Add(request)) = inbox.try_command() else {
            panic!("no request for the engine");
        };
        let output = RequestOutput {
            request_id: request.id.clone(),
            new_token_ids: Vec::new(),
            finish_reason: Some(reason),
            ..RequestOutput::default()
        };
        service
            .frontend()
            .handle(EngineEvent::Outputs(vec![output]));
        running.poll(0);
        assert!(running.is_over());
        assert_eq!(running.status, status, "{}", running.text());
        if status == 500 {
            let error = &serde_json::from_str::<Json>(&running.text()).unwrap()["error"];
            assert_eq!(error["message"], "Internal server error");
        }
    }
}

/// What the metrics count, and the line the launcher looks for.
#[test]
fn metrics_follow_the_engine() {
    let (service, inbox) = service(&["*".into()], None);
    let ask = |method: &str, path: &str, body: Json| {
        let body = if body.is_null() {
            String::new()
        } else {
            body.to_string()
        };
        let case = json!({"path": path, "body": body, "sent_headers": json_type()});
        Exchange::new(&service, method, &case)
    };
    let mut exchange = ask(
        "POST",
        "/v1/completions",
        json!({"prompt": [1, 2, 3, 4, 5]}),
    );
    let Some(EngineCommand::Add(request)) = inbox.try_command() else {
        panic!("no request for the engine");
    };
    let mut stats = EngineStats {
        running: 1,
        waiting: 2,
        kv_cache_usage: 0.0625,
        ..EngineStats::default()
    };
    stats.totals.prefix_cache_queries = 5;
    stats.totals.prefix_cache_hits = 2;
    stats.totals.preemptions = 7;
    let frontend = service.frontend();
    let output = RequestOutput {
        request_id: request.id.clone(),
        new_token_ids: vec![19496, 24128, 220],
        finish_reason: Some(FinishReason::Length),
        stop_reason: None,
        prefill_stats: Some(vllm_core::PrefillStats {
            num_prompt_tokens: 5,
            num_cached_tokens: 2,
            num_cache_creation_tokens: 3,
        }),
        ..RequestOutput::default()
    };
    frontend.handle(EngineEvent::Outputs(vec![output.clone()]));
    // A request that is gone does not count anymore.
    frontend.handle(EngineEvent::Outputs(vec![output]));
    frontend.handle(EngineEvent::Stats(stats));
    exchange.poll(1);
    assert_eq!(exchange.status, 200);

    let page = ask("GET", "/metrics", Json::Null).text();
    let value = |name: &str, label: &str| {
        let line = page
            .lines()
            .find(|line| line.starts_with(&format!("{name}{{")) && line.contains(label));
        line.unwrap_or_else(|| panic!("{name}"))
            .rsplit(' ')
            .next()
            .unwrap()
    };
    // As in `launcher.sh`: the first line with the name, digits only.
    assert_eq!(value("vllm:kv_cache_usage_perc", ""), "0.0625");
    for (name, label, want) in [
        ("vllm:num_requests_running", "", "1.0"),
        ("vllm:num_requests_waiting", "", "2.0"),
        ("vllm:prefix_cache_queries_total", "", "5.0"),
        ("vllm:prefix_cache_hits_total", "", "2.0"),
        ("vllm:num_preemptions_total", "", "7.0"),
        ("vllm:prompt_tokens_total", "", "5.0"),
        ("vllm:generation_tokens_total", "", "3.0"),
        ("vllm:request_success_total", "=\"length\"", "1.0"),
        ("vllm:request_success_total", "=\"stop\"", "0.0"),
    ] {
        assert_eq!(value(name, label), want, "{name} {label}");
    }
    // Every family has its type and at least one value of that name; a
    // counter has the time of its creation next to it.
    let mut families = 0;
    for line in page.lines() {
        let Some(family) = line.strip_prefix("# TYPE ") else {
            continue;
        };
        let (name, kind) = family.split_once(' ').unwrap();
        let shown: f64 = value(name, "").parse().unwrap();
        if name.ends_with("_created") {
            assert!(shown > 1.7e9, "{name} {shown}");
        }
        if let Some(counter) = name.strip_suffix("_total") {
            assert_eq!(kind, "counter", "{name}");
            value(&format!("{counter}_created"), "");
        } else {
            assert_eq!(kind, "gauge", "{name}");
        }
        assert!(page.contains(&format!("# HELP {name} ")), "{name}");
        families += 1;
    }
    assert_eq!(families, 3 + 2 * 6);
}

/// What the reference has and the port does not: an answer that says so,
/// never one that ignores the wish.
#[test]
fn what_is_missing_is_refused() {
    let (service, inbox) = service(&["*".into()], None);
    let chat = |more: Json| {
        let mut body = json!({"messages": [{"role": "user", "content": "x"}]});
        body.as_object_mut()
            .unwrap()
            .extend(more.as_object().unwrap().clone());
        ("/v1/chat/completions", body)
    };
    let clip = json!([{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AA=="}}]);
    for ((path, body), want) in [
        (
            (
                "/v1/completions",
                json!({"prompt": "x", "use_beam_search": true, "n": 2}),
            ),
            "does not support beam search",
        ),
        (
            chat(json!({"use_beam_search": true, "n": 2})),
            "does not support beam search",
        ),
        (
            (
                "/v1/completions",
                json!({"prompt": "x", "structured_outputs": {"regex": "a+"}}),
            ),
            "guided decoding",
        ),
        (
            chat(json!({"response_format": {"type": "json_object"}})),
            "guided decoding",
        ),
        (
            chat(json!({"structured_outputs": {"structural_tag": "{}"}})),
            "Structural tags need guided decoding",
        ),
        (
            chat(json!({"messages": [{"role": "user", "content": clip}]})),
            "does not support videos",
        ),
    ] {
        let case = json!({"path": path, "body": body.to_string(), "sent_headers": json_type()});
        let got = Exchange::new(&service, "POST", &case);
        assert_eq!(got.status, 400, "{}", got.text());
        let text = got.text();
        assert!(text.contains(want), "{text}");
        assert!(text.contains("BadRequestError"), "{text}");
        assert!(inbox.try_command().is_none());
    }
}

/// With `--disable-log-stats` the page is there, without the engine's numbers.
#[test]
fn without_statistics_the_metrics_page_is_empty() {
    let mut config = config_of("launcher", &lines("serve-launcher.jsonl", 2501)[0]);
    config.log_stats = false;
    let (service, _inbox) = start(config, &route());
    let case = json!({"path": "/metrics", "body": "", "sent_headers": []});
    let page = Exchange::new(&service, "GET", &case);
    assert_eq!((page.status, page.text().as_str()), (200, ""));
}
