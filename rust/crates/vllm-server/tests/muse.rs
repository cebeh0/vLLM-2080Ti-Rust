// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Where the server answers for Muse Glimmer otherwise than for Qwen4, as the
//! runs of `parity/run_http.sh` against the reference have shown.

mod common;

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use common::{env, media, start, Exchange};
use serde_json::{json, Value as Json};
use vllm_core::FinishReason;
use vllm_runner::engine::{EngineCommand, EngineEvent, EngineInbox, EngineRequest, RequestOutput};
use vllm_runner::request::RouteSampling;
use vllm_server::{image_processor, MediaConfig, ServerConfig, Service};
use vllm_sys::library::{load_reference_libraries, DEFAULT_SITE_PACKAGES};
use vllm_text::parser::ParserConfig;
use vllm_text::pyjson::Dict;
use vllm_text::ChatFormat;

/// A picture of one pixel.
const PIXEL: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==";

fn server() -> (Arc<Service>, EngineInbox) {
    let model = env("RUSTPORT_MODEL_DIR_MUSE");
    let config = ServerConfig {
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
    };
    let route = RouteSampling::from_model_dir(&model, 202_048, 262_144).unwrap();
    start(config, &route)
}

/// A chat, and what the engine gets of it, if anything.
fn chat(
    (service, inbox): &(Arc<Service>, EngineInbox),
    content: Json,
    more: Json,
) -> (Exchange, Option<Box<EngineRequest>>) {
    let mut body = json!({
        "model": "muse",
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 1,
    });
    let more = more.as_object().unwrap().clone();
    body.as_object_mut().unwrap().extend(more);
    let request = json!({
        "path": "/v1/chat/completions",
        "sent_headers": [["content-type", "application/json"]],
        "body": body.to_string(),
    });
    let mut exchange = Exchange::new(service, "POST", &request);
    loop {
        if let Some(command) = inbox.try_command() {
            let EngineCommand::Add(request) = command else {
                panic!("aborted");
            };
            return (exchange, Some(request));
        }
        if exchange.is_over() {
            return (exchange, None);
        }
        std::thread::sleep(Duration::from_micros(200));
        exchange.poll(0);
    }
}

/// `PlaceholderRange.length`: the start and the end of an image count, too.
#[test]
fn the_usage_counts_images_with_their_frames() {
    load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES)).unwrap();
    // The images load on its threads.
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let _context = runtime.enter();
    let server = server();
    for images in 0..3 {
        let mut content = vec![json!({"type": "text", "text": "What is it?"})];
        let image = json!({"type": "image_url", "image_url": {"url": PIXEL}});
        content.resize(1 + images, image);
        let (mut exchange, request) = chat(&server, json!(content), json!({}));
        let request = request.unwrap_or_else(|| panic!("{}", exchange.text()));
        assert_eq!(request.images.len(), images);
        let output = RequestOutput {
            request_id: request.id.clone(),
            new_token_ids: vec![1919],
            finish_reason: Some(FinishReason::Length),
            ..RequestOutput::default()
        };
        let frontend = server.0.frontend();
        frontend.handle(EngineEvent::Outputs(vec![output]));
        exchange.poll(1);
        let answer: Json = serde_json::from_str(&exchange.text()).unwrap();
        let usage = &answer["usage"];
        assert_eq!(usage["prompt_tokens"], request.prompt_token_ids.len());
        let counted = &usage["prompt_tokens_details"]["multimodal_tokens"];
        let want = match request.images.first() {
            None => Json::Null,
            Some(image) => {
                assert_eq!(image.frame, 1);
                json!({ "image": images * (image.tokens + 2) })
            }
        };
        assert_eq!(*counted, want, "{usage}");
    }
}

/// The reference has no `ReasoningConfig` for the parser of Muse Glimmer.
#[test]
fn a_budget_for_reasoning_is_refused() {
    load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES)).unwrap();
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let _context = runtime.enter();
    let server = server();
    let (exchange, request) = chat(&server, json!("Hi"), json!({"thinking_token_budget": 24}));
    assert!(request.is_none());
    assert_eq!(exchange.status, 400);
    let text = exchange.text();
    assert!(
        text.contains("reasoning_config is not configured"),
        "{text}"
    );
    // -1 is no limit.
    let (exchange, request) = chat(&server, json!("Hi"), json!({"thinking_token_budget": -1}));
    assert!(request.is_some(), "{}", exchange.text());
}
