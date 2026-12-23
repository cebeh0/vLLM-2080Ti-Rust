// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Chats with images against the reference's server: what the engine gets
//! (the prompt with its placeholders, their places, the patches), the ids of
//! `/tokenize`, and the errors (`kernels-aot/golden/http_server.py`, part
//! `images`).

mod common;

use std::collections::{BTreeMap, HashMap};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use common::{config_of, in_parallel, lines, route, start, texts, Exchange};
use serde_json::{json, Value as Json};
use sha2::{Digest, Sha256};
use vllm_core::FinishReason;
use vllm_media::processor::PromptImage;
use vllm_runner::engine::{EngineCommand, EngineEvent, EngineInbox, EngineRequest, RequestOutput};
use vllm_server::Service;
use vllm_sys::library::{load_reference_libraries, DEFAULT_SITE_PACKAGES};

const NAME: &str = "images.jsonl";

/// A web server that has one answer per first part of the path.
struct Site {
    address: String,
}

impl Site {
    fn start(answers: &Json) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap().to_string();
        let answers: HashMap<String, Vec<u8>> = answers
            .as_object()
            .unwrap()
            .iter()
            .map(|(case, answer)| {
                let answer = answer.as_str().unwrap().replace("{base}", &address);
                let answer = answer.chars().map(|c| u8::try_from(c).unwrap());
                (case.clone(), answer.collect())
            })
            .collect();
        let answers = Arc::new(answers);
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let answers = answers.clone();
                std::thread::spawn(move || Self::answer(stream.unwrap(), &answers));
            }
        });
        Self { address }
    }

    fn real(&self, text: &str) -> String {
        text.replace("{base}", &self.address)
    }

    fn answer(mut stream: TcpStream, answers: &HashMap<String, Vec<u8>>) {
        let mut head = Vec::new();
        let mut piece = [0; 1024];
        while !head.ends_with(b"\r\n\r\n") {
            match stream.read(&mut piece) {
                Ok(n) if n > 0 => head.extend_from_slice(&piece[..n]),
                _ => return,
            }
        }
        let head = String::from_utf8(head).unwrap();
        let case = head.split(['/', '?']).nth(1).unwrap();
        // The client may leave before the end.
        let _ = stream.write_all(&answers[case]);
    }
}

/// `[id, count]` stands for a run of the same id.
fn unpacked(ids: &Json) -> Vec<i64> {
    let mut all = Vec::new();
    for id in ids.as_array().unwrap() {
        match id.as_array() {
            Some(run) => {
                let count = usize::try_from(run[1].as_u64().unwrap()).unwrap();
                all.resize(all.len() + count, run[0].as_i64().unwrap());
            }
            None => all.push(id.as_i64().unwrap()),
        }
    }
    all
}

/// An image as the golden writes it.
fn feature(image: &PromptImage) -> Json {
    let patches = &image.patches;
    let count: usize = patches.grid.iter().product();
    let hash = Sha256::digest(&patches.pixels);
    let hash: String = hash.iter().map(|byte| format!("{byte:02x}")).collect();
    let width = patches.pixels.len() / count;
    json!([
        "image",
        image.offset,
        image.tokens,
        ["image_grid_thw", "int64", [3], patches.grid],
        ["pixel_values", "uint8", [count, width], hash]
    ])
}

/// The texts of the reference that this server words in its own way.
fn is_own_text(want: &str, got: &str) -> bool {
    [
        // The reference shows the call of the image processor instead.
        (
            "Failed to apply Qwen3VLProcessor on data=",
            "absolute aspect ratio must be smaller than 200, got ",
        ),
        (
            "cannot identify image file <_io.BytesIO object>",
            "cannot identify image file\"",
        ),
        // A URL that is none, next to a `uuid`.
        (
            "'int' object is not subscriptable",
            "the URL of a content part must be a string, got 5",
        ),
        // Those of the operating system come after the address.
        ("[Connect call failed (", "[Connect call failed ("),
        // Recorded without the cache of processed images, which the launcher
        // leaves on.
        (
            "Failed to apply Qwen3VLProcessor on data=",
            "Cache miss for image at index ",
        ),
    ]
    .iter()
    .any(|(theirs, ours)| want.contains(theirs) && got.contains(ours))
}

struct Server {
    service: Arc<Service>,
    inbox: EngineInbox,
}

impl Server {
    /// Sends the request of a case: what the engine gets of it, if anything.
    fn send(
        &self,
        site: &Site,
        case: &Json,
    ) -> Result<(Exchange, Option<Box<EngineRequest>>), String> {
        let sent = site.real(case["body"].as_str().unwrap());
        let request = json!({
            "path": case["path"],
            "sent_headers": [["content-type", "application/json"]],
            "body": sent.bytes().map(char::from).collect::<String>(),
        });
        let mut exchange = Exchange::new(&self.service, "POST", &request);
        loop {
            if let Some(command) = self.inbox.try_command() {
                let EngineCommand::Add(request) = command else {
                    return Err("aborted".into());
                };
                return Ok((exchange, Some(request)));
            }
            if exchange.is_over() {
                return Ok((exchange, None));
            }
            std::thread::sleep(Duration::from_micros(200));
            exchange.poll(0);
        }
    }

    /// The kind of the answer, or how it differs.
    fn check(&self, site: &Site, case: &Json) -> Result<String, String> {
        let (mut exchange, request) = self.send(site, case)?;
        let Some(request) = request else {
            if case.get("accepted").is_some() {
                return Err(format!("refused: {}", exchange.text()));
            }
            return compare(&exchange, case, |text| site.real(text));
        };
        exchange.leave();
        let Some(EngineCommand::Abort(_)) = self.inbox.try_command() else {
            return Err("still runs".into());
        };
        let want = case.get("accepted").ok_or("reaches the engine")?;
        if request.prompt_token_ids != unpacked(&want["prompt"]) {
            return Err(format!("prompt {:?}", request.prompt_token_ids));
        }
        let max_tokens = json!(request.params.max_tokens);
        if max_tokens != want["max_tokens"] {
            return Err(format!("max_tokens {max_tokens}"));
        }
        let images: Vec<Json> = request.images.iter().map(feature).collect();
        if json!(images) != want["features"] {
            return Err(format!("images {}", json!(images)));
        }
        Ok(format!("{} images", images.len().min(4)))
    }
}

/// Compares an answer that the engine has no part in.
fn compare(
    exchange: &Exchange,
    case: &Json,
    real: impl Fn(&str) -> String,
) -> Result<String, String> {
    let status = exchange.status;
    let got = exchange.text();
    // With a `uuid`, audio that is no object gets past the check of the request
    // and breaks the reference. The port takes no audio in any form.
    let crash = json!(
        r#"{"error":{"message":"'str' object has no attribute 'get'","type":"InternalServerError","param":null,"code":500}}"#
    );
    if status == 400 && case["chunks"][0] == crash && got.contains("At most 0 audio(s)") {
        return Ok("400 for 500".into());
    }
    if Some(u64::from(status)) != case["status"].as_u64() {
        return Err(format!("status {status}: {got}"));
    }
    if let Some(want) = case.get("tokens") {
        let answer: Json = serde_json::from_str(&got).unwrap();
        let ids = unpacked(&want[1]);
        if answer["count"] != want[0] || answer["tokens"] != json!(ids) {
            return Err(format!("tokens {got}"));
        }
        return Ok("tokens".into());
    }
    let want: String = texts(&case["chunks"]).iter().map(|t| real(t)).collect();
    if got == want {
        Ok(format!("{status}"))
    } else if is_own_text(&want, &got) {
        Ok(format!("{status}, own text"))
    } else {
        Err(format!("got  {got}\nwant {want}"))
    }
}

/// The reference sizes the cache for the largest image its processor makes,
/// and so does the server; only a cache that is too small shows the check.
#[test]
fn images_must_fit_into_the_encoder_cache() {
    load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES)).unwrap();
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let _context = runtime.enter();
    let cases = lines(NAME, 1603);
    let mut config = config_of("launcher", &cases[0]);
    config.media.encoder_cache_size = 63;
    let (service, inbox) = start(config, &route());
    let site = Site::start(&cases[0]["answers"]);
    let server = Server { service, inbox };
    let has_images = |case: &&Json| {
        let features = case["accepted"]["features"].as_array();
        features.map(|features| !features.is_empty())
    };
    let mut plain = cases.iter().filter(|case| has_images(case) == Some(false));
    assert!(server.check(&site, plain.next().unwrap()).is_ok());
    let mut images = cases.iter().filter(|case| has_images(case) == Some(true));
    let refused = server.check(&site, images.next().unwrap()).unwrap_err();
    assert!(
        refused
            .contains("embedding tokens, which exceeds the pre-allocated encoder cache size 63."),
        "{refused}"
    );
}

/// The port reads no videos, whatever `--limit-mm-per-prompt` allows.
#[test]
fn videos_are_refused() {
    load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES)).unwrap();
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let _context = runtime.enter();
    let cases = lines(NAME, 1603);
    let mut config = config_of("launcher", &cases[0]);
    config.media.limits.video = 1;
    let (service, inbox) = start(config, &route());
    let site = Site::start(&cases[0]["answers"]);
    let server = Server { service, inbox };
    let video = json!({"type": "video_url", "video_url": {"url": "http://{base}/ok"}});
    let body = json!({"messages": [{"role": "user", "content": [video]}]});
    let case = json!({"path": "/v1/chat/completions", "body": body.to_string()});
    let (exchange, request) = server.send(&site, &case).unwrap();
    assert!(request.is_none());
    assert_eq!(exchange.status, 400);
    let text = exchange.text();
    assert!(text.contains("does not support videos"), "{text}");
}

/// `multimodal_tokens` of the usage: those of all images of the chat.
#[test]
fn the_usage_counts_the_tokens_of_images() {
    load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES)).unwrap();
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let _context = runtime.enter();
    let cases = lines(NAME, 1603);
    let (service, inbox) = start(config_of("launcher", &cases[0]), &route());
    let site = Site::start(&cases[0]["answers"]);
    let server = Server { service, inbox };
    for images in 0..3 {
        let has_images = |case: &&Json| {
            let features = case["accepted"]["features"].as_array();
            features.is_some_and(|features| features.len() == images)
        };
        let case = cases.iter().find(has_images).unwrap();
        let (mut exchange, request) = server.send(&site, case).unwrap();
        let request = request.unwrap();
        let output = RequestOutput {
            request_id: request.id.clone(),
            new_token_ids: vec![1919],
            finish_reason: Some(FinishReason::Length),
            stop_reason: None,
            prefill_stats: None,
            logprobs: Vec::new(),
            prompt_logprobs: None,
            records: Vec::new(),
        };
        let frontend = server.service.frontend();
        frontend.handle(EngineEvent::Outputs(vec![output]));
        exchange.poll(1);
        let answer: Json = serde_json::from_str(&exchange.text()).unwrap();
        let usage = &answer["usage"];
        assert_eq!(usage["prompt_tokens"], request.prompt_token_ids.len());
        let counted = &usage["prompt_tokens_details"]["multimodal_tokens"];
        let tokens: usize = request.images.iter().map(|image| image.tokens).sum();
        let want = match tokens {
            0 => Json::Null,
            _ => json!({ "image": tokens }),
        };
        assert_eq!(*counted, want, "{usage}");
    }
}

#[test]
fn chats_with_images() {
    load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES)).unwrap();
    // The images load on its threads.
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let cases = lines(NAME, 1603);
    let site = Site::start(&cases[0]["answers"]);
    let route = route();
    let seen = Mutex::new(BTreeMap::<String, usize>::new());
    let wrong = Mutex::new(Vec::new());
    // Each part starts with the settings of its server.
    let second = 1 + cases[1..]
        .iter()
        .position(|case| case.get("domains").is_some())
        .unwrap();
    let (all, some) = cases.split_at(second);
    for part in [all, some] {
        let (settings, cases) = part.split_first().unwrap();
        let mut config = config_of("launcher", settings);
        config.media.allowed_domains = texts(&settings["domains"]);
        in_parallel(cases, |cases| {
            let _context = runtime.enter();
            let (service, inbox) = start(config.clone(), &route);
            let server = Server { service, inbox };
            for case in cases {
                match server.check(&site, case) {
                    Ok(kind) => *seen.lock().unwrap().entry(kind).or_default() += 1,
                    Err(why) => {
                        let body: String =
                            case["body"].as_str().unwrap().chars().take(300).collect();
                        let path = case["path"].as_str().unwrap();
                        wrong.lock().unwrap().push(format!("{path} {body}\n{why}"));
                    }
                }
            }
        });
    }
    let (seen, wrong) = (seen.into_inner().unwrap(), wrong.into_inner().unwrap());
    println!("{seen:?}");
    for wrong in wrong.iter().take(8) {
        let short: String = wrong.chars().take(1500).collect();
        println!("--\n{short}");
    }
    assert!(wrong.is_empty(), "{} of {}", wrong.len(), cases.len() - 2);
    for kind in ["1 images", "4 images", "tokens", "400", "422", "500", "501"] {
        assert!(seen.get(kind).is_some_and(|&count| count > 3), "{kind}");
    }
}
