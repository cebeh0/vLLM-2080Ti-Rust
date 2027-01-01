// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Replays the text goldens of Muse Glimmer 1.5
//! (`GOLDEN_SCRIPT=muse_text.py kernels-aot/golden/text.sh`, run `p8-text`).
//!
//! Needs `RUSTPORT_GOLDEN_DIR` and `RUSTPORT_MODEL_DIR_MUSE`
//! (`scripts/cargo-in-reference.sh` sets both). Best run with `--release`:
//! the sweep tokenizes every code point.

mod common;

use common::{assert_error, golden, ids, in_parallel, lines, muse_tokenizer};
use serde_json::Value as Json;
use sha2::{Digest, Sha256};
use vllm_text::params::{TokenizeRequest, TruncationSide};
use vllm_text::pyjson::{self, Dict, Value};
use vllm_text::{
    ChatFormat, ChatOptions, ChatRenderer, ClientError, MediaLimits, Message, TokenizeParams,
};

const RUN: &str = "p8-text";

fn hash_ids(hash: &mut Sha256, ids: &[u32]) {
    for id in ids {
        hash.update(id.to_le_bytes());
    }
}

fn hex(hash: Sha256) -> String {
    hash.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
fn vocabulary() {
    let want: Json = serde_json::from_str(&golden(RUN, "tokenizer.json")).unwrap();
    let tok = muse_tokenizer();
    let number = |key: &str| want[key].as_u64().unwrap();
    assert_eq!(tok.vocab_size() as u64, number("len"));
    assert_eq!(tok.eos_token_id() as u64, number("eos_token_id"));
    assert_eq!(tok.pad_token_id() as u64, number("pad_token_id"));
    assert_eq!(
        tok.bos_token_id().map(u64::from),
        want["bos_token_id"].as_u64()
    );
    assert_eq!(
        tok.max_chars_per_token() as u64,
        number("max_chars_per_token")
    );
    assert_eq!(tok.all_special_ids(), ids(&want["all_special_ids"]));
    let added = want["added_tokens"].as_object().unwrap();
    assert_eq!(added.len(), 2048);
    for (id, token) in added {
        let id: u32 = id.parse().unwrap();
        assert_eq!(tok.special_id(token[0].as_str().unwrap()), Some(id));
        assert_eq!(token[1], true);
        assert!(tok.is_added(id) && tok.is_skipped(id));
    }
    assert!(!tok.is_added(199_999) && !tok.is_skipped(202_048));
    let surfaces: Vec<String> = (0..tok.vocab_size() as u32)
        .map(|id| tok.token_str(id).unwrap())
        .collect();
    let mut hash = Sha256::new();
    hash.update(surfaces.join("\n"));
    assert_eq!(hex(hash), want["surfaces_sha256"].as_str().unwrap());
    // `TokenizeParams` cuts from the left where the request does not say.
    assert_eq!(want["truncation_side"], "left");
}

/// Every code point in six surroundings: the Unicode tables of the split.
#[test]
fn code_points() {
    let want: Json = serde_json::from_str(&golden(RUN, "tokenizer.json")).unwrap();
    let rows: Vec<(u32, &str)> = (0..)
        .step_by(0x400)
        .zip(want["sweep_sha256"].as_array().unwrap())
        .map(|(start, sha)| (start, sha.as_str().unwrap()))
        .collect();
    assert_eq!(rows.len(), 0x110000 / 0x400);
    let wrong = std::sync::Mutex::new(Vec::new());
    in_parallel(&rows, |rows| {
        for (start, want) in rows {
            let mut hash = Sha256::new();
            for c in (*start..start + 0x400).filter_map(char::from_u32) {
                let text = format!("a{c}b {c}{c} {c}\n{c}1{c}2'{c} {c}");
                let ids = muse_tokenizer().encode(&text, false).unwrap();
                hash.update((ids.len() as u32).to_le_bytes());
                hash_ids(&mut hash, &ids);
            }
            if hex(hash) != *want {
                wrong.lock().unwrap().push(format!("{start:#x}"));
            }
        }
    });
    let mut wrong = wrong.into_inner().unwrap();
    wrong.sort();
    assert!(wrong.is_empty(), "code points from {wrong:?}");
}

#[test]
fn decoding() {
    let tok = muse_tokenizer();
    for case in lines(RUN, "decode.jsonl", 6000) {
        let ids = ids(&case["ids"]);
        let text = tok.decode(&ids).unwrap();
        assert_eq!(text, case["text"].as_str().unwrap(), "{case}");
        let tokens: Vec<Json> = ids.iter().map(|&id| tok.token_str(id).into()).collect();
        assert_eq!(Json::from(tokens), case["tokens"], "{case}");
        let kept: Vec<u32> = ids.into_iter().filter(|&id| !tok.is_skipped(id)).collect();
        let text = tok.decode(&kept).unwrap();
        assert_eq!(text, case["skip_special"].as_str().unwrap(), "{case}");
    }
}

#[test]
fn encoding() {
    let cases = lines(RUN, "encode.jsonl", 20_040);
    in_parallel(&cases, |cases| {
        for case in cases {
            let text = case["text"].as_str().unwrap();
            let got = muse_tokenizer().encode(text, true).unwrap();
            assert_eq!(got, ids(&case["ids"]), "{text:?}");
        }
    });
}

#[test]
fn long_texts() {
    let cases = lines(RUN, "long.jsonl", 29);
    std::thread::scope(|scope| {
        for case in &cases {
            scope.spawn(move || {
                let runs = case["runs"].as_array().unwrap();
                let text: String = runs
                    .iter()
                    .map(|r| {
                        let times = r[1].as_u64().unwrap() as usize;
                        r[0].as_str().unwrap().repeat(times)
                    })
                    .collect();
                let name: String = text.chars().take(8).collect();
                let ids = muse_tokenizer().encode(&text, true).unwrap();
                assert_eq!(Some(ids.len() as u64), case["count"].as_u64(), "{name:?}");
                let mut hash = Sha256::new();
                hash_ids(&mut hash, &ids);
                assert_eq!(hex(hash), case["sha256"].as_str().unwrap(), "{name:?}");
            });
        }
    });
}

/// JSON text inside a golden, as the port reads it from a request.
fn python(v: &Json) -> Option<Value> {
    v.as_str()
        .map(|text| pyjson::loads(text).unwrap_or_else(|e| panic!("{e}: {text}")))
}

/// The prompts of whole requests, as the chat route and `/tokenize` make
/// them. Cases the reference's request validation refuses are left out, and
/// two kinds more:
///
/// - `tokenize: true`, which the script that made the goldens does not take;
/// - half a surrogate pair (`"\ud800"`), which a Python string can hold. The
///   reference's tokenizer refuses it; the port has read it as U+FFFD.
#[test]
fn chat_requests() {
    let dir = common::env("RUSTPORT_MODEL_DIR_MUSE");
    let format = ChatFormat::of_checkpoint(&dir).unwrap();
    assert_eq!(format, ChatFormat::Muse);
    let renderer = ChatRenderer::new(muse_tokenizer().clone(), MediaLimits::default(), format);
    let params = TokenizeParams::new(TokenizeRequest {
        max_total_tokens: Some(1_048_576),
        add_special_tokens: Some(false),
        ..TokenizeRequest::default()
    })
    .unwrap();
    let (mut prompts, mut errors, mut invalid, mut media) = (0, 0, 0, 0);
    let mut wrong = Vec::new();
    for case in lines(RUN, "render.jsonl", 1403) {
        let kind = case["error"]["type"].as_str();
        let message = case["error"]["message"].as_str().unwrap_or_default();
        if case.get("invalid").is_some()
            || kind == Some("AssertionError")
            || message.starts_with("TextEncodeInput must be")
        {
            invalid += 1;
            continue;
        }
        let kwargs = match python(&case["chat_template_kwargs"]) {
            Some(Value::Dict(kwargs)) => kwargs,
            None => Dict::new(),
            other => panic!("chat_template_kwargs {other:?}"),
        };
        // The template writes the day of the golden run where the request
        // names none.
        let mut defaults = Dict::new();
        defaults.insert("current_date", case["day"].as_str().unwrap().into());
        let options = ChatOptions {
            tools: python(&case["tools"]),
            reasoning_effort: case["reasoning_effort"].as_str().map(str::to_owned),
            add_generation_prompt: case["add_generation_prompt"].as_bool().unwrap(),
            continue_final_message: case["continue_final_message"].as_bool().unwrap(),
            chat_template: case["chat_template"].as_str().map(str::to_owned),
            chat_template_kwargs: kwargs,
            default_chat_template_kwargs: defaults,
        };
        let Some(Value::List(messages)) = python(&case["messages"]) else {
            panic!("messages of {case}");
        };
        let messages = messages
            .into_iter()
            .map(|message| match message {
                Value::Dict(message) => Message::from(message),
                other => panic!("not a message: {other:?}"),
            })
            .collect();
        let mut items = Vec::new();
        let rendered = options.check_template().and_then(|()| {
            let mut chat = renderer.parse(messages)?;
            items = std::mem::take(&mut chat.media);
            renderer.encode(chat, &options, &params)
        });
        match rendered {
            Ok(chat) => {
                prompts += 1;
                if case.get("ids").is_none() {
                    wrong.push(format!("the reference refuses {case}"));
                } else if chat.token_ids != ids(&case["ids"]) {
                    let got = muse_tokenizer().decode(&chat.token_ids).unwrap();
                    wrong.push(format!("{got}\n--- instead of\n{case}"));
                }
                if let Some(want) = case["uuids"].as_object() {
                    assert!(want.keys().eq(["image"]), "{case}");
                    let got = items.iter().map(|m| m.uuid.as_deref());
                    let want = want["image"].as_array().unwrap().iter();
                    assert!(got.eq(want.map(Json::as_str)), "{case}");
                    media += 1;
                }
            }
            Err(e) => {
                errors += 1;
                let want = case.get("refused").unwrap_or(&case["error"]["message"]);
                let parameter = case["error"]["parameter"].as_str();
                if *want != e.message || e.parameter != parameter {
                    wrong.push(format!("{e:?}\n--- instead of\n{case}"));
                }
            }
        }
    }
    println!("{prompts} prompts ({media} with media), {errors} errors, {invalid} left out");
    for wrong in wrong.iter().take(12) {
        let text: String = wrong.chars().take(2500).collect();
        println!("==== {text}");
    }
    assert!(wrong.is_empty(), "{} cases differ", wrong.len());
    // Other cases than the tests' own may be a few less of a kind.
    assert!(prompts > 1000 && errors > 60 && media > 30);
}

#[test]
fn prompt_lengths() {
    let mut checked = 0;
    for case in lines(RUN, "prompt.jsonl", 2400) {
        // No route of the server pads.
        if !case["pad_prompt_tokens"].is_null() {
            continue;
        }
        checked += 1;
        let count = |key: &str| case[key].as_u64().map(|n| n as usize);
        let params = TokenizeParams::new(TokenizeRequest {
            max_total_tokens: count("max_total_tokens"),
            max_output_tokens: count("max_output_tokens"),
            max_output_tokens_param: Some("max_tokens"),
            truncate_prompt_tokens: case["truncate_prompt_tokens"].as_i64(),
            truncation_side: case["truncation_side"].as_str().map(|side| match side {
                "left" => TruncationSide::Left,
                _ => TruncationSide::Right,
            }),
            add_special_tokens: None,
        });
        let text = case["text"].as_str().unwrap();
        let check = |got: Result<Vec<u32>, ClientError>, want: &Json| match got {
            Ok(got) => assert_eq!(Json::from(got), *want, "{case}"),
            Err(e) => {
                assert_error(&e, want, &case);
                let value = want["value"].as_i64().map(|v| v.to_string());
                assert_eq!(e.value, value, "{case}");
            }
        };
        let tok = muse_tokenizer();
        check(
            params.clone().and_then(|params| params.encode(tok, text)),
            &case["text_ids"],
        );
        let mut whole = vec![tok.bos_token_id().unwrap()];
        tok.encode_into(text, true, &mut whole).unwrap();
        check(
            params.and_then(|params| params.apply(whole)),
            &case["id_ids"],
        );
    }
    println!("{checked} parameter sets");
}
