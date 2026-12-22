// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Replays the goldens of `kernels-aot/golden/text.sh` (run `p5-text`):
//! token ids, prompts and errors of the reference's own classes.
//!
//! Needs `RUSTPORT_GOLDEN_DIR` and `RUSTPORT_MODEL_DIR`
//! (`scripts/cargo-in-reference.sh` sets both). Best run with `--release`:
//! the sweep tokenizes every code point.

use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use serde_json::Value as Json;
use sha2::{Digest, Sha256};
use vllm_text::chat::{encode, EncodeOptions};
use vllm_text::params::{TokenizeRequest, TruncationSide};
use vllm_text::pyjson::{self, Dict, Value};
use vllm_text::{ChatOptions, ClientError, MediaLimits, Qwen4Renderer, TokenizeParams, Tokenizer};

fn env(name: &str) -> PathBuf {
    std::env::var(name)
        .unwrap_or_else(|_| panic!("{name} (run through scripts/cargo-in-reference.sh)"))
        .into()
}

fn golden(file: &str) -> String {
    let path = env("RUSTPORT_GOLDEN_DIR").join("p5-text/out").join(file);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn lines(file: &str, count: usize) -> Vec<Json> {
    let cases: Vec<Json> = golden(file)
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(cases.len(), count, "{file}");
    cases
}

fn tokenizer() -> &'static Arc<Tokenizer> {
    static TOKENIZER: OnceLock<Arc<Tokenizer>> = OnceLock::new();
    TOKENIZER.get_or_init(|| {
        let dir = env("RUSTPORT_MODEL_DIR");
        Arc::new(Tokenizer::from_dir(Path::new(&dir)).unwrap())
    })
}

/// Splits `items` over the cores and runs `check` on each part.
fn in_parallel<T: Sync>(items: &[T], check: impl Fn(&[T]) + Sync) {
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    std::thread::scope(|scope| {
        for part in items.chunks(items.len().div_ceil(threads)) {
            scope.spawn(|| check(part));
        }
    });
}

fn ids(v: &Json) -> Vec<u32> {
    let list = v.as_array().unwrap_or_else(|| panic!("not ids: {v}"));
    list.iter().map(|id| id.as_u64().unwrap() as u32).collect()
}

fn hash_ids(hash: &mut Sha256, ids: &[u32]) {
    for id in ids {
        hash.update(id.to_le_bytes());
    }
}

fn hex(hash: Sha256) -> String {
    hash.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// JSON text inside a golden, as the port reads it from a request.
fn python(v: &Json) -> Option<Value> {
    v.as_str()
        .map(|text| pyjson::loads(text).unwrap_or_else(|e| panic!("{e}: {text}")))
}

fn dicts(v: &Json) -> Vec<Dict> {
    let Some(Value::List(items)) = python(v) else {
        panic!("not a list: {v}");
    };
    items
        .into_iter()
        .map(|item| match item {
            Value::Dict(dict) => dict,
            other => panic!("not a message: {other:?}"),
        })
        .collect()
}

fn assert_error(got: &ClientError, want: &Json, context: &dyn std::fmt::Display) {
    assert_eq!(got.message, want["message"].as_str().unwrap(), "{context}");
    assert_eq!(got.parameter, want["parameter"].as_str(), "{context}");
}

#[test]
fn vocabulary() {
    let want: Json = serde_json::from_str(&golden("tokenizer.json")).unwrap();
    let tok = tokenizer();
    assert_eq!(tok.vocab_size() as u64, want["len"].as_u64().unwrap());
    assert_eq!(
        tok.eos_token_id() as u64,
        want["eos_token_id"].as_u64().unwrap()
    );
    assert_eq!(
        tok.pad_token_id() as u64,
        want["pad_token_id"].as_u64().unwrap()
    );
    assert_eq!(
        tok.max_chars_per_token() as u64,
        want["max_chars_per_token"].as_u64().unwrap()
    );
    assert_eq!(tok.all_special_ids(), ids(&want["all_special_ids"]));
    let special = want["special_tokens"].as_object().unwrap();
    assert_eq!(special.len(), 276);
    for (name, id) in special {
        assert_eq!(tok.special_id(name).map(u64::from), id.as_u64(), "{name}");
    }
    let surfaces: Vec<String> = (0..tok.vocab_size() as u32)
        .map(|id| tok.token_str(id).unwrap())
        .collect();
    let mut hash = Sha256::new();
    hash.update(surfaces.join("\n"));
    assert_eq!(hex(hash), want["surfaces_sha256"].as_str().unwrap());
    assert_eq!(tok.token_bytes(tok.vocab_size() as u32), None);
    assert_eq!(tok.decode(&[1, 248_320]), Err(248_320));
}

/// Every code point in six surroundings: the Unicode tables of the split.
#[test]
fn code_points() {
    let want: Json = serde_json::from_str(&golden("tokenizer.json")).unwrap();
    let rows: Vec<(u32, &str)> = (0..)
        .step_by(0x400)
        .zip(want["sweep_sha256"].as_array().unwrap())
        .map(|(start, sha)| (start, sha.as_str().unwrap()))
        .collect();
    assert_eq!(rows.len(), 0x110000 / 0x400);
    in_parallel(&rows, |rows| {
        for (start, want) in rows {
            let mut hash = Sha256::new();
            for c in (*start..start + 0x400).filter_map(char::from_u32) {
                let text = format!("a{c}b {c}{c} {c}\n{c}1{c}2'{c} {c}");
                let ids = tokenizer().encode(&text, false).unwrap();
                hash.update((ids.len() as u32).to_le_bytes());
                hash_ids(&mut hash, &ids);
            }
            assert_eq!(hex(hash), *want, "code points from {start:#x}");
        }
    });
}

#[test]
fn character_classes() {
    let want: Json = serde_json::from_str(&golden("tokenizer.json")).unwrap();
    let space: Vec<u32> = (0..0x110000)
        .filter(|&cp| char::from_u32(cp).is_some_and(pyjson::is_space))
        .collect();
    assert_eq!(space, ids(&want["isspace"]));
    let mut hash = Sha256::new();
    for cp in 0..0x110000 {
        let printable = char::from_u32(cp).is_some_and(pyjson::is_printable);
        hash.update(if printable { b"1" } else { b"0" });
    }
    assert_eq!(hex(hash), want["isprintable_sha256"].as_str().unwrap());
}

#[test]
fn decoding() {
    let tok = tokenizer();
    for case in lines("decode.jsonl", 6000) {
        let ids = ids(&case["ids"]);
        assert_eq!(
            tok.decode(&ids).unwrap(),
            case["text"].as_str().unwrap(),
            "{case}"
        );
        let tokens: Vec<String> = ids.iter().map(|&id| tok.token_str(id).unwrap()).collect();
        let want: Vec<&str> = case["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t.as_str().unwrap())
            .collect();
        assert_eq!(tokens, want, "{case}");
        let kept: Vec<u32> = ids
            .into_iter()
            .filter(|id| !tok.all_special_ids().contains(id))
            .collect();
        assert_eq!(
            tok.decode(&kept).unwrap(),
            case["skip_special"].as_str().unwrap(),
            "{case}"
        );
    }
}

#[test]
fn encoding() {
    let cases = lines("encode.jsonl", 20_026);
    in_parallel(&cases, |cases| {
        for case in cases {
            let text = case["text"].as_str().unwrap();
            let special = ids(&case["special"]);
            assert_eq!(tokenizer().encode(text, true).unwrap(), special, "{text:?}");
            let plain = case.get("plain").map_or(special, ids);
            assert_eq!(tokenizer().encode(text, false).unwrap(), plain, "{text:?}");
        }
    });
}

#[test]
fn long_texts() {
    let cases = lines("long.jsonl", 23);
    let errors = cases.iter().filter(|c| c.get("error").is_some()).count();
    assert_eq!(errors, 1);
    std::thread::scope(|scope| {
        for case in &cases {
            scope.spawn(move || {
                let runs = case["runs"].as_array().unwrap();
                let text: String = runs
                    .iter()
                    .map(|r| {
                        r[0].as_str()
                            .unwrap()
                            .repeat(r[1].as_u64().unwrap() as usize)
                    })
                    .collect();
                let name: String = text.chars().take(8).collect();
                match tokenizer().encode(&text, true) {
                    Ok(ids) => {
                        assert_eq!(Some(ids.len() as u64), case["count"].as_u64(), "{name:?}");
                        let mut hash = Sha256::new();
                        hash_ids(&mut hash, &ids);
                        assert_eq!(hex(hash), case["sha256"].as_str().unwrap(), "{name:?}");
                    }
                    Err(e) => {
                        assert_eq!(case["error"]["message"], e.message, "{name:?}");
                    }
                }
            });
        }
    });
}

/// The prompts of whole requests, as the chat route and `/tokenize` make
/// them. Cases the reference's request validation refuses are left out.
#[test]
fn chat_requests() {
    let renderer = Qwen4Renderer::new(tokenizer().clone(), MediaLimits::default());
    let (mut prompts, mut errors, mut invalid, mut media) = (0, 0, 0, 0);
    for case in lines("render.jsonl", 1054) {
        if case.get("invalid").is_some() {
            invalid += 1;
            continue;
        }
        let kwargs = match python(&case["chat_template_kwargs"]) {
            Some(Value::Dict(kwargs)) => kwargs,
            None => Dict::new(),
            other => panic!("chat_template_kwargs {other:?}"),
        };
        let options = ChatOptions {
            tools: python(&case["tools"]),
            reasoning_effort: case["reasoning_effort"].as_str().map(str::to_owned),
            add_generation_prompt: case["add_generation_prompt"].as_bool().unwrap(),
            continue_final_message: case["continue_final_message"].as_bool().unwrap(),
            chat_template: case["chat_template"].as_str().map(str::to_owned),
            chat_template_kwargs: kwargs,
        };
        match renderer.render(dicts(&case["messages"]), &options) {
            Ok(chat) => {
                assert!(case.get("ids").is_some(), "the reference refuses {case}");
                assert_eq!(chat.token_ids, ids(&case["ids"]), "{case}");
                let pads = [248_056, 248_057, 248_076];
                let pads = chat.token_ids.iter().filter(|id| pads.contains(id)).count();
                // `max_length` can cut placeholders off.
                if !case.to_string().contains("max_length") {
                    assert_eq!(chat.media.len(), pads, "{case}");
                }
                if let Some(want) = case["uuids"].as_object() {
                    assert!(want.keys().eq(["image"]), "{case}");
                    let got = chat.media.iter().map(|m| m.uuid.as_deref());
                    let want = want["image"].as_array().unwrap().iter();
                    assert!(got.eq(want.map(Json::as_str)), "{case}");
                    media += 1;
                }
                prompts += 1;
            }
            Err(e) => {
                match case.get("refused") {
                    Some(refused) => assert_eq!(e.message, refused.as_str().unwrap(), "{case}"),
                    None => assert_error(&e, &case["error"], &case),
                }
                errors += 1;
            }
        }
    }
    println!("{prompts} prompts ({media} with media), {errors} errors, {invalid} left out");
    assert!(prompts > 800 && errors > 40 && media > 40);
}

/// `Qwen4ChatEncoder.encode` called directly: forms of messages and tools a
/// request cannot have, and the segments themselves.
#[test]
fn chat_segments() {
    for case in lines("encoder.jsonl", 78) {
        let Some(Value::Dict(mut kwargs)) = python(&case["kwargs"]) else {
            panic!("kwargs of {case}");
        };
        let mut options = EncodeOptions::default();
        for (key, slot) in [
            ("enable_thinking", &mut options.enable_thinking),
            ("reasoning_effort", &mut options.reasoning_effort),
            ("preserve_thinking", &mut options.preserve_thinking),
        ] {
            if let Some(value) = kwargs.remove(key) {
                *slot = value;
            }
        }
        if let Some(value) = kwargs.remove("add_generation_prompt") {
            options.add_generation_prompt = value.truthy();
        }
        assert!(kwargs.is_empty(), "{case}");
        let tools = python(&case["tools"]);
        match encode(dicts(&case["messages"]), tools.as_ref(), &options) {
            Ok(segments) => {
                let got: Vec<Json> = segments
                    .into_iter()
                    .map(|s| serde_json::json!([s.text, s.allow_special]))
                    .collect();
                assert_eq!(Json::from(got), case["segments"], "{case}");
            }
            Err(e) => assert_error(&e, &case["error"], &case),
        }
    }
}

#[test]
fn prompt_lengths() {
    let mut checked = 0;
    for case in lines("prompt.jsonl", 2400) {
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
        check(
            params
                .clone()
                .and_then(|params| params.encode(tokenizer(), text)),
            &case["text_ids"],
        );
        check(
            params.and_then(|params| params.apply(tokenizer().encode(text, true)?)),
            &case["id_ids"],
        );
    }
    println!("{checked} parameter sets");
}

#[test]
fn json_values() {
    for case in lines("json.jsonl", 8073) {
        let text = case["text"].as_str().unwrap();
        match pyjson::loads(text) {
            Ok(value) => assert_eq!(
                Some(value.dumps().as_str()),
                case["dumps"].as_str(),
                "{text}"
            ),
            Err(_) => assert!(case.get("error").is_some(), "{text}"),
        }
    }
}
