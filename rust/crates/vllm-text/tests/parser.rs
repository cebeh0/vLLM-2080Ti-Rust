// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Replays the goldens of `kernels-aot/golden/chat_parser.sh` (run
//! `p5-parser`): what the reference's parser makes of the same answers, whole
//! and streamed, and which requests it lets through.
//!
//! Needs `RUSTPORT_GOLDEN_DIR` and `RUSTPORT_MODEL_DIR`
//! (`scripts/cargo-in-reference.sh` sets both).

mod common;

use std::collections::HashSet;

use common::answers::{check_full, check_stream, choice, python, Goldens};
use common::{assert_error, lines, tokenizer};
use serde_json::{json, Value as Json};
use vllm_text::parser::{random_id, ParserRequest};
use vllm_text::pyjson::{Dict, Value};
use vllm_text::{ChatFormat, ChatOptions};

const GOLDENS: Goldens = Goldens {
    run: "p5-parser",
    format: ChatFormat::Qwen4,
    tokenizer,
};

#[test]
fn whole_answers() {
    let seen = GOLDENS.replay("full.jsonl", 12_000, &[check_full]);
    assert!(seen["tool_calls"] > 2000 && seen["reasoning"] > 3000 && seen["error"] > 50);
}

#[test]
fn streamed_answers() {
    let seen = GOLDENS.replay("stream.jsonl", 7000, &[check_stream]);
    assert!(seen["tool call"] > 15_000 && seen["reasoning"] > 15_000 && seen["error"] > 5);
}

/// Text that arrives any number of characters behind its tokens.
#[test]
fn text_behind_its_tokens() {
    let seen = GOLDENS.replay("lag.jsonl", 7000, &[check_stream]);
    assert!(seen["tool call"] > 15_000 && seen["reasoning"] > 15_000 && seen["error"] > 5);
}

#[test]
fn argument_types() {
    GOLDENS.replay("args.jsonl", 3512, &[check_full, check_stream]);
}

/// Which requests need a tool parser or a grammar, and what the parser
/// changes in the others.
#[test]
fn requests() {
    let (mut refused, mut constrained, mut accepted) = (0, 0, 0);
    for strict in [true, false] {
        for case in lines(
            GOLDENS.run,
            &format!("request-{}.jsonl", u8::from(strict)),
            1176,
        ) {
            // Refused by the validation or the chat encoding.
            if case.get("invalid").is_some() || case.get("error").is_some() {
                continue;
            }
            let parsers = GOLDENS.parsers(&case["config"], strict);
            let tools = python(&case["tools"]);
            let parallel = case["parallel_tool_calls"].as_bool();
            let mode = parsers.check_tools(tools.as_ref(), &choice(&case["tool_choice"]), parallel);
            if let Some(message) = case.get("refused") {
                let want = json!({"message": message, "parameter": case["param"]});
                assert_error(&mode.unwrap_err(), &want, &case);
                refused += 1;
                continue;
            }
            if case["grammar"].as_bool().unwrap() {
                // The reference guides the sampler; the port refuses.
                let error = mode.unwrap_err();
                assert!(error.message.contains("guided decoding"), "{case}");
                assert!(error.parameter.is_some(), "{case}");
                constrained += 1;
                continue;
            }
            let mode = mode.unwrap_or_else(|e| panic!("{e}: {case}"));

            // Unset is the same as true.
            let flag = |v: &Json| v.as_bool().unwrap_or(true);
            let (mut skip, mut spaces) = (flag(&case["before"][0]), flag(&case["before"][1]));
            let requested = case["spaces_given"].as_bool().unwrap();
            parsers.adjust_output(mode, &mut skip, &mut spaces, requested);
            let after = (flag(&case["after"][0]), flag(&case["after"][1]));
            assert_eq!((skip, spaces), after, "{case}");

            if let Some(thinking) = case.get("thinking") {
                let kwargs = match python(&case["chat_template_kwargs"]) {
                    Some(Value::Dict(kwargs)) => kwargs,
                    _ => Dict::new(),
                };
                let options = ChatOptions {
                    reasoning_effort: case["reasoning_effort"].as_str().map(str::to_owned),
                    chat_template_kwargs: kwargs,
                    ..ChatOptions::default()
                };
                let request = ParserRequest::new(mode, &options, true, parallel);
                assert_eq!(request.thinking(), thinking.as_bool().unwrap(), "{case}");
            }
            accepted += 1;
        }
    }
    println!("{refused} refused, {constrained} need a grammar, {accepted} accepted");
    assert_eq!((refused, constrained), (344, 204));
}

#[test]
fn ids_do_not_repeat() {
    let ids: HashSet<String> = (0..10_000).map(|_| random_id()).collect();
    assert_eq!(ids.len(), 10_000);
    assert!(ids.iter().all(|id| id.len() == 16));
}
