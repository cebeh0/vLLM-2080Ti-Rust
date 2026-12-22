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

use std::collections::{BTreeMap, HashSet};
use std::sync::Mutex;

use common::{assert_error, ids, in_parallel, lines, tokenizer};
use serde_json::{json, Value as Json};
use vllm_core::FinishReason;
use vllm_text::parser::{
    random_id, ChatParsers, ParserConfig, ParserError, ParserRequest, ToolChoice, ToolMode,
};
use vllm_text::pyjson::{self, Dict, Value};
use vllm_text::ChatOptions;

const RUN: &str = "p5-parser";

fn parsers(config: &Json, strict_tools: bool) -> ChatParsers {
    let (reasoning, tools) = match config.as_str().unwrap() {
        "both" => (true, true),
        "reasoning" => (true, false),
        "tools" => (false, true),
        "none" => (false, false),
        other => panic!("config {other}"),
    };
    let config = ParserConfig {
        reasoning,
        tools,
        strict_tools,
    };
    ChatParsers::new(tokenizer().clone(), config)
}

/// JSON text inside a golden, as the port reads it from a request.
fn python(v: &Json) -> Option<Value> {
    v.as_str().map(|text| pyjson::loads(text).unwrap())
}

fn choice(v: &Json) -> ToolChoice {
    match v {
        Json::Null => ToolChoice::Null,
        Json::Object(o) => ToolChoice::Function(o["name"].as_str().unwrap().into()),
        _ => match v.as_str().unwrap() {
            "none" => ToolChoice::None,
            "auto" => ToolChoice::Auto,
            "required" => ToolChoice::Required,
            other => panic!("tool_choice {other}"),
        },
    }
}

/// The request of a case about answers; the goldens hold no choice that needs
/// a grammar.
fn request(case: &Json) -> ParserRequest {
    let mut kwargs = Dict::new();
    kwargs.insert(
        "enable_thinking",
        case["thinking"].as_bool().unwrap().into(),
    );
    let options = ChatOptions {
        tools: python(&case["tools"]),
        chat_template_kwargs: kwargs,
        ..ChatOptions::default()
    };
    let mode = match choice(&case["tool_choice"]) {
        ToolChoice::Null => ToolMode::Null,
        ToolChoice::None => ToolMode::None,
        ToolChoice::Auto => ToolMode::Auto,
        other => panic!("{other:?}"),
    };
    ParserRequest::new(
        mode,
        &options,
        case["include_reasoning"].as_bool().unwrap(),
        case["parallel_tool_calls"].as_bool(),
    )
}

fn finish_reason(v: &Json) -> Option<FinishReason> {
    v.as_str().map(|name| match name {
        "stop" => FinishReason::Stop,
        "length" => FinishReason::Length,
        "abort" => FinishReason::Abort,
        other => panic!("finish reason {other}"),
    })
}

/// Tool call ids are random; numbers them in the order they appear.
#[derive(Default)]
struct Ids(Vec<String>);

impl Ids {
    fn number(&mut self, json: &str, prefix: &str, len: Option<usize>) -> String {
        let mut parts = json.split("\"id\":\"");
        let mut out = parts.next().unwrap().to_owned();
        for part in parts {
            let (id, rest) = part.split_once('"').unwrap();
            let digits = id.strip_prefix(prefix).unwrap_or_else(|| panic!("id {id}"));
            assert!(len.map_or(true, |len| {
                digits.len() == len && digits.bytes().all(|b| b"0123456789abcdef".contains(&b))
            }));
            let known = self.0.iter().position(|known| known == id);
            let number = known.unwrap_or_else(|| {
                self.0.push(id.to_owned());
                self.0.len() - 1
            });
            out.push_str(&format!("\"id\":\"{number}\"{rest}"));
        }
        out
    }

    fn port(&mut self, value: &impl serde::Serialize) -> String {
        let json = serde_json::to_string(value).unwrap();
        self.number(&json, "chatcmpl-tool-", Some(16))
    }

    fn reference(&mut self, json: &Json) -> String {
        self.number(json.as_str().unwrap(), "call-", None)
    }
}

/// The reference's exception for the same failure.
fn assert_same_error(got: &ParserError, want: &str, case: &Json) {
    let expected = match got {
        ParserError::Schema { .. } => format!("AttributeError: {got}"),
        ParserError::Name(_) => format!("ValidationError: {got}"),
        ParserError::Json(_) => format!("ValueError: {got}"),
    };
    // The goldens cut long messages.
    let len = expected.len().min(want.len());
    assert_eq!(expected[..len], want[..len], "{case}");
}

type Seen = Mutex<BTreeMap<String, usize>>;

fn count(seen: &Seen, what: &str) {
    *seen.lock().unwrap().entry(what.into()).or_default() += 1;
}

fn check_full(case: &Json, seen: &Seen) {
    let parsers = parsers(&case["config"], true);
    let got = parsers.parse(
        &request(case),
        &ids(&case["prompt"]),
        case["text"].as_str().unwrap(),
        &ids(&case["ids"]),
        finish_reason(&case["reason"]),
    );
    if let Some(error) = case.get("error") {
        let got = got.expect_err("the reference fails");
        count(seen, "error");
        return assert_same_error(&got, error.as_str().unwrap(), case);
    }
    let got = got.unwrap_or_else(|e| panic!("{e}: {case}"));
    assert_eq!(
        Ids::default().port(&got.message.with_role("assistant")),
        Ids::default().reference(&case["message"]),
        "{case}"
    );
    assert_eq!(
        got.finish_reason,
        case["finish"].as_str().unwrap(),
        "{case}"
    );
    let tokens = case["reasoning_tokens"].as_u64().unwrap();
    assert_eq!(got.reasoning_tokens as u64, tokens, "{case}");
    count(seen, got.finish_reason);
    if got.message.reasoning.is_some() {
        count(seen, "reasoning");
    }
}

fn check_stream(case: &Json, seen: &Seen) {
    let mut stream = parsers(&case["config"], true).stream(&request(case), &ids(&case["prompt"]));
    let hidden = case["hide_metadata"].as_bool().unwrap();
    assert_eq!(stream.hides_metadata(), hidden, "{case}");
    let chunks = case["chunks"].as_array().unwrap();
    let steps = case["steps"].as_array().unwrap();
    let (mut port, mut reference) = (Ids::default(), Ids::default());
    for (i, (chunk, step)) in chunks.iter().zip(steps).enumerate() {
        let got = stream.step(
            chunk[0].as_str().unwrap(),
            &ids(&chunk[1]),
            finish_reason(&chunk[2]),
        );
        if let Some(error) = step.get("error") {
            let got = got.expect_err("the reference fails");
            count(seen, "error");
            return assert_same_error(&got, error.as_str().unwrap(), case);
        }
        let got = got.unwrap_or_else(|e| panic!("step {i}: {e}: {case}"));
        let delta = got.delta.as_ref().map(|delta| port.port(delta));
        let want = (!step[0].is_null()).then(|| reference.reference(&step[0]));
        assert_eq!(delta, want, "step {i}: {case}");
        assert_eq!(got.finish_reason, step[1].as_str(), "step {i}: {case}");
        match step[2].as_u64() {
            Some(tokens) => {
                let got = stream.reasoning_tokens();
                assert_eq!(got.unwrap() as u64, tokens, "{i}: {case}");
            }
            None => {
                let got = stream.reasoning_tokens();
                assert!(got.is_err(), "{i}: {case}");
                count(seen, "error of the count");
            }
        }
        if let Some(delta) = got.delta {
            for (what, there) in [
                ("content", delta.content.flatten().is_some()),
                ("reasoning", delta.reasoning.flatten().is_some()),
                ("tool call", !delta.tool_calls.is_empty()),
            ] {
                if there {
                    count(seen, what);
                }
            }
        }
    }
    assert_eq!(chunks.len(), steps.len(), "{case}");
}

fn replay(file: &str, cases: usize, checks: &[fn(&Json, &Seen)]) -> BTreeMap<String, usize> {
    let cases = lines(RUN, file, cases);
    let seen = Seen::default();
    in_parallel(&cases, |part| {
        for case in part {
            checks.iter().for_each(|check| check(case, &seen));
        }
    });
    let seen = seen.into_inner().unwrap();
    println!("{file}: {seen:?}");
    seen
}

#[test]
fn whole_answers() {
    let seen = replay("full.jsonl", 12_000, &[check_full]);
    assert!(seen["tool_calls"] > 2000 && seen["reasoning"] > 3000 && seen["error"] > 50);
}

#[test]
fn streamed_answers() {
    let seen = replay("stream.jsonl", 7000, &[check_stream]);
    assert!(seen["tool call"] > 15_000 && seen["reasoning"] > 15_000 && seen["error"] > 5);
}

/// Text that arrives any number of characters behind its tokens.
#[test]
fn text_behind_its_tokens() {
    let seen = replay("lag.jsonl", 7000, &[check_stream]);
    assert!(seen["tool call"] > 15_000 && seen["reasoning"] > 15_000 && seen["error"] > 5);
}

#[test]
fn argument_types() {
    replay("args.jsonl", 3512, &[check_full, check_stream]);
}

/// Which requests need a tool parser or a grammar, and what the parser
/// changes in the others.
#[test]
fn requests() {
    let (mut refused, mut constrained, mut accepted) = (0, 0, 0);
    for strict in [true, false] {
        for case in lines(RUN, &format!("request-{}.jsonl", u8::from(strict)), 1176) {
            // Refused by the validation or the chat encoding.
            if case.get("invalid").is_some() || case.get("error").is_some() {
                continue;
            }
            let parsers = parsers(&case["config"], strict);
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
