// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Replays the goldens of the answer parsers (`kernels-aot/golden/
//! chat_parser.py` and `muse_parser.py`), which have the same form.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use serde_json::Value as Json;
use vllm_core::FinishReason;
use vllm_text::parser::{
    ChatParsers, ParserConfig, ParserError, ParserRequest, ToolChoice, ToolMode,
};
use vllm_text::pyjson::{self, Dict, Value};
use vllm_text::{ChatFormat, ChatOptions, Tokenizer};

use super::{ids, in_parallel, lines};

/// The recordings of one model.
pub struct Goldens {
    pub run: &'static str,
    pub format: ChatFormat,
    pub tokenizer: fn() -> &'static Arc<Tokenizer>,
}

pub type Seen = BTreeMap<String, usize>;

/// What a replay checks of a case; it counts what the case had.
pub type Check = fn(&Goldens, &Json, &Mutex<Seen>);

impl Goldens {
    pub fn parsers(&self, config: &Json, strict_tools: bool) -> ChatParsers {
        let (reasoning, tools) = match config.as_str().unwrap() {
            "both" => (true, true),
            "reasoning" => (true, false),
            "tools" => (false, true),
            "none" => (false, false),
            other => panic!("config {other}"),
        };
        let config = ParserConfig {
            format: self.format,
            reasoning,
            tools,
            strict_tools,
        };
        ChatParsers::new((self.tokenizer)().clone(), config)
    }

    pub fn replay(&self, file: &str, cases: usize, checks: &[Check]) -> Seen {
        let cases = lines(self.run, file, cases);
        let seen = Mutex::new(Seen::new());
        in_parallel(&cases, |part| {
            for case in part {
                checks.iter().for_each(|check| check(self, case, &seen));
            }
        });
        let seen = seen.into_inner().unwrap();
        println!("{file}: {seen:?}");
        seen
    }
}

/// JSON text inside a golden, as the port reads it from a request.
pub fn python(v: &Json) -> Option<Value> {
    v.as_str().map(|text| pyjson::loads(text).unwrap())
}

pub fn choice(v: &Json) -> ToolChoice {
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

/// The request of a case about answers.
fn request(goldens: &Goldens, case: &Json) -> ParserRequest {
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
    let mode = match (goldens.format, choice(&case["tool_choice"])) {
        (_, ToolChoice::Null) => ToolMode::Null,
        (_, ToolChoice::None) => ToolMode::None,
        (_, ToolChoice::Auto) => ToolMode::Auto,
        (ChatFormat::Muse, ToolChoice::Required) => ToolMode::Required,
        (ChatFormat::Muse, ToolChoice::Function(_)) => ToolMode::Function,
        // The goldens hold no choice that needs a grammar.
        (ChatFormat::Qwen4, other) => panic!("{other:?}"),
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

fn count(seen: &Mutex<Seen>, what: &str) {
    *seen.lock().unwrap().entry(what.into()).or_default() += 1;
}

pub fn check_full(goldens: &Goldens, case: &Json, seen: &Mutex<Seen>) {
    let parsers = goldens.parsers(&case["config"], true);
    let got = parsers.parse(
        &request(goldens, case),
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

pub fn check_stream(goldens: &Goldens, case: &Json, seen: &Mutex<Seen>) {
    let parsers = goldens.parsers(&case["config"], true);
    let mut stream = parsers.stream(&request(goldens, case), &ids(&case["prompt"]));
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
