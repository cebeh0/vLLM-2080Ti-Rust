// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Request bodies against the reference's validation: about 26 000 bodies,
//! most of them wrong, through its real HTTP routes
//! (`kernels-aot/golden/http_server.py`, parts `check-*`).

mod common;

use std::sync::Mutex;

use common::{body, in_parallel, lines};
use serde_json::Value as Json;
use vllm_server::body::{RequestKind, ValidRequest};
use vllm_text::pyjson::{self, Dict, Value};

/// The reference keeps lone surrogates and quotes them in its errors, this
/// port reads them as U+FFFD. In the name of a field or for one of several
/// words they are an error, too, which a text of several errors may only
/// count.
fn quotes_a_surrogate(case: &Json) -> bool {
    let (error, quoted) = match (&case["error"], &case["late"]) {
        (Json::String(json), _) => (json, r"\\ud8"),
        (_, Json::String(text)) => (text, r"\ud8"),
        _ => return false,
    };
    error.contains("string_unicode")
        || error.contains(quoted)
        || error.contains("more errors") && has_lone_surrogate(case["body"].as_str().unwrap())
}

fn has_lone_surrogate(json: &str) -> bool {
    let units: Vec<u16> = json
        .split('\\')
        .filter_map(|escape| escape.strip_prefix('u')?.get(..4))
        .filter_map(|digits| u16::from_str_radix(digits, 16).ok())
        .collect();
    char::decode_utf16(units).any(|unit| unit.is_err())
}

/// What the port refuses because it has no grammars; the reference compiles
/// these and may answer in another way.
fn needs_a_grammar(case: &Json, error: &str) -> bool {
    error.contains("Structural tags need guided decoding")
        && case["body"].as_str().unwrap().contains("structural_tag")
}

fn check(case: &Json, kind: RequestKind) -> Result<(), String> {
    // The only header of these requests.
    let content_type = case["headers"][0][1].as_str();
    let got = ValidRequest::read(kind, content_type, &body(case));
    let status = case["status"].as_u64().unwrap();
    let request = match got {
        Err(error) => {
            let (got, want) = (
                error.to_json(),
                case["error"].as_str().unwrap_or("accepted"),
            );
            return if needs_a_grammar(case, &got)
                || (u64::from(error.status), &*got) == (status, want)
            {
                Ok(())
            } else {
                Err(difference(&got, want))
            };
        }
        Ok(_) if status != 299 => {
            return Err(format!("got accepted\nwant {status} {}", case["error"]));
        }
        Ok(request) => request,
    };
    let refused = request.messages.iter().find_map(|m| m.refused.clone());
    if let Some(late) = case["late"].as_str() {
        let got = refused.map(|text| format!("ValidationError: {text}"));
        return if got.as_deref() == Some(late) {
            Ok(())
        } else {
            Err(format!("got late {got:?}\nwant late {late:?}"))
        };
    }
    if request.class != case["model"].as_str().unwrap() {
        return Err(format!("got {}, want {}", request.class, case["model"]));
    }
    let mut fields = request.fields;
    if let Some(embeds) = fields.remove("prompt_embeds") {
        fields.insert("prompt_embeds", as_bytes(embeds));
    }
    if request.class.contains("Chat") {
        let messages = request.messages.into_iter().map(|m| Value::Dict(m.fields));
        fields.insert("messages", Value::List(messages.collect()));
    }
    let outputs = fields
        .iter_mut()
        .find(|(key, _)| *key == "structured_outputs");
    if let Some((_, Value::Dict(outputs))) = outputs {
        outputs.remove("_backend");
        outputs.remove("_backend_was_auto");
    }
    // Ids the server makes up are left out of the goldens.
    if fields.get("request_id") == Some(&Value::None) {
        fields.remove("request_id");
    }
    let got = sorted(Value::Dict(fields)).dumps();
    let want = sorted(pyjson::loads(case["valid"].as_str().unwrap()).unwrap()).dumps();
    if got == want && refused.is_none() {
        Ok(())
    } else {
        Err(format!("{} {refused:?}", difference(&got, &want)))
    }
}

/// `bytes` of text, which the goldens hold as numbers.
fn as_bytes(value: Value) -> Value {
    let number = |byte: u8| Value::Int(byte.to_string());
    match value {
        Value::Str(text) => Value::List(text.bytes().map(number).collect()),
        Value::List(items) => Value::List(items.into_iter().map(as_bytes).collect()),
        other => other,
    }
}

/// Where two texts part, with what is around.
fn difference(got: &str, want: &str) -> String {
    let same = got.chars().zip(want.chars()).take_while(|(a, b)| a == b);
    let start = same.count().saturating_sub(60);
    let around = |text: &str| text.chars().skip(start).take(300).collect::<String>();
    format!("got  ...{}\nwant ...{}", around(got), around(want))
}

/// The order of keys matters only in what the client gave.
fn sorted(value: Value) -> Value {
    let Value::Dict(dict) = value else {
        return value;
    };
    let mut entries: Vec<(String, Value)> = dict
        .iter()
        .map(|(k, v)| (k.to_owned(), v.clone()))
        .collect();
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    let mut dict = Dict::new();
    for (key, value) in entries {
        dict.insert(key, value);
    }
    Value::Dict(dict)
}

fn compare(file: &str, count: usize, kind: RequestKind) {
    let wrong = Mutex::new(Vec::new());
    let skipped = Mutex::new(0);
    in_parallel(&lines(file, count), |cases| {
        for case in cases {
            if quotes_a_surrogate(case) {
                *skipped.lock().unwrap() += 1;
            } else if let Err(difference) = check(case, kind) {
                wrong
                    .lock()
                    .unwrap()
                    .push(format!("{}\n{difference}", case["body"]));
            }
        }
    });
    let wrong = wrong.into_inner().unwrap();
    let skipped = skipped.into_inner().unwrap();
    assert!(
        wrong.is_empty(),
        "{} of {count} differ:\n{}",
        wrong.len(),
        wrong[..wrong.len().min(12)].join("\n\n")
    );
    assert!(skipped * 200 <= count, "{skipped} skipped");
}

/// Numbers written as text: every short one over the characters of a number,
/// and long ones around the limit for digits (part `numbers`).
#[test]
fn numbers_in_text_are_read_as_in_the_reference() {
    let wrong = Mutex::new(Vec::new());
    in_parallel(&lines("numbers.jsonl", 57_633), |cases| {
        for case in cases {
            let [kind, text, want] = [0, 1, 2].map(|i| case[i].as_str().unwrap());
            let field = match kind {
                "int" => "max_tokens",
                _ => "temperature",
            };
            let body = serde_json::json!({"prompt": "x", field: text}).to_string();
            let json = Some("application/json");
            let got = match ValidRequest::read(RequestKind::Completion, json, body.as_bytes()) {
                Ok(request) => request.fields.get(field).unwrap().to_str(),
                Err(error) => {
                    let error = error.to_json();
                    let start = error.find("{'type': '").unwrap() + "{'type': '".len();
                    error[start..].split('\'').next().unwrap().to_owned()
                }
            };
            if got != want {
                let short = |text: &str| text.chars().take(40).collect::<String>();
                let line = format!(
                    "{kind} {:?}: {} for {}",
                    short(text),
                    short(&got),
                    short(want)
                );
                wrong.lock().unwrap().push(line);
            }
        }
    });
    let wrong = wrong.into_inner().unwrap();
    assert!(
        wrong.is_empty(),
        "{}: {:#?}",
        wrong.len(),
        &wrong[..wrong.len().min(20)]
    );
}

#[test]
fn chat_requests_are_checked_as_in_the_reference() {
    compare("check-chat.jsonl", 7343, RequestKind::Chat);
}

#[test]
fn more_chat_requests_are_checked_as_in_the_reference() {
    compare("check-chat2.jsonl", 7000, RequestKind::Chat);
}

#[test]
fn completion_requests_are_checked_as_in_the_reference() {
    compare("check-completion.jsonl", 6137, RequestKind::Completion);
}

#[test]
fn tokenize_requests_are_checked_as_in_the_reference() {
    compare("check-tokenize.jsonl", 5055, RequestKind::Tokenize);
}

#[test]
fn detokenize_requests_are_checked_as_in_the_reference() {
    compare("check-detokenize.jsonl", 855, RequestKind::Detokenize);
}
