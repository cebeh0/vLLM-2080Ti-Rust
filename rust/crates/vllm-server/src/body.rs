// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! From the bytes of a request to its validated fields, or to the error the
//! reference answers with. The steps and their order are those of FastAPI,
//! of `validate_json_request` and of the handler of validation errors
//! (`entrypoints/serve/exception_handling/handlers/validation.py`).

use vllm_text::pyjson::{self, Dict, JsonError, Value};
use vllm_text::Message;

use crate::checks;
use crate::error::{trim, ApiError};
use crate::schema::schemas;
use crate::validate::{validate, ErrorLine, Loc, Out, Refusal};

/// The models a body is validated against.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequestKind {
    Chat,
    Completion,
    Tokenize,
    Detokenize,
}

/// A request that holds.
#[derive(Debug)]
pub struct ValidRequest {
    /// The model it was validated against; `/tokenize` knows two.
    pub class: String,
    /// All fields but the messages, with their defaults.
    pub fields: Dict,
    /// Keys that are no fields, as far as the reference reads them all the
    /// same: its models keep what they do not know.
    extras: Dict,
    pub messages: Vec<Message>,
    /// The keys of the body: which fields the client has set
    /// (`model_fields_set`).
    keys: Vec<String>,
}

const MAX_REPORTED_ERRORS: usize = 10;
const MAX_INPUT_CHARS: usize = 200;
const MAX_ERROR_CHARS: usize = 1000;

/// Parts of an error's place that name a type and not a field.
const INTERNAL_MARKERS: [&str; 30] = [
    "function-wrap",
    "function-after",
    "function-before",
    "function-plain",
    "json-or-python",
    "lax-or-strict",
    "chain",
    "default",
    "nullable",
    "tagged-union",
    "union",
    "call",
    "arguments",
    "is-instance",
    "is-subclass",
    "callable",
    "str",
    "int",
    "float",
    "bool",
    "bytes",
    "bytearray",
    "list",
    "tuple",
    "dict",
    "set",
    "frozenset",
    "complex",
    "none",
    "nonetype",
];

impl ValidRequest {
    /// `content_type` is the value of the header, if there is one.
    pub fn read(
        kind: RequestKind,
        content_type: Option<&str>,
        body: &[u8],
    ) -> Result<Self, ApiError> {
        let content_type = content_type.unwrap_or_default();
        let value = if body.is_empty() || !is_json(content_type) {
            Value::None
        } else {
            parse(body)?
        };
        let media_type = content_type.split(';').next().unwrap_or_default();
        if !media_type.eq_ignore_ascii_case("application/json") {
            return Err(refusal(
                &["Unsupported Media Type: Only 'application/json' is allowed".into()],
                1,
                None,
            ));
        }
        if value == Value::None {
            return Err(of_lines(&[ErrorLine {
                kind: "missing",
                loc: Vec::new(),
                message: "Field required".into(),
                input: Value::None,
                ctx: Vec::new(),
            }]));
        }
        let schemas = schemas();
        let (schema, read_anyway): (_, &[&str]) = match kind {
            RequestKind::Chat => (&schemas.chat, &[]),
            RequestKind::Completion => (
                &schemas.completion,
                &["mm_processor_kwargs", "media_io_kwargs"],
            ),
            RequestKind::Tokenize => (
                &schemas.tokenize,
                &[
                    "mm_processor_kwargs",
                    "media_io_kwargs",
                    "kv_transfer_params",
                    "echo",
                ],
            ),
            RequestKind::Detokenize => (&schemas.detokenize, &[]),
        };
        let (mut keys, mut extras) = (Vec::new(), Dict::new());
        if let Value::Dict(body) = &value {
            keys.extend(body.iter().map(|(key, _)| key.to_owned()));
            for name in read_anyway {
                if let Some(value) = body.get(name) {
                    extras.insert(*name, value.clone());
                }
            }
            if checks::has_non_text_content(body.get("messages")) {
                checks::drop_prompt_ids(&mut extras);
            }
        }
        let valid = validate(schema, value).map_err(|refused| match refused {
            Refusal::Lines(lines) => of_lines(&lines),
            Refusal::Raised(failure) => failure.into(),
        })?;
        let mut request = Self {
            class: valid.class,
            fields: Dict::new(),
            extras,
            messages: Vec::new(),
            keys,
        };
        for (name, value) in valid.fields {
            match value {
                Out::List(messages) if name == "messages" => {
                    request.messages = messages.into_iter().map(message).collect();
                }
                value => {
                    request.fields.insert(name, value.into_value(&mut None));
                }
            }
        }
        Ok(request)
    }

    /// Whether the client has set a field.
    pub(crate) fn sets(&self, name: &str) -> bool {
        self.keys.iter().any(|key| key == name)
    }

    /// A field that is not null.
    pub(crate) fn get(&self, name: &str) -> Option<&Value> {
        self.fields.get(name).filter(|v| **v != Value::None)
    }

    /// A value that is not null, be it a field or not: `getattr`.
    pub(crate) fn attribute(&self, name: &str) -> Option<&Value> {
        let extra = || self.extras.get(name).filter(|v| **v != Value::None);
        self.get(name).or_else(extra)
    }

    /// Takes the prompt another server has tokenized out of
    /// `kv_transfer_params`.
    pub(crate) fn take_prompt_ids(&mut self) -> Option<Value> {
        let name = "kv_transfer_params";
        let params = match self.fields.get_mut(name) {
            None => self.extras.get_mut(name),
            params => params,
        };
        match params {
            Some(Value::Dict(params)) => params.remove("prompt_token_ids"),
            _ => None,
        }
    }

    pub(crate) fn text(&self, name: &str) -> Option<&str> {
        self.fields.get_str(name)
    }

    pub(crate) fn boolean(&self, name: &str) -> Option<bool> {
        match self.get(name) {
            Some(Value::Bool(on)) => Some(*on),
            _ => None,
        }
    }

    pub(crate) fn flag(&self, name: &str) -> bool {
        self.boolean(name) == Some(true)
    }

    pub(crate) fn int(&self, name: &str) -> Option<i64> {
        self.get(name).and_then(to_int)
    }

    pub(crate) fn float(&self, name: &str) -> Option<f64> {
        match self.get(name)? {
            Value::Float(value) => Some(*value),
            Value::Int(digits) => digits.parse().ok(),
            _ => None,
        }
    }

    pub(crate) fn ints(&self, name: &str) -> Option<Vec<i64>> {
        match self.get(name)? {
            Value::List(list) => Some(list.iter().filter_map(to_int).collect()),
            _ => None,
        }
    }

    /// A list of texts, which may be given as a single one.
    pub(crate) fn texts(&self, name: &str) -> Option<Vec<String>> {
        match self.get(name)? {
            Value::Str(text) => Some(vec![text.clone()]),
            Value::List(list) => Some(list.iter().map(Value::to_str).collect()),
            _ => None,
        }
    }

    pub(crate) fn dict(&self, name: &str) -> Option<&Dict> {
        match self.get(name)? {
            Value::Dict(dict) => Some(dict),
            _ => None,
        }
    }
}

/// An integer. The checks that follow treat all beyond 64 bits alike.
pub(crate) fn to_int(value: &Value) -> Option<i64> {
    match value {
        Value::Int(digits) => Some(digits.parse().unwrap_or(match digits.strip_prefix('-') {
            Some(_) => i64::MIN,
            None => i64::MAX,
        })),
        Value::Bool(on) => Some((*on).into()),
        _ => None,
    }
}

fn message(message: Out) -> Message {
    let mut refused = None;
    let Value::Dict(fields) = message.into_value(&mut refused) else {
        unreachable!("a message is an object")
    };
    Message { fields, refused }
}

/// Whether FastAPI reads the body as JSON.
fn is_json(content_type: &str) -> bool {
    let kind = trim(content_type.split(';').next().unwrap_or_default()).to_lowercase();
    match kind.split_once('/') {
        Some(("application", subtype)) if !subtype.contains('/') => {
            subtype == "json" || subtype.ends_with("+json")
        }
        _ => false,
    }
}

/// `json.loads` of the bytes.
fn parse(body: &[u8]) -> Result<Value, ApiError> {
    let broken = || ApiError::detail(400, "There was an error parsing the body");
    let text = decode(body).ok_or_else(broken)?;
    pyjson::loads(&text).map_err(|error| match error {
        JsonError::Syntax { message, at } => {
            let place = text[..at].chars().count();
            of_lines(&[ErrorLine {
                kind: "json_invalid",
                loc: vec![Loc::Index(place)],
                message: "JSON decode error".into(),
                input: Value::Dict(Dict::new()),
                ctx: vec![("error", message.into())],
            }])
        }
        JsonError::IntDigits(_) | JsonError::Depth => broken(),
    })
}

/// Decodes JSON as `json.detect_encoding` tells. Lone surrogates, which
/// Python keeps, become U+FFFD as the tokenizer makes them later anyway.
fn decode(body: &[u8]) -> Option<String> {
    let utf16 = |bytes: &[u8], unit: fn([u8; 2]) -> u16| {
        let units: Vec<u16> = bytes
            .chunks(2)
            .map(|pair| pair.try_into().ok().map(unit))
            .collect::<Option<_>>()?;
        Some(String::from_utf16_lossy(&units))
    };
    let utf32 = |bytes: &[u8], unit: fn([u8; 4]) -> u32| {
        let char_of = |code: u32| match code {
            0xd800..=0xdfff => Some(char::REPLACEMENT_CHARACTER),
            code => char::from_u32(code),
        };
        bytes
            .chunks(4)
            .map(|four| four.try_into().ok().map(unit).and_then(char_of))
            .collect()
    };
    match body {
        [0, 0, 0xfe, 0xff, rest @ ..] => utf32(rest, u32::from_be_bytes),
        [0xff, 0xfe, 0, 0, rest @ ..] => utf32(rest, u32::from_le_bytes),
        [0xfe, 0xff, rest @ ..] => utf16(rest, u16::from_be_bytes),
        [0xff, 0xfe, rest @ ..] => utf16(rest, u16::from_le_bytes),
        [0xef, 0xbb, 0xbf, rest @ ..] => utf8(rest),
        [0, 0, _, _, ..] => utf32(body, u32::from_be_bytes),
        [0, _, _, _, ..] | [0, _] => utf16(body, u16::from_be_bytes),
        [_, 0, 0, 0, ..] => utf32(body, u32::from_le_bytes),
        [_, 0, _, _, ..] | [_, 0] => utf16(body, u16::from_le_bytes),
        _ => utf8(body),
    }
}

/// UTF-8 that may hold encoded surrogates.
fn utf8(mut bytes: &[u8]) -> Option<String> {
    let mut text = String::with_capacity(bytes.len());
    loop {
        match std::str::from_utf8(bytes) {
            Ok(rest) => {
                text += rest;
                return Some(text);
            }
            Err(error) => {
                let (valid, rest) = bytes.split_at(error.valid_up_to());
                text += std::str::from_utf8(valid).expect("checked above");
                let [0xed, 0xa0..=0xbf, 0x80..=0xbf, rest @ ..] = rest else {
                    return None;
                };
                text.push(char::REPLACEMENT_CHARACTER);
                bytes = rest;
            }
        }
    }
}

fn of_lines(lines: &[ErrorLine]) -> ApiError {
    let shown: Vec<String> = lines.iter().take(MAX_REPORTED_ERRORS).map(show).collect();
    refusal(&shown, lines.len(), lines.first().map(place))
}

/// `validation_exception_handler`.
fn refusal(shown: &[String], count: usize, param: Option<String>) -> ApiError {
    let label = if count == 1 { "error" } else { "errors" };
    let mut message = format!("{count} validation {label}:");
    for line in shown {
        message += "\n  ";
        message += line;
    }
    if count > shown.len() {
        message += &format!("\n  ...and {} more {label}", count - shown.len());
    }
    ApiError::validation(&message, param)
}

/// `_format_error`: the dict of an error, bounded in size.
fn show(line: &ErrorLine) -> String {
    let mut error = Dict::new();
    error.insert("type", line.kind.into());
    error.insert("loc", place(line).as_str().into());
    error.insert("msg", line.message.as_str().into());
    error.insert("input", summary(&line.input).as_str().into());
    if !line.ctx.is_empty() {
        let mut ctx = Dict::new();
        for (key, value) in &line.ctx {
            ctx.insert(*key, value.clone());
        }
        error.insert("ctx", Value::Dict(ctx));
    }
    cut(&Value::Dict(error).repr(), MAX_ERROR_CHARS)
}

/// `_summarize_error_input`.
fn summary(input: &Value) -> String {
    match input {
        Value::List(list) => format!("<list of {} items>", list.len()),
        Value::Dict(dict) => format!("<dict of {} items>", dict.len()),
        other => cut(&other.to_str(), MAX_INPUT_CHARS),
    }
}

fn cut(text: &str, limit: usize) -> String {
    match text.char_indices().nth(limit) {
        Some((end, _)) => format!("{}...[truncated]", &text[..end]),
        None => text.to_owned(),
    }
}

/// `clean_loc_for_param`: the dotted place without what names a type.
fn place(line: &ErrorLine) -> String {
    let is_internal = |part: &str| {
        part.contains(['[', ']', '{', '}', '(', ')'])
            || INTERNAL_MARKERS.contains(&part.to_lowercase().as_str())
    };
    // The place starts with `body`, which is no marker.
    let mut place = "body".to_owned();
    for part in line.loc.iter().rev().map(Loc::to_string) {
        if !is_internal(&part) {
            place.push('.');
            place += &part;
        }
    }
    place
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_comes_in_all_encodings() {
        let text = "[\"ä𝄞\"]";
        let units: Vec<u16> = text.encode_utf16().collect();
        let le: Vec<u8> = units.iter().flat_map(|u| u.to_le_bytes()).collect();
        let be: Vec<u8> = units.iter().flat_map(|u| u.to_be_bytes()).collect();
        let le32: Vec<u8> = text
            .chars()
            .flat_map(|c| (c as u32).to_le_bytes())
            .collect();
        let be32: Vec<u8> = text
            .chars()
            .flat_map(|c| (c as u32).to_be_bytes())
            .collect();
        let with = |bom: &[u8], bytes: &[u8]| [bom, bytes].concat();
        for body in [
            text.as_bytes().to_vec(),
            with(&[0xef, 0xbb, 0xbf], text.as_bytes()),
            le.clone(),
            be.clone(),
            with(&[0xff, 0xfe], &le),
            with(&[0xfe, 0xff], &be),
            le32.clone(),
            be32.clone(),
            with(&[0xff, 0xfe, 0, 0], &le32),
            with(&[0, 0, 0xfe, 0xff], &be32),
        ] {
            assert_eq!(decode(&body).as_deref(), Some(text), "{body:x?}");
        }
        assert_eq!(decode(b"1\0").as_deref(), Some("1"));
        assert_eq!(decode(b"\x001").as_deref(), Some("1"));
        assert_eq!(decode(b"a\xed\xa0\x80b").as_deref(), Some("a\u{fffd}b"));
        for broken in [&b"\xff"[..], b"a\xc3", b"\xff\xfe1", b"1\0\0\0\0\0\x11\0"] {
            assert_eq!(decode(broken), None, "{broken:x?}");
        }
    }
}
