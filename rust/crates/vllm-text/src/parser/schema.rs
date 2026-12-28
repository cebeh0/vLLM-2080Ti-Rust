// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Tool arguments to the types their schema asks for
//! (`tool_parsers/utils.py` and the type correction in
//! `parser/engine/parser_engine.py`).

use std::sync::OnceLock;

use fancy_regex::Regex;

use super::ParserError;
use crate::pyjson::{self, is_space, Dict, Value};

/// `sys.get_int_max_str_digits()`.
const MAX_INT_DIGITS: usize = 4300;

/// `parameters.properties` of a tool.
#[derive(Debug, Clone, PartialEq)]
enum Properties {
    /// None, or empty.
    Missing,
    Dict(Dict),
    /// Not an object. The reference fails as soon as it looks inside.
    Invalid(&'static str),
}

/// The parameter schemas of the request's tools, by name.
#[derive(Debug, Clone, Default)]
pub(super) struct ToolSchemas(Vec<(String, Properties)>);

impl ToolSchemas {
    /// `tools` as the request's Pydantic models dump them.
    pub(super) fn new(tools: Option<&Value>) -> Self {
        let Some(Value::List(tools)) = tools else {
            return Self::default();
        };
        let schema = |tool: &Value| {
            let Value::Dict(tool) = tool else { return None };
            let Some(Value::Dict(function)) = tool.get("function") else {
                return None;
            };
            let properties = match function.get("parameters") {
                Some(Value::Dict(parameters)) => parameters.get("properties"),
                _ => None,
            };
            let properties = match properties {
                Some(Value::Dict(dict)) if !dict.is_empty() => Properties::Dict(dict.clone()),
                Some(other) if other.truthy() => Properties::Invalid(other.type_name()),
                _ => Properties::Missing,
            };
            Some((function.get_str("name")?.to_owned(), properties))
        };
        Self(tools.iter().filter_map(schema).collect())
    }

    /// Whether the request has a tool of this name.
    pub(super) fn has(&self, name: &str) -> bool {
        self.0.iter().any(|(known, _)| known == name)
    }

    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// `find_tool_properties`: of the first tool with this name. `attribute`
    /// is what the reference uses of them, for its error message.
    fn properties(
        &self,
        name: &str,
        attribute: &'static str,
    ) -> Result<Option<&Dict>, ParserError> {
        match self.0.iter().find(|(n, _)| n == name) {
            Some((_, Properties::Dict(dict))) => Ok(Some(dict)),
            Some((_, Properties::Invalid(found))) => Err(ParserError::Schema { found, attribute }),
            _ => Ok(None),
        }
    }

    /// The parameters that are strings whatever the model writes, so that
    /// their values can go out while they are open. `None` without a schema:
    /// all are strings then.
    pub(super) fn string_keys(&self, tool: &str) -> Result<Option<Vec<String>>, ParserError> {
        Ok(self.properties(tool, "items")?.map(|properties| {
            properties
                .iter()
                .filter(|(_, schema)| types_of(schema) == ["string"])
                .map(|(key, _)| key.to_owned())
                .collect()
        }))
    }

    /// `_fix_arg_types`: the JSON of the arguments with the types of the
    /// schema. Unchanged if there is no schema or nothing to change.
    pub(super) fn fix_types(&self, json: String, tool: &str) -> Result<String, ParserError> {
        let mut args = match pyjson::loads(&json) {
            Ok(Value::Dict(args)) if !args.is_empty() => args,
            _ => return Ok(json),
        };
        let Some(properties) = self.properties(tool, "get")? else {
            return Ok(json);
        };
        Ok(if coerce_dict(&mut args, properties) {
            Value::Dict(args).dumps()
        } else {
            json
        })
    }
}

/// `_coerce_dict`: whether something changed.
fn coerce_dict(args: &mut Dict, properties: &Dict) -> bool {
    let mut changed = false;
    for (key, value) in args.iter_mut() {
        if let Some(Value::Dict(schema)) = properties.get(key) {
            changed |= coerce_value(value, schema);
        }
    }
    changed
}

/// `_coerce_value`: whether something changed.
fn coerce_value(value: &mut Value, schema: &Dict) -> bool {
    match value {
        Value::Str(text) => match coerce(text, &types_of_dict(schema)) {
            Some(coerced) => {
                *value = coerced;
                true
            }
            None => false,
        },
        Value::Dict(dict) => match schema.get("properties") {
            Some(Value::Dict(properties)) => coerce_dict(dict, properties),
            _ => false,
        },
        Value::List(items) => match schema.get("items") {
            Some(Value::Dict(schema)) => {
                let mut changed = false;
                for item in items {
                    changed |= coerce_value(item, schema);
                }
                changed
            }
            _ => false,
        },
        scalar => {
            let text = scalar.dumps();
            let coerced = coerce(&text, &types_of_dict(schema)).unwrap_or(Value::Str(text));
            let changed = coerced != *scalar;
            *scalar = coerced;
            changed
        }
    }
}

/// `extract_types_from_schema`, without repetitions.
fn types_of(schema: &Value) -> Vec<String> {
    match schema {
        Value::Dict(schema) => types_of_dict(schema),
        _ => vec!["string".into()],
    }
}

fn types_of_dict(schema: &Dict) -> Vec<String> {
    let mut types: Vec<String> = Vec::new();
    let mut add = |name: &str| {
        if !types.iter().any(|t| t == name) {
            types.push(name.to_owned());
        }
    };
    match schema.get("type") {
        Some(Value::Str(name)) => add(name),
        Some(Value::List(names)) => {
            for name in names {
                if let Value::Str(name) = name {
                    add(name);
                }
            }
        }
        _ => {}
    }
    if let Some(Value::List(values)) = schema.get("enum") {
        for value in values {
            add(match value {
                Value::None => "null",
                Value::Bool(_) => "boolean",
                Value::Int(_) => "integer",
                Value::Float(_) => "number",
                Value::Str(_) => "string",
                Value::List(_) => "array",
                Value::Dict(_) => "object",
            });
        }
    }
    for field in ["anyOf", "oneOf", "allOf"] {
        if let Some(Value::List(choices)) = schema.get(field) {
            for choice in choices {
                types_of(choice).iter().for_each(|name| add(name));
            }
        }
    }
    if types.is_empty() {
        types.push("string".into());
    }
    types
}

/// `_TYPE_ALIASES`.
fn canonical(name: &str) -> String {
    let name = name.trim_matches(is_space).to_lowercase();
    match name.as_str() {
        "str" | "text" | "varchar" | "char" | "enum" => "string".into(),
        "int" | "int32" | "int64" | "uint" | "uint32" | "uint64" | "long" | "short"
        | "unsigned" => "integer".into(),
        "float" | "float32" | "float64" | "double" => "number".into(),
        "bool" => "boolean".into(),
        "dict" => "object".into(),
        "arr" | "list" | "sequence" => "array".into(),
        _ => name,
    }
}

/// `coerce_to_schema_type`: the first type the text can be read as, `None` if
/// it stays the string it is.
fn coerce(text: &str, types: &[String]) -> Option<Value> {
    let types: Vec<String> = types.iter().map(|name| canonical(name)).collect();
    let wants = |name: &str| types.iter().any(|t| t == name);
    if wants("null") && text.to_lowercase() == "null" {
        return Some(Value::None);
    }
    if wants("integer") || wants("number") {
        if let Some(int) = parse_int(text) {
            return Some(int);
        }
    }
    if wants("number") {
        if let Some(number) = parse_float(text) {
            return Some(number);
        }
    }
    if wants("boolean") {
        match text.to_lowercase().trim_matches(is_space) {
            "true" | "1" => return Some(Value::Bool(true)),
            "false" | "0" => return Some(Value::Bool(false)),
            _ => {}
        }
    }
    // Any JSON will do for an object or an array, and for unknown types.
    let json = || pyjson::loads(text).ok().filter(is_finite);
    if wants("object") || wants("array") {
        if let Some(value) = json() {
            return Some(value);
        }
    }
    if wants("string") {
        return None;
    }
    json()
}

/// Whether JSON can hold the value.
fn is_finite(value: &Value) -> bool {
    match value {
        Value::Float(f) => f.is_finite(),
        Value::List(items) => items.iter().all(is_finite),
        Value::Dict(dict) => dict.iter().all(|(_, v)| is_finite(v)),
        _ => true,
    }
}

/// `int(text)`.
fn parse_int(text: &str) -> Option<Value> {
    let text = ascii_number(text)?;
    let (negative, digits) = match text.as_bytes().first()? {
        b'-' => (true, &text[1..]),
        b'+' => (false, &text[1..]),
        _ => (false, text.as_str()),
    };
    let digits = without_underscores(digits)?;
    if digits.is_empty()
        || digits.len() > MAX_INT_DIGITS
        || !digits.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    Some(int(negative, digits.trim_start_matches('0')))
}

fn int(negative: bool, digits: &str) -> Value {
    Value::Int(match digits {
        "" => "0".into(),
        digits if negative => format!("-{digits}"),
        digits => digits.into(),
    })
}

/// `float(text)`, as an integer if it is one. `None` also for infinity and
/// NaN, which JSON does not have.
fn parse_float(text: &str) -> Option<Value> {
    let text = without_underscores(&ascii_number(text)?)?;
    // Rust also reads "inf" and "nan"; those do not matter here.
    let float: f64 = text.parse().ok()?;
    if !float.is_finite() {
        return None;
    }
    if float.fract() != 0.0 {
        return Some(Value::Float(float));
    }
    let digits = format!("{:.0}", float.abs());
    Some(int(float < 0.0, digits.trim_start_matches('0')))
}

/// Without the underscores Python allows between two digits.
fn without_underscores(text: &str) -> Option<String> {
    let bytes = text.as_bytes();
    let digit = |at: Option<usize>| {
        at.and_then(|at| bytes.get(at))
            .is_some_and(u8::is_ascii_digit)
    };
    let allowed = |(at, _)| digit(usize::checked_sub(at, 1)) && digit(Some(at + 1));
    text.match_indices('_')
        .all(allowed)
        .then(|| text.replace('_', ""))
}

/// `_PyUnicode_TransformDecimalAndSpaceToASCII` and the trimming after it:
/// decimal digits of any script become ASCII. `None` if other characters
/// remain that no number has.
fn ascii_number(text: &str) -> Option<String> {
    let ascii = text
        .chars()
        .map(|c| match c {
            c if c.is_ascii() => Some(c),
            c if is_space(c) => Some(' '),
            c => decimal_digit(c),
        })
        .collect::<Option<String>>()?;
    // C's `isspace`, which leaves out U+001C to U+001F.
    let trimmed = ascii.trim_matches(|c| matches!(c, ' ' | '\t'..='\r'));
    Some(trimmed.to_owned())
}

/// The ASCII digit with the value of a decimal digit (Unicode 15.0, as
/// Python 3.12 knows it).
fn decimal_digit(c: char) -> Option<char> {
    static DECIMAL: OnceLock<Regex> = OnceLock::new();
    let decimal = DECIMAL
        .get_or_init(|| Regex::new(r"[\p{Age=15.0}&&\p{Nd}]").expect("a valid character class"));
    let is_decimal = |c: char| {
        decimal
            .is_match(c.encode_utf8(&mut [0; 4]))
            .expect("a character class does not backtrack")
    };
    if !is_decimal(c) {
        return None;
    }
    // Decimal digits come in runs from zero to nine.
    let before = (0..c as u32)
        .rev()
        .map_while(char::from_u32)
        .take_while(|&c| is_decimal(c))
        .count();
    char::from_digit((before % 10) as u32, 10)
}
