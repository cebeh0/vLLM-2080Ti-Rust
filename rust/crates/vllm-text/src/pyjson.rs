// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! JSON values as Python holds them.
//!
//! Tool schemas and tool arguments reach the prompt through `json.loads` and
//! `json.dumps(..., ensure_ascii=False)`, so the token ids depend on Python's
//! details: `1.0` and `1` stay apart, integers have any length, `1e400` is
//! `Infinity`, a repeated key keeps its first place and its last value, and
//! error messages show values with `repr`.
//!
//! One difference: a Python string can hold a lone surrogate (`"\ud800"`), a
//! Rust string cannot. [`loads`] puts U+FFFD in its place, which is what
//! tiktoken makes of it before it encodes the text.

use std::collections::HashMap;
use std::fmt;
use std::fmt::Write as _;
use std::sync::OnceLock;

use fancy_regex::Regex;

/// Nesting deeper than this is refused, so that a request cannot exhaust the
/// stack (Python raises `RecursionError` at a limit of its own).
const MAX_DEPTH: usize = 1000;

/// Python's `sys.get_int_max_str_digits()`.
const MAX_INT_DIGITS: usize = 4300;

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    None,
    Bool(bool),
    /// The decimal digits, with a minus sign where needed.
    Int(String),
    Float(f64),
    Str(String),
    List(Vec<Value>),
    Dict(Dict),
}

/// A `dict` with string keys, in insertion order. Requests have few keys, so
/// lookups scan.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Dict(Vec<(String, Value)>);

impl AsRef<Dict> for Dict {
    fn as_ref(&self) -> &Self {
        self
    }
}

impl Dict {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.0.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    pub fn get_mut(&mut self, key: &str) -> Option<&mut Value> {
        self.0.iter_mut().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    /// The string under `key`, if there is one.
    pub fn get_str(&self, key: &str) -> Option<&str> {
        match self.get(key) {
            Some(Value::Str(s)) => Some(s),
            _ => None,
        }
    }

    pub fn contains_key(&self, key: &str) -> bool {
        self.get(key).is_some()
    }

    /// Sets `key`; a key that exists keeps its place.
    pub fn insert(&mut self, key: impl Into<String>, value: Value) {
        let key = key.into();
        match self.0.iter_mut().find(|(k, _)| *k == key) {
            Some((_, v)) => *v = value,
            None => self.0.push((key, value)),
        }
    }

    pub fn remove(&mut self, key: &str) -> Option<Value> {
        let at = self.0.iter().position(|(k, _)| k == key)?;
        Some(self.0.remove(at).1)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &Value)> {
        self.0.iter().map(|(k, v)| (k.as_str(), v))
    }

    pub fn iter_mut(&mut self) -> impl Iterator<Item = (&str, &mut Value)> {
        self.0.iter_mut().map(|(k, v)| (k.as_str(), v))
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl From<&str> for Value {
    fn from(s: &str) -> Self {
        Value::Str(s.to_owned())
    }
}

impl From<bool> for Value {
    fn from(b: bool) -> Self {
        Value::Bool(b)
    }
}

impl Value {
    /// `bool(value)`.
    pub fn truthy(&self) -> bool {
        match self {
            Value::None => false,
            Value::Bool(b) => *b,
            Value::Int(digits) => digits != "0",
            Value::Float(f) => *f != 0.0,
            Value::Str(s) => !s.is_empty(),
            Value::List(l) => !l.is_empty(),
            Value::Dict(d) => !d.is_empty(),
        }
    }

    /// `type(value).__name__`.
    pub fn type_name(&self) -> &'static str {
        match self {
            Value::None => "NoneType",
            Value::Bool(_) => "bool",
            Value::Int(_) => "int",
            Value::Float(_) => "float",
            Value::Str(_) => "str",
            Value::List(_) => "list",
            Value::Dict(_) => "dict",
        }
    }

    /// `repr(value)`.
    pub fn repr(&self) -> String {
        let mut out = String::new();
        self.write_repr(&mut out);
        out
    }

    /// `repr(value)` as pydantic shows it in an error: at most 50 bytes, the
    /// middle left out.
    pub fn repr_short(&self) -> String {
        let repr = self.repr();
        if repr.len() <= 50 {
            return repr;
        }
        let (mut head, mut tail) = (25, repr.len() - 24);
        while !repr.is_char_boundary(head) {
            head -= 1;
        }
        while !repr.is_char_boundary(tail) {
            tail += 1;
        }
        format!("{}...{}", &repr[..head], &repr[tail..])
    }

    /// `str(value)`.
    pub fn to_str(&self) -> String {
        match self {
            Value::Str(s) => s.clone(),
            other => other.repr(),
        }
    }

    fn write_repr(&self, out: &mut String) {
        match self {
            Value::None => out.push_str("None"),
            Value::Bool(true) => out.push_str("True"),
            Value::Bool(false) => out.push_str("False"),
            Value::Int(digits) => out.push_str(digits),
            Value::Float(f) => out.push_str(&float_repr(*f)),
            Value::Str(s) => write_str_repr(s, out),
            Value::List(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    item.write_repr(out);
                }
                out.push(']');
            }
            Value::Dict(dict) => {
                out.push('{');
                for (i, (key, value)) in dict.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    write_str_repr(key, out);
                    out.push_str(": ");
                    value.write_repr(out);
                }
                out.push('}');
            }
        }
    }

    /// `json.dumps(value, ensure_ascii=False)`.
    pub fn dumps(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out);
        out
    }

    fn write_json(&self, out: &mut String) {
        match self {
            Value::None => out.push_str("null"),
            Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Value::Int(digits) => out.push_str(digits),
            Value::Float(f) if f.is_nan() => out.push_str("NaN"),
            Value::Float(f) if f.is_infinite() => {
                out.push_str(if *f > 0.0 { "Infinity" } else { "-Infinity" })
            }
            Value::Float(f) => out.push_str(&float_repr(*f)),
            Value::Str(s) => write_json_str(s, out),
            Value::List(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    item.write_json(out);
                }
                out.push(']');
            }
            Value::Dict(dict) => {
                out.push('{');
                for (i, (key, value)) in dict.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    write_json_str(key, out);
                    out.push_str(": ");
                    value.write_json(out);
                }
                out.push('}');
            }
        }
    }
}

fn write_json_str(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            c if c < ' ' => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// `repr(s)` of a string.
pub fn str_repr(s: &str) -> String {
    let mut out = String::new();
    write_str_repr(s, &mut out);
    out
}

fn write_str_repr(s: &str, out: &mut String) {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if is_printable(c) => out.push(c),
            c => {
                let cp = c as u32;
                let _ = match cp {
                    0..=0xff => write!(out, "\\x{cp:02x}"),
                    0x100..=0xffff => write!(out, "\\u{cp:04x}"),
                    _ => write!(out, "\\U{cp:08x}"),
                };
            }
        }
    }
    out.push(quote);
}

/// `c.isprintable()` of the reference's Python 3.12, which knows Unicode 15.0.
pub fn is_printable(c: char) -> bool {
    static PRINTABLE: OnceLock<Regex> = OnceLock::new();
    if c.is_ascii() {
        return (' '..='~').contains(&c);
    }
    PRINTABLE
        .get_or_init(|| {
            Regex::new(r"[\p{Age=15.0}&&[^\p{C}\p{Z}]]").expect("a valid character class")
        })
        .is_match(c.encode_utf8(&mut [0; 4]))
        .expect("a character class does not backtrack")
}

/// `c.isspace()`: Unicode's white space plus the separators U+001C to U+001F.
pub fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)
}

/// `repr(f)`: the shortest digits that read back as `f`, with an exponent
/// below 1e-4 and from 1e16 on.
pub fn float_repr(f: f64) -> String {
    if f.is_nan() {
        return "nan".into();
    }
    if f.is_infinite() {
        return if f > 0.0 { "inf" } else { "-inf" }.into();
    }
    let shortest = format!("{:e}", f.abs());
    // Halfway between two candidates of the same length Rust rounds up,
    // Python to the even digit, as Rust does for a given number of digits.
    let decimals = shortest.find('e').unwrap_or(0).saturating_sub(2);
    let even = format!("{:.decimals$e}", f.abs());
    let chosen = if even.parse() == Ok(f.abs()) {
        even
    } else {
        shortest
    };
    let (mantissa, exponent) = chosen.split_once('e').expect("{:e} has an exponent");
    let exponent: i32 = exponent.parse().expect("{:e} has a decimal exponent");
    let sign = if f.is_sign_negative() { "-" } else { "" };
    if !(-4..16).contains(&exponent) {
        let exponent_sign = if exponent < 0 { '-' } else { '+' };
        return format!("{sign}{mantissa}e{exponent_sign}{:02}", exponent.abs());
    }
    let digits = mantissa.replace('.', "");
    if exponent < 0 {
        let zeros = "0".repeat(exponent.unsigned_abs() as usize - 1);
        return format!("{sign}0.{zeros}{digits}");
    }
    let whole = exponent as usize + 1;
    if digits.len() <= whole {
        return format!("{sign}{digits:0<whole$}.0");
    }
    format!("{sign}{}.{}", &digits[..whole], &digits[whole..])
}

/// Why [`loads`] refused a text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JsonError {
    /// Not JSON (`json.JSONDecodeError`): Python's message and the byte.
    Syntax { message: &'static str, at: usize },
    /// An integer with more digits than Python converts (`ValueError`).
    IntDigits(usize),
    /// Nested deeper than this port reads.
    Depth,
}

impl fmt::Display for JsonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Syntax { message, at } => write!(f, "{message}: byte {at}"),
            Self::IntDigits(n) => write!(
                f,
                "Exceeds the limit ({MAX_INT_DIGITS} digits) for integer string conversion: \
                 value has {n} digits; use sys.set_int_max_str_digits() to increase the limit"
            ),
            Self::Depth => write!(f, "JSON nested deeper than {MAX_DEPTH} levels"),
        }
    }
}

impl std::error::Error for JsonError {}

/// `json.loads(text)`.
pub fn loads(text: &str) -> Result<Value, JsonError> {
    let mut parser = Parser { text, at: 0 };
    parser.skip_space();
    let value = parser.value(0)?;
    parser.skip_space();
    if parser.at < text.len() {
        return Err(parser.syntax("Extra data"));
    }
    Ok(value)
}

struct Parser<'a> {
    text: &'a str,
    at: usize,
}

impl Parser<'_> {
    fn syntax(&self, message: &'static str) -> JsonError {
        JsonError::Syntax {
            message,
            at: self.at,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.text.as_bytes().get(self.at).copied()
    }

    fn skip_space(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.at += 1;
        }
    }

    fn take(&mut self, literal: &str) -> bool {
        let found = self.text.as_bytes()[self.at..].starts_with(literal.as_bytes());
        if found {
            self.at += literal.len();
        }
        found
    }

    fn value(&mut self, depth: usize) -> Result<Value, JsonError> {
        if depth > MAX_DEPTH {
            return Err(JsonError::Depth);
        }
        match self.peek() {
            Some(b'"') => {
                self.at += 1;
                Ok(Value::Str(self.string()?))
            }
            Some(b'{') => {
                self.at += 1;
                self.object(depth)
            }
            Some(b'[') => {
                self.at += 1;
                self.array(depth)
            }
            Some(b'n') if self.take("null") => Ok(Value::None),
            Some(b't') if self.take("true") => Ok(Value::Bool(true)),
            Some(b'f') if self.take("false") => Ok(Value::Bool(false)),
            Some(b'N') if self.take("NaN") => Ok(Value::Float(f64::NAN)),
            Some(b'I') if self.take("Infinity") => Ok(Value::Float(f64::INFINITY)),
            Some(b'-') if self.take("-Infinity") => Ok(Value::Float(f64::NEG_INFINITY)),
            Some(b'-' | b'0'..=b'9') => self.number(),
            _ => Err(self.syntax("Expecting value")),
        }
    }

    fn digits(&mut self) -> usize {
        let start = self.at;
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.at += 1;
        }
        self.at - start
    }

    fn number(&mut self) -> Result<Value, JsonError> {
        let start = self.at;
        self.take("-");
        let first = self.at;
        if !self.take("0") && self.digits() == 0 {
            self.at = start;
            return Err(self.syntax("Expecting value"));
        }
        let integer_end = self.at;
        // A fraction or an exponent without digits is not part of the number.
        if self.take(".") && self.digits() == 0 {
            self.at = integer_end;
        }
        let fraction_end = self.at;
        if self.take("e") || self.take("E") {
            let _ = self.take("+") || self.take("-");
            if self.digits() == 0 {
                self.at = fraction_end;
            }
        }
        let number = &self.text[start..self.at];
        if self.at > integer_end {
            let float = number.parse().expect("a JSON number is a Rust float");
            return Ok(Value::Float(float));
        }
        let digits = integer_end - first;
        if digits > MAX_INT_DIGITS {
            return Err(JsonError::IntDigits(digits));
        }
        Ok(Value::Int(if number == "-0" { "0" } else { number }.into()))
    }

    /// The rest of a string after its opening quote.
    fn string(&mut self) -> Result<String, JsonError> {
        let unterminated = JsonError::Syntax {
            message: "Unterminated string starting at",
            at: self.at - 1,
        };
        let mut out = String::new();
        loop {
            let run = self.at;
            while !matches!(self.peek(), None | Some(b'"' | b'\\' | 0..=0x1f)) {
                self.at += 1;
            }
            out.push_str(&self.text[run..self.at]);
            match self.peek() {
                Some(b'"') => {
                    self.at += 1;
                    return Ok(out);
                }
                Some(b'\\') => {
                    let Some(&escape) = self.text.as_bytes().get(self.at + 1) else {
                        return Err(unterminated);
                    };
                    let c = match escape {
                        b'"' | b'\\' | b'/' => escape as char,
                        b'b' => '\x08',
                        b'f' => '\x0c',
                        b'n' => '\n',
                        b'r' => '\r',
                        b't' => '\t',
                        b'u' => {
                            self.at += 1;
                            out.push(self.unicode_escape()?);
                            continue;
                        }
                        _ => return Err(self.syntax("Invalid \\escape")),
                    };
                    self.at += 2;
                    out.push(c);
                }
                None => return Err(unterminated),
                Some(_) => return Err(self.syntax("Invalid control character at")),
            }
        }
    }

    /// `XXXX` of an escape, from its `u` on.
    fn hex4(&mut self) -> Result<u32, JsonError> {
        let hex = self.text.as_bytes().get(self.at + 1..self.at + 5);
        let code = hex
            .filter(|h| h.iter().all(u8::is_ascii_hexdigit))
            .and_then(|h| std::str::from_utf8(h).ok())
            .and_then(|h| u32::from_str_radix(h, 16).ok())
            .filter(|_| self.has_chars(6))
            .ok_or_else(|| self.syntax("Invalid \\uXXXX escape"))?;
        self.at += 5;
        Ok(code)
    }

    fn has_chars(&self, n: usize) -> bool {
        self.text[self.at..].chars().nth(n - 1).is_some()
    }

    /// The character of `\uXXXX` (from the `u` on) or of a surrogate pair.
    fn unicode_escape(&mut self) -> Result<char, JsonError> {
        let code = self.hex4()?;
        if (0xd800..0xdc00).contains(&code) {
            let after_high = self.at;
            if self.has_chars(7) && self.take("\\u") {
                self.at -= 1;
                let low = self.hex4()?;
                if (0xdc00..0xe000).contains(&low) {
                    let joined = 0x10000 + ((code - 0xd800) << 10) + (low - 0xdc00);
                    return Ok(char::from_u32(joined).expect("a surrogate pair is a character"));
                }
                self.at = after_high;
            }
        }
        Ok(char::from_u32(code).unwrap_or(char::REPLACEMENT_CHARACTER))
    }

    fn array(&mut self, depth: usize) -> Result<Value, JsonError> {
        let mut items = Vec::new();
        self.skip_space();
        if self.take("]") {
            return Ok(Value::List(items));
        }
        loop {
            self.skip_space();
            items.push(self.value(depth + 1)?);
            self.skip_space();
            if self.take("]") {
                return Ok(Value::List(items));
            }
            if !self.take(",") {
                return Err(self.syntax("Expecting ',' delimiter"));
            }
        }
    }

    fn object(&mut self, depth: usize) -> Result<Value, JsonError> {
        let mut entries: Vec<(String, Value)> = Vec::new();
        let mut places: HashMap<String, usize> = HashMap::new();
        self.skip_space();
        if self.take("}") {
            return Ok(Value::Dict(Dict(entries)));
        }
        loop {
            self.skip_space();
            if self.peek() != Some(b'"') {
                return Err(self.syntax("Expecting property name enclosed in double quotes"));
            }
            self.at += 1;
            let key = self.string()?;
            self.skip_space();
            if !self.take(":") {
                return Err(self.syntax("Expecting ':' delimiter"));
            }
            self.skip_space();
            let value = self.value(depth + 1)?;
            match places.get(&key) {
                Some(&place) => entries[place].1 = value,
                None => {
                    places.insert(key.clone(), entries.len());
                    entries.push((key, value));
                }
            }
            self.skip_space();
            if self.take("}") {
                return Ok(Value::Dict(Dict(entries)));
            }
            if !self.take(",") {
                return Err(self.syntax("Expecting ',' delimiter"));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floats_print_as_in_python() {
        for (f, repr) in [
            (0.0, "0.0"),
            (-0.0, "-0.0"),
            (1.0, "1.0"),
            (-100.0, "-100.0"),
            (0.1, "0.1"),
            (1234.5, "1234.5"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (0.00012345, "0.00012345"),
            (1e15, "1000000000000000.0"),
            (9007199254740992.0, "9007199254740992.0"),
            (1e16, "1e+16"),
            (-1.5e300, "-1.5e+300"),
            (5e-324, "5e-324"),
            // Halfway between two shortest candidates.
            (-(2215599002060575.0 + 0.25), "-2215599002060575.2"),
            (2215599002060575.0 + 0.75, "2215599002060575.8"),
            (f64::MAX, "1.7976931348623157e+308"),
            (f64::NAN, "nan"),
            (f64::NEG_INFINITY, "-inf"),
        ] {
            assert_eq!(float_repr(f), repr);
        }
    }

    #[test]
    fn repr_picks_the_quote_and_escapes() {
        assert_eq!(str_repr("a"), "'a'");
        assert_eq!(str_repr("it's"), "\"it's\"");
        assert_eq!(str_repr("it's \"x\"\n"), r#"'it\'s "x"\n'"#);
        assert_eq!(
            str_repr("\u{e9}\u{200b}\u{85}\u{e0001}"),
            "'\u{e9}\\u200b\\x85\\U000e0001'"
        );
        let value = loads(r#"{"a": [1, null, true, 1.0], "b": {}}"#).unwrap();
        assert_eq!(value.repr(), "{'a': [1, None, True, 1.0], 'b': {}}");
    }

    #[test]
    fn syntax_errors_are_pythons() {
        for (text, message, at) in [
            ("", "Expecting value", 0),
            ("[1,", "Expecting value", 3),
            ("[1 2]", "Expecting ',' delimiter", 3),
            ("-x", "Expecting value", 0),
            (r#""a"#, "Unterminated string starting at", 0),
            (r#"["a\"#, "Unterminated string starting at", 1),
            (r#"["\q"]"#, "Invalid \\escape", 2),
            ("\"\t\"", "Invalid control character at", 1),
            (r#""\u12"#, "Invalid \\uXXXX escape", 2),
            // Python wants a character after the four digits.
            (r#""\u1234"#, "Invalid \\uXXXX escape", 2),
            (r#""\u12g4""#, "Invalid \\uXXXX escape", 2),
            (r#""\ud800\u12g4""#, "Invalid \\uXXXX escape", 8),
            (r#"{"a": 1 "b""#, "Expecting ',' delimiter", 8),
            (
                r#"{"a": 1, b"#,
                "Expecting property name enclosed in double quotes",
                9,
            ),
            ("1 1", "Extra data", 2),
        ] {
            assert_eq!(
                loads(text),
                Err(JsonError::Syntax { message, at }),
                "{text}"
            );
        }
        assert_eq!(loads(r#""\ud800\u0041""#), Ok("\u{fffd}A".into()));
    }

    #[test]
    fn deep_nesting_is_an_error() {
        let nested = |n: usize| "[".repeat(n) + &"]".repeat(n);
        assert!(loads(&nested(MAX_DEPTH)).is_ok());
        assert_eq!(loads(&nested(100_000)), Err(JsonError::Depth));
    }
}
