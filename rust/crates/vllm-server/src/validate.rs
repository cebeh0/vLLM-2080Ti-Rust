// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Validates a request body against a [`Schema`] the way pydantic-core 2.50
//! does it for the reference (`validate_python` in lax mode on what
//! `json.loads` returned): the same conversions, the same choice in unions
//! and the same errors in the same order.

use vllm_text::pydantic::{self, Finding};
use vllm_text::pyjson::{Dict, Value};

use crate::checks::{self, Check};
use crate::error::Failure;
use crate::schema::{DefaultValue, Field, Node, Schema};

/// A validated value.
#[derive(Debug, Clone)]
pub(crate) enum Out {
    Value(Value),
    List(Vec<Out>),
    Dict(Vec<(String, Out)>),
    /// An instance of a model or a dataclass.
    Object(Vec<(String, Out)>),
    /// What reading an `Iterable` gives: the items up to the first one that
    /// is refused, and the text of that error.
    Iterator {
        items: Vec<Out>,
        refused: Option<Vec<ErrorLine>>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Loc {
    Key(String),
    Index(usize),
    /// A choice of a union that has no name of its own (`list[int]`).
    Unnamed,
}

/// One error of a validation, as `ValidationError.errors()` lists them.
#[derive(Debug, Clone)]
pub(crate) struct ErrorLine {
    pub kind: &'static str,
    /// From the inside to the outside.
    pub loc: Vec<Loc>,
    pub message: String,
    pub input: Value,
    pub ctx: Vec<(&'static str, Value)>,
}

#[derive(Debug)]
pub(crate) enum Refusal {
    Lines(Vec<ErrorLine>),
    /// A validator raised something else than a `ValueError`; it ends the
    /// validation.
    Raised(Failure),
}

impl From<Failure> for Refusal {
    fn from(failure: Failure) -> Self {
        Self::Raised(failure)
    }
}

type Validated = Result<Out, Refusal>;

/// How well a value fits a type, from worst to best.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Exactness {
    Lax,
    Strict,
    Exact,
}

/// What a union compares its choices by.
#[derive(Debug)]
struct State {
    exactness: Exactness,
    fields_set: Option<usize>,
}

impl State {
    fn new() -> Self {
        Self {
            exactness: Exactness::Exact,
            fields_set: None,
        }
    }

    fn floor(&mut self, exactness: Exactness) {
        self.exactness = self.exactness.min(exactness);
    }

    fn add_fields_set(&mut self, count: usize) {
        *self.fields_set.get_or_insert(0) += count;
    }
}

/// A request that holds.
#[derive(Debug)]
pub(crate) struct Valid {
    /// The name of the model.
    pub class: String,
    pub fields: Vec<(String, Out)>,
}

pub(crate) fn validate(schema: &Schema, body: Value) -> Result<Valid, Refusal> {
    let validator = Validator { schema };
    let mut class = String::new();
    let out = validator.top(&schema.root, body, &mut class)?;
    match out {
        Out::Object(fields) => Ok(Valid { class, fields }),
        other => unreachable!("a request is a model, not {other:?}"),
    }
}

/// `str(error)` for what a one-shot iterator raises where it is read.
pub(crate) fn iterator_error(lines: &[ErrorLine]) -> String {
    let findings: Vec<Finding> = lines
        .iter()
        .map(|line| Finding {
            place: line
                .loc
                .iter()
                .rev()
                .map(Loc::to_string)
                .collect::<Vec<_>>()
                .join("."),
            kind: line.kind,
            message: line.message.clone(),
            input: line.input.clone(),
        })
        .collect();
    pydantic::error_text("ValidatorIterator", &findings)
}

impl std::fmt::Display for Loc {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Key(key) => f.write_str(key),
            Self::Index(index) => write!(f, "{index}"),
            Self::Unnamed => f.write_str("[]"),
        }
    }
}

struct Validator<'a> {
    schema: &'a Schema,
}

fn error(kind: &'static str, message: impl Into<String>, input: &Value) -> Refusal {
    Refusal::Lines(vec![line(kind, message, input)])
}

fn line(kind: &'static str, message: impl Into<String>, input: &Value) -> ErrorLine {
    ErrorLine {
        kind,
        loc: Vec::new(),
        message: message.into(),
        input: input.clone(),
        ctx: Vec::new(),
    }
}

/// Collects the errors of the parts of a value.
#[derive(Default)]
struct Errors(Vec<ErrorLine>);

impl Errors {
    /// Takes the value of a part, or its errors with the place of the part.
    fn take(&mut self, part: Validated, loc: impl FnOnce() -> Loc) -> Result<Option<Out>, Refusal> {
        match part {
            Ok(out) => Ok(Some(out)),
            Err(Refusal::Lines(mut lines)) => {
                let loc = loc();
                for line in &mut lines {
                    line.loc.push(loc.clone());
                }
                self.0.append(&mut lines);
                Ok(None)
            }
            Err(raised) => Err(raised),
        }
    }

    fn missing(&mut self, key: &str, input: &Value) {
        let mut line = line("missing", "Field required", input);
        line.loc.push(Loc::Key(key.into()));
        self.0.push(line);
    }

    fn finish(self) -> Result<(), Refusal> {
        if self.0.is_empty() {
            Ok(())
        } else {
            Err(Refusal::Lines(self.0))
        }
    }
}

impl Validator<'_> {
    /// The request itself. The checks of its model may change the body, so
    /// they get it before anything is copied.
    fn top(&self, node: &Node, body: Value, class: &mut String) -> Validated {
        match node {
            Node::After(check, inner) => {
                let out = self.top(inner, body, class)?;
                checks::after(*check, out)
            }
            Node::Model {
                class: name,
                before,
                fields,
                ..
            } => {
                class.clone_from(name);
                self.model(before, fields, false, body, &mut State::new())
            }
            Node::Union(choices) => {
                let mut state = State::new();
                let (mut out, best) = self.union(choices, &body, &mut state)?;
                if let (
                    Node::Model {
                        class: name,
                        fields: known,
                        ..
                    },
                    Out::Object(fields),
                ) = (&choices[best], &mut out)
                {
                    class.clone_from(name);
                    fields.retain(|(key, _)| known.iter().any(|field| field.name == *key));
                }
                Ok(out)
            }
            other => unreachable!("a request is a model, not {other:?}"),
        }
    }

    fn node(&self, node: &Node, input: &Value, state: &mut State) -> Validated {
        match node {
            Node::Any => {
                state.floor(Exactness::Strict);
                Ok(Out::Value(input.clone()))
            }
            Node::Bool => boolean(input, state),
            Node::Int { ge, le } => integer(input, *ge, *le, state),
            Node::Float => float(input, state),
            Node::Str { min, max } => string(input, *min, *max),
            Node::Bytes => match input {
                Value::Str(_) => {
                    state.floor(Exactness::Lax);
                    Ok(Out::Value(input.clone()))
                }
                _ => Err(error("bytes_type", "Input should be a valid bytes", input)),
            },
            Node::Literal(expected) => one_of("literal_error", expected, input),
            Node::Enum(members) => one_of("enum", members, input),
            Node::Instance(class) => {
                let mut line = line(
                    "is_instance_of",
                    format!("Input should be an instance of {class}"),
                    input,
                );
                line.ctx.push(("class", class.as_str().into()));
                Err(Refusal::Lines(vec![line]))
            }
            Node::Nullable(inner) => match input {
                Value::None => Ok(Out::Value(Value::None)),
                input => self.node(inner, input, state),
            },
            Node::Default { schema, .. } => self.node(schema, input, state),
            Node::Union(choices) => self.union(choices, input, state).map(|(out, _)| out),
            Node::List { items, max } => self.list(items, *max, input, state),
            Node::Dict(values) => {
                let Value::Dict(dict) = input else {
                    return Err(not_a_dict(input));
                };
                let mut out = Vec::with_capacity(dict.len());
                let mut errors = Errors::default();
                for (key, value) in dict.iter() {
                    let part = self.node(values, value, state);
                    if let Some(value) = errors.take(part, || Loc::Key(key.into()))? {
                        out.push((key.to_owned(), value));
                    }
                }
                errors.finish()?;
                Ok(Out::Dict(out))
            }
            Node::Generator(items) => self.iterator(items, input),
            Node::TypedDict { fields, .. } => {
                let Value::Dict(dict) = input else {
                    return Err(not_a_dict(input));
                };
                self.typed_dict(fields, dict, input, state)
            }
            Node::Model {
                before,
                fields,
                keeps_extras,
                ..
            } => self.model(before, fields, *keeps_extras, input.clone(), state),
            Node::Dataclass { class, fields } => self.dataclass(class, fields, input, state),
            Node::Before(check, inner) => {
                let input = checks::convert(*check, input)?;
                self.node(inner, &input, state)
            }
            Node::After(check, inner) => {
                let out = self.node(inner, input, state)?;
                checks::after(*check, out)
            }
            Node::Ref(place) => self.node(&self.schema.definitions[*place], input, state),
        }
    }

    /// The smart mode of unions: the choice that takes most fields of the
    /// input, then the one that fits best, then the first.
    fn union(
        &self,
        choices: &[Node],
        input: &Value,
        state: &mut State,
    ) -> Result<(Out, usize), Refusal> {
        let mut errors = Errors::default();
        let mut best: Option<(Out, usize, State)> = None;
        for (index, choice) in choices.iter().enumerate() {
            let mut own = State::new();
            let result = self.node(choice, input, &mut own);
            if let Some(out) = errors.take(result, || self.label(choice))? {
                if own.exactness == Exactness::Exact && own.fields_set.is_none() {
                    return Ok((out, index));
                }
                let better = match &best {
                    None => true,
                    Some((_, _, best)) => match (best.fields_set, own.fields_set) {
                        (Some(best), Some(own)) if best != own => own > best,
                        _ => own.exactness > best.exactness,
                    },
                };
                if better {
                    best = Some((out, index, own));
                }
            }
        }
        match best {
            Some((out, index, own)) => {
                state.floor(own.exactness);
                if let Some(count) = own.fields_set {
                    state.add_fields_set(count);
                }
                Ok((out, index))
            }
            None => Err(Refusal::Lines(errors.0)),
        }
    }

    /// The name of a union's choice in the place of an error.
    fn label(&self, node: &Node) -> Loc {
        let name = match node {
            Node::TypedDict { class, .. } => class,
            // A model of the reference's own base class stands behind a
            // wrapper, whose name is all brackets.
            Node::Model {
                class,
                keeps_extras: false,
                ..
            } => class,
            Node::Ref(place) => return self.label(&self.schema.definitions[*place]),
            Node::Str { .. } => "str",
            Node::Int { .. } => "int",
            Node::Float => "float",
            Node::Bytes => "bytes",
            _ => return Loc::Unnamed,
        };
        Loc::Key(name.to_owned())
    }

    fn list(
        &self,
        items: &Node,
        max: Option<usize>,
        input: &Value,
        state: &mut State,
    ) -> Validated {
        let Value::List(list) = input else {
            return Err(error("list_type", "Input should be a valid list", input));
        };
        let mut out = Vec::with_capacity(list.len());
        let mut errors = Errors::default();
        for (index, item) in list.iter().enumerate() {
            let part = self.node(items, item, state);
            let part = errors.take(part, || Loc::Index(index))?;
            if let Some(max) = max.filter(|max| index >= *max) {
                let plural = if max == 1 { "" } else { "s" };
                let mut line = line(
                    "too_long",
                    format!(
                        "List should have at most {max} item{plural} after validation, not {}",
                        list.len()
                    ),
                    input,
                );
                line.ctx = vec![
                    ("field_type", "List".into()),
                    ("max_length", Value::Int(max.to_string())),
                    ("actual_length", Value::Int(list.len().to_string())),
                ];
                return Err(Refusal::Lines(vec![line]));
            }
            out.extend(part);
        }
        errors.finish()?;
        Ok(Out::List(out))
    }

    fn iterator(&self, items: &Node, input: &Value) -> Validated {
        let keys;
        let list = match input {
            Value::List(list) => list,
            // Iterating over a dict gives its keys, over a string its
            // characters.
            Value::Dict(dict) => {
                keys = dict.iter().map(|(key, _)| key.into()).collect();
                &keys
            }
            Value::Str(text) => {
                keys = checks::characters(text);
                &keys
            }
            _ => return Err(error("iterable_type", "Input should be iterable", input)),
        };
        let mut out = Vec::with_capacity(list.len());
        for (index, item) in list.iter().enumerate() {
            match self.node(items, item, &mut State::new()) {
                Ok(item) => out.push(item),
                Err(Refusal::Lines(mut lines)) => {
                    for line in &mut lines {
                        line.loc.push(Loc::Index(index));
                    }
                    return Ok(Out::Iterator {
                        items: out,
                        refused: Some(lines),
                    });
                }
                Err(raised) => return Err(raised),
            }
        }
        Ok(Out::Iterator {
            items: out,
            refused: None,
        })
    }

    fn typed_dict(
        &self,
        fields: &[Field],
        dict: &Dict,
        input: &Value,
        state: &mut State,
    ) -> Validated {
        let mut out = Vec::with_capacity(dict.len());
        let mut errors = Errors::default();
        let mut count = 0;
        for field in fields {
            match dict.get(&field.key) {
                Some(value) => {
                    let part = self.node(&field.schema, value, state);
                    if let Some(value) = errors.take(part, || Loc::Key(field.key.clone()))? {
                        out.push((field.name.clone(), value));
                        count += 1;
                    }
                }
                None if field.required => errors.missing(&field.key, input),
                None => {}
            }
        }
        extras(fields, dict, &mut out);
        errors.finish()?;
        state.add_fields_set(count);
        Ok(Out::Dict(out))
    }

    fn model(
        &self,
        before: &[Check],
        fields: &[Field],
        keeps_extras: bool,
        mut input: Value,
        state: &mut State,
    ) -> Validated {
        for check in before {
            checks::before(*check, &mut input)?;
        }
        let Value::Dict(dict) = &input else {
            return Err(error(
                "model_attributes_type",
                "Input should be a valid dictionary or object to extract fields from",
                &input,
            ));
        };
        // Making an object of a dict is not an exact match.
        state.floor(Exactness::Lax);
        let mut out = Vec::with_capacity(fields.len());
        let mut errors = Errors::default();
        let mut count = 0;
        for field in fields {
            match dict.get(&field.key) {
                Some(value) => {
                    let part = self.node(&field.schema, value, state);
                    if let Some(value) = errors.take(part, || Loc::Key(field.key.clone()))? {
                        out.push((field.name.clone(), value));
                        count += 1;
                    }
                }
                None => match default_of(&field.schema) {
                    Some(value) => out.push((field.name.clone(), value)),
                    None => errors.missing(&field.key, &input),
                },
            }
        }
        errors.finish()?;
        if keeps_extras {
            extras(fields, dict, &mut out);
        }
        state.add_fields_set(count);
        Ok(Out::Object(out))
    }

    fn dataclass(
        &self,
        class: &str,
        fields: &[Field],
        input: &Value,
        state: &mut State,
    ) -> Validated {
        let Value::Dict(dict) = input else {
            let mut line = line(
                "dataclass_type",
                format!("Input should be a dictionary or an instance of {class}"),
                input,
            );
            line.ctx.push(("class_name", class.into()));
            return Err(Refusal::Lines(vec![line]));
        };
        let mut out = Vec::with_capacity(fields.len());
        let mut errors = Errors::default();
        for field in fields {
            // Those with an underscore are no arguments (`init=False`).
            let given = dict.get(&field.key).filter(|_| !field.key.starts_with('_'));
            match given {
                Some(value) => {
                    let part = self.node(&field.schema, value, state);
                    if let Some(value) = errors.take(part, || Loc::Key(field.key.clone()))? {
                        out.push((field.name.clone(), value));
                    }
                }
                None => match default_of(&field.schema) {
                    Some(value) => out.push((field.name.clone(), value)),
                    None => errors.missing(&field.key, input),
                },
            }
        }
        errors.finish()?;
        checks::post_init(class, &out)?;
        Ok(Out::Object(out))
    }
}

fn default_of(node: &Node) -> Option<Out> {
    match node {
        Node::Default { default, .. } => Some(match default {
            DefaultValue::Value(value) => Out::Value(value.clone()),
            DefaultValue::EmptyList => Out::Value(Value::List(Vec::new())),
            DefaultValue::RandomId => Out::Value(Value::None),
        }),
        _ => None,
    }
}

/// Keys that are no fields stay, behind the fields.
fn extras(fields: &[Field], dict: &Dict, out: &mut Vec<(String, Out)>) {
    for (key, value) in dict.iter() {
        if !fields.iter().any(|field| field.key == key) {
            out.push((key.to_owned(), Out::Value(value.clone())));
        }
    }
}

fn not_a_dict(input: &Value) -> Refusal {
    error("dict_type", "Input should be a valid dictionary", input)
}

fn one_of(kind: &'static str, expected: &[String], input: &Value) -> Validated {
    if let Value::Str(text) = input {
        if expected.contains(text) {
            return Ok(Out::Value(input.clone()));
        }
    }
    let quoted: Vec<String> = expected.iter().map(|word| format!("'{word}'")).collect();
    let (last, others) = quoted.split_last().expect("a literal has values");
    let listed = if others.is_empty() {
        last.clone()
    } else {
        format!("{} or {last}", others.join(", "))
    };
    let mut line = line(kind, format!("Input should be {listed}"), input);
    line.ctx.push(("expected", listed.as_str().into()));
    Err(Refusal::Lines(vec![line]))
}

fn string(input: &Value, min: Option<usize>, max: Option<usize>) -> Validated {
    let Value::Str(text) = input else {
        return Err(error(
            "string_type",
            "Input should be a valid string",
            input,
        ));
    };
    let bound = |kind, word, limit: usize, key| {
        let plural = if limit == 1 { "" } else { "s" };
        let mut line = line(
            kind,
            format!("String should have at {word} {limit} character{plural}"),
            input,
        );
        line.ctx.push((key, Value::Int(limit.to_string())));
        Err(Refusal::Lines(vec![line]))
    };
    let length = text.chars().count();
    if let Some(min) = min.filter(|min| length < *min) {
        return bound("string_too_short", "least", min, "min_length");
    }
    if let Some(max) = max.filter(|max| length > *max) {
        return bound("string_too_long", "most", max, "max_length");
    }
    Ok(Out::Value(input.clone()))
}

fn boolean(input: &Value, state: &mut State) -> Validated {
    let unclear = || {
        error(
            "bool_parsing",
            "Input should be a valid boolean, unable to interpret input",
            input,
        )
    };
    let wrong_type = || error("bool_type", "Input should be a valid boolean", input);
    let of_number = |number: f64| {
        if !number.is_finite() || number.fract() != 0.0 || !fits_i64(number) {
            Err(wrong_type())
        } else if number == 0.0 || number == 1.0 {
            Ok(number == 1.0)
        } else {
            Err(unclear())
        }
    };
    let value = match input {
        Value::Bool(_) => return Ok(Out::Value(input.clone())),
        Value::Str(text) => match text.to_ascii_lowercase().as_str() {
            "0" | "f" | "n" | "no" | "off" | "false" => false,
            "1" | "t" | "y" | "on" | "yes" | "true" => true,
            _ => return Err(unclear()),
        },
        Value::Int(digits) => match digits.parse::<i64>() {
            Ok(0) => false,
            Ok(1) => true,
            Ok(_) => return Err(unclear()),
            Err(_) => of_number(digits.parse().unwrap_or(f64::INFINITY))?,
        },
        Value::Float(number) => of_number(*number)?,
        _ => return Err(wrong_type()),
    };
    state.floor(Exactness::Lax);
    Ok(Out::Value(Value::Bool(value)))
}

/// Whether pydantic-core turns the float into a 64-bit integer.
fn fits_i64(number: f64) -> bool {
    (i64::MIN as f64) < number && number < (i64::MAX as f64)
}

fn integer(input: &Value, ge: Option<i64>, le: Option<i64>, state: &mut State) -> Validated {
    let too_big = || {
        error(
            "int_parsing_size",
            "Unable to parse input string as an integer, exceeded maximum size",
            input,
        )
    };
    let digits =
        match input {
            Value::Int(digits) => digits.clone(),
            lax => {
                state.floor(Exactness::Lax);
                match lax {
                    Value::Bool(value) => i64::from(*value).to_string(),
                    Value::Float(number) if !number.is_finite() => {
                        return Err(error(
                            "finite_number",
                            "Input should be a finite number",
                            input,
                        ))
                    }
                    Value::Float(number) if number.fract() != 0.0 => {
                        return Err(error(
                            "int_from_float",
                            "Input should be a valid integer, got a number with a fractional part",
                            input,
                        ))
                    }
                    Value::Float(number) if fits_i64(*number) => (*number as i64).to_string(),
                    Value::Float(_) => return Err(too_big()),
                    Value::Str(text) if starts_too_long(text) => return Err(too_big()),
                    Value::Str(text) => match digits_of(text) {
                        Some(digits) => digits,
                        None => return Err(error(
                            "int_parsing",
                            "Input should be a valid integer, unable to parse string as an integer",
                            input,
                        )),
                    },
                    _ => return Err(error("int_type", "Input should be a valid integer", input)),
                }
            }
        };
    // Beyond 64 bits only the sign matters for a bound.
    let bound = |limit: i64| match digits.parse::<i64>() {
        Ok(number) => number.cmp(&limit),
        Err(_) if digits.starts_with('-') => std::cmp::Ordering::Less,
        Err(_) => std::cmp::Ordering::Greater,
    };
    for (limit, wrong, kind, word, key) in [
        (
            le,
            std::cmp::Ordering::Greater,
            "less_than_equal",
            "less",
            "le",
        ),
        (
            ge,
            std::cmp::Ordering::Less,
            "greater_than_equal",
            "greater",
            "ge",
        ),
    ] {
        if let Some(limit) = limit.filter(|limit| bound(*limit) == wrong) {
            let mut line = line(
                kind,
                format!("Input should be {word} than or equal to {limit}"),
                input,
            );
            line.ctx.push((key, Value::Int(limit.to_string())));
            return Err(Refusal::Lines(vec![line]));
        }
    }
    Ok(Out::Value(Value::Int(digits)))
}

/// The most digits an integer in a text may have.
const MAX_INT_DIGITS: usize = 4300;

/// Whether the text starts like a JSON integer with too many digits, whatever
/// follows. That is the first thing pydantic-core tries.
fn starts_too_long(text: &str) -> bool {
    let text = text.strip_prefix('-').unwrap_or(text);
    let digits = text.bytes().take_while(u8::is_ascii_digit).count();
    digits > MAX_INT_DIGITS && !text.starts_with('0')
}

/// The digits of an integer written as text, as pydantic-core cleans it up:
/// with a sign, with single underscores, with zeros behind a point. In front
/// may be zeros and any underscores between them; even a minus may follow.
fn digits_of(text: &str) -> Option<String> {
    let text = text.trim();
    let (sign, text) = match text.strip_prefix('-') {
        Some(rest) => ("-", rest),
        None => ("", text.strip_prefix('+').unwrap_or(text)),
    };
    let text = match text.bytes().next()? {
        b'0' => {
            let rest = text.trim_start_matches(['0', '_']);
            match rest.bytes().next() {
                Some(b'1'..=b'9' | b'-') => rest,
                // The last zero stays.
                _ => &text[text.len() - rest.len() - 1..],
            }
        }
        b'1'..=b'9' => text,
        _ => return None,
    };
    let whole = match text.split_once('.') {
        Some((whole, zeros)) if !zeros.is_empty() && zeros.bytes().all(|b| b == b'0') => whole,
        Some(_) => return None,
        None => text,
    };
    let number = without_underscores(&format!("{sign}{whole}"))?;
    let digits = number.strip_prefix('-').unwrap_or(&number);
    let read = match digits.bytes().next()? {
        b'0' => digits.len() == 1,
        _ => digits.len() <= MAX_INT_DIGITS && digits.bytes().all(|b| b.is_ascii_digit()),
    };
    if digits == "0" {
        return Some("0".to_owned());
    }
    read.then_some(number)
}

fn without_underscores(text: &str) -> Option<String> {
    let misplaced = text.starts_with('_') || text.ends_with('_') || text.contains("__");
    (!misplaced).then(|| text.replace('_', ""))
}

fn float(input: &Value, state: &mut State) -> Validated {
    let number = match input {
        Value::Float(_) => return Ok(Out::Value(input.clone())),
        Value::Str(text) => {
            state.floor(Exactness::Lax);
            let plain = text.trim().parse().ok();
            plain
                .or_else(|| without_underscores(text)?.parse().ok())
                .ok_or_else(|| {
                    error(
                        "float_parsing",
                        "Input should be a valid number, unable to parse string as a number",
                        input,
                    )
                })?
        }
        Value::Bool(value) => {
            state.floor(Exactness::Lax);
            f64::from(u8::from(*value))
        }
        Value::Int(digits) => {
            state.floor(Exactness::Strict);
            let number: f64 = digits.parse().unwrap_or(f64::INFINITY);
            if number.is_infinite() {
                return Err(error("float_type", "Input should be a valid number", input));
            }
            number
        }
        _ => return Err(error("float_type", "Input should be a valid number", input)),
    };
    Ok(Out::Value(Value::Float(number)))
}

impl Out {
    /// The value without the difference between dicts and objects. Of an
    /// iterator that refuses an item, `refused` gets the error's text.
    pub(crate) fn into_value(self, refused: &mut Option<String>) -> Value {
        let dict = |entries: Vec<(String, Out)>, refused: &mut Option<String>| {
            let mut dict = Dict::new();
            for (key, value) in entries {
                let value = value.into_value(refused);
                dict.insert(key, value);
            }
            Value::Dict(dict)
        };
        match self {
            Self::Value(value) => value,
            Self::List(items) => {
                Value::List(items.into_iter().map(|i| i.into_value(refused)).collect())
            }
            Self::Dict(entries) | Self::Object(entries) => dict(entries, refused),
            Self::Iterator { items, refused: e } => {
                let items = items.into_iter().map(|i| i.into_value(refused)).collect();
                if let (None, Some(lines)) = (&refused, e) {
                    *refused = Some(iterator_error(&lines));
                }
                Value::List(items)
            }
        }
    }
}
