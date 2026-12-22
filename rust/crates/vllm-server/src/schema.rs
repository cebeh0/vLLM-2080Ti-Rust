// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The request models of the reference as pydantic-core validates them.
//!
//! `schema/requests.json` is the core schema of the Pydantic models in
//! `entrypoints/openai/{chat_completion,completion}/protocol.py` and
//! `entrypoints/serve/tokenize/protocol.py` (which in turn hold message types
//! of the `openai` package), written by
//! `kernels-aot/golden/http_server.py --part schema`. The validators in it
//! that are Python functions stand there by name; `checks.rs` has them.

use std::sync::OnceLock;

use serde_json::Value as Json;
use vllm_text::pyjson::{self, Value};

use crate::checks::Check;

/// A validator.
#[derive(Debug)]
pub(crate) enum Node {
    Any,
    Bool,
    Int {
        ge: Option<i64>,
        le: Option<i64>,
    },
    Float,
    Str {
        min: Option<usize>,
        max: Option<usize>,
    },
    Bytes,
    Literal(Vec<String>),
    Enum(Vec<String>),
    /// A Python object of this class; JSON holds none.
    Instance(String),
    Nullable(Box<Node>),
    Default {
        schema: Box<Node>,
        default: DefaultValue,
    },
    Union(Vec<Node>),
    List {
        items: Box<Node>,
        max: Option<usize>,
    },
    /// The keys are text in every schema of a request.
    Dict(Box<Node>),
    /// An `Iterable`: its items are validated only where they are read.
    Generator(Box<Node>),
    TypedDict {
        class: String,
        fields: Vec<Field>,
    },
    Model {
        class: String,
        /// The checks that see the data before the fields do.
        before: Vec<Check>,
        fields: Vec<Field>,
        keeps_extras: bool,
    },
    Dataclass {
        class: String,
        fields: Vec<Field>,
    },
    Before(Check, Box<Node>),
    After(Check, Box<Node>),
    /// The place of a shared definition.
    Ref(usize),
}

#[derive(Debug)]
pub(crate) enum DefaultValue {
    Value(Value),
    EmptyList,
    /// `random_uuid`; the server makes one where it needs it.
    RandomId,
}

#[derive(Debug)]
pub(crate) struct Field {
    pub name: String,
    /// The key in the request.
    pub key: String,
    pub required: bool,
    pub schema: Node,
}

#[derive(Debug)]
pub(crate) struct Schema {
    pub root: Node,
    pub definitions: Vec<Node>,
}

#[derive(Debug)]
pub(crate) struct Schemas {
    pub chat: Schema,
    pub completion: Schema,
    /// `TokenizeCompletionRequest | TokenizeChatRequest`.
    pub tokenize: Schema,
    pub detokenize: Schema,
}

pub(crate) fn schemas() -> &'static Schemas {
    static SCHEMAS: OnceLock<Schemas> = OnceLock::new();
    SCHEMAS.get_or_init(|| {
        let text = include_str!("schema/requests.json");
        let all: Json = serde_json::from_str(text).expect("requests.json is JSON");
        let chat = Schema::read(&all["TokenizeChatRequest"]);
        Schemas {
            chat: Schema::read(&all["ChatCompletionRequest"]),
            completion: Schema::read(&all["CompletionRequest"]),
            tokenize: Schema {
                root: Node::Union(vec![
                    Schema::read(&all["TokenizeCompletionRequest"]).root,
                    chat.root,
                ]),
                definitions: chat.definitions,
            },
            detokenize: Schema::read(&all["DetokenizeRequest"]),
        }
    })
}

impl Schema {
    fn read(json: &Json) -> Self {
        let mut names = Vec::new();
        let mut definitions = Vec::new();
        if json["type"] == "definitions" {
            let shared = json["definitions"].as_array().expect("definitions");
            names.extend(shared.iter().map(|d| text(&d["ref"])));
            let reader = Reader { names: &names };
            definitions.extend(shared.iter().map(|d| reader.node(d)));
        }
        let root = if json["type"] == "definitions" {
            &json["schema"]
        } else {
            json
        };
        Self {
            root: Reader { names: &names }.node(root),
            definitions,
        }
    }
}

fn text(json: &Json) -> String {
    json.as_str().expect("a string in requests.json").to_owned()
}

struct Reader<'a> {
    names: &'a [String],
}

impl Reader<'_> {
    fn node(&self, json: &Json) -> Node {
        let inner = |key: &str| Box::new(self.node(&json[key]));
        let size = |key: &str| json[key].as_u64().map(|n| n as usize);
        let words = |key: &str| {
            let words = json[key].as_array().expect("a list in requests.json");
            words.iter().map(text).collect()
        };
        let class = || text(&json["cls"]);
        let check = || {
            let name = text(&json["function"]);
            Check::named(&name).unwrap_or_else(|| panic!("no port of the validator {name}"))
        };
        match json["type"].as_str().expect("a schema has a type") {
            "any" => Node::Any,
            "bool" => Node::Bool,
            "int" => Node::Int {
                ge: json["ge"].as_i64(),
                le: json["le"].as_i64(),
            },
            "float" => Node::Float,
            "str" => Node::Str {
                min: size("min_length"),
                max: size("max_length"),
            },
            "bytes" => Node::Bytes,
            "literal" => Node::Literal(words("expected")),
            "enum" => Node::Enum(words("members")),
            "is-instance" => Node::Instance(class()),
            "nullable" => Node::Nullable(inner("schema")),
            "default" => Node::Default {
                schema: inner("schema"),
                default: match json["default_factory"].as_str() {
                    None => DefaultValue::Value(
                        pyjson::loads(&json["default"].to_string()).expect("a default is JSON"),
                    ),
                    Some("list") => DefaultValue::EmptyList,
                    Some("random_uuid") => DefaultValue::RandomId,
                    Some(other) => panic!("no port of the default {other}"),
                },
            },
            "union" => Node::Union(
                json["choices"]
                    .as_array()
                    .expect("a union has choices")
                    .iter()
                    .map(|choice| self.node(choice))
                    .collect(),
            ),
            "list" => Node::List {
                items: inner("items_schema"),
                max: size("max_length"),
            },
            "dict" => Node::Dict(inner("values_schema")),
            "generator" => Node::Generator(inner("items_schema")),
            "typed-dict" => Node::TypedDict {
                class: class(),
                fields: self.fields(json),
            },
            "model" => {
                let mut before = Vec::new();
                let mut schema = &json["schema"];
                while schema["type"] == "function-before" {
                    let name = text(&schema["function"]);
                    before.push(
                        Check::named(&name)
                            .unwrap_or_else(|| panic!("no port of the validator {name}")),
                    );
                    schema = &schema["schema"];
                }
                Node::Model {
                    class: class(),
                    before,
                    fields: self.fields(schema),
                    keeps_extras: json["extra_fields_behavior"] == "allow",
                }
            }
            "dataclass" => Node::Dataclass {
                class: class(),
                fields: self.fields(&json["schema"]),
            },
            "function-before" => Node::Before(check(), inner("schema")),
            "function-after" => Node::After(check(), inner("schema")),
            // `__log_extra_fields__` only logs.
            "function-wrap" => self.node(&json["schema"]),
            "definition-ref" => {
                let name = text(&json["schema_ref"]);
                let place = self.names.iter().position(|n| *n == name);
                Node::Ref(place.expect("a definition of requests.json"))
            }
            other => panic!("no port of the schema type {other}"),
        }
    }

    fn fields(&self, json: &Json) -> Vec<Field> {
        let fields = json["fields"].as_array().expect("a schema has fields");
        fields
            .iter()
            .map(|entry| {
                // Pairs of name and field, or a dataclass field with a name.
                let (name, field) = match entry.as_array() {
                    Some(pair) => (text(&pair[0]), &pair[1]),
                    None => (text(&entry["name"]), entry),
                };
                Field {
                    key: field["validation_alias"]
                        .as_str()
                        .map_or_else(|| name.clone(), str::to_owned),
                    name,
                    // Typed dicts say it; the others have a default or not.
                    required: field["required"].as_bool().unwrap_or(true),
                    schema: self.node(&field["schema"]),
                }
            })
            .collect()
    }
}
