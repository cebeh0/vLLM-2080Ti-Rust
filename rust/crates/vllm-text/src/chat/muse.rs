// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).
//
// The texts and their order come from `chat_template.jinja` of Meta's
// meta-models/Muse-Glimmer-1.5-30B-NVFP4, Apache-2.0. Continuing the last
// message follows `render_jinja_template` of Hugging Face's transformers,
// Apache-2.0.

//! The chat template of Muse Glimmer 1.5, as code.
//!
//! The reference renders `chat_template.jinja` with Jinja. The port has no
//! Jinja; it has this one template, and [`TEMPLATE_SHA256`] says which
//! version of it. Where the template looks at values a client can choose
//! freely (tools in `chat_template_kwargs`, for example), Jinja's and
//! Python's rules apply: a missing key is "undefined", other values print as
//! `str()` prints them.

use std::collections::BTreeSet;

use crate::error::ClientError;
use crate::pyjson::{is_space, Dict, Value};

/// The hash of the template this file implements.
pub const TEMPLATE_SHA256: &str =
    "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3";

/// The efforts a request can ask for, and what the model reads.
const EFFORTS: [(&str, u32); 4] = [("low", 8), ("medium", 32), ("high", 256), ("xhigh", 512)];

const CUTOFF_DATE: &str = "2026-02-28";

/// What the template reads besides the messages.
#[derive(Debug, Clone)]
pub struct Variables {
    pub bos_token: Value,
    pub tools: Option<Value>,
    pub add_generation_prompt: bool,
    pub reasoning_effort: Option<Value>,
    pub cutoff_date: Option<Value>,
    pub current_date: Value,
    pub deferred_render_mode: Option<Value>,
    pub response_format: Option<Value>,
}

/// The prompt as text.
pub fn render(messages: &[Dict], vars: &Variables) -> Result<String, ClientError> {
    let effort = match &vars.reasoning_effort {
        Some(effort) if effort.truthy() => effort.clone(),
        _ => "xhigh".into(),
    };
    let strength = EFFORTS
        .iter()
        .find(|(name, _)| matches!(&effort, Value::Str(effort) if effort == name));
    let Some((_, strength)) = strength else {
        return Err(ClientError::new(format!(
            "Unsupported reasoning_effort: {}. Expected one of: low, medium, high, xhigh.",
            effort.to_str()
        )));
    };

    let (instructions, rest) = match messages.split_first() {
        Some((first, rest)) if matches!(first.get_str("role"), Some("system" | "developer")) => {
            let text = content(first.get("content"))
                .replace("Reasoning effort", "Reasoning strength")
                .replace("Reasoning Effort", "Reasoning Strength")
                .replace("reasoning effort", "reasoning strength")
                .replace("REASONING EFFORT", "REASONING STRENGTH");
            (text, rest)
        }
        _ => (String::new(), messages),
    };
    let tools = vars.tools.as_ref().filter(|tools| tools.truthy());
    let tools = tools.map(items).transpose()?;

    let cutoff = vars
        .cutoff_date
        .as_ref()
        .map_or_else(|| CUTOFF_DATE.to_owned(), Value::to_str);
    let mut parts = vec![
        "You are an open source large language model trained by Meta Superintelligence Labs"
            .to_owned(),
        format!("Knowledge cutoff: {cutoff}."),
    ];
    if vars.current_date.truthy() {
        parts.push(format!("Current date: {}.", vars.current_date.to_str()));
    }
    let names_strength = instructions.to_lowercase().contains("reasoning strength:");
    if !instructions.is_empty() {
        parts.push(instructions);
    }
    if let Some(tools) = &tools {
        let mode = vars.deferred_render_mode.as_ref();
        let names_only = matches!(mode, Some(Value::Str(mode)) if mode == "tool_name_only");
        parts.push(tool_definitions(tools, names_only)?);
    }
    if let Some(schema) = json_schema(vars.response_format.as_ref()) {
        parts.push(format!(
            "In your final response to the user's latest message the output must adhere to the \
             following json schema: {}",
            esc(&schema.dumps())
        ));
    }
    if !names_strength {
        parts.push(format!("Reasoning strength: {strength}."));
    }
    parts.push(recipients(tools.as_deref()));

    let mut out = vars.bos_token.to_str();
    out.push_str("<|start|>system<|message|>");
    out.push_str(&parts.join("\n\n"));
    out.push_str("<|eot|>");
    for (at, message) in rest.iter().enumerate() {
        let role = message.get_str("role").unwrap_or_default();
        let same_role_follows =
            rest.get(at + 1).map(|next| next.get_str("role")) == Some(Some(role));
        let body = || content(message.get("content"));
        match role {
            "system" | "developer" | "user" => {
                out.push_str(&format!("<|start|>{role}<|message|>{}<|eot|>", body()));
            }
            "tool" => {
                let name = tool_name(message, messages).ok_or_else(|| {
                    ClientError::new("tool message has no name and no matching tool_call_id")
                })?;
                out.push_str(&format!(
                    "<|start|>tool {}<|message|><tool_output name=\"{}\">\n{}\n</tool_output><|eot|>",
                    esc_header(&name),
                    esc_attr(&name),
                    body()
                ));
            }
            "assistant" => assistant(message, &body(), same_role_follows, &mut out)?,
            // The template says nothing about other roles.
            _ => {}
        }
    }
    if vars.add_generation_prompt {
        out.push_str("<|start|>assistant");
    }
    Ok(out)
}

/// `continue_final_message`: the prompt ends where the text of the last
/// message ends. transformers marks the place with a tag and cuts there.
pub fn render_unfinished(mut messages: Vec<Dict>, vars: &Variables) -> Result<String, ClientError> {
    const TAG: &str = "CONTINUE_FINAL_MESSAGE_TAG ";
    let last = messages.last_mut().and_then(|m| m.get_mut("content"));
    let last = match last {
        Some(Value::List(parts)) => parts.iter_mut().rev().find_map(|part| match part {
            Value::Dict(part) => part.get_mut("text"),
            _ => None,
        }),
        other => other,
    };
    let Some(Value::Str(text)) = last else {
        return Err(ClientError::new(
            "continue_final_message is set but we could not find any text to continue in the \
             final message!",
        ));
    };
    let unmarked = text.clone();
    text.push_str(TAG);
    let mut out = render(&messages, vars)?;
    let unmarked = unmarked.trim_matches(is_space);
    match out.rfind(TAG.trim_end()).filter(|_| out.contains(unmarked)) {
        // The template leaves the space behind the tag alone.
        Some(at) => out.truncate(at),
        None => {
            return Err(ClientError::new(format!(
                "continue_final_message is set but the final message does not appear in the chat \
                 after applying the chat template! This can happen if the chat template deletes \
                 portions of the final message. Please verify the chat template and final message \
                 in your chat to ensure they are compatible.Final message to continue: \
                 {unmarked}\nRendered chat:\n{out}"
            )))
        }
    }
    Ok(out)
}

/// A turn of the model: its reasoning, its text and its tool calls are
/// messages of their own.
fn assistant(
    message: &Dict,
    body: &str,
    same_role_follows: bool,
    out: &mut String,
) -> Result<(), ClientError> {
    let given = |key: &str| message.get(key).filter(|value| value.truthy());
    let reasoning = given("reasoning_content").or_else(|| given("reasoning"));
    if let Some(reasoning) = reasoning {
        let reasoning = esc(&reasoning.to_str());
        out.push_str(&format!(
            "<|start|>assistant to=self<|message|>{reasoning}<|eom|>"
        ));
    }
    if let Some(calls) = given("tool_calls") {
        if !body.is_empty() {
            out.push_str(&format!(
                "<|start|>assistant to=commentary<|message|>{body}<|eom|>"
            ));
        }
        let calls = items(calls)?;
        for (at, call) in calls.iter().enumerate() {
            let function = attr(call, "function");
            let name = function.and_then(|f| attr(f, "name"));
            let name = name.map(Value::to_str).unwrap_or_default();
            out.push_str("<|start|>assistant to=");
            out.push_str(&esc_header(&name));
            out.push_str("<|message|>");
            tool_call(&name, function.and_then(|f| attr(f, "arguments")), out);
            let ends_turn = at + 1 == calls.len() && !same_role_follows;
            out.push_str(if ends_turn { "<|eot|>" } else { "<|eom|>" });
        }
    } else if !body.is_empty() || reasoning.is_none() {
        out.push_str(&format!(
            "<|start|>assistant to=user<|message|>{body}<|eot|>"
        ));
    }
    Ok(())
}

/// One call in ATEM, the model's notation. The arguments are an object
/// already ([`super::messages`] sees to it).
fn tool_call(name: &str, arguments: Option<&Value>, out: &mut String) {
    out.push_str("<atem:function_calls>\n<atem:invoke name=\"");
    out.push_str(&esc_attr(name));
    out.push_str("\">\n");
    if let Some(Value::Dict(arguments)) = arguments {
        for (key, value) in arguments.iter() {
            out.push_str("<atem:parameter name=\"");
            out.push_str(&esc_attr(key));
            out.push_str("\">");
            let value = match value {
                Value::Bool(true) => "true".to_owned(),
                Value::Bool(false) => "false".to_owned(),
                Value::None => "null".to_owned(),
                Value::Dict(_) | Value::List(_) => esc(&value.dumps()),
                other => esc(&other.to_str()),
            };
            out.push_str(&value);
            out.push_str("</atem:parameter>\n");
        }
    }
    out.push_str("</atem:invoke>\n</atem:function_calls>");
}

/// The name in the header of a tool's result: its own, or that of the last
/// call with its id, or the id.
fn tool_name(message: &Dict, messages: &[Dict]) -> Option<String> {
    if let Some(name) = message.get("name").filter(|name| name.truthy()) {
        return Some(name.to_str());
    }
    let id = message
        .get("tool_call_id")
        .filter(|id| **id != Value::None)?;
    let called = messages
        .iter()
        .rev()
        .filter_map(|m| match m.get("tool_calls") {
            Some(Value::List(calls)) => Some(calls.iter().rev()),
            _ => None,
        })
        .flatten()
        .find(|call| attr(call, "id") == Some(id));
    let name = match called {
        Some(call) => attr(call, "function").and_then(|f| attr(f, "name"))?,
        None => id,
    };
    name.truthy().then(|| name.to_str())
}

/// `render_content`: the text of a message, with a mark for each image.
fn content(content: Option<&Value>) -> String {
    match content {
        Some(Value::Str(text)) => esc(text),
        Some(Value::List(parts)) => parts
            .iter()
            .filter_map(|part| match part {
                Value::Dict(part) => Some(part),
                _ => None,
            })
            .map(|part| match part.get_str("type") {
                Some("image" | "input_image" | "image_url") => "<|patch|>".to_owned(),
                Some("video" | "input_video" | "video_url") => "<|video|>".to_owned(),
                Some("text" | "input_text" | "output_text") => part
                    .get("text")
                    .map_or_else(String::new, |t| esc(&t.to_str())),
                _ => String::new(),
            })
            .collect(),
        _ => String::new(),
    }
}

/// The text a client sends cannot hold a special token or the mark of an
/// image: both are broken up.
fn esc(text: &str) -> String {
    text.replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

fn esc_header(text: &str) -> String {
    esc(text).replace(['\r', '\n'], " ")
}

fn esc_attr(text: &str) -> String {
    esc_header(text)
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// `value.name` in Jinja; `None` is "undefined".
fn attr<'a>(value: &'a Value, name: &str) -> Option<&'a Value> {
    match value {
        Value::Dict(dict) => dict.get(name),
        _ => None,
    }
}

/// `value.name | default('')` in front of `~`.
fn attr_text(value: &Value, name: &str) -> String {
    attr(value, name).map(Value::to_str).unwrap_or_default()
}

fn is_true(value: Option<&Value>) -> bool {
    value.is_some_and(Value::truthy)
}

/// `value | tojson`.
fn to_json(value: Option<&Value>) -> Result<String, ClientError> {
    let value = value
        .ok_or_else(|| ClientError::new("Object of type Undefined is not JSON serializable"))?;
    Ok(value.dumps())
}

/// What `for item in value` goes through.
fn items(value: &Value) -> Result<Vec<Value>, ClientError> {
    match value {
        Value::List(items) => Ok(items.clone()),
        Value::Dict(dict) => Ok(dict.iter().map(|(key, _)| key.into()).collect()),
        Value::Str(text) => Ok(text.chars().map(|c| Value::Str(c.into())).collect()),
        other => Err(ClientError::new(format!(
            "'{}' object is not iterable",
            other.type_name()
        ))),
    }
}

/// The function a tool describes: itself, unless it wraps one.
fn function(tool: &Value) -> &Value {
    attr(tool, "function").unwrap_or(tool)
}

fn is_namespace(tool: &Value) -> bool {
    matches!(attr(tool, "type"), Some(Value::Str(kind)) if kind == "namespace")
}

/// The schema an answer must follow, if the request's `response_format` has
/// one.
fn json_schema(format: Option<&Value>) -> Option<&Value> {
    let format = format?;
    match attr(format, "type") {
        Some(Value::Str(kind)) if kind == "json_schema" => {}
        _ => return None,
    }
    attr(attr(format, "json_schema")?, "schema").filter(|schema| matches!(schema, Value::Dict(_)))
}

/// `fn_line`: one function as JSON. A deferred one has no schema.
fn function_line(
    name: Option<&Value>,
    function: &Value,
    deferred: bool,
    names_only: bool,
) -> Result<String, ClientError> {
    let given = |key: &str| attr(function, key).filter(|value| value.truthy());
    let name = esc(&to_json(name)?);
    let description = given("description").cloned().unwrap_or_else(|| "".into());
    if deferred {
        let mut text = String::new();
        if !names_only {
            text = description.to_str() + " ";
        }
        text.push_str("[deferred: use tool_search to load full schema]");
        let text = esc(&Value::Str(text).dumps());
        return Ok(format!(
            "\n{{\"name\": {name}, \"description\": {text}, \"defer_loading\": true}}"
        ));
    }
    let parameters = match given("parameters") {
        None => r#"{"type": "object", "properties": {}, "additionalProperties": false}"#.to_owned(),
        Some(Value::Dict(schema)) if !schema.contains_key("additionalProperties") => {
            let mut json = Value::Dict(schema.clone()).dumps();
            json.pop();
            json + r#", "additionalProperties": false}"#
        }
        Some(other) => other.dumps(),
    };
    Ok(format!(
        "\n{{\"name\": {name}, \"description\": {}, \"parameters\": {}}}",
        esc(&description.dumps()),
        esc(&parameters)
    ))
}

/// `render_tool_defs`.
fn tool_definitions(tools: &[Value], names_only: bool) -> Result<String, ClientError> {
    let is_eager = |f: &Value| attr(f, "defer_loading") == Some(&Value::Bool(false));
    let mut meta = String::new();
    let mut functions = String::new();
    let mut loose = false;
    for tool in tools {
        if !is_namespace(tool) {
            let f = function(tool);
            if !loose {
                meta.push_str("\n{\"name\": \"\", \"description\": \"\"}");
                loose = true;
            }
            let deferred = is_true(attr(f, "defer_loading"));
            functions.push_str(&function_line(attr(f, "name"), f, deferred, names_only)?);
            continue;
        }
        let deferred = is_true(attr(tool, "defer_loading"));
        let given = |key: &str| attr(tool, key).filter(|value| value.truthy());
        let mut description = given("description").cloned().unwrap_or_else(|| "".into());
        let members = given("tools").map_or_else(|| Ok(Vec::new()), items)?;
        // Functions that say nothing are deferred with their namespace; one
        // that says "no" keeps its schema only if not all of them do.
        let mixed = members.iter().any(|m| is_eager(function(m)))
            && members.iter().any(|m| !is_eager(function(m)));
        if deferred {
            description = Value::Str(if names_only {
                "[deferred: use tool_search to load descriptions and schemas]".to_owned()
            } else {
                let mut text = String::new();
                if description.truthy() {
                    text = description.to_str() + " ";
                }
                text + "[deferred: use tool_search to discover functions]"
            });
        }
        meta.push_str(&format!(
            "\n{{\"name\": {}, \"description\": {}{}",
            esc(&to_json(attr(tool, "name"))?),
            esc(&description.dumps()),
            if deferred {
                ", \"has_deferred_functions\": true}"
            } else {
                "}"
            }
        ));
        for member in &members {
            let f = function(member);
            let eager = mixed && is_eager(f);
            if deferred && !eager && !names_only {
                continue;
            }
            let name = format!("{}.{}", attr_text(tool, "name"), attr_text(f, "name"));
            let deferred = if deferred {
                !eager
            } else {
                is_true(attr(f, "defer_loading"))
            };
            let line = function_line(Some(&Value::Str(name)), f, deferred, names_only)?;
            functions.push_str(&line);
        }
    }
    Ok(format!(
        "{TOOLS_BEFORE}// Tool metadata{meta}\n// Function schemas{functions}{TOOLS_AFTER}"
    ))
}

const TOOLS_BEFORE: &str = "\
In this environment you have access to a set of tools you can use to answer the user's question.

You can invoke a function by writing a \"<atem:function_calls>\" block like the following:
<atem:function_calls>
<atem:invoke name=\"$FUNCTION_NAME\">
<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>
...
</atem:invoke>
</atem:function_calls>

String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.
Here are the functions available in JSONSchema format:
";

const TOOLS_AFTER: &str = "

Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:
(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)

to=example_tool_name_1.example_function_name_1

<atem:function_calls>
<atem:invoke name=\"example_tool_name_1.example_function_name_1\">
<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>
</atem:invoke>
</atem:function_calls>

to=example_tool_name_2.example_function_name_2

<atem:function_calls>
<atem:invoke name=\"example_tool_name_2.example_function_name_2\">
<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter
that can span
\"multiple\" lines
</atem:parameter>
<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>
</atem:invoke>
</atem:function_calls>

Tool Use Constraints:
You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.";

/// `render_valid_recipients`: whom the model can write to.
fn recipients(tools: Option<&[Value]>) -> String {
    let mut out = "\
Use the appropriate recipient for each message:

- \"self\": private reasoning and tool planning.
- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
"
    .to_owned();
    let mut names = vec!["\"self\"".to_owned(), "\"commentary\"".to_owned()];
    if let Some(tools) = tools {
        // Sorted by code point, each name once.
        let mut called = BTreeSet::new();
        let mut first = Some(&Value::None);
        for tool in tools {
            if is_namespace(tool) {
                called.insert(attr_text(tool, "name") + ".*");
            } else if first == Some(&Value::None) {
                first = attr(function(tool), "name");
                let name = first.map(Value::to_str).unwrap_or_default();
                called.insert(format!("[func_name] (e.g., {name})"));
            }
        }
        names.extend(
            called
                .iter()
                .map(|name| format!("\"{}\"", esc_header(name))),
        );
        out.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    names.push("\"user\"".to_owned());
    out.push_str(
        "- \"user\": messages that end the assistant turn, such as a completed response or \
         clarification question that waits for the user's reply; do not use for pre-tool updates \
         or partial responses.\n",
    );
    out.push_str(&format!("\n# Valid recipients: {}.", names.join(", ")));
    out
}
