// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! What the parser adds to a response: the message of a chat answer and the
//! deltas of a streamed one (`entrypoints/generate/base/protocol.py`).

use serde::ser::SerializeMap;
use serde::{Serialize, Serializer};

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct DeltaFunctionCall {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arguments: Option<String>,
}

/// The first delta of a call has its id and the name, the later ones more of
/// the arguments.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DeltaToolCall {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub kind: Option<&'static str>,
    pub index: usize,
    pub function: DeltaFunctionCall,
}

/// A streamed piece of the message. The reference leaves out fields that were
/// never set, but shows one set to nothing as `null`: that is `Some(None)`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct DeltaMessage {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<Option<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<Option<String>>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<DeltaToolCall>,
}

impl DeltaMessage {
    pub(super) fn of_content(text: impl Into<String>) -> Self {
        Self {
            content: Some(Some(text.into())),
            ..Self::default()
        }
    }

    pub(super) fn has_content(&self) -> bool {
        is_filled(&self.content)
    }

    pub(super) fn has_reasoning(&self) -> bool {
        is_filled(&self.reasoning)
    }
}

fn is_filled(field: &Option<Option<String>>) -> bool {
    matches!(field, Some(Some(text)) if !text.is_empty())
}

/// Appends to a field; nothing is added for an empty text.
pub(super) fn append(field: &mut Option<Option<String>>, text: Option<Option<String>>) {
    if let Some(Some(text)) = text.filter(|text| text.as_ref().is_some_and(|t| !t.is_empty())) {
        let field = field.get_or_insert_with(Default::default);
        field.get_or_insert_with(Default::default).push_str(&text);
    }
}

/// A call of a complete answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// JSON, unless the model wrote something else.
    pub arguments: String,
}

impl Serialize for ToolCall {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        struct Function<'a> {
            name: &'a str,
            arguments: &'a str,
        }
        let mut map = serializer.serialize_map(Some(3))?;
        map.serialize_entry("id", &self.id)?;
        map.serialize_entry("type", "function")?;
        map.serialize_entry(
            "function",
            &Function {
                name: &self.name,
                arguments: &self.arguments,
            },
        )?;
        map.end()
    }
}

/// The message of an answer that was not streamed.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ChatMessage {
    pub content: Option<String>,
    pub tool_calls: Vec<ToolCall>,
    pub reasoning: Option<String>,
}

impl ChatMessage {
    /// The message with its role, as a response shows it.
    pub fn with_role<'a>(&'a self, role: &'a str) -> impl Serialize + 'a {
        RoleMessage {
            role,
            message: self,
        }
    }
}

struct RoleMessage<'a> {
    role: &'a str,
    message: &'a ChatMessage,
}

impl Serialize for RoleMessage<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(None)?;
        let message = self.message;
        map.serialize_entry("role", self.role)?;
        map.serialize_entry("content", &message.content)?;
        // Fields of the OpenAI format this server has no values for.
        for field in ["refusal", "audio", "function_call"] {
            map.serialize_entry(field, &())?;
        }
        if !message.tool_calls.is_empty() {
            map.serialize_entry("tool_calls", &message.tool_calls)?;
        }
        map.serialize_entry("reasoning", &message.reasoning)?;
        map.end()
    }
}
