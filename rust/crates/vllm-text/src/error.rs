// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

use std::fmt;

/// An error the client caused: the reference's `VLLMValidationError`, and the
/// `ValueError`/`TypeError` its HTTP layer answers with status 400 as well.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClientError {
    pub message: String,
    /// The request parameter at fault (`param` of the error response).
    pub parameter: Option<&'static str>,
    /// The rejected value, as Python prints it.
    pub value: Option<String>,
}

impl ClientError {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            parameter: None,
            value: None,
        }
    }

    pub fn of(parameter: &'static str, message: impl Into<String>) -> Self {
        Self {
            parameter: Some(parameter),
            ..Self::new(message)
        }
    }

    pub fn with_value(mut self, value: impl fmt::Display) -> Self {
        self.value = Some(value.to_string());
        self
    }
}

/// The text the client reads (`VLLMValidationError.__str__`).
impl fmt::Display for ClientError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)?;
        match (self.parameter, &self.value) {
            (None, None) => Ok(()),
            (Some(p), None) => write!(f, " (parameter={p})"),
            (None, Some(v)) => write!(f, " (value={v})"),
            (Some(p), Some(v)) => write!(f, " (parameter={p}, value={v})"),
        }
    }
}

impl std::error::Error for ClientError {}
