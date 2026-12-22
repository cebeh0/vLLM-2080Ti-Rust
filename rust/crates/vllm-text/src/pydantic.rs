// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The text of a Pydantic `ValidationError`. Requests and parts of an answer
//! that the reference validates outside of its HTTP framework reach the client
//! with this text.

use crate::pyjson::Value;

/// One finding of a validation.
#[derive(Debug, Clone, PartialEq)]
pub struct Finding {
    /// Where, as `0.text`; empty for the value as a whole.
    pub place: String,
    /// The error type, as `string_type`.
    pub kind: &'static str,
    pub message: String,
    pub input: Value,
}

/// `str(ValidationError)`; `title` names what was validated.
pub fn error_text(title: &str, findings: &[Finding]) -> String {
    let plural = if findings.len() == 1 { "" } else { "s" };
    let mut text = format!("{} validation error{plural} for {title}", findings.len());
    for Finding {
        place,
        kind,
        message,
        input,
    } in findings
    {
        if !place.is_empty() {
            text += "\n";
            text += place;
        }
        text += &format!(
            "\n  {message} [type={kind}, input_value={}, input_type={}]\n    For further \
             information visit https://errors.pydantic.dev/2.14/v/{kind}",
            input.repr_short(),
            input.type_name(),
        );
    }
    text
}
