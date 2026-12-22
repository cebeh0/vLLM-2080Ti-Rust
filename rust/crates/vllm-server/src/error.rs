// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Errors as the client gets them (`entrypoints/serve/exception_handling`).

use std::sync::OnceLock;

use fancy_regex::Regex;
use serde::Serialize;
use vllm_text::ClientError;

use crate::json;

/// What stopped a request while it was handled.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Failure {
    /// The request is at fault: `VLLMValidationError`, and the `ValueError`
    /// and `TypeError` the reference answers with status 400 as well.
    Client(ClientError),
    /// `VLLMUnprocessableEntityError`: the request names something that
    /// cannot be had.
    Unprocessable(ClientError),
    /// `NotImplementedError`
    NotImplemented(String),
    /// Any other exception of the reference.
    Internal(String),
}

impl From<ClientError> for Failure {
    fn from(error: ClientError) -> Self {
        Self::Client(error)
    }
}

/// An error response.
#[derive(Debug, Clone, PartialEq)]
pub struct ApiError {
    pub status: u16,
    body: Body,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
enum Body {
    /// `ErrorResponse` of the OpenAI protocol.
    Error(ErrorInfo),
    /// What the HTTP framework of the reference answers on its own.
    Detail(&'static str),
}

#[derive(Debug, Clone, PartialEq, Serialize)]
struct ErrorInfo {
    message: String,
    #[serde(rename = "type")]
    kind: &'static str,
    param: Option<String>,
    code: u16,
}

impl ApiError {
    /// `create_error_response` with a parameter, which its text does not name.
    pub(crate) fn of(parameter: &str, message: &str) -> Self {
        Self::new(400, "BadRequestError", message, Some(parameter.to_owned()))
    }

    fn new(status: u16, kind: &'static str, message: &str, param: Option<String>) -> Self {
        Self {
            status,
            body: Body::Error(ErrorInfo {
                message: sanitize(message),
                kind,
                param,
                code: status,
            }),
        }
    }

    pub(crate) fn detail(status: u16, detail: &'static str) -> Self {
        Self {
            status,
            body: Body::Detail(detail),
        }
    }

    /// A body or a content type the validation refuses. `param` is the place
    /// of the first error.
    pub(crate) fn validation(message: &str, param: Option<String>) -> Self {
        Self::new(400, "Bad Request", message, param)
    }

    pub(crate) fn not_found(message: &str, param: &str) -> Self {
        Self::new(404, "NotFoundError", message, Some(param.to_owned()))
    }

    pub(crate) fn internal(message: &str) -> Self {
        Self::new(500, "InternalServerError", message, None)
    }

    /// The body of a response (`JSONResponse`).
    pub fn to_json(&self) -> String {
        serde_json::to_string(&self.body).expect("an error is JSON")
    }

    /// `json.dumps` with its default separators, as the completions route
    /// writes an error into a stream.
    pub(crate) fn to_spaced_json(&self) -> String {
        json::spaced(&self.body)
    }
}

impl From<ClientError> for ApiError {
    fn from(error: ClientError) -> Self {
        let param = error.parameter.map(str::to_owned);
        Self::new(400, "BadRequestError", &error.to_string(), param)
    }
}

impl From<Failure> for ApiError {
    fn from(failure: Failure) -> Self {
        match failure {
            Failure::Client(error) => error.into(),
            Failure::Unprocessable(error) => {
                let param = error.parameter.map(str::to_owned);
                Self::new(422, "UnprocessableEntityError", &error.to_string(), param)
            }
            Failure::NotImplemented(message) => {
                Self::new(501, "NotImplementedError", &message, None)
            }
            Failure::Internal(message) => Self::internal(&message),
        }
    }
}

/// `sanitize_message`: without memory addresses, tracebacks and paths.
fn sanitize(message: &str) -> String {
    static PATTERNS: OnceLock<[(Regex, &str); 4]> = OnceLock::new();
    let [address, frame, system, path] = PATTERNS.get_or_init(|| {
        [
            (r" at 0x[0-9a-fA-F]+>", ">"),
            (r#"\n?\s*File "[^"]+", line \d+, in \S+(\n\s+.*)?"#, ""),
            (
                r"/(?:home|usr|opt|var|tmp|root|lib|mnt|srv)(?:/[\w.\-]+)+",
                "<path>",
            ),
            // The reference's atomic group makes no difference to what this
            // matches, only to how fast its engine fails.
            (r"(?:/[\w\-]+)+/[\w\-]+\.\w+", "<path>"),
        ]
        .map(|(pattern, with)| (Regex::new(pattern).expect("a valid pattern"), with))
    });
    let mut message = message.to_owned();
    for (pattern, with) in [address, frame, system] {
        message = pattern.replace_all(&message, *with).into_owned();
    }
    if message.contains('.') {
        message = path.0.replace_all(&message, path.1).into_owned();
    }
    trim(&message).to_owned()
}

/// `str.strip()`.
pub(crate) fn trim(text: &str) -> &str {
    text.trim_matches(vllm_text::pyjson::is_space)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_messages_are_searched_to_their_end() {
        for part in ["a b ", "/a", " at 0x1", "\n  File \"a", "/home", "\n \n "] {
            let long = part.repeat(1_000_000);
            let message = format!("{long} . <x at 0x1f>");
            let got = sanitize(&message);
            assert!(got.ends_with(". <x>"), "{part:?}");
        }
    }

    #[test]
    fn messages_lose_paths_and_addresses() {
        for (message, want) in [
            ("<object at 0x7f3a> in /home/x/a.py", "<object> in <path>"),
            ("<a at 0x90AFaf0> <b at 0x9g>", "<a> <b at 0x9g>"),
            ("  see a/b/c.txt, a/b", "see a<path>, a/b"),
            ("no /a/b/c here", "no /a/b/c here"),
            ("/opt/x y", "<path> y"),
            (
                "x\n  File \"a.py\", line 3, in f\n    raise E\nE: y",
                "x\nE: y",
            ),
        ] {
            assert_eq!(sanitize(message), want, "{message}");
        }
    }

    #[test]
    fn a_stream_shows_errors_with_spaces() {
        let error = ApiError::from(ClientError::of("n", "ä"));
        assert_eq!(
            error.to_json(),
            r#"{"error":{"message":"ä (parameter=n)","type":"BadRequestError","param":"n","code":400}}"#
        );
        assert_eq!(
            error.to_spaced_json(),
            r#"{"error": {"message": "\u00e4 (parameter=n)", "type": "BadRequestError", "param": "n", "code": 400}}"#
        );
        assert_eq!(
            ApiError::detail(404, "Not Found").to_json(),
            r#"{"detail":"Not Found"}"#
        );
    }
}
