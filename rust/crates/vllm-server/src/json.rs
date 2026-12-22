// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The three ways the reference writes JSON. Pydantic's own, which streams
//! use, is that of `serde_json`; these are the two of Python's `json.dumps`.

use std::io::{self, Write};

use serde::Serialize;
use serde_json::ser::Formatter;
use vllm_text::pyjson::float_repr;

/// `json.dumps(value, ensure_ascii=False, separators=(",", ":"))`, the body
/// of a `JSONResponse`: floats look as in Python (`1e-05`).
pub(crate) fn response(value: &impl Serialize) -> String {
    write(value, PythonFloats)
}

/// `model_dump_json()`, the chunks of a stream.
pub(crate) fn stream(value: &impl Serialize) -> String {
    serde_json::to_string(value).expect("a value is JSON")
}

/// `json.dumps(value)`: spaces behind the separators and ASCII only.
pub(crate) fn spaced(value: &impl Serialize) -> String {
    write(value, Spaced)
}

fn write(value: &impl Serialize, formatter: impl Formatter) -> String {
    let mut out = Vec::new();
    let mut serializer = serde_json::Serializer::with_formatter(&mut out, formatter);
    value.serialize(&mut serializer).expect("a value is JSON");
    String::from_utf8(out).expect("JSON is text")
}

struct PythonFloats;

impl Formatter for PythonFloats {
    fn write_f64<W: ?Sized + Write>(&mut self, out: &mut W, value: f64) -> io::Result<()> {
        out.write_all(float_repr(value).as_bytes())
    }
}

/// For values without floats and lists: errors.
struct Spaced;

impl Formatter for Spaced {
    fn begin_object_key<W: ?Sized + Write>(&mut self, out: &mut W, first: bool) -> io::Result<()> {
        out.write_all(if first { b"" } else { b", " })
    }

    fn begin_object_value<W: ?Sized + Write>(&mut self, out: &mut W) -> io::Result<()> {
        out.write_all(b": ")
    }

    fn write_string_fragment<W: ?Sized + Write>(
        &mut self,
        out: &mut W,
        fragment: &str,
    ) -> io::Result<()> {
        for c in fragment.chars() {
            if matches!(c, ' '..='~') {
                write!(out, "{c}")?;
            } else {
                for unit in c.encode_utf16(&mut [0; 2]) {
                    write!(out, "\\u{unit:04x}")?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_looks_as_in_python() {
        assert_eq!(
            response(&(1e-5, 0.5, 1e16, "ä\u{7f}\n")),
            "[1e-05,0.5,1e+16,\"ä\u{7f}\\n\"]"
        );
        let map = serde_json::json!({"a": "ä𝄞\u{7f}\n\"", "b": null});
        assert_eq!(
            spaced(&map),
            r#"{"a": "\u00e4\ud834\udd1e\u007f\n\"", "b": null}"#
        );
    }
}
