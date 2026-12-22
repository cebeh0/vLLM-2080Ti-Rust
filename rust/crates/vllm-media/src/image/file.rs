// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! What Pillow's readers stand on: a file in memory and Python's exceptions.
//! Follows `PIL/ImageFile.py` and `PIL/_binary.py` of Pillow 13.0.0 (MIT-CMU
//! license, Jeffrey A. Clark and contributors).

/// An exception of the reference. The kind decides what happens to it: while
/// a file is opened, the first group means "not this format".
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Raised {
    Syntax(String),
    Index,
    Struct,
    Type(String),
    Eof(String),
    Os(String),
    Value(String),
}

impl Raised {
    pub(crate) fn syntax(text: impl Into<String>) -> Self {
        Self::Syntax(text.into())
    }

    pub(crate) fn os(text: impl Into<String>) -> Self {
        Self::Os(text.into())
    }

    pub(crate) fn value(text: impl Into<String>) -> Self {
        Self::Value(text.into())
    }

    /// Whether `Image.open` goes on to the next format.
    pub(crate) fn declines(&self) -> bool {
        !matches!(self, Self::Os(_) | Self::Value(_))
    }
}

/// `_safe_read` when the file ends too early.
pub(crate) fn truncated_read() -> Raised {
    Raised::os("Truncated File Read")
}

/// `io.BytesIO`: reads stop at the end of the data, seeks go anywhere.
#[derive(Clone, Copy, Debug)]
pub(crate) struct File<'a> {
    pub(crate) data: &'a [u8],
    pub(crate) pos: usize,
}

impl<'a> File<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    /// `fp.read(n)`
    pub(crate) fn read(&mut self, n: usize) -> &'a [u8] {
        let rest = self.data.get(self.pos..).unwrap_or(&[]);
        let part = &rest[..n.min(rest.len())];
        self.pos += part.len();
        part
    }

    /// `ImageFile._safe_read(fp, n)`
    pub(crate) fn read_all(&mut self, n: usize) -> Result<&'a [u8], Raised> {
        let part = self.read(n);
        if part.len() < n {
            return Err(truncated_read());
        }
        Ok(part)
    }

    pub(crate) fn byte(&mut self) -> Option<u8> {
        self.read(1).first().copied()
    }
}

fn number<const N: usize>(data: &[u8], at: usize) -> Result<[u8; N], Raised> {
    let part = at.checked_add(N).and_then(|end| data.get(at..end));
    part.and_then(|part| part.try_into().ok())
        .ok_or(Raised::Struct)
}

pub(crate) fn u16be(data: &[u8], at: usize) -> Result<u16, Raised> {
    number(data, at).map(u16::from_be_bytes)
}

pub(crate) fn u32be(data: &[u8], at: usize) -> Result<u32, Raised> {
    number(data, at).map(u32::from_be_bytes)
}

pub(crate) fn u16le(data: &[u8], at: usize) -> Result<u16, Raised> {
    number(data, at).map(u16::from_le_bytes)
}

pub(crate) fn u32le(data: &[u8], at: usize) -> Result<u32, Raised> {
    number(data, at).map(u32::from_le_bytes)
}

/// `repr` of Python's `bytes`.
pub(crate) fn repr(data: &[u8]) -> String {
    let quote = if data.contains(&b'\'') && !data.contains(&b'"') {
        '"'
    } else {
        '\''
    };
    let mut out = format!("b{quote}");
    for &byte in data {
        match byte {
            b'\\' => out.push_str("\\\\"),
            b'\t' => out.push_str("\\t"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\'' if quote == '\'' => out.push_str("\\'"),
            0x20..=0x7e => out.push(char::from(byte)),
            _ => out.push_str(&format!("\\x{byte:02x}")),
        }
    }
    out.push(quote);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bytes_are_printed_as_python_prints_them() {
        assert_eq!(repr(b"\0IEN"), r"b'\x00IEN'");
        assert_eq!(repr(b"a'b"), "b\"a'b\"");
        assert_eq!(repr(b"a'\"\\\n\xff"), r#"b'a\'"\\\n\xff'"#);
    }

    #[test]
    fn reads_stop_at_the_end() {
        let mut file = File::new(b"abcd");
        assert_eq!(file.read(3), b"abc");
        assert_eq!(file.read(3), b"d");
        assert_eq!(file.read(3), b"");
        file.pos = 100;
        assert_eq!(file.read(1), b"");
        assert_eq!(file.read_all(1), Err(truncated_read()));
        assert_eq!(file.read_all(0), Ok(&b""[..]));
    }
}
