// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! What the launcher asks the server: whether it answers (`wait_for_ready`)
//! and one chat (`smoke_test`).

use std::io::{ErrorKind, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpStream};
use std::time::Duration;

use serde_json::{json, Value};

/// The server on this machine.
#[derive(Debug, Clone)]
pub struct Client {
    pub port: u16,
    /// The reference asks without a key: with `VLLM_API_KEY` its server
    /// refuses the chat and the launcher ends it again.
    pub api_key: Option<String>,
}

impl Client {
    /// `GET /health` says 200.
    pub fn is_ready(&self) -> bool {
        let asked = self.exchange("GET", "/health", None, Duration::from_secs(2));
        matches!(asked, Ok((200, _)))
    }

    /// The answer to "Reply with OK." in one line of at most 120 characters.
    pub fn smoke_test(&self, served_name: &str) -> Result<String, String> {
        let models = self.json("GET", "/v1/models", None, Duration::from_secs(30))?;
        let model = models["data"][0]["id"]
            .as_str()
            .ok_or("no model returned")?;
        if model != served_name {
            return Err(format!("another server answers, with the model {model}"));
        }
        let request = json!({
            "model": model,
            "messages": [{"role": "user", "content": "Reply with OK."}],
            "max_tokens": 64,
            "temperature": 0,
            "stream": false,
            "chat_template_kwargs": {"enable_thinking": false},
        });
        let path = "/v1/chat/completions";
        let answer = self.json("POST", path, Some(&request), Duration::from_secs(120))?;
        let message = &answer["choices"][0]["message"];
        let texts = ["content", "reasoning_content", "reasoning"];
        let texts = texts.iter().filter_map(|part| message[part].as_str());
        let text = texts.map(str::trim).find(|text| !text.is_empty());
        let text = text.ok_or("empty smoke response")?.replace('\n', " ");
        Ok(text.chars().take(120).collect())
    }

    fn json(
        &self,
        method: &str,
        path: &str,
        body: Option<&Value>,
        patience: Duration,
    ) -> Result<Value, String> {
        let (status, text) = self
            .exchange(method, path, body, patience)
            .map_err(|e| format!("{path}: {e}"))?;
        if status != 200 {
            return Err(format!("{path}: HTTP {status} {}", text.trim()));
        }
        serde_json::from_str(&text).map_err(|e| format!("{path}: {e}"))
    }

    /// One request on a connection of its own; the server closes it.
    fn exchange(
        &self,
        method: &str,
        path: &str,
        body: Option<&Value>,
        patience: Duration,
    ) -> std::io::Result<(u16, String)> {
        let address = SocketAddr::from((Ipv4Addr::LOCALHOST, self.port));
        let mut stream = TcpStream::connect_timeout(&address, Duration::from_secs(2))?;
        stream.set_read_timeout(Some(patience))?;
        stream.set_write_timeout(Some(patience))?;
        let body = body.map(Value::to_string).unwrap_or_default();
        let key = self.api_key.as_ref();
        let key = key.map_or(String::new(), |key| {
            format!("Authorization: Bearer {key}\r\n")
        });
        let head = format!(
            "{method} {path} HTTP/1.1\r\nHost: {address}\r\nConnection: close\r\n{key}\
             Content-Type: application/json\r\nContent-Length: {}\r\n\r\n",
            body.len()
        );
        stream.write_all(head.as_bytes())?;
        stream.write_all(body.as_bytes())?;
        let mut answer = Vec::new();
        stream.read_to_end(&mut answer)?;
        parse(&answer).ok_or_else(|| ErrorKind::InvalidData.into())
    }
}

/// Status and body. The server gives its length for everything but streams.
fn parse(answer: &[u8]) -> Option<(u16, String)> {
    let end = answer.windows(4).position(|bytes| bytes == b"\r\n\r\n")?;
    let head = std::str::from_utf8(&answer[..end]).ok()?;
    let status = head.strip_prefix("HTTP/1.1 ")?.get(..3)?.parse().ok()?;
    let mut lines = head.lines().filter_map(|line| line.split_once(':'));
    let length = lines.find(|(name, _)| name.eq_ignore_ascii_case("content-length"));
    let body = &answer[end + 4..];
    let body = match length {
        Some((_, length)) => body.get(..length.trim().parse().ok()?)?,
        None => body,
    };
    Some((status, String::from_utf8_lossy(body).into_owned()))
}

#[cfg(test)]
mod tests {
    use super::parse;

    #[test]
    fn answers() {
        let ok = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}";
        assert_eq!(parse(ok), Some((200, "{}".into())));
        assert_eq!(
            parse(b"HTTP/1.1 401 No\r\n\r\nno"),
            Some((401, "no".into()))
        );
        // Cut off, and not an answer at all.
        assert_eq!(
            parse(b"HTTP/1.1 200 OK\r\nContent-Length: 9\r\n\r\n{}"),
            None
        );
        assert_eq!(parse(b"HTTP/1.1 200 OK\r\n"), None);
        assert_eq!(parse(b"SSH-2.0-x\r\n\r\n"), None);
    }
}
