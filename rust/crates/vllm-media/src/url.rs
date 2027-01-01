// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).
//
// Parts are derived from urllib3 (github.com/urllib3/urllib3, `util/url.py`,
// MIT license, Copyright (c) 2008-2020 Andrey Petrov and contributors) and
// from yarl (github.com/aio-libs/yarl, `_parse.py`, `_path.py`,
// `_quoting_py.py`, `_url.py`, Apache-2.0 license, Copyright 2016-2021,
// Andrew Svetlov and aio-libs team).

//! URLs as the reference reads them. A URL of a request passes two readers
//! there: urllib3's `parse_url` in vLLM ([`Parsed`]), which refuses what is
//! no URL and writes the rest anew, and then yarl's `URL` in the HTTP client
//! ([`Url`]), which also reads where a redirect goes.
//!
//! Host names beyond ASCII are refused here: the reference turns them into
//! their `xn--` form with the tables of the `idna` package.

use std::fmt::Write as _;
use std::net::{Ipv4Addr, Ipv6Addr};

use vllm_text::pyjson::Value;

/// `repr(str)`.
pub(crate) fn quoted(text: &str) -> String {
    Value::Str(text.to_owned()).repr()
}

/// `urllib3.util.Url`.
#[derive(Debug, Default, Clone, PartialEq)]
pub(crate) struct Parsed {
    pub scheme: Option<String>,
    auth: Option<String>,
    pub host: Option<String>,
    port: Option<u16>,
    path: Option<String>,
    query: Option<String>,
    fragment: Option<String>,
}

const SUB_DELIMS: &[u8] = b"!$&'()*+,;=";

fn is_unreserved(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || b"._-~".contains(&byte)
}

fn is_userinfo(byte: u8) -> bool {
    is_unreserved(byte) || SUB_DELIMS.contains(&byte) || byte == b':'
}

fn is_path(byte: u8) -> bool {
    is_userinfo(byte) || byte == b'@' || byte == b'/'
}

fn is_query(byte: u8) -> bool {
    is_path(byte) || byte == b'?'
}

/// `_HOST_INVALID_CHAR_RE`.
fn is_invalid_in_host(c: char) -> bool {
    c <= ' ' || c == '\x7f'
}

/// The byte that `text`, which starts with `%`, writes with two digits.
fn escape(text: &[u8]) -> Option<u8> {
    let digit = |at: usize| char::from(*text.get(at)?).to_digit(16);
    Some((digit(1)? << 4 | digit(2)?) as u8)
}

impl Parsed {
    /// `parse_url`. The error is the text of its `LocationParseError`.
    pub fn new(url: &str) -> Result<Self, String> {
        Self::read(url).map_err(|reason| format!("Failed to parse: {reason}"))
    }

    fn read(url: &str) -> Result<Self, String> {
        if url.is_empty() {
            return Ok(Self::default());
        }
        let is_scheme = |text: &str, more: &[u8]| {
            let text = text.as_bytes();
            text.first().is_some_and(u8::is_ascii_alphabetic)
                && text
                    .iter()
                    .all(|b| b.is_ascii_alphanumeric() || more.contains(b))
        };
        let before_colon = url.split_once(':').map(|(before, _)| before);
        let has_scheme = before_colon.is_some_and(|text| is_scheme(text, b"+-"));
        let url = if has_scheme || url.starts_with('/') {
            url.to_owned()
        } else {
            format!("//{url}")
        };

        // `_URI_RE`, which matches everything.
        let (scheme, rest) = match url.split_once(':') {
            Some((scheme, rest)) if is_scheme(scheme, b"+.-") => {
                (Some(scheme.to_ascii_lowercase()), rest)
            }
            _ => (None, url.as_str()),
        };
        let (authority, rest) = match rest.strip_prefix("//") {
            Some(rest) => {
                let end = rest.find(['\\', '/', '?', '#']).unwrap_or(rest.len());
                rest.split_at(end)
            }
            None => ("", rest),
        };
        let (rest, fragment) = split_off(rest, '#');
        let (path, query) = split_off(rest, '?');

        let normalize = matches!(scheme.as_deref(), None | Some("http" | "https"));
        let mut parsed = Self::default();
        if !authority.is_empty() {
            let (auth, host_port) = authority.rsplit_once('@').unwrap_or(("", authority));
            let Some((host, port)) = split_host(host_port) else {
                return Err(match host_port.chars().find(|&c| is_invalid_in_host(c)) {
                    Some(c) => invalid_character(host_port, c),
                    None => format!("{} is not a valid host or port", quoted(host_port)),
                });
            };
            if !auth.is_empty() {
                let normal = normalize.then(|| encode_invalid(auth, is_userinfo));
                parsed.auth = Some(normal.unwrap_or_else(|| auth.to_owned()));
            }
            // At most five digits.
            let port = port.map(|digits| digits.parse::<u32>().unwrap_or(0));
            parsed.port = port.map(u16::try_from).transpose().map_err(|_| &*url)?;
            parsed.host = Some(normalize_host(host, normalize)?);
        }
        parsed.scheme = scheme;
        let normal = |text: &str, allowed: fn(u8) -> bool| {
            if normalize {
                encode_invalid(text, allowed)
            } else {
                text.to_owned()
            }
        };
        parsed.path = if path.is_empty() {
            (query.is_some() || fragment.is_some()).then(String::new)
        } else if normalize {
            Some(normal(&remove_dot_segments(path), is_path))
        } else {
            Some(path.to_owned())
        };
        if let Some(path) = &mut parsed.path {
            if !path.is_empty() && !path.starts_with('/') {
                path.insert(0, '/');
            }
        }
        parsed.query = query.map(|query| normal(query, is_query));
        parsed.fragment = fragment.map(|fragment| normal(fragment, is_query));
        Ok(parsed)
    }

    /// `Url.url`.
    pub fn url(&self) -> String {
        let mut url = String::new();
        if let Some(scheme) = &self.scheme {
            url += &format!("{scheme}://");
        }
        if let Some(auth) = &self.auth {
            url += &format!("{auth}@");
        }
        url += self.host.as_deref().unwrap_or("");
        if let Some(port) = self.port {
            url += &format!(":{port}");
        }
        url += self.path.as_deref().unwrap_or("");
        if let Some(query) = &self.query {
            url += &format!("?{query}");
        }
        if let Some(fragment) = &self.fragment {
            url += &format!("#{fragment}");
        }
        url
    }
}

/// What stands before the first `at`, and what behind it.
fn split_off(text: &str, at: char) -> (&str, Option<&str>) {
    match text.split_once(at) {
        Some((before, behind)) => (before, Some(behind)),
        None => (text, None),
    }
}

fn invalid_character(host: &str, c: char) -> String {
    let c = quoted(&c.to_string());
    format!("Host {} contains invalid character {c}", quoted(host))
}

/// `_HOST_PORT_RE`: the host, and the digits of the port without the zeros
/// before them.
fn split_host(text: &str) -> Option<(&str, Option<&str>)> {
    let (host, port) = if text.starts_with('[') {
        let end = text.find(']')? + 1;
        let (host, port) = text.split_at(end);
        split_zone(host)?;
        (host, port)
    } else {
        let end = text.find(':').unwrap_or(text.len());
        let (host, port) = text.split_at(end);
        let bytes = host.as_bytes();
        let valid = |(at, &byte): (usize, &u8)| match byte {
            b'%' => escape(&bytes[at..]).is_some(),
            _ => !b"[]/?#".contains(&byte),
        };
        if !bytes.iter().enumerate().all(valid) {
            return None;
        }
        (host, port)
    };
    let Some(digits) = port.strip_prefix(':') else {
        return port.is_empty().then_some((host, None));
    };
    if digits.is_empty() {
        return Some((host, None));
    }
    let number = digits.trim_start_matches('0');
    let valid = digits.bytes().all(|b| b.is_ascii_digit()) && number.len() <= 5;
    valid.then_some((host, Some(if number.is_empty() { "0" } else { number })))
}

/// `_IPV6_ADDRZ_PAT`: the address and the zone of `[address%zone]`, the zone
/// with its `%`.
fn split_zone(host: &str) -> Option<(&str, &str)> {
    let inner = host.strip_prefix('[')?.strip_suffix(']')?;
    let (address, zone) = inner.split_at(inner.find('%').unwrap_or(inner.len()));
    address.parse::<Ipv6Addr>().ok()?;
    if !zone.is_empty() {
        let bytes = zone.as_bytes();
        let valid = |from: usize| {
            let mut at = from;
            while at < bytes.len() {
                at += match bytes[at] {
                    b'%' if escape(&bytes[at..]).is_some() => 3,
                    byte if is_unreserved(byte) => 1,
                    _ => return false,
                };
            }
            at > from
        };
        if !valid(1) && !(zone.starts_with("%25") && valid(3)) {
            return None;
        }
    }
    Some((address, zone))
}

/// `_normalize_host`.
fn normalize_host(host: &str, normalize: bool) -> Result<String, String> {
    if let Some(c) = host.chars().find(|&c| is_invalid_in_host(c)) {
        return Err(invalid_character(host, c));
    }
    if !normalize || host.is_empty() {
        return Ok(host.to_owned());
    }
    let control = |byte: u8, from: &[u8]| {
        let from = std::str::from_utf8(&from[..3]).expect("three ASCII characters");
        (byte < b' ' || byte == 0x7f).then(|| {
            format!(
                "Host {} contains invalid percent-encoded control character {}",
                quoted(host),
                quoted(from)
            )
        })
    };
    if let Some((address, zone)) = split_zone(host) {
        let address = address.to_ascii_lowercase();
        if zone.is_empty() {
            return Ok(format!("[{address}]"));
        }
        let named = zone.strip_prefix("%25").filter(|name| !name.is_empty());
        let zone = named.unwrap_or(&zone[1..]);
        for (at, _) in zone.match_indices('%') {
            let from = &zone.as_bytes()[at..];
            if let Some(error) = escape(from).and_then(|byte| control(byte, from)) {
                return Err(error);
            }
        }
        return Ok(format!(
            "[{address}%{}]",
            encode_invalid(zone, is_unreserved)
        ));
    }
    if is_old_ipv4(host) {
        return Ok(host.to_owned());
    }
    let mut normal = String::new();
    let mut rest = host;
    while let Some(at) = rest.find('%') {
        normal += &rest[..at];
        let from = &rest.as_bytes()[at..];
        // `split_host` lets no other `%` pass.
        let byte = escape(from).ok_or_else(|| format!("{} is not a valid host", quoted(host)))?;
        if let Some(error) = control(byte, from) {
            return Err(error);
        }
        if is_unreserved(byte) {
            normal.push(char::from(byte));
        } else {
            normal += &rest[at..at + 3];
        }
        rest = &rest[at + 3..];
    }
    normal += rest;
    if !normal.is_ascii() {
        return Err(format!(
            "Host {} has characters beyond ASCII. This server takes such a name in its \
             'xn--' form only",
            quoted(host)
        ));
    }
    Ok(with_upper_escapes(&normal.to_ascii_lowercase()))
}

/// `_IPV4_RE`, which has also the forms that only the C library knows.
fn is_old_ipv4(host: &str) -> bool {
    let is_number = |part: &str| {
        let hex = part.strip_prefix("0x").or_else(|| part.strip_prefix("0X"));
        match hex {
            Some(hex) => !hex.is_empty() && hex.bytes().all(|b| b.is_ascii_hexdigit()),
            None => !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()),
        }
    };
    host.split('.').count() <= 4 && host.split('.').all(is_number)
}

/// The text with the digits of its escapes in upper case.
fn with_upper_escapes(text: &str) -> String {
    let mut upper = text.as_bytes().to_vec();
    let mut at = 0;
    while at < upper.len() {
        if upper[at] == b'%' && escape(&upper[at..]).is_some() {
            upper[at..at + 3].make_ascii_uppercase();
            at += 3;
        } else {
            at += 1;
        }
    }
    String::from_utf8(upper).expect("only ASCII has changed")
}

/// `_encode_invalid_chars`: escapes what is not allowed. A `%` stays if every
/// one of the text starts an escape.
fn encode_invalid(text: &str, allowed: fn(u8) -> bool) -> String {
    let text = with_upper_escapes(text);
    let bytes = text.as_bytes();
    let is_encoded = (0..bytes.len()).all(|at| bytes[at] != b'%' || escape(&bytes[at..]).is_some());
    let mut encoded = String::with_capacity(bytes.len());
    for &byte in bytes {
        if allowed(byte) || is_encoded && byte == b'%' {
            encoded.push(char::from(byte));
        } else {
            push_escape(&mut encoded, byte);
        }
    }
    encoded
}

fn push_escape(text: &mut String, byte: u8) {
    write!(text, "%{byte:02X}").expect("a string takes everything");
}

/// `_remove_path_dot_segments`.
fn remove_dot_segments(path: &str) -> String {
    let mut output = Vec::new();
    for segment in path.split('/') {
        match segment {
            "." => {}
            ".." => {
                output.pop();
            }
            segment => output.push(segment),
        }
    }
    if path.starts_with('/') && output.first().map_or(true, |first| !first.is_empty()) {
        output.insert(0, "");
    }
    if path.ends_with("/.") || path.ends_with("/..") {
        output.push("");
    }
    output.join("/")
}

/// `yarl.URL`: a URL, or a reference relative to one. All parts are encoded.
#[derive(Debug, Default, Clone, PartialEq)]
pub(crate) struct Url {
    /// Empty for a relative one, as the host.
    pub scheme: String,
    user: Option<String>,
    password: Option<String>,
    /// Without the brackets of an IPv6 address.
    pub host: String,
    explicit_port: Option<u16>,
    path: String,
    query: String,
}

/// The text is no URL that the HTTP client of the reference takes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct InvalidUrl;

/// `_Quoter`: what may stay as it is, and which of it keeps its escape.
struct Quoter {
    safe: &'static [u8],
    protected: &'static [u8],
    is_query: bool,
}

const USER: Quoter = Quoter {
    safe: b"",
    protected: b"",
    is_query: false,
};
const PATH: Quoter = Quoter {
    safe: b"@:",
    protected: b"/+",
    is_query: false,
};
const QUERY: Quoter = Quoter {
    safe: b"?/:@",
    protected: b"=+&;",
    is_query: true,
};

impl Quoter {
    fn is_safe(&self, byte: u8) -> bool {
        is_unreserved(byte)
            || b"!$'()*,".contains(&byte)
            || !self.is_query && b"+&=;".contains(&byte)
            || self.safe.contains(&byte)
            || self.protected.contains(&byte)
    }

    fn quote(&self, text: &str) -> String {
        let bytes = text.as_bytes();
        let mut quoted = String::with_capacity(bytes.len());
        let mut at = 0;
        while at < bytes.len() {
            let byte = bytes[at];
            at += 1;
            if byte == b'%' {
                let Some(escaped) = escape(&bytes[at - 1..]) else {
                    quoted += "%25";
                    continue;
                };
                at += 2;
                if self.is_safe(escaped) && !self.protected.contains(&escaped) {
                    quoted.push(char::from(escaped));
                } else {
                    push_escape(&mut quoted, escaped);
                }
            } else if self.is_query && byte == b' ' {
                quoted.push('+');
            } else if self.is_safe(byte) {
                quoted.push(char::from(byte));
            } else {
                push_escape(&mut quoted, byte);
            }
        }
        quoted
    }
}

/// `UNQUOTER`: without the escapes, except those that are no UTF-8.
fn unquote(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut plain = String::with_capacity(bytes.len());
    let mut at = 0;
    while let Some(found) = text[at..].find('%') {
        plain += &text[at..at + found];
        at += found;
        let mut escaped = Vec::new();
        while escaped.len() < 4 && bytes.get(at + 3 * escaped.len()) == Some(&b'%') {
            let Some(byte) = escape(&bytes[at + 3 * escaped.len()..]) else {
                break;
            };
            escaped.push(byte);
        }
        let valid = match std::str::from_utf8(&escaped) {
            Ok(valid) => valid,
            Err(e) => std::str::from_utf8(&escaped[..e.valid_up_to()]).expect("checked"),
        };
        match valid.chars().next() {
            Some(c) => {
                plain.push(c);
                at += 3 * c.len_utf8();
            }
            None => {
                // The escape stays, or the `%` that starts none.
                let end = at + if escaped.is_empty() { 1 } else { 3 };
                plain += &text[at..end];
                at = end;
            }
        }
    }
    plain + &text[at..]
}

/// `normalize_path`.
fn normalize_path(path: &str) -> String {
    let (prefix, path) = match path.strip_prefix('/') {
        Some(rest) => ("/", rest),
        None => ("", path),
    };
    let mut resolved = Vec::new();
    let mut last = "";
    for segment in path.split('/') {
        last = segment;
        match segment {
            "." => {}
            ".." => {
                resolved.pop();
            }
            segment => resolved.push(segment),
        }
    }
    if matches!(last, "." | "..") {
        resolved.push("");
    }
    format!("{prefix}{}", resolved.join("/"))
}

/// `ip_address(..).compressed` of an IPv6 address.
fn compressed(address: Ipv6Addr) -> String {
    let groups = address.segments();
    // The first one of the longest runs of zeros, if it has more than one.
    let (mut start, mut length) = (0, 1);
    for from in 0..groups.len() {
        let run = groups[from..].iter().take_while(|&&group| group == 0);
        let run = run.count();
        if run > length {
            (start, length) = (from, run);
        }
    }
    let join = |groups: &[u16]| {
        let groups: Vec<String> = groups.iter().map(|group| format!("{group:x}")).collect();
        groups.join(":")
    };
    if length == 1 {
        return join(&groups);
    }
    let (before, behind) = (&groups[..start], &groups[start + length..]);
    format!("{}::{}", join(before), join(behind))
}

/// `_encode_host` without the brackets.
fn encode_host(host: &str) -> Result<String, InvalidUrl> {
    if host.ends_with(|c: char| c.is_ascii_digit()) || host.contains(':') {
        let sep = if host.contains("%25") { "%25" } else { "%" };
        let (ip, zone) = host.split_at(host.find(sep).unwrap_or(host.len()));
        if let Ok(ip) = ip.parse::<Ipv6Addr>() {
            return Ok(compressed(ip) + zone);
        }
        if ip.parse::<Ipv4Addr>().is_ok() {
            return Ok(host.to_owned());
        }
    }
    if !host.is_ascii() {
        return Err(InvalidUrl);
    }
    Ok(host.to_ascii_lowercase())
}

/// What the reference takes away before a URL.
fn trim_start(url: &str) -> &str {
    url.trim_start_matches(|c| c <= ' ')
}

impl Url {
    /// `URL(url)`.
    pub fn new(url: &str) -> Result<Self, InvalidUrl> {
        // `split_url`.
        let url = trim_start(url).replace(['\t', '\r', '\n'], "");
        let mut made = Self::default();
        let is_scheme = |text: &str| {
            let valid = |b: u8| b.is_ascii_alphanumeric() || b"+-.".contains(&b);
            !text.is_empty() && text.bytes().all(valid)
        };
        let mut rest = url.as_str();
        if let Some((scheme, behind)) = rest.split_once(':') {
            if is_scheme(scheme) {
                made.scheme = scheme.to_ascii_lowercase();
                rest = behind;
            }
        }
        let mut has_host = false;
        if let Some(behind) = rest.strip_prefix("//") {
            let end = behind.find(['/', '?', '#']).unwrap_or(behind.len());
            let (netloc, behind) = behind.split_at(end);
            rest = behind;
            if !netloc.is_empty() {
                made.read_netloc(netloc)?;
                has_host = true;
            }
        }
        let (rest, _) = split_off(rest, '#');
        let (path, query) = split_off(rest, '?');
        made.path = PATH.quote(path);
        if has_host && made.path.contains('.') {
            made.path = normalize_path(&made.path);
        }
        made.query = QUERY.quote(query.unwrap_or(""));
        Ok(made)
    }

    /// `split_netloc` with the checks of `split_url`.
    fn read_netloc(&mut self, netloc: &str) -> Result<(), InvalidUrl> {
        if netloc.contains('\\') || netloc.contains('[') != netloc.contains(']') {
            return Err(InvalidUrl);
        }
        let (user, address) = match netloc.rsplit_once('@') {
            Some((user, address)) => (Some(user), address),
            None => (None, netloc),
        };
        let (host, port) = if netloc.contains('[') {
            let inner = address.strip_prefix('[').ok_or(InvalidUrl)?;
            let (host, behind) = inner.split_once(']').ok_or(InvalidUrl)?;
            if inner.contains('[') || behind.contains(']') {
                return Err(InvalidUrl);
            }
            // An address of a future version is not one that can be reached.
            if !host.contains(':') {
                return Err(InvalidUrl);
            }
            match behind.strip_prefix(':') {
                Some(port) => (host, port),
                None if behind.is_empty() => (host, ""),
                None => return Err(InvalidUrl),
            }
        } else {
            address.split_once(':').unwrap_or((address, ""))
        };
        if !port.is_empty() {
            let digits = port.bytes().all(|b| b.is_ascii_digit());
            let port = port.parse().ok().filter(|_| digits);
            self.explicit_port = Some(port.ok_or(InvalidUrl)?);
        }
        if host.is_empty() {
            return Err(InvalidUrl);
        }
        self.host = encode_host(host)?;
        if let Some(user) = user {
            let (user, password) = split_off(user, ':');
            self.user = (!user.is_empty()).then(|| USER.quote(user));
            self.password = password.map(|password| USER.quote(password));
        }
        Ok(())
    }

    /// Where `Location` leads from here: the steps of the HTTP client with a
    /// redirect. `Err` holds what it says about a URL that is none of HTTP.
    pub fn redirect(&self, location: &str) -> Result<Self, Option<InvalidUrl>> {
        let url = Self::new(location).map_err(Some)?;
        if !matches!(url.scheme.as_str(), "" | "http" | "https") {
            return Err(None);
        }
        // `_has_no_authority`: "http:path" is a reference to this URL.
        let bare = trim_start(location).replace(['\t', '\r', '\n'], "");
        let is_bare = || {
            let behind = bare.as_bytes().get(url.scheme.len() + 1..);
            let mut slashes = behind.unwrap_or(&[]).iter().take(2);
            !(0..2).all(|_| slashes.next().is_some_and(|b| b"/\\".contains(b)))
        };
        let url = if url.scheme.is_empty() || url.scheme == self.scheme && is_bare() {
            self.join(url)
        } else {
            url
        };
        if url.host.is_empty() {
            return Err(Some(InvalidUrl));
        }
        Ok(url)
    }

    /// `URL.join` with a reference that has no other scheme.
    fn join(&self, url: Self) -> Self {
        if !url.host.is_empty() {
            return Self {
                scheme: self.scheme.clone(),
                ..url
            };
        }
        let mut path = if url.path.is_empty() {
            self.path.clone()
        } else if url.path.starts_with('/') {
            url.path.clone()
        } else {
            match self.path.rfind('/') {
                None => format!("/{}", url.path),
                Some(at) if at + 1 == self.path.len() => format!("{}{}", self.path, url.path),
                // The reference takes the parts without their escapes.
                Some(at) => {
                    let parts: Vec<String> = self.path[..at].split('/').map(unquote).collect();
                    format!("{}/{}", parts.join("/"), url.path)
                }
            }
        };
        if !url.path.is_empty() && path.contains('.') {
            path = normalize_path(&path);
        }
        let keeps_query = url.path.is_empty() && url.query.is_empty();
        Self {
            path,
            query: if keeps_query {
                self.query.clone()
            } else {
                url.query
            },
            ..self.clone()
        }
    }

    pub fn is_tls(&self) -> bool {
        self.scheme == "https"
    }

    pub fn port(&self) -> u16 {
        let default = if self.is_tls() { 443 } else { 80 };
        self.explicit_port.unwrap_or(default)
    }

    /// `URL.origin()`, to be compared.
    pub fn origin(&self) -> (&str, &str, Option<u16>) {
        (&self.scheme, &self.host, self.explicit_port)
    }

    /// Whether there is a host that the client connects to. It takes an IPv4
    /// address only in its usual form, not in the others that the system knows.
    pub fn host_is_usable(&self) -> bool {
        let digits = self.host.bytes().all(|b| b.is_ascii_digit() || b == b'.')
            && self.host.bytes().any(|b| b.is_ascii_digit());
        !self.host.is_empty() && (!digits || self.host.parse::<Ipv4Addr>().is_ok())
    }

    /// `strip_auth_from_url`: the header of the user in the URL.
    pub fn take_authorization(&mut self) -> Option<Result<String, InvalidUrl>> {
        let (user, password) = (self.user.take(), self.password.take());
        if user.is_none() && password.is_none() {
            return None;
        }
        let user = unquote(&user.unwrap_or_default());
        let password = unquote(&password.unwrap_or_default());
        if user.contains(':') {
            return Some(Err(InvalidUrl));
        }
        let text = format!("{user}:{password}");
        let latin = text.chars().map(|c| u8::try_from(c).ok());
        let latin: Option<Vec<u8>> = latin.collect();
        Some(match latin {
            Some(latin) => Ok(format!("Basic {}", crate::load::to_base64(&latin))),
            None => Err(InvalidUrl),
        })
    }

    /// The name to look up: the client takes several dots at its end for one.
    pub fn name(&self) -> String {
        match self.host.strip_suffix("..") {
            Some(host) => format!("{}.", host.trim_end_matches('.')),
            None => self.host.clone(),
        }
    }

    /// `host_port_subcomponent`, the `Host` header.
    pub fn authority(&self) -> String {
        let host = self.host.trim_end_matches('.');
        let mut authority = if host.contains(':') {
            format!("[{host}]")
        } else {
            host.to_owned()
        };
        let default = if self.is_tls() { 443 } else { 80 };
        if let Some(port) = self.explicit_port.filter(|&port| port != default) {
            authority += &format!(":{port}");
        }
        authority
    }

    /// `raw_path_qs`, what a request asks for.
    pub fn target(&self) -> String {
        let path = if self.path.is_empty() {
            "/"
        } else {
            &self.path
        };
        if self.query.is_empty() {
            path.to_owned()
        } else {
            format!("{path}?{}", self.query)
        }
    }
}

/// `str(url)`, as the errors of the client show it.
impl std::fmt::Display for Url {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}://", self.scheme)?;
        if self.host.contains(':') {
            write!(f, "[{}]", self.host)?;
        } else {
            f.write_str(&self.host)?;
        }
        if let Some(port) = self.explicit_port {
            write!(f, ":{port}")?;
        }
        f.write_str(&self.target())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn addresses_are_compressed_as_in_python() {
        for (address, want) in [
            ("::", "::"),
            ("::1", "::1"),
            ("1:0:0:2:0:0:0:3", "1:0:0:2::3"),
            ("1:0:2:3:4:5:6:7", "1:0:2:3:4:5:6:7"),
            ("1:0:0:2:3:0:0:4", "1::2:3:0:0:4"),
            ("::ffff:1.2.3.4", "::ffff:102:304"),
            ("1:2:3:4:5:6:0:0", "1:2:3:4:5:6::"),
        ] {
            assert_eq!(compressed(address.parse().unwrap()), want);
        }
    }

    #[test]
    fn escapes_are_taken_away_where_they_are_text() {
        for (text, want) in [
            ("a%20b", "a b"),
            ("%C3%A4%c3", "ä%c3"),
            ("%E2%82%AC%", "€%"),
            ("%zz%41%4", "%zzA%4"),
            ("%F0%9F%98%80", "😀"),
            ("%ED%A0%80", "%ED%A0%80"),
        ] {
            assert_eq!(unquote(text), want, "{text}");
        }
    }

    #[test]
    fn a_name_beyond_ascii_is_refused() {
        let error = Parsed::new("http://ä.test/x").unwrap_err();
        assert!(error.contains("'xn--' form only"), "{error}");
        assert!(Parsed::new("http://xn--4ca.test/x").is_ok());
        assert_eq!(Url::new("http://ä.test/"), Err(InvalidUrl));
    }

    #[test]
    fn a_line_break_does_not_get_into_a_request() {
        let url = Url::new("http://a.test/x%0d%0ay/z").unwrap();
        let next = url.redirect("b").unwrap();
        // The client refuses to send this.
        assert_eq!(next.target(), "/x\r\ny/b");
    }
}
