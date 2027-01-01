// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! A `GET` over HTTP/1.1 for the images of a request, which takes the answers
//! that the client of the reference takes (aiohttp with its parser llhttp)
//! and follows redirects like it.
//!
//! Every request has a connection of its own. The proxies of the
//! environment, `.netrc` and cookies, which the reference knows, are left
//! out.

use std::io::{self, ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::path::PathBuf;
use std::sync::{mpsc, Arc, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, ServerName};
use rustls::{ClientConfig, ClientConnection, RootCertStore, StreamOwned};

use crate::unpack::{Corrupt, Unpacker};
use crate::url::{quoted, InvalidUrl, Url};

/// `User-Agent`, as `HTTPConnection._headers` sets it.
const AGENT: &str = "vLLM/0.34.0";

/// `max_redirects` of the client: this one is not followed any more.
const MAX_REDIRECTS: usize = 10;

/// `max_line_size` and `max_field_size`
const MAX_LINE: usize = 8190;

/// `max_headers`
const MAX_HEADERS: usize = 128;

/// What the event loop of the reference reads at once.
const BLOCK: usize = 256 * 1024;

/// `happy_eyeballs_delay`
const NEXT_ADDRESS: Duration = Duration::from_millis(250);

/// Why there is no answer that can be used.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Error {
    /// `ClientResponseError`. What is no HTTP counts as status 400, too many
    /// redirects as status 0.
    Status {
        status: u16,
        reason: String,
        url: String,
    },
    InvalidUrl,
    /// A limit of the caller
    TooLarge(String),
    /// A redirect to something else than HTTP
    NotHttp(String),
    /// The certificate of the server does not hold.
    Certificate,
    /// The connection has ended before the answer began.
    Gone(String),
    /// Anything else on the way, which another try may get past
    Network(String),
}

impl From<InvalidUrl> for Error {
    fn from(_: InvalidUrl) -> Self {
        Self::InvalidUrl
    }
}

/// Takes the unpacked bytes of a body. Its first call has none and says how
/// many the answer has announced.
pub(crate) type Sink<'a> = dyn FnMut(&[u8], Option<u64>) -> Result<(), Error> + 'a;

#[derive(Default)]
pub(crate) struct Client {
    tls: OnceLock<Result<Arc<ClientConfig>, String>>,
    /// Certificates to trust instead of those of the system
    roots: Option<PathBuf>,
}

impl std::fmt::Debug for Client {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Client")
            .field("roots", &self.roots)
            .finish()
    }
}

/// The certificates of the system where OpenSSL looks for them.
const SYSTEM_ROOTS: &str = "/etc/ssl/certs/ca-certificates.crt";

impl Client {
    /// `roots`: `SSL_CERT_FILE`
    pub fn new(roots: Option<PathBuf>) -> Self {
        Self {
            tls: OnceLock::new(),
            roots,
        }
    }

    fn tls(&self) -> Result<Arc<ClientConfig>, Error> {
        let made = self.tls.get_or_init(|| {
            let path = self.roots.clone().unwrap_or_else(|| SYSTEM_ROOTS.into());
            let read = |e| format!("cannot read the certificates in {}: {e}", path.display());
            let mut roots = RootCertStore::empty();
            for certificate in
                CertificateDer::pem_file_iter(&path).map_err(|e| read(e.to_string()))?
            {
                // One that cannot be used does not spoil the others.
                let _ = roots.add(certificate.map_err(|e| read(e.to_string()))?);
            }
            // Deprecated for a lack of post-quantum algorithms only. aws-lc,
            // which has them, is far larger and needs more tools to build.
            #[allow(deprecated)]
            let provider = Arc::new(rustls::crypto::ring::default_provider());
            let mut config = ClientConfig::builder_with_provider(provider)
                .with_safe_default_protocol_versions()
                .map_err(|e| e.to_string())?
                .with_root_certificates(roots)
                .with_no_client_auth();
            config.alpn_protocols = vec![b"http/1.1".to_vec()];
            Ok(Arc::new(config))
        });
        made.clone().map_err(Error::Network)
    }

    /// Asks for `url` and hands the body to `sink`. `timeout` is for all of
    /// it, redirects included.
    pub fn get(
        &self,
        mut url: Url,
        timeout: Option<Duration>,
        redirects: bool,
        sink: &mut Sink,
    ) -> Result<(), Error> {
        // Without a limit: longer than anybody waits
        let timeout = timeout.unwrap_or(Duration::from_secs(1 << 25));
        let deadline = Instant::now() + timeout;
        let mut followed = 0;
        let mut may_repeat = true;
        let mut authorization: Option<String> = None;
        loop {
            check(&mut url, &mut authorization)?;
            let user = authorization.as_deref();
            let answer = self.ask(&url, user, deadline, redirects, sink);
            let location = match answer {
                Ok(None) => return Ok(()),
                Ok(Some(location)) => location,
                Err(Error::Gone(_)) if may_repeat => {
                    may_repeat = false;
                    continue;
                }
                Err(Error::Gone(text)) => return Err(Error::Network(text)),
                Err(error) => return Err(error),
            };
            followed += 1;
            if followed >= MAX_REDIRECTS {
                return Err(Error::Status {
                    status: 0,
                    reason: String::new(),
                    url: url.to_string(),
                });
            }
            let next = match url.redirect(&location) {
                Ok(next) => next,
                Err(Some(InvalidUrl)) => return Err(Error::InvalidUrl),
                Err(None) => return Err(Error::NotHttp(location)),
            };
            if next.origin() != url.origin() {
                authorization = None;
            }
            url = next;
        }
    }

    /// One request. `Some`: the answer sends us there.
    fn ask(
        &self,
        url: &Url,
        authorization: Option<&str>,
        deadline: Instant,
        redirects: bool,
        sink: &mut Sink,
    ) -> Result<Option<String>, Error> {
        let lost = |e: &dyn std::fmt::Display| {
            let (host, port) = (&url.host, url.port());
            Error::Network(format!(
                "Cannot connect to host {host}:{port} ssl:default [{e}]"
            ))
        };
        let stream = match connect(&url.name(), url.port(), deadline) {
            Ok(stream) => stream,
            Err(e) if e.kind() == ErrorKind::TimedOut => {
                return Err(Error::Network(format!("Connection timeout to host {url}")));
            }
            Err(e) => return Err(lost(&e)),
        };
        let mut stream = Timed { stream, deadline };
        if !url.is_tls() {
            let request = request(url, authorization)?;
            return exchange(&mut stream, url, &request, redirects, sink);
        }
        let host = url.host.trim_end_matches('.').to_owned();
        let name = ServerName::try_from(host).map_err(|e| lost(&e))?;
        let mut tls = ClientConnection::new(self.tls()?, name).map_err(|e| lost(&e))?;
        while tls.is_handshaking() {
            if let Err(e) = tls.complete_io(&mut stream) {
                let cause = e.get_ref().and_then(|cause| cause.downcast_ref());
                return Err(match cause {
                    Some(rustls::Error::InvalidCertificate(_)) => Error::Certificate,
                    _ if e.kind() == ErrorKind::TimedOut => {
                        Error::Network(format!("Connection timeout to host {url}"))
                    }
                    _ => lost(&e),
                });
            }
        }
        let request = request(url, authorization)?;
        let mut stream = StreamOwned::new(tls, stream);
        exchange(&mut stream, url, &request, redirects, sink)
    }
}

/// What the client of the reference checks before it connects. Who asks, if
/// the URL says so, moves to `authorization` and stays there for the next ones.
pub(crate) fn check(url: &mut Url, authorization: &mut Option<String>) -> Result<(), Error> {
    if let Some(header) = url.take_authorization() {
        *authorization = Some(header?);
    }
    if !url.host_is_usable() {
        return Err(Error::InvalidUrl);
    }
    Ok(())
}

/// The request as the client of the reference writes it, on a connection.
pub(crate) fn request(url: &Url, authorization: Option<&str>) -> Result<String, Error> {
    let (target, host) = (url.target(), url.authority());
    // `_safe_header`: the path of a redirect may have these.
    let is_bad = |c: char| c.is_ascii_control() && c != '\t';
    if target.contains(is_bad) || host.contains(is_bad) {
        return Err(Error::InvalidUrl);
    }
    let mut request = format!(
        "GET {target} HTTP/1.1\r\nHost: {host}\r\nUser-Agent: {AGENT}\r\nAccept: */*\r\n\
         Accept-Encoding: gzip, deflate\r\n"
    );
    if let Some(authorization) = authorization {
        request += &format!("Authorization: {authorization}\r\n");
    }
    Ok(request + "\r\n")
}

/// A connection that ends its waits at the deadline.
#[derive(Debug)]
struct Timed {
    stream: TcpStream,
    deadline: Instant,
}

fn time_left(deadline: Instant) -> io::Result<Duration> {
    let left = deadline.saturating_duration_since(Instant::now());
    if left.is_zero() {
        return Err(ErrorKind::TimedOut.into());
    }
    Ok(left)
}

/// The system says that a wait was too long with another error.
fn timed_out(e: io::Error) -> io::Error {
    match e.kind() {
        ErrorKind::WouldBlock => ErrorKind::TimedOut.into(),
        _ => e,
    }
}

impl Read for Timed {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let left = time_left(self.deadline)?;
        self.stream.set_read_timeout(Some(left))?;
        self.stream.read(buffer).map_err(timed_out)
    }
}

impl Write for Timed {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        let left = time_left(self.deadline)?;
        self.stream.set_write_timeout(Some(left))?;
        self.stream.write(data).map_err(timed_out)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.stream.flush()
    }
}

/// Runs `work` in a thread that nobody waits for in the end, as the system
/// has no limit for the time of a name.
fn aside<T: Send + 'static>(
    sender: &mpsc::Sender<io::Result<T>>,
    work: impl FnOnce() -> io::Result<T> + Send + 'static,
) -> io::Result<()> {
    let sender = sender.clone();
    let work = move || {
        // Nobody may be listening any more.
        let _ = sender.send(work());
    };
    thread::Builder::new().spawn(work).map(drop)
}

/// Connects to the first address of the host that answers. The others get
/// their turn after a short while, as in the reference.
fn connect(host: &str, port: u16, deadline: Instant) -> io::Result<TcpStream> {
    let (sender, receiver) = mpsc::channel();
    let name = host.to_owned();
    aside(&sender, move || {
        let addresses = (name.as_str(), port).to_socket_addrs()?;
        Ok(addresses.collect::<Vec<SocketAddr>>())
    })?;
    let found = receiver.recv_timeout(time_left(deadline)?);
    let found = found.unwrap_or_else(|_| Err(ErrorKind::TimedOut.into()))?;

    // Both kinds of addresses by turns
    let first = found.first().map(SocketAddr::is_ipv4);
    let (same, other): (Vec<_>, Vec<_>) =
        (found.into_iter()).partition(|address| Some(address.is_ipv4()) == first);
    let mut addresses = Vec::new();
    let (mut same, mut other) = (same.into_iter(), other.into_iter());
    loop {
        let two = [same.next(), other.next()];
        if two == [None, None] {
            break;
        }
        addresses.extend(two.into_iter().flatten());
    }

    let (sender, receiver) = mpsc::channel();
    let mut addresses = addresses.into_iter().peekable();
    let mut running = 0;
    let mut last = io::Error::new(ErrorKind::NotFound, "the name has no address");
    loop {
        if let Some(address) = addresses.next() {
            let left = time_left(deadline)?;
            aside(&sender, move || {
                TcpStream::connect_timeout(&address, left).map_err(|e| match e.kind() {
                    ErrorKind::TimedOut => e,
                    kind => io::Error::new(kind, format!("Connect call failed ({address}): {e}")),
                })
            })?;
            running += 1;
        } else if running == 0 {
            return Err(last);
        }
        let mut wait = time_left(deadline)?;
        if addresses.peek().is_some() {
            wait = wait.min(NEXT_ADDRESS);
        }
        match receiver.recv_timeout(wait) {
            Ok(Ok(stream)) => return Ok(stream),
            Ok(Err(e)) => {
                running -= 1;
                last = e;
            }
            Err(_) => {}
        }
    }
}

/// Why the parser goes no further.
#[derive(Debug)]
enum Stop {
    /// This is no HTTP.
    Syntax,
    /// The connection has ended.
    End,
    /// It has ended in another way.
    Lost(io::Error),
    Failed(Error),
}

impl From<Error> for Stop {
    fn from(error: Error) -> Self {
        Self::Failed(error)
    }
}

/// How the end of a body is found.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Framing {
    Nothing,
    Length(u64),
    Chunked,
    ToTheEnd,
}

#[derive(Debug, Default)]
struct Head {
    status: u16,
    reason: String,
    /// The names in lower case
    fields: Vec<(String, Vec<u8>)>,
}

impl Head {
    fn all<'a>(&'a self, name: &'a str) -> impl DoubleEndedIterator<Item = &'a [u8]> {
        let named = self.fields.iter().filter(move |(field, _)| field == name);
        named.map(|(_, value)| value.as_slice())
    }

    fn length(&self) -> Result<Option<u64>, Stop> {
        let mut lengths = self.all("content-length");
        let Some(length) = lengths.next() else {
            return Ok(None);
        };
        if lengths.next().is_some() || !length.iter().all(u8::is_ascii_digit) {
            return Err(Stop::Syntax);
        }
        let length = std::str::from_utf8(length)
            .ok()
            .and_then(|l| l.parse().ok());
        length.map(Some).ok_or(Stop::Syntax)
    }

    fn framing(&self) -> Result<Framing, Stop> {
        let length = self.length()?;
        let is_encoded = self.all("transfer-encoding").any(|value| !value.is_empty());
        if is_encoded && length.is_some() {
            return Err(Stop::Syntax);
        }
        if matches!(self.status, 100..=103 | 204 | 304) {
            return Ok(Framing::Nothing);
        }
        let last = self.all("transfer-encoding").next_back().unwrap_or(b"");
        let last = last.rsplit(|&byte| byte == b',').next().unwrap_or(b"");
        Ok(match length {
            _ if last.trim_ascii().eq_ignore_ascii_case(b"chunked") => Framing::Chunked,
            Some(0) => Framing::Nothing,
            Some(length) => Framing::Length(length),
            None if self.is_hint() => Framing::Nothing,
            None => Framing::ToTheEnd,
        })
    }

    /// Whether the real answer is still to come.
    fn is_hint(&self) -> bool {
        matches!(self.status, 100..=199) && self.status != 101
    }
}

/// `tchar`
fn is_token(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&byte)
}

/// What a connection has sent.
struct Source<'a> {
    stream: &'a mut dyn Read,
    buffer: Vec<u8>,
    at: usize,
    end: usize,
    is_open: bool,
    /// How often something has come.
    pieces: usize,
}

impl<'a> Source<'a> {
    fn new(stream: &'a mut dyn Read) -> Self {
        Self {
            stream,
            buffer: vec![0; BLOCK],
            at: 0,
            end: 0,
            is_open: true,
            pieces: 0,
        }
    }

    /// Waits for more when everything has been read.
    fn fill(&mut self) -> Result<(), Stop> {
        while self.at == self.end {
            if !self.is_open {
                return Err(Stop::End);
            }
            match self.stream.read(&mut self.buffer) {
                Ok(0) => self.is_open = false,
                Ok(size) => {
                    (self.at, self.end) = (0, size);
                    self.pieces += 1;
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                // An end without a word of TLS, which the reference accepts
                Err(e) if e.kind() == ErrorKind::UnexpectedEof => self.is_open = false,
                Err(e) => return Err(Stop::Lost(e)),
            }
        }
        Ok(())
    }

    fn peek(&mut self) -> Result<u8, Stop> {
        self.fill()?;
        Ok(self.buffer[self.at])
    }

    fn byte(&mut self) -> Result<u8, Stop> {
        let byte = self.peek()?;
        self.at += 1;
        Ok(byte)
    }

    fn expect(&mut self, want: &[u8]) -> Result<(), Stop> {
        for &want in want {
            if self.byte()? != want {
                return Err(Stop::Syntax);
            }
        }
        Ok(())
    }

    /// Whether the line ends with this byte, or with it and the next one.
    fn ends_line(&mut self, byte: u8) -> Result<bool, Stop> {
        match byte {
            b'\n' => Ok(true),
            b'\r' => self.expect(b"\n").map(|()| true),
            _ => Ok(false),
        }
    }

    fn digit(&mut self) -> Result<u16, Stop> {
        let byte = self.byte()?;
        if byte.is_ascii_digit() {
            Ok(u16::from(byte - b'0'))
        } else {
            Err(Stop::Syntax)
        }
    }

    /// The first line and the header.
    fn head(&mut self) -> Result<Head, Stop> {
        let mut first = self.byte()?;
        while matches!(first, b'\r' | b'\n') {
            first = self.byte()?;
        }
        self.expect(match first {
            b'H' => b"TTP/",
            b'R' => b"TSP/",
            b'I' => b"CE/",
            _ => return Err(Stop::Syntax),
        })?;
        let major = self.digit()?;
        self.expect(b".")?;
        if !matches!((major, self.digit()?), (0, 9) | (1, 0 | 1) | (2, 0)) {
            return Err(Stop::Syntax);
        }
        self.expect(b" ")?;
        let status = 100 * self.digit()? + 10 * self.digit()? + self.digit()?;
        let mut reason = Vec::new();
        let mut byte = self.byte()?;
        if byte == b' ' {
            byte = self.byte()?;
        } else if !matches!(byte, b'\r' | b'\n') {
            return Err(Stop::Syntax);
        }
        while !self.ends_line(byte)? {
            reason.push(byte);
            if reason.len() > MAX_LINE {
                return Err(Stop::Syntax);
            }
            byte = self.byte()?;
        }
        // A line that goes on where there is none yet
        while matches!(self.peek()?, b' ' | b'\t') {
            while !self.ends_line_next()? {}
        }
        Ok(Head {
            status,
            reason: String::from_utf8_lossy(&reason).into_owned(),
            fields: self.fields()?,
        })
    }

    fn ends_line_next(&mut self) -> Result<bool, Stop> {
        let byte = self.byte()?;
        self.ends_line(byte)
    }

    /// The lines of a header or a trailer with the empty one behind them.
    fn fields(&mut self) -> Result<Vec<(String, Vec<u8>)>, Stop> {
        let mut fields = Vec::new();
        loop {
            let mut byte = self.byte()?;
            if self.ends_line(byte)? {
                return Ok(fields);
            }
            let mut name = String::new();
            while byte != b':' {
                if !is_token(byte) || name.len() == MAX_LINE {
                    return Err(Stop::Syntax);
                }
                name.push(char::from(byte.to_ascii_lowercase()));
                byte = self.byte()?;
            }
            let mut value = Vec::new();
            loop {
                let mut byte = self.byte()?;
                if self.ends_line(byte)? {
                    if !matches!(self.peek()?, b' ' | b'\t') {
                        break;
                    }
                    byte = self.byte()?;
                }
                if byte == 0 {
                    return Err(Stop::Syntax);
                }
                if !value.is_empty() || !matches!(byte, b' ' | b'\t') {
                    value.push(byte);
                }
                if name.len() + value.len() > MAX_LINE {
                    return Err(Stop::Syntax);
                }
            }
            if name.is_empty() || fields.len() == MAX_HEADERS {
                return Err(Stop::Syntax);
            }
            let end = value.trim_ascii_end().len();
            value.truncate(end);
            fields.push((name, value));
        }
    }

    /// `size` bytes of a body.
    fn data(
        &mut self,
        mut size: u64,
        sink: &mut dyn FnMut(&[u8]) -> Result<(), Stop>,
    ) -> Result<(), Stop> {
        while size > 0 {
            if let Err(stop) = self.fill() {
                return Err(match stop {
                    // How much is missing
                    Stop::End => Stop::Lost(io::Error::other(Missing(size))),
                    stop => stop,
                });
            }
            let now = (self.end - self.at).min(usize::try_from(size).unwrap_or(usize::MAX));
            let data = &self.buffer[self.at..self.at + now];
            self.at += now;
            size -= now as u64;
            sink(data)?;
        }
        Ok(())
    }

    fn chunk_size(&mut self) -> Result<u64, Stop> {
        let mut size = None;
        let mut byte = self.byte()?;
        while let Some(digit) = char::from(byte).to_digit(16) {
            let before: u64 = size.unwrap_or(0);
            let larger = before
                .checked_mul(16)
                .map(|larger| larger + u64::from(digit));
            size = Some(larger.ok_or(Stop::Syntax)?);
            byte = self.byte()?;
        }
        let size = size.ok_or(Stop::Syntax)?;
        while matches!(byte, b' ' | b'\t') {
            byte = self.byte()?;
        }
        // Extensions: `;name`, `;name=value` and `;name="value"`. The name may
        // be missing before `;` and `=`, and the value altogether.
        while byte == b';' {
            byte = self.byte()?;
            if byte == b'\r' {
                return Err(Stop::Syntax);
            }
            byte = self.token(byte)?;
            if byte == b'=' {
                byte = self.byte()?;
                byte = self.token(byte)?;
                if byte == b'"' {
                    self.quoted()?;
                    byte = self.byte()?;
                }
            }
        }
        if byte != b'\r' {
            return Err(Stop::Syntax);
        }
        self.expect(b"\n")?;
        Ok(size)
    }

    /// Skips the token that starts with `byte`, if one does, and returns what
    /// stands behind it.
    fn token(&mut self, mut byte: u8) -> Result<u8, Stop> {
        while is_token(byte) {
            byte = self.byte()?;
        }
        Ok(byte)
    }

    /// Skips what is left of a text in quotes.
    fn quoted(&mut self) -> Result<(), Stop> {
        let is_text = |byte: u8| byte == b'\t' || byte >= b' ' && byte != 0x7f;
        loop {
            match self.byte()? {
                b'"' => return Ok(()),
                b'\\' => {
                    if !is_text(self.byte()?) {
                        return Err(Stop::Syntax);
                    }
                }
                byte if !is_text(byte) => return Err(Stop::Syntax),
                _ => {}
            }
        }
    }

    fn body(
        &mut self,
        framing: Framing,
        sink: &mut dyn FnMut(&[u8]) -> Result<(), Stop>,
    ) -> Result<(), Stop> {
        match framing {
            Framing::Nothing => Ok(()),
            Framing::Length(size) => self.data(size, sink),
            Framing::ToTheEnd => loop {
                match self.fill() {
                    Err(Stop::End) => return Ok(()),
                    filled => filled?,
                }
                let data = &self.buffer[self.at..self.end];
                self.at = self.end;
                sink(data)?;
            },
            Framing::Chunked => loop {
                let size = self.chunk_size()?;
                if size == 0 {
                    return self.fields().map(drop);
                }
                self.data(size, sink)?;
                if !self.ends_line_next()? {
                    return Err(Stop::Syntax);
                }
            },
        }
    }

    /// The parser of the reference has seen all that came with the head
    /// before the client gets to see the answer: what is wrong there spoils
    /// the answer. The start of another one is not.
    fn check_rest(&mut self) -> Result<(), Stop> {
        self.is_open = false;
        loop {
            let rest = &self.buffer[self.at..self.end];
            if rest.iter().all(|byte| matches!(byte, b'\r' | b'\n')) {
                return Ok(());
            }
            self.skip_message()?;
        }
    }

    /// The same in the middle of a message.
    fn check_body(&mut self, framing: Framing) -> Result<(), Stop> {
        self.is_open = false;
        match self.body(framing, &mut |_| Ok(())) {
            Err(Stop::Syntax) => Err(Stop::Syntax),
            Err(_) => Ok(()),
            Ok(()) => self.check_rest(),
        }
    }

    fn skip_message(&mut self) -> Result<(), Stop> {
        let read = (self.head()).and_then(|head| self.body(head.framing()?, &mut |_| Ok(())));
        match read {
            Err(Stop::Syntax) => Err(Stop::Syntax),
            _ => Ok(()),
        }
    }
}

/// So many bytes of a body have not come.
#[derive(Debug)]
struct Missing(u64);

impl std::fmt::Display for Missing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} bytes are missing", self.0)
    }
}

impl std::error::Error for Missing {}

/// `ContentEncodingError`
fn cannot_decode(encoding: &str) -> Error {
    Error::Network(format!(
        "400, message:\n  Can not decode content-encoding: {encoding}"
    ))
}

impl From<Corrupt> for Stop {
    fn from(_: Corrupt) -> Self {
        // `receive` names the encoding.
        Self::Lost(io::Error::other(Corrupt))
    }
}

/// `ClientPayloadError`, with what the reference has been missing.
fn incomplete(kind: &str, text: &str) -> Error {
    let cause = format!("<{kind}: 400, message={}>", quoted(text));
    Error::Network(format!("Response payload is not completed: {cause}"))
}

/// Sends the request and reads the answer.
fn exchange(
    stream: &mut (impl Read + Write),
    url: &Url,
    request: &str,
    redirects: bool,
    sink: &mut Sink,
) -> Result<Option<String>, Error> {
    let gone = |e: io::Error| match e.kind() {
        // `TimeoutError` has no text.
        ErrorKind::TimedOut => Error::Network(String::new()),
        _ => Error::Gone(e.to_string()),
    };
    stream.write_all(request.as_bytes()).map_err(gone)?;
    stream.flush().map_err(gone)?;

    let status = |status, reason: &str| Error::Status {
        status,
        reason: reason.to_owned(),
        url: url.to_string(),
    };
    let mut source = Source::new(stream);
    let before = |stop| match stop {
        Stop::Syntax => status(400, "Bad Request"),
        Stop::End => Error::Gone("Server disconnected".into()),
        Stop::Lost(e) => gone(e),
        Stop::Failed(error) => error,
    };
    let (head, framing) = loop {
        let head = source.head().map_err(before)?;
        let framing = head.framing().map_err(before)?;
        if !head.is_hint() {
            break (head, framing);
        }
        let skipped = source.body(framing, &mut |_| Ok(()));
        skipped.map_err(before)?;
    };
    let pieces = source.pieces;

    if head.status == 101 {
        // From here on it is no HTTP any more.
        return sink(&[], Some(0)).map(|()| None);
    }
    let encoding = head.all("content-encoding").next_back().unwrap_or(b"");
    let encoding = encoding.to_ascii_lowercase();
    if framing != Framing::Nothing && matches!(&encoding[..], b"br" | b"zstd") {
        return Err(status(400, "Can not decode content-encoding"));
    }
    if redirects && matches!(head.status, 301..=303 | 307 | 308) {
        let first = |name| head.all(name).next().filter(|value| !value.is_empty());
        if let Some(location) = first("location").or_else(|| first("uri")) {
            source.check_body(framing).map_err(before)?;
            // Bytes that are no UTF-8 get lost in the reference, too.
            let valid = location.utf8_chunks().map(|chunk| chunk.valid());
            return Ok(Some(valid.collect()));
        }
    }
    if head.status >= 400 {
        source.check_body(framing).map_err(before)?;
        return Err(status(head.status, &head.reason));
    }

    let announced = match framing {
        Framing::Nothing => Some(0),
        Framing::Length(length) => Some(length),
        _ => None,
    };
    sink(&[], announced)?;
    let (name, mut unpacker) = match &encoding[..] {
        b"gzip" => ("gzip", Some(Unpacker::new(true))),
        b"deflate" => ("deflate", Some(Unpacker::new(false))),
        _ => ("", None),
    };
    let read = source.body(framing, &mut |data| match &mut unpacker {
        Some(unpacker) => unpacker.push(data, &mut |made| Ok(sink(made, None)?)),
        None => Ok(sink(data, None)?),
    });
    let read = read.and_then(|()| match &unpacker {
        Some(unpacker) if !unpacker.may_end() => match framing {
            // The reference has the error only if nothing came later than the
            // head. Else it waits for the end of its timeout.
            Framing::Length(_) | Framing::Chunked if source.pieces == pieces => Err(Stop::Syntax),
            _ => Err(incomplete("ContentEncodingError", name).into()),
        },
        _ if framing != Framing::ToTheEnd && source.pieces == pieces => source.check_rest(),
        _ => Ok(()),
    });
    read.map(|()| None).map_err(|stop| match stop {
        Stop::Syntax if source.pieces == pieces => status(400, "Bad Request"),
        Stop::Syntax | Stop::End => incomplete(
            "TransferEncodingError",
            "Not enough data to satisfy transfer length header.",
        ),
        Stop::Lost(e) if e.kind() == ErrorKind::TimedOut => Error::Network(String::new()),
        Stop::Lost(e) => match (e.get_ref().and_then(|e| e.downcast_ref()), framing) {
            (Some(Missing(missing)), Framing::Length(all)) => incomplete(
                "ContentLengthError",
                &format!(
                    "Not enough data to satisfy content length header (received {} of {all} bytes).",
                    all - missing
                ),
            ),
            (Some(Missing(_)), _) => incomplete(
                "TransferEncodingError",
                "Not enough data to satisfy transfer length header.",
            ),
            _ if e.get_ref().is_some_and(|e| e.is::<Corrupt>()) => cannot_decode(name),
            _ => Error::Network(format!("Response payload is not completed: {e}")),
        },
        Stop::Failed(error) => error,
    })
}
