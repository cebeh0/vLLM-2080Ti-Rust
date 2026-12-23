// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! From the URL of an image to its pixels: `MediaConnector` with the
//! `HTTPConnection` under it. A URL holds the file itself (`data:`) or says
//! where it is (`http:`, `https:`). Files of the server are not read; the
//! reference reads them only with `--allowed-local-media-path`, which the
//! launcher does not set.
//!
//! All of it blocks. [`Loader::read`] may wait for a server for minutes,
//! [`Loader::decode`] needs a processor.

use std::path::PathBuf;
use std::sync::{Mutex, PoisonError};
use std::thread;
use std::time::Duration;

use base64::alphabet::STANDARD;
use base64::engine::{GeneralPurpose, GeneralPurposeConfig};
use base64::Engine as _;

use crate::http::{self, Client, Error};
use crate::image::{self, Image};
use crate::url::{quoted, Parsed, Url};

const MIB: u64 = 1 << 20;

/// `_RETRY_BACKOFF_FACTOR`: for the timeout and for the pause.
const BACKOFF: u32 = 4;

/// `_RESPONSE_READ_CHUNK_SIZE`
const PIECE: usize = 65536;

/// The padding has to be there; bits that nothing needs may be set.
const BASE64: GeneralPurpose = GeneralPurpose::new(
    &STANDARD,
    GeneralPurposeConfig::new().with_decode_allow_trailing_bits(true),
);

pub(crate) fn to_base64(data: &[u8]) -> String {
    BASE64.encode(data)
}

/// The variables of the environment that the reference reads for images. In
/// all limits `None` is what 0 and less mean there: no limit.
#[derive(Clone, Debug)]
pub struct Settings {
    /// `VLLM_IMAGE_FETCH_TIMEOUT`, of the first try
    pub timeout: Option<Duration>,
    /// `VLLM_MEDIA_FETCH_MAX_RETRIES`, the first one included
    pub tries: u32,
    /// `VLLM_MEDIA_URL_ALLOW_REDIRECTS`
    pub redirects: bool,
    /// `VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB`
    pub max_download: Option<u64>,
    /// `VLLM_MAX_MEDIA_REQUEST_DOWNLOAD_SIZE_MB`
    pub max_request_download: Option<u64>,
    /// `VLLM_MAX_IMAGE_PIXELS`
    pub max_pixels: Option<u64>,
    /// `VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES`
    pub max_request_decoded: Option<u64>,
    /// `VLLM_MEDIA_LOADING_THREAD_COUNT`: images that are decoded at a time
    pub threads: usize,
    /// `SSL_CERT_FILE`
    pub certificates: Option<PathBuf>,
}

impl Settings {
    pub fn from_env(env: impl Fn(&str) -> Option<String>) -> Result<Self, String> {
        let number = |name: &str, default: i64| match env(name) {
            Some(text) => text
                .trim()
                .parse::<i64>()
                .map_err(|_| format!("{name} must be an integer, not {}", quoted(&text))),
            None => Ok(default),
        };
        let limit = |name: &str, default: i64| {
            number(name, default).map(|limit| u64::try_from(limit).ok().filter(|&limit| limit > 0))
        };
        let threads = number("VLLM_MEDIA_LOADING_THREAD_COUNT", 8)?;
        let threads = usize::try_from(threads).ok().filter(|&threads| threads > 0);
        let tries = number("VLLM_MEDIA_FETCH_MAX_RETRIES", 3)?;
        Ok(Self {
            timeout: limit("VLLM_IMAGE_FETCH_TIMEOUT", 5)?.map(Duration::from_secs),
            tries: tries.clamp(1, i64::from(u32::MAX)) as u32,
            redirects: number("VLLM_MEDIA_URL_ALLOW_REDIRECTS", 1)? != 0,
            max_download: limit("VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB", 256)?,
            max_request_download: limit("VLLM_MAX_MEDIA_REQUEST_DOWNLOAD_SIZE_MB", 256)?,
            max_pixels: limit("VLLM_MAX_IMAGE_PIXELS", 178_956_970)?,
            max_request_decoded: limit("VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES", 715_827_880)?,
            threads: threads.ok_or("VLLM_MEDIA_LOADING_THREAD_COUNT must be greater than 0")?,
            certificates: env("SSL_CERT_FILE").map(PathBuf::from),
        })
    }
}

/// Whose fault it is that there is no image, as the server tells it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// `ValueError`
    Invalid,
    /// `NotImplementedError`
    NotImplemented,
    /// `VLLMUnprocessableEntityError`: nothing can be fetched from the URL.
    Unprocessable,
    /// Anything else, for the reference an error of the server
    Internal,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadError {
    pub kind: Kind,
    pub message: String,
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for LoadError {}

fn invalid(message: impl Into<String>) -> LoadError {
    LoadError {
        kind: Kind::Invalid,
        message: message.into(),
    }
}

/// `_wrap_media_fetch_error`
impl From<Error> for LoadError {
    fn from(error: Error) -> Self {
        let failed = |why: String| Self {
            kind: Kind::Unprocessable,
            message: format!("Failed to fetch media from URL: {why}"),
        };
        match error {
            Error::Status {
                status: status @ (408 | 429 | 500..),
                reason,
                url,
            } => LoadError {
                kind: Kind::Internal,
                message: format!(
                    "{status}, message={}, url={}",
                    quoted(&reason),
                    quoted(&url)
                ),
            },
            Error::Status { status, .. } => failed(format!("HTTP {status} error")),
            Error::InvalidUrl | Error::Certificate => failed("Invalid URL".into()),
            Error::TooLarge(why) => failed(why),
            Error::NotHttp(message) | Error::Network(message) | Error::Gone(message) => LoadError {
                kind: Kind::Internal,
                message,
            },
        }
    }
}

/// What the images of one request may cost together.
#[derive(Debug, Default)]
pub struct Budget {
    downloaded: Mutex<u64>,
    decoded: Mutex<u64>,
}

/// Adds `size` to `used`. `Err`: that would be this much, more than `limit`.
fn charge(used: &Mutex<u64>, size: u64, limit: Option<u64>) -> Result<(), (u64, u64)> {
    let Some(limit) = limit else {
        return Ok(());
    };
    let mut used = used.lock().unwrap_or_else(PoisonError::into_inner);
    let all = used.saturating_add(size);
    if all > limit {
        return Err((all, limit));
    }
    *used = all;
    Ok(())
}

/// `_validate_http_url`, which reads what `parse_url` has written once more,
/// and the reader of the HTTP client.
fn to_ask(url: &str) -> Result<Url, Error> {
    let parsed = Parsed::new(url).map_err(|_| Error::InvalidUrl)?;
    if !matches!(parsed.scheme.as_deref(), Some("http" | "https")) {
        return Err(Error::InvalidUrl);
    }
    Ok(Url::new(url)?)
}

#[derive(Debug)]
pub struct Loader {
    settings: Settings,
    /// `--allowed-media-domains`; none means all.
    domains: Vec<String>,
    client: Client,
}

impl Loader {
    pub fn new(settings: Settings, domains: Vec<String>) -> Self {
        let client = Client::new(settings.certificates.clone());
        Self {
            settings,
            domains,
            client,
        }
    }

    pub fn settings(&self) -> &Settings {
        &self.settings
    }

    /// Whether the URL holds the file, so that nobody has to wait for it.
    pub fn is_inline(url: &str) -> bool {
        let start = url.get(..5);
        start.is_some_and(|start| start.eq_ignore_ascii_case("data:"))
    }

    /// The file behind a URL.
    pub fn read(&self, url: &str, budget: &Budget) -> Result<Vec<u8>, LoadError> {
        if Self::is_inline(url) {
            return read_data_url(url);
        }
        self.download(&self.remote(url)?, budget)
    }

    /// The URL to download, written anew.
    fn remote(&self, url: &str) -> Result<String, LoadError> {
        let parsed = Parsed::new(url).map_err(invalid)?;
        match parsed.scheme.as_deref() {
            Some(scheme) if scheme.starts_with("http") => {
                self.check_domain(parsed.host.as_deref())?;
                Ok(parsed.url())
            }
            Some("file") => Err(invalid(
                "Cannot load local files without `--allowed-local-media-path`.",
            )),
            _ => Err(invalid("The URL must be either a HTTP, data or file URL.")),
        }
    }

    fn check_domain(&self, host: Option<&str>) -> Result<(), LoadError> {
        let is_allowed = |host: &str| self.domains.iter().any(|domain| domain == host);
        if self.domains.is_empty() || host.is_some_and(is_allowed) {
            return Ok(());
        }
        let domains: Vec<String> = self.domains.iter().map(|domain| quoted(domain)).collect();
        Err(invalid(format!(
            "The URL must be from one of the allowed domains: [{}]. Input URL domain: {}",
            domains.join(", "),
            host.unwrap_or("None")
        )))
    }

    /// `async_get_bytes` with its tries.
    fn download(&self, url: &str, budget: &Budget) -> Result<Vec<u8>, LoadError> {
        let mut attempt = 0;
        let error = loop {
            // The pause is as long as the timeout has grown.
            let factor = BACKOFF.saturating_pow(attempt);
            let timeout = (self.settings.timeout).map(|timeout| timeout.saturating_mul(factor));
            let error = match self.fetch(url, timeout, budget) {
                Ok(data) => return Ok(data),
                Err(error) => error,
            };
            attempt += 1;
            let is_passing = match &error {
                Error::Status { status, .. } => *status >= 500,
                Error::Network(_) | Error::Gone(_) | Error::Certificate => true,
                Error::InvalidUrl | Error::TooLarge(_) | Error::NotHttp(_) => false,
            };
            if !is_passing || attempt >= self.settings.tries {
                break error;
            }
            thread::sleep(Duration::from_secs(factor.into()));
        };
        Err(error.into())
    }

    fn fetch(
        &self,
        url: &str,
        timeout: Option<Duration>,
        budget: &Budget,
    ) -> Result<Vec<u8>, Error> {
        let url = to_ask(url)?;
        let settings = &self.settings;
        let mut data = Vec::new();
        let mut sink = |piece: &[u8], announced: Option<u64>| {
            let check = |received: u64| match settings.max_download {
                Some(limit) if received > limit.saturating_mul(MIB) => {
                    Err(Error::TooLarge(format!(
                        "Remote media download exceeds VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB={limit} \
                         (received at least {received} bytes)"
                    )))
                }
                _ => Ok(()),
            };
            check(announced.unwrap_or(0))?;
            for piece in piece.chunks(PIECE) {
                check((data.len() + piece.len()) as u64)?;
                let limit = settings.max_request_download;
                let bytes = limit.map(|limit| limit.saturating_mul(MIB));
                charge(&budget.downloaded, piece.len() as u64, bytes).map_err(
                    |(received, _)| {
                        Error::TooLarge(format!(
                            "Request media downloads exceed \
                         VLLM_MAX_MEDIA_REQUEST_DOWNLOAD_SIZE_MB={} \
                         ({received} bytes received, including retried attempts).",
                            limit.unwrap_or(0)
                        ))
                    },
                )?;
                data.extend_from_slice(piece);
            }
            Ok(())
        };
        self.client
            .get(url, timeout, settings.redirects, &mut sink)?;
        Ok(data)
    }

    /// The host and the port to which [`Loader::read`] connects first for a
    /// URL that is not inline, and what it sends there.
    pub fn first_request(&self, url: &str) -> Result<(String, u16, String), LoadError> {
        let mut url = to_ask(&self.remote(url)?)?;
        let mut authorization = None;
        http::check(&mut url, &mut authorization)?;
        let request = http::request(&url, authorization.as_deref())?;
        Ok((url.host.clone(), url.port(), request))
    }

    /// `ImageMediaIO.load_bytes`
    pub fn decode(&self, data: &[u8], budget: &Budget) -> Result<Image, LoadError> {
        let settings = &self.settings;
        let check = |width: u32, height: u32| {
            let pixels = u64::from(width) * u64::from(height);
            if let Some(limit) = settings.max_pixels.filter(|&limit| pixels > limit) {
                return Err(format!(
                    "Image dimensions {width}x{height} ({pixels} pixels) exceed the maximum of \
                     {limit} pixels. Set VLLM_MAX_IMAGE_PIXELS to increase this limit."
                ));
            }
            let size = pixels.saturating_mul(4);
            charge(&budget.decoded, size, settings.max_request_decoded).map_err(|(used, limit)| {
                format!(
                    "Request decoded media exceeds VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES={limit} \
                     ({used} bytes)."
                )
            })
        };
        image::decode_within(data, check).map_err(|error| LoadError {
            kind: if error.unexpected {
                Kind::Internal
            } else {
                Kind::Invalid
            },
            message: error.message,
        })
    }
}

/// `_load_data_url`: `data:[<type>][;<name>=<value>]*;base64,<data>`
fn read_data_url(url: &str) -> Result<Vec<u8>, LoadError> {
    let Some((spec, data)) = url[5..].split_once(',') else {
        let start: String = url.chars().take(32).collect();
        let start = quoted(&start);
        return Err(invalid(format!(
            "Invalid data URL {start}: missing ',' separator."
        )));
    };
    if !matches!(spec.rsplit_once(';'), Some((_, "base64"))) {
        return Err(LoadError {
            kind: Kind::NotImplemented,
            message: "Only base64 data URLs are supported for now.".into(),
        });
    }
    BASE64.decode(data).map_err(|_| {
        // Python keeps characters up to U+00FF in one byte.
        let is_wide = data.chars().any(|c| c > '\u{ff}');
        invalid(if is_wide {
            "string argument should contain only ASCII characters"
        } else {
            "Non-base64 digit found"
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_come_from_the_environment() {
        let settings = Settings::from_env(|_| None).unwrap();
        assert_eq!(settings.timeout, Some(Duration::from_secs(5)));
        assert_eq!((settings.tries, settings.threads), (3, 8));
        assert_eq!(settings.max_pixels, Some(178_956_970));
        let with = |name: &'static str, value: &'static str| {
            Settings::from_env(move |asked| (asked == name).then(|| value.to_owned()))
        };
        assert_eq!(
            with("VLLM_IMAGE_FETCH_TIMEOUT", " 0 ").unwrap().timeout,
            None
        );
        assert_eq!(
            with("VLLM_MAX_IMAGE_PIXELS", "-1").unwrap().max_pixels,
            None
        );
        assert_eq!(with("VLLM_MEDIA_FETCH_MAX_RETRIES", "0").unwrap().tries, 1);
        assert_eq!(
            with("VLLM_MAX_IMAGE_PIXELS", "many").unwrap_err(),
            "VLLM_MAX_IMAGE_PIXELS must be an integer, not 'many'"
        );
        assert!(with("VLLM_MEDIA_LOADING_THREAD_COUNT", "0").is_err());
    }

    #[test]
    fn the_images_of_a_request_share_a_budget() {
        let used = Mutex::new(0);
        assert_eq!(charge(&used, 6, Some(10)), Ok(()));
        assert_eq!(charge(&used, 5, Some(10)), Err((11, 10)));
        assert_eq!(charge(&used, 4, Some(10)), Ok(()));
        assert_eq!(charge(&used, 1, None), Ok(()));
    }
}
