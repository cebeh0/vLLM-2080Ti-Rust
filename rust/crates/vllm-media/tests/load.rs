// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Images by URL against the reference (kernels-aot/golden/image_urls.py):
//! the same answers of a server give the same requests, the same pixels and
//! the same errors.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use rustls::{ServerConfig, ServerConnection, StreamOwned};
use serde_json::Value as Json;
use sha2::{Digest, Sha256};
use vllm_media::load::{Budget, Kind, LoadError, Loader, Settings};

fn golden(name: &str) -> PathBuf {
    let dir = std::env::var_os("RUSTPORT_GOLDEN_DIR").expect("RUSTPORT_GOLDEN_DIR is not set");
    PathBuf::from(dir).join("p5-image/out").join(name)
}

fn cases(name: &str) -> Vec<Json> {
    let text = std::fs::read_to_string(golden(name)).expect("the golden run p5-image is missing");
    let cases = text.lines().map(|line| serde_json::from_str(line).unwrap());
    cases.collect()
}

/// The server of the golden run, which sends what a case prescribes.
struct Site {
    /// `{base}` and so on with the addresses they stand for
    names: Vec<(&'static str, String)>,
    answers: HashMap<String, Vec<Vec<Json>>>,
    asked: Mutex<HashMap<String, Vec<String>>>,
}

impl Site {
    fn real(&self, text: &str) -> String {
        let mut text = text.to_owned();
        for (name, address) in &self.names {
            text = text.replace(name, address);
        }
        text
    }

    fn named(&self, text: &str) -> String {
        let mut text = text.to_owned();
        for (name, address) in &self.names {
            text = text.replace(address, name);
        }
        text
    }

    fn start(cases: &[Json]) -> Arc<Self> {
        let listen = || TcpListener::bind("127.0.0.1:0").unwrap();
        let (plain, tls) = (listen(), listen());
        let port = |listener: &TcpListener| listener.local_addr().unwrap().port();
        let answers = cases.iter().map(|case| {
            let answers = serde_json::from_value(case["answers"].clone()).unwrap();
            (case["case"].as_str().unwrap().to_owned(), answers)
        });
        let site = Arc::new(Self {
            names: vec![
                ("{base}", format!("127.0.0.1:{}", port(&plain))),
                ("{other}", format!("localhost:{}", port(&plain))),
                ("{tls}", format!("localhost:{}", port(&tls))),
                ("{tls-ip}", format!("127.0.0.1:{}", port(&tls))),
            ],
            answers: answers.collect(),
            asked: Mutex::default(),
        });
        let chain = CertificateDer::pem_file_iter(golden("tls-cert.pem")).unwrap();
        let key = PrivateKeyDer::from_pem_file(golden("tls-key.pem")).unwrap();
        #[allow(deprecated)]
        let provider = Arc::new(rustls::crypto::ring::default_provider());
        let config = ServerConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_no_client_auth()
            .with_single_cert(chain.map(Result::unwrap).collect(), key)
            .unwrap();
        let config = Arc::new(config);
        let serve = |listener: TcpListener, config: Option<Arc<ServerConfig>>| {
            let site = site.clone();
            thread::spawn(move || {
                for stream in listener.incoming() {
                    let (site, config, stream) = (site.clone(), config.clone(), stream.unwrap());
                    thread::spawn(move || match config {
                        None => site.serve(stream),
                        Some(config) => {
                            // Without a word to somebody who starts no TLS
                            let mut first = [0];
                            if !matches!(stream.peek(&mut first), Ok(1)) || first != [0x16] {
                                let _ = (&stream).read(&mut [0; 4096]);
                                return;
                            }
                            let tls = ServerConnection::new(config).unwrap();
                            let mut stream = StreamOwned::new(tls, stream);
                            site.serve(&mut stream);
                            stream.conn.send_close_notify();
                            let _ = stream.flush();
                        }
                    });
                }
            });
        };
        serve(plain, None);
        serve(tls, Some(config));
        site
    }

    fn serve(&self, mut stream: impl Read + Write) {
        let (mut head, mut byte) = (Vec::new(), [0]);
        while !head.ends_with(b"\r\n\r\n") {
            if !matches!(stream.read(&mut byte), Ok(1)) {
                return;
            }
            head.push(byte[0]);
            if head == [0x16] {
                let _ = stream.write_all(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\n\r\n");
                return;
            }
        }
        let head: String = head.into_iter().map(char::from).collect();
        let case = head.split('/').nth(1).unwrap_or("");
        let case = case.split(' ').next().unwrap();
        let Some(answers) = self.answers.get(case) else {
            return;
        };
        let number = {
            let mut asked = self.asked.lock().unwrap();
            let asked = asked.entry(case.to_owned()).or_default();
            asked.push(self.named(&head));
            asked.len() - 1
        };
        for piece in &answers[number.min(answers.len() - 1)] {
            let bytes = |text: &str| text.chars().map(|c| c as u8).collect::<Vec<u8>>();
            let sent = match piece {
                Json::String(text) if text.contains('{') => {
                    stream.write_all(&bytes(&self.real(text)))
                }
                Json::String(text) => stream.write_all(&bytes(text)),
                Json::Array(repeated) => {
                    let byte = bytes(repeated[0].as_str().unwrap());
                    stream.write_all(&byte.repeat(repeated[1].as_u64().unwrap() as usize))
                }
                pause => {
                    thread::sleep(Duration::from_secs_f64(pause.as_f64().unwrap()));
                    Ok(())
                }
            };
            if sent.and_then(|()| stream.flush()).is_err() {
                return;
            }
        }
    }
}

/// How the reference shows the outcome: the size and the checksum of the
/// pixels, or the kind and the text of the error.
fn outcome(loader: &Loader, url: &str) -> Result<Json, LoadError> {
    let budget = Budget::default();
    let data = loader.read(url, &budget)?;
    let image = loader.decode(&data, &budget)?;
    let sum = Sha256::digest(&image.rgb);
    let sum: String = sum.iter().map(|byte| format!("{byte:02x}")).collect();
    Ok(serde_json::json!([image.width, image.height, sum]))
}

/// The text without what differs from run to run.
fn plain(text: &str) -> String {
    let mut text = text.to_owned();
    if let Some(at) = text.find(" <_io.BytesIO object") {
        text.truncate(at);
    }
    for (start, end) in [
        ("(received at least ", " bytes"),
        ("_MB=1 (", " bytes received"),
    ] {
        if let Some(from) = text.find(start).map(|at| at + start.len()) {
            if let Some(to) = text[from..].find(end) {
                text.replace_range(from..from + to, "N");
            }
        }
    }
    text
}

/// Cases whose text is another one here: details of the system or of the TLS
/// library, and what the reference prints of a head that has been cut.
/// `-in-pieces`: the reference waits for its timeout instead of the error.
const OWN_TEXT: [&str; 7] = [
    "no-server",
    "no-name",
    "tls-on-plain-port",
    "half-a-header",
    "encoded-deflate-cut-in-pieces",
    "encoded-deflate-raw-cut-in-pieces",
    "encoded-deflate-no-sum-in-pieces",
];

/// One packed stream more than may arrive at once. A busy system may hand the
/// loader these 20 KB in two pieces, and then the image comes through, here as
/// in the reference (`encoded-gzip-1025-in-pieces`), without a further
/// request. `unpack.rs` has the test of the limit.
const TOO_MANY_AT_ONCE: [&str; 2] = ["encoded-gzip-1025", "encoded-gzip-1025-to-the-end"];

fn compare(case: &Json, got: &Result<Json, LoadError>, url: &str) -> Result<(), String> {
    let error = match got {
        Ok(image) if *image == case["image"] => return Ok(()),
        Ok(image) => return Err(format!("{image}")),
        Err(error) => error,
    };
    let kind = match case["kind"].as_str() {
        Some("VLLMUnprocessableEntityError") => Kind::Unprocessable,
        Some("NotImplementedError") => Kind::NotImplemented,
        Some("ValueError" | "VLLMValidationError") => Kind::Invalid,
        Some("Exception") => Kind::Internal,
        _ => return Err(format!("{error:?}")),
    };
    let text = match kind {
        Kind::Unprocessable => format!("{error} (parameter=image_url, value={url})"),
        _ => error.to_string(),
    };
    let want = case["text"].as_str().unwrap();
    let is_own = |name: &Json| OWN_TEXT.iter().any(|own| name == own);
    if error.kind == kind && (plain(&text) == plain(want) || is_own(&case["name"])) {
        return Ok(());
    }
    Err(format!("{error:?} instead of {want:?}"))
}

fn loader(case: &Json, site: &Site) -> Loader {
    let env = |name: &str| match name {
        "SSL_CERT_FILE" => Some(golden("tls-root.pem").display().to_string()),
        _ => case["env"][name].as_str().map(str::to_owned),
    };
    let domains = case["domains"].as_array().into_iter().flatten();
    let domains = domains.map(|domain| site.real(domain.as_str().unwrap()));
    Loader::new(Settings::from_env(env).unwrap(), domains.collect())
}

#[test]
fn answers_of_a_server() {
    let mut cases = cases("fetch.jsonl");
    // The reference asks on the same connection again and gets what came late
    // for an answer. Here every request has its own connection.
    cases.retain(|case| case["name"] != "redirect-more-later");
    let site = Site::start(&cases);
    let failures = Mutex::new(Vec::new());
    // So many connections at once overflow the queue of the listener, and one
    // that was dropped is tried again after a second. That is all the time some
    // cases have, so these go first.
    let (short, others): (Vec<&Json>, Vec<&Json>) =
        (cases.iter()).partition(|case| !case["env"]["VLLM_IMAGE_FETCH_TIMEOUT"].is_null());
    assert!((1..100).contains(&short.len()), "{}", short.len());
    let in_pieces = cases
        .iter()
        .find(|case| case["name"] == "encoded-gzip-1025-in-pieces")
        .map(|case| &case["image"])
        .unwrap();
    assert!(in_pieces.is_array());
    let run = |cases: &[&Json]| {
        thread::scope(|scope| {
            for &case in cases {
                let (site, failures) = (&site, &failures);
                scope.spawn(move || {
                    let url = case["url"].as_str().unwrap();
                    let got = outcome(&loader(case, site), &site.real(url));
                    let got = got.map_err(|error| LoadError {
                        message: site.named(&error.message),
                        ..error
                    });
                    let asked = site.asked.lock().unwrap();
                    let asked = asked.get(case["case"].as_str().unwrap());
                    let asked = asked.cloned().unwrap_or_default();
                    let mut wrong = compare(case, &got, url);
                    let name = case["name"].as_str().unwrap();
                    let mut want = case["asked"].as_array().unwrap().clone();
                    if TOO_MANY_AT_ONCE.contains(&name) && got.as_ref().ok() == Some(in_pieces) {
                        wrong = Ok(());
                        want.truncate(asked.len().max(1));
                    }
                    // This loader keeps no cookies.
                    let want = Json::from(want).to_string();
                    let want = want.replace("Cookie: a=b\\r\\n", "");
                    let asked = Json::from(asked).to_string();
                    if wrong.is_ok() && asked != want {
                        wrong = Err(format!("asked {asked} instead of {want}"));
                    }
                    if let Err(wrong) = wrong {
                        failures.lock().unwrap().push(format!("{name}: {wrong}"));
                    }
                });
            }
        });
    };
    run(&short);
    run(&others);
    check(failures.into_inner().unwrap(), cases.len());
}

fn check(failures: Vec<String>, cases: usize) {
    let count = failures.len();
    let shown = &failures[..count.min(40)];
    assert!(
        failures.is_empty(),
        "{count} of {cases} cases:\n{}",
        shown.join("\n")
    );
}

/// How a URL may be written: whom the reference asks for what.
#[test]
fn urls() {
    let cases = cases("urls.jsonl");
    let loader = Loader::new(Settings::from_env(|_| None).unwrap(), Vec::new());
    let real = |text: &str| {
        let text = text.replace("{base}", "127.0.0.1:45678");
        let text = text.replace("{other}", "localhost:45678");
        text.replace("{port}", "45678")
    };
    let (mut failures, mut beyond_ascii) = (Vec::new(), 0);
    for case in &cases {
        let case: Json = serde_json::from_str(&real(&case.to_string())).unwrap();
        let url = case["url"].as_str().unwrap();
        let wrong = if Loader::is_inline(url) {
            let got = outcome(&loader, url);
            compare(&case, &got, url)
        } else {
            match loader.first_request(url) {
                // The reference has the tables for such names.
                Err(error) if error.message.contains("its 'xn--' form only") => {
                    beyond_ascii += 1;
                    Ok(())
                }
                Err(error) => compare(&case, &Err(error), url),
                Ok((host, port, request)) => {
                    let connected = serde_json::json!([[host, port.to_string()]]);
                    let asked = &case["asked"][0];
                    if connected == case["connected"] && (asked.is_null() || *asked == request) {
                        Ok(())
                    } else {
                        Err(format!("{host} {port} {request:?}"))
                    }
                }
            }
        };
        if let Err(wrong) = wrong {
            failures.push(format!("{url:?}: {wrong}\n    {case}"));
        }
    }
    check(failures, cases.len());
    let few = beyond_ascii * 50 < cases.len();
    assert!(few, "{beyond_ascii} names are refused");
}

/// The client asks for one of several dots behind a name, the server hears of
/// none.
#[test]
fn dots_behind_a_name() {
    let loader = Loader::new(Settings::from_env(|_| None).unwrap(), Vec::new());
    for (url, name) in [
        ("http://a.invalid/", "a.invalid"),
        ("http://a.invalid./", "a.invalid."),
        ("http://a.invalid../", "a.invalid."),
        ("http://a.invalid..../", "a.invalid."),
    ] {
        let (host, port, request) = loader.first_request(url).unwrap();
        assert_eq!((&*host, port), (name, 80));
        assert!(request.contains("\r\nHost: a.invalid\r\n"), "{request}");
    }
}
