// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Images, URLs and answers of web servers that nobody has recorded (see
//! `vllm-text/tests/common/damage.rs`). That files are read as Pillow reads
//! them, also broken ones, is what `image.rs` and `load.rs` check.

#[path = "../../vllm-text/tests/common/damage.rs"]
mod damage;

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::thread;
use std::time::Duration;

use damage::Random;
use serde_json::{json, Value as Json};
use vllm_media::load::{Budget, Loader, Settings};
use vllm_media::processor::Processor;

fn golden(file: &str) -> Vec<u8> {
    let dir = std::env::var_os("RUSTPORT_GOLDEN_DIR").expect("RUSTPORT_GOLDEN_DIR is not set");
    let path = PathBuf::from(dir).join("p5-image/out").join(file);
    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn cases(file: &str) -> Vec<Json> {
    let text = String::from_utf8(golden(file)).unwrap();
    text.lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

/// Small files of every format, whole ones and broken ones.
static FILES: LazyLock<Vec<Vec<u8>>> = LazyLock::new(|| {
    let mut files = Vec::new();
    for (part, step) in [
        ("files", 1),
        ("edges", 3),
        ("broken", 9),
        ("exif", 23),
        ("jpeg", 11),
    ] {
        let data = golden(&format!("{part}.bin"));
        for case in cases(&format!("{part}.jsonl")).iter().step_by(step) {
            let [at, len] = [0, 1].map(|i| case["file"][i].as_u64().unwrap() as usize);
            if (1..60_000).contains(&len) {
                files.push(data[at..at + len].to_vec());
            }
        }
    }
    files
});

fn crc32(data: &[u8]) -> u32 {
    !data.iter().fold(!0, |crc, &byte| {
        (0..8).fold(crc ^ u32::from(byte), |crc, _| {
            (crc >> 1) ^ (0xedb8_8320 * (crc & 1))
        })
    })
}

/// Makes the checksums of a PNG file right again: with a wrong one the reader
/// does not get to what is behind it.
fn with_checksums(mut data: Vec<u8>) -> Vec<u8> {
    let mut at = 8;
    while let Some(length) = data.get(at..at + 4) {
        let length = u32::from_be_bytes(length.try_into().unwrap()) as usize;
        let Some(end) = at
            .checked_add(8 + length)
            .filter(|end| end + 4 <= data.len())
        else {
            break;
        };
        let sum = crc32(&data[at + 4..end]);
        data[end..end + 4].copy_from_slice(&sum.to_be_bytes());
        at = end + 4;
    }
    data
}

struct File(Vec<u8>);

impl std::fmt::Debug for File {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let hex: String = self.0.iter().map(|byte| format!("{byte:02x}")).collect();
        write!(f, "{} bytes {hex}", self.0.len())
    }
}

fn file(random: &mut Random) -> File {
    let data = random.pick(&FILES).clone();
    let data = damage::bytes(random, &data, &FILES);
    let is_png = data.starts_with(b"\x89PNG\r\n\x1a\n");
    File(if is_png && random.percent(80) {
        with_checksums(data)
    } else {
        data
    })
}

fn loader(env: &'static [(&str, &str)]) -> Loader {
    let env = |name: &str| {
        let found = env.iter().find(|(own, _)| *own == name);
        found.map(|(_, value)| (*value).to_owned())
    };
    Loader::new(Settings::from_env(env).unwrap(), Vec::new())
}

fn processors() -> [Processor; 2] {
    let qwen4 = json!({
        "image_processor_type": "Qwen2VLImageProcessorFast",
        "patch_size": 16,
        "temporal_patch_size": 2,
        "merge_size": 2,
        "size": {"shortest_edge": 65536, "longest_edge": 1_048_576},
    });
    let muse = json!({"image_processor": {
        "image_processor_type": "MuseGlimmerImageProcessor",
        "max_image_tokens": 1024,
        "merge_size": 2,
        "patch_size": 14,
        "resample": 1,
        "temporal_patch_size": 2,
    }});
    [qwen4, muse].map(|config| Processor::from_config(&config).unwrap())
}

/// A file is refused, or has as many pixels as it says, which can be made
/// into patches.
#[test]
fn files() {
    let loader = loader(&[("VLLM_MAX_IMAGE_PIXELS", "4000000")]);
    let processors = processors();
    damage::run("files", 20_000, file, |File(data)| {
        let image = match loader.decode(data, &Budget::default()) {
            Ok(image) => image,
            Err(_) => return Ok("refused"),
        };
        let size = image.width * image.height;
        if size == 0 || image.rgb.len() != 3 * size {
            return Err(format!("{image:?} with {} bytes", image.rgb.len()));
        }
        // That takes longer than reading it.
        if data.len() % 8 != 0 {
            return Ok("read");
        }
        for processor in &processors {
            let Ok(patches) = processor.run(&image) else {
                continue;
            };
            if patches.pixels.is_empty() || processor.tokens(&patches) == 0 {
                return Err(format!("{:?} out of {image:?}", patches.grid));
            }
        }
        Ok("read and cut")
    });
}

const PIECES: [&str; 47] = [
    "http://",
    "https://",
    "data:",
    "file://",
    "data:image/png;base64,",
    ";base64,",
    ",",
    "//",
    "/",
    "\\",
    "@",
    ":",
    ":0",
    ":65536",
    ":-1",
    "?",
    "#",
    "%",
    "%2",
    "%00",
    "%0d%0a",
    "%ff",
    "%C3%A4",
    "[",
    "]",
    "[::1]",
    "[::1%25eth0]",
    "127.0.0.1",
    "0x7f.1",
    "localhost",
    "..",
    "/../",
    ".",
    "xn--",
    "xn--a-ecp.ru",
    "user:pass@",
    "\u{e4}",
    "\u{ff0e}",
    "\u{3002}",
    " ",
    "\t",
    "\r\n",
    "\u{0}",
    "+",
    "&",
    "=",
    "==",
];

/// A URL is refused, or asks one host for one thing: nothing in it ends the
/// line or adds another.
#[test]
fn urls() {
    let urls: Vec<String> = (cases("urls.jsonl").iter())
        .map(|case| {
            case["url"]
                .as_str()
                .unwrap()
                .replace("{base}", "127.0.0.1:45678")
        })
        .collect();
    let loader = loader(&[]);
    damage::run(
        "urls",
        40_000,
        |random| {
            let url = random.pick(&urls).clone();
            damage::text(random, &url, &PIECES)
        },
        |url| {
            if Loader::is_inline(url) {
                return Ok(match loader.read(url, &Budget::default()) {
                    Ok(_) => "inline",
                    Err(_) => "inline, refused",
                });
            }
            let Ok((host, port, request)) = loader.first_request(url) else {
                return Ok("refused");
            };
            let Some(head) = request.strip_suffix("\r\n\r\n") else {
                return Err("the head does not end".into());
            };
            let lines: Vec<&str> = head.split("\r\n").collect();
            let first: Vec<&str> = lines[0].split(' ').collect();
            if !matches!(first[..], ["GET", target, "HTTP/1.1"] if target.starts_with('/')) {
                return Err(format!("asks {:?}", lines[0]));
            }
            let names: Vec<&str> = lines[1..]
                .iter()
                .filter_map(|l| l.split(": ").next())
                .collect();
            let want = ["Host", "User-Agent", "Accept", "Accept-Encoding"];
            let others = names.iter().filter(|name| !want.contains(name));
            if others.clone().any(|name| *name != "Authorization") || others.count() > 1 {
                return Err(format!("sends {names:?}"));
            }
            if head
                .replace("\r\n", "")
                .contains(|c: char| c.is_ascii_control())
            {
                return Err("control characters in the head".into());
            }
            if host.is_empty() {
                return Err("asks no host".into());
            }
            // Nobody listens on port 0, as in the reference.
            Ok(if port == 0 { "asks port 0" } else { "asks" })
        },
    );
}

/// A web server that sends the answers it was given, by number.
struct Site {
    port: u16,
    answers: Mutex<HashMap<u64, Vec<Vec<u8>>>>,
    next: AtomicU64,
}

impl Site {
    fn start() -> Arc<Self> {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let site = Arc::new(Self {
            port: listener.local_addr().unwrap().port(),
            answers: Mutex::default(),
            next: AtomicU64::new(0),
        });
        let own = site.clone();
        thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let site = own.clone();
                thread::spawn(move || site.answer(stream));
            }
        });
        site
    }

    fn answer(&self, mut stream: TcpStream) -> Option<()> {
        stream.set_read_timeout(Some(Duration::from_secs(2))).ok()?;
        let (mut head, mut byte) = (Vec::new(), [0]);
        while !head.ends_with(b"\r\n\r\n") {
            stream.read_exact(&mut byte).ok()?;
            head.push(byte[0]);
        }
        let head = String::from_utf8_lossy(&head);
        let number = head.split(['/', ' ']).find_map(|part| part.parse().ok())?;
        let pieces = self.answers.lock().unwrap().get(&number).cloned()?;
        for piece in pieces {
            stream.write_all(&piece).ok()?;
            stream.flush().ok()?;
            thread::yield_now();
        }
        Some(())
    }
}

/// Whether an answer leads to another place than the site of the test. The
/// test asks nobody else.
fn leads_away(answer: &[u8], site: &Site) -> bool {
    let text = String::from_utf8_lossy(answer).to_lowercase();
    let own = format!("http://127.0.0.1:{}/", site.port);
    text.match_indices("location").any(|(at, name)| {
        let rest = text[at + name.len()..].trim_start_matches([':', ' ', '\t']);
        let inside = rest.starts_with('/') && !rest.starts_with("//") && !rest.starts_with("/\\");
        !inside && !rest.starts_with(&own)
    })
}

/// Whatever a server sends, it is an image or an error, and soon.
#[test]
fn answers_of_servers() {
    let site = Site::start();
    let own = format!("127.0.0.1:{}", site.port);
    let answers: Vec<Vec<u8>> = (cases("fetch.jsonl").iter())
        .flat_map(|case| case["answers"].as_array().unwrap().clone())
        .map(|answer| {
            let pieces = answer.as_array().unwrap().iter().filter_map(Json::as_str);
            let text = pieces.collect::<String>().replace("{base}", &own);
            text.chars().map(|c| c as u8).collect()
        })
        .filter(|answer: &Vec<u8>| answer.len() < 60_000)
        .collect();
    let loader = loader(&[
        ("VLLM_IMAGE_FETCH_TIMEOUT", "2"),
        ("VLLM_MEDIA_FETCH_MAX_RETRIES", "1"),
        ("VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB", "4"),
        ("VLLM_MAX_IMAGE_PIXELS", "4000000"),
    ]);
    damage::run(
        "answers of servers",
        4000,
        |random| {
            let answer = random.pick(&answers).clone();
            let mut answer = damage::bytes(random, &answer, &answers);
            let mut pieces = Vec::new();
            while random.percent(50) && !answer.is_empty() {
                let rest = answer.split_off(random.below(answer.len()));
                pieces.push(std::mem::replace(&mut answer, rest));
            }
            pieces.push(answer);
            pieces.into_iter().map(File).collect::<Vec<_>>()
        },
        |pieces| {
            let pieces: Vec<Vec<u8>> = pieces.iter().map(|File(piece)| piece.clone()).collect();
            if leads_away(&pieces.concat(), &site) {
                return Ok("left out");
            }
            let number = site.next.fetch_add(1, Ordering::Relaxed);
            site.answers.lock().unwrap().insert(number, pieces);
            let budget = Budget::default();
            let data = loader.read(&format!("http://{own}/{number}"), &budget);
            site.answers.lock().unwrap().remove(&number);
            let Ok(data) = data else {
                return Ok("refused");
            };
            if data.len() > 4 << 20 {
                return Err(format!("{} bytes", data.len()));
            }
            Ok(match loader.decode(&data, &budget) {
                Ok(_) => "an image",
                Err(_) => "no image",
            })
        },
    );
}
