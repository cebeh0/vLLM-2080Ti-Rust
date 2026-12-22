// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Images against the reference: every file of the goldens of
//! `kernels-aot/golden/image.sh` must give the same pixels or the same error.

use std::path::PathBuf;

use serde_json::Value as Json;
use sha2::{Digest, Sha256};
use vllm_media::image::{decode, ImageError};

const RUN: &str = "p5-image";

fn golden(file: &str) -> PathBuf {
    let base = std::env::var("RUSTPORT_GOLDEN_DIR")
        .expect("RUSTPORT_GOLDEN_DIR (run through scripts/cargo-in-reference.sh)");
    PathBuf::from(base).join(RUN).join("out").join(file)
}

fn read(file: &str) -> Vec<u8> {
    let path = golden(file);
    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

struct Part {
    cases: Vec<Json>,
    files: Vec<u8>,
    pixels: Vec<u8>,
}

impl Part {
    fn new(name: &str, count: usize) -> Self {
        let lines = String::from_utf8(read(&format!("{name}.jsonl"))).unwrap();
        let cases: Vec<Json> = lines
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(cases.len(), count, "{name}");
        Self {
            cases,
            files: read(&format!("{name}.bin")),
            pixels: read(&format!("{name}.rgb")),
        }
    }

    fn file(&self, case: &Json) -> &[u8] {
        let [at, length] = [0, 1].map(|i| case["file"][i].as_u64().unwrap() as usize);
        &self.files[at..at + length]
    }

    /// Checks the cases over all cores and lists the ones that differ.
    fn check(&self, prefix: &str, check: impl Fn(&Self, &Json) -> Result<(), String> + Sync) {
        let cases: Vec<&Json> = self
            .cases
            .iter()
            .filter(|case| case["name"].as_str().unwrap().starts_with(prefix))
            .collect();
        assert!(!cases.is_empty(), "no case {prefix}");
        let threads = std::thread::available_parallelism().map_or(1, usize::from);
        let failed: Vec<String> = std::thread::scope(|scope| {
            let parts: Vec<_> = cases
                .chunks(cases.len().div_ceil(threads))
                .map(|part| {
                    let check = &check;
                    scope.spawn(move || {
                        let failed = part.iter().filter_map(|case| {
                            let error = check(self, case).err()?;
                            Some(format!("{}: {error}", case["name"].as_str().unwrap()))
                        });
                        failed.collect::<Vec<_>>()
                    })
                })
                .collect();
            parts.into_iter().flat_map(|p| p.join().unwrap()).collect()
        });
        assert!(
            failed.is_empty(),
            "{} of {} {prefix} files differ:\n{}",
            failed.len(),
            cases.len(),
            failed[..failed.len().min(60)].join("\n")
        );
    }
}

fn same_pixels(part: &Part, case: &Json) -> Result<(), String> {
    match (decode(part.file(case)), case.get("error")) {
        (Err(got), Some(_)) => same_error(&got, case),
        (Err(got), None) => Err(format!("refused: {got}")),
        (Ok(_), Some(_)) => Err(format!("accepted, but: {}", case["text"])),
        (Ok(got), None) => {
            let size = [0, 1].map(|i| case["size"][i].as_u64().unwrap() as usize);
            if [got.width, got.height] != size {
                return Err(format!("{got:?} instead of {size:?}"));
            }
            let at = case["at"].as_u64().unwrap() as usize;
            let want = &part.pixels[at..at + got.rgb.len()];
            if got.rgb == want {
                return Ok(());
            }
            let wrong = got.rgb.iter().zip(want).filter(|(a, b)| a != b).count();
            let first = got.rgb.iter().zip(want).position(|(a, b)| a != b).unwrap();
            let (x, y) = (first / 3 % got.width, first / 3 / got.width);
            let largest = got.rgb.iter().zip(want).map(|(a, b)| a.abs_diff(*b)).max();
            Err(format!(
                "{wrong} of {} values, first at {x},{y} channel {}: {} instead of {}, at most by {}",
                want.len(),
                first % 3,
                got.rgb[first],
                want[first],
                largest.unwrap()
            ))
        }
    }
}

fn same_error(got: &ImageError, case: &Json) -> Result<(), String> {
    // Python prints where the file is in memory.
    let text = case["text"].as_str().unwrap();
    let text = text.replace(" <_io.BytesIO object>", "");
    let unexpected = case["error"] != "ValueError";
    if got.message == text && got.unexpected == unexpected {
        return Ok(());
    }
    Err(format!("{got:?} instead of {} {text}", case["error"]))
}

const FORMATS: [&str; 6] = ["png-", "gif-", "bmp-", "jpeg-", "webp-", "real-"];

#[test]
fn files_have_the_pixels_of_the_reference() {
    let part = Part::new("files", 1192);
    for format in FORMATS {
        part.check(format, same_pixels);
    }
    part.check("none-", same_pixels);
}

#[test]
fn broken_files_are_read_or_refused_as_in_the_reference() {
    let part = Part::new("broken", 13264);
    for format in FORMATS {
        part.check(format, same_pixels);
    }
}

#[test]
fn photos_turn_if_the_reference_turns_them() {
    Part::new("exif", 8000).check("exif-", same_pixels);
}

#[test]
fn jpeg_files_with_gaps_have_the_pixels_of_the_reference() {
    let part = Part::new("jpeg", 7996);
    // The one kind the port leaves out.
    const REFUSED: &str = "Failed to load image: lossless JPEG is not supported";
    part.check("lossless-", |part, case| {
        assert!(case.get("error").is_none());
        match decode(part.file(case)) {
            Err(error) if error.message == REFUSED && !error.unexpected => Ok(()),
            other => Err(format!("{other:?}")),
        }
    });
    part.check("", |part, case| {
        if case["name"].as_str().unwrap().starts_with("lossless-") {
            return Ok(());
        }
        same_pixels(part, case)
    });
}

#[test]
fn webp_streams_that_no_encoder_makes() {
    Part::new("webp", 17300).check("", same_pixels);
}

#[test]
fn the_golden_files_are_whole() {
    let part = Part::new("files", 1192);
    for case in part.cases.iter().filter(|case| case.get("size").is_some()) {
        let [width, height] = [0, 1].map(|i| case["size"][i].as_u64().unwrap() as usize);
        let at = case["at"].as_u64().unwrap() as usize;
        let hash = Sha256::digest(&part.pixels[at..at + 3 * width * height]);
        let hash: String = hash.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(hash, case["sha256"], "{}", case["name"]);
    }
}
