// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Images against the reference: every file of the goldens of
//! `kernels-aot/golden/image.sh` must give the same pixels or the same error.
//! The image processor of Muse Glimmer has its own (`muse_image.py`).

use std::path::PathBuf;

use serde_json::{json, Value as Json};
use sha2::{Digest, Sha256};
use vllm_media::image::{decode, Image, ImageError};
use vllm_media::processor::Processor;

const RUN: &str = "p5-image";
const MUSE: &str = "p8-image";

fn golden(run: &str, file: &str) -> PathBuf {
    let base = std::env::var("RUSTPORT_GOLDEN_DIR")
        .expect("RUSTPORT_GOLDEN_DIR (run through scripts/cargo-in-reference.sh)");
    PathBuf::from(base).join(run).join("out").join(file)
}

fn read(run: &str, file: &str) -> Vec<u8> {
    let path = golden(run, file);
    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The lines of a file, of which there must be `count`.
fn cases(run: &str, file: &str, count: usize) -> Vec<Json> {
    let lines = String::from_utf8(read(run, file)).unwrap();
    let cases: Vec<Json> = lines
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    // Other cases than the tests' own (`GOLDEN_SEED`) are as many as they are.
    let other = std::env::var_os("RUSTPORT_DAMAGE_GOLDENS").is_some();
    assert!(
        other || cases.len() == count,
        "{file}: {} cases",
        cases.len()
    );
    cases
}

fn sha256(data: &[u8]) -> String {
    let hash = Sha256::digest(data);
    hash.iter().map(|b| format!("{b:02x}")).collect()
}

struct Part {
    cases: Vec<Json>,
    files: Vec<u8>,
    pixels: Vec<u8>,
}

impl Part {
    fn new(name: &str, count: usize) -> Self {
        Self {
            cases: cases(RUN, &format!("{name}.jsonl"), count),
            files: read(RUN, &format!("{name}.bin")),
            pixels: read(RUN, &format!("{name}.rgb")),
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
    let text = case["text"].as_str().unwrap();
    let unexpected = case["error"] != "ValueError";
    if got.message == text && got.unexpected == unexpected {
        return Ok(());
    }
    Err(format!("{got:?} instead of {} {text}", case["error"]))
}

const FORMATS: [&str; 6] = ["png-", "gif-", "bmp-", "jpeg-", "webp-", "real-"];

#[test]
fn files_have_the_pixels_of_the_reference() {
    let part = Part::new("files", 1300);
    for format in FORMATS {
        part.check(format, same_pixels);
    }
    part.check("none-", same_pixels);
}

#[test]
fn broken_files_are_read_or_refused_as_in_the_reference() {
    let part = Part::new("broken", 14561);
    for format in FORMATS {
        part.check(format, same_pixels);
    }
}

#[test]
fn photos_turn_if_the_reference_turns_them() {
    Part::new("exif", 14388).check("exif-", same_pixels);
}

#[test]
fn jpeg_files_with_gaps_have_the_pixels_of_the_reference() {
    let part = Part::new("jpeg", 9332);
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
fn files_at_the_limits() {
    Part::new("edges", 2351).check("", same_pixels);
}

/// Pillow writes the tags back before it turns a photo, and moves the offsets
/// of the strips by the size of the rest. For every file one offset is the
/// largest that still fits, so the size must be right to the byte.
#[test]
fn a_photo_only_turns_if_its_strips_can_move() {
    Part::new("strips", 20069).check("strips-", same_pixels);
}

fn processor(limits: &Json) -> Processor {
    let config = json!({
        "image_processor_type": "Qwen2VLImageProcessorFast",
        "patch_size": 16,
        "temporal_patch_size": 2,
        "merge_size": 2,
        "size": {"shortest_edge": 65536, "longest_edge": 16777216},
    });
    let processor = Processor::from_config(&config).unwrap();
    processor.with_options(limits).unwrap()
}

/// What the image processor of the checkpoint makes of files, with its own
/// limits and with those of the launcher.
#[test]
fn files_have_the_patches_of_the_reference() {
    let part = Part::new("sizes", 42);
    let launcher = json!({"size": {"shortest_edge": 65536, "longest_edge": 1048576}});
    part.check("", |part, case| {
        let image = decode(part.file(case)).unwrap();
        for (name, options) in [("own", &json!({})), ("launcher", &launcher)] {
            let want = &case[name];
            match (processor(options).run(&image), want.get("error")) {
                (Err(got), Some(_)) if want["text"] == got.to_string() => {}
                (Err(got), _) => return Err(format!("{name}: {got}")),
                (Ok(got), _) => {
                    if want["grid"] != json!(got.grid) {
                        return Err(format!("{name}: {:?} instead of {want}", got.grid));
                    }
                    if want["sha256"] != sha256(&got.pixels) {
                        return Err(format!("{name}: other pixels"));
                    }
                }
            }
        }
        Ok(())
    });
}

/// The picture `pattern` in `image.py` draws.
fn pattern(width: usize, height: usize) -> Image {
    let mut rgb = Vec::with_capacity(3 * width * height);
    for y in 0..height as u64 {
        for x in 0..width as u64 {
            for c in 0..3 {
                let noise = (x * 7919 + y * 104_729 + c * 1_299_709) * 2_654_435_761;
                let noise = (noise & 0xffff_ffff) >> 27;
                let edges = (x / 9 + y / 7) % 2 * 90;
                rgb.push((((x * (3 + c)) >> 1) + ((y * 5) >> 2) + edges + noise) as u8);
            }
        }
    }
    Image { width, height, rgb }
}

#[test]
fn every_size_is_resized_as_in_the_reference() {
    each_on_all_cores(&cases(RUN, "resize.jsonl", 20000), |case| {
        let [width, height] = [0, 1].map(|i| case["size"][i].as_u64().unwrap() as usize);
        let options = json!({"min_pixels": case["limits"][0], "max_pixels": case["limits"][1]});
        let processor = processor(&options);
        match processor.size(height, width) {
            Ok((h, w)) => assert_eq!(json!([h, w]), case["made"], "{case}"),
            Err(error) => assert_eq!(error.to_string(), case["text"], "{case}"),
        }
        if let Some(sha) = case.get("sha256") {
            let made = processor.run(&pattern(width, height)).unwrap();
            assert_eq!(*sha, sha256(&made.pixels), "{case}");
        }
    });
}

fn each_on_all_cores(cases: &[Json], check: impl Fn(&Json) + Copy + Send) {
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    std::thread::scope(|scope| {
        for part in 0..threads {
            let cases = cases.iter().skip(part).step_by(threads);
            scope.spawn(move || cases.for_each(check));
        }
    });
}

fn muse_processor(tokens: &Json) -> Processor {
    let config = json!({"image_processor": {
        "image_processor_type": "MuseGlimmerImageProcessor",
        "max_image_tokens": 4096,
        "merge_size": 2,
        "patch_size": 14,
        "resample": 1,
        "temporal_patch_size": 2,
    }});
    let processor = Processor::from_config(&config).unwrap();
    (processor.with_options(&json!({"max_image_tokens": tokens}))).unwrap()
}

#[test]
fn muse_resizes_every_size_as_the_reference() {
    each_on_all_cores(&cases(MUSE, "resize.jsonl", 20000), |case| {
        let [width, height] = [0, 1].map(|i| case["size"][i].as_u64().unwrap() as usize);
        let processor = muse_processor(&case["tokens"]);
        let (h, w) = processor.size(height, width).unwrap();
        assert_eq!(json!([h, w]), case["made"], "{case}");
        if let Some(sha) = case.get("sha256") {
            let made = processor.run(&pattern(width, height)).unwrap();
            assert_eq!(*sha, sha256(&made.pixels), "{case}");
        }
    });
}

#[test]
fn the_golden_files_are_whole() {
    let part = Part::new("files", 1300);
    for case in part.cases.iter().filter(|case| case.get("size").is_some()) {
        let [width, height] = [0, 1].map(|i| case["size"][i].as_u64().unwrap() as usize);
        let at = case["at"].as_u64().unwrap() as usize;
        let hash = sha256(&part.pixels[at..at + 3 * width * height]);
        assert_eq!(case["sha256"], hash, "{}", case["name"]);
    }
}
