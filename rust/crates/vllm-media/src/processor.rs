// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! An image to the patches the vision tower takes: `Qwen2VLImageProcessor` of
//! transformers 5.22.2 (`models/qwen2_vl/image_processing_qwen2_vl.py`,
//! Apache-2.0, Copyright 2024 The Qwen team, Alibaba Group and the HuggingFace
//! Inc. team) with vLLM's options for it (`_get_vision_size` in
//! `vllm/model_executor/models/qwen2_vl.py`), and `MuseGlimmerImageProcessor`
//! of the same package (`models/muse_glimmer/image_processing_muse_glimmer.py`,
//! Apache-2.0, Copyright 2026 the HuggingFace Team).
//!
//! The patches keep the 8-bit values of the pixels; the vision tower
//! normalizes them on the GPU.

use std::sync::Arc;

use serde_json::Value;
use vllm_sys::{Arg, DType, Device, Operator, Tensor};

use crate::image::Image;

/// Red, green and blue.
const CHANNELS: usize = 3;

/// `smart_resize` takes no image that is longer than this many times its
/// width.
const MAX_RATIO: f64 = 200.0;

/// Why an image has no patches.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProcessorError {
    /// The image has a shape the model cannot take.
    Image(String),
    /// libtorch failed.
    Internal(String),
}

impl std::fmt::Display for ProcessorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Image(message) | Self::Internal(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for ProcessorError {}

impl From<vllm_sys::Error> for ProcessorError {
    fn from(error: vllm_sys::Error) -> Self {
        Self::Internal(error.to_string())
    }
}

/// How many pixels an image has after resizing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pixels {
    /// `size["shortest_edge"]`, or `min_pixels`
    pub min: u64,
    /// `size["longest_edge"]`, or `max_pixels`
    pub max: u64,
}

/// The patches of one image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Patches {
    /// `image_grid_thw`: patches in time, down and across.
    pub grid: [usize; 3],
    /// `pixel_values` before the normalization, one patch after the other.
    /// Qwen: the patches of a token after each other, and for each patch its
    /// channels, for each of them two equal frames. Muse Glimmer: the patches
    /// row by row, and for each patch two equal frames of its channels.
    pub pixels: Vec<u8>,
}

/// An image and the tokens of the prompt that stand for it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PromptImage {
    /// Equal for images that are the same file, or that the client names by
    /// the same `uuid` (`MultiModalFeatureSpec.identifier`).
    pub identifier: Arc<str>,
    /// The place of the first of them.
    pub offset: usize,
    /// How many of them stand for an embedding of the image.
    pub tokens: usize,
    /// How many more there are at each end, as [`Placeholder::frame`] says.
    pub frame: usize,
    pub patches: Arc<Patches>,
}

impl PromptImage {
    /// All its tokens.
    pub fn len(&self) -> usize {
        self.tokens + 2 * self.frame
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The place after the last of them.
    pub fn end(&self) -> usize {
        self.offset + self.len()
    }
}

/// How the prompt has an image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placeholder {
    /// The special token that the chat template writes for an image, and that
    /// the prompt then has once for each embedding.
    pub token: &'static str,
    /// The special tokens that come with these: one before them, one after.
    pub frame: Option<[&'static str; 2]>,
}

/// The image processor of a model family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Family {
    /// `Qwen2VLImageProcessor`
    Qwen(Pixels),
    /// `MuseGlimmerImageProcessor`
    Muse {
        /// `max_image_tokens`
        most: usize,
    },
}

/// The image processor of a checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Processor {
    patch: usize,
    /// Patches in time, for videos; an image is repeated.
    frames: usize,
    /// The vision tower makes one token of this many patches in a square.
    merge: usize,
    family: Family,
}

impl Processor {
    /// Reads `preprocessor_config.json` of a checkpoint, or its
    /// `processor_config.json`, which has the image processor inside.
    pub fn from_config(config: &Value) -> Result<Self, String> {
        let config = config.get("image_processor").unwrap_or(config);
        let is_muse = match config["image_processor_type"].as_str() {
            Some("Qwen2VLImageProcessor" | "Qwen2VLImageProcessorFast") => false,
            Some("MuseGlimmerImageProcessor") => true,
            other => return Err(format!("the image processor {other:?} is not supported")),
        };
        let number = |key: &str| {
            config[key]
                .as_u64()
                .filter(|n| (1..=1024).contains(n))
                .map(|n| n as usize)
                .ok_or_else(|| format!("{key} is {}", config[key]))
        };
        let family = if is_muse {
            // `PIL.Image.Resampling.LANCZOS`
            if config["resample"] != 1 {
                return Err(format!("resample is {}", config["resample"]));
            }
            let most = count(&config["max_image_tokens"], "max_image_tokens")?;
            let most = most.and_then(|most| usize::try_from(most).ok());
            Family::Muse {
                most: most.ok_or("there is no max_image_tokens")?,
            }
        } else {
            let size = &config["size"];
            Family::Qwen(Pixels {
                min: edge(size, "shortest_edge")?.ok_or("size has no shortest_edge")?,
                max: edge(size, "longest_edge")?.ok_or("size has no longest_edge")?,
            })
        };
        Ok(Self {
            patch: number("patch_size")?,
            frames: number("temporal_patch_size")?,
            merge: number("merge_size")?,
            family,
        })
    }

    /// Applies `--mm-processor-kwargs`: `size`, `min_pixels` and `max_pixels`,
    /// or `max_image_tokens` for Muse Glimmer, by themselves or in
    /// `images_kwargs`, which goes first.
    pub fn with_options(mut self, options: &Value) -> Result<Self, String> {
        const QWEN: &[&str] = &["size", "min_pixels", "max_pixels"];
        const MUSE: &[&str] = &["max_image_tokens"];
        let keys = match self.family {
            Family::Qwen(_) => QWEN,
            Family::Muse { .. } => MUSE,
        };
        let object = |value: &Value, name: &str, more: Option<&str>| {
            let object = value
                .as_object()
                .ok_or_else(|| format!("{name} must be an object"))?;
            for key in object.keys() {
                if !keys.contains(&key.as_str()) && Some(key.as_str()) != more {
                    return Err(format!("{key:?} in {name} is not supported"));
                }
            }
            Ok(())
        };
        const SCOPE: &str = "images_kwargs";
        object(options, "--mm-processor-kwargs", Some(SCOPE))?;
        let scoped = &options[SCOPE];
        if !scoped.is_null() {
            object(scoped, SCOPE, None)?;
        }
        let option = |key: &str| {
            let scoped = scoped.get(key);
            scoped.or_else(|| options.get(key)).unwrap_or(&Value::Null)
        };
        let pixels = match &mut self.family {
            Family::Qwen(pixels) => pixels,
            Family::Muse { most } => {
                let value = count(option("max_image_tokens"), "max_image_tokens")?;
                if let Some(value) = value.and_then(|value| usize::try_from(value).ok()) {
                    *most = value;
                }
                return Ok(self);
            }
        };
        let size = option("size");
        if !size.is_null() && !size.is_object() {
            return Err(format!("size is {size}"));
        }
        for (pixels, name, alias) in [
            (&mut pixels.min, "shortest_edge", "min_pixels"),
            (&mut pixels.max, "longest_edge", "max_pixels"),
        ] {
            let alias = count(option(alias), alias)?;
            if let Some(value) = alias.or(edge(size, name)?) {
                *pixels = value;
            }
        }
        Ok(self)
    }

    /// What stands for an image in the prompt (`_get_prompt_updates`).
    pub fn placeholder(&self) -> Placeholder {
        match self.family {
            Family::Qwen(_) => Placeholder {
                token: "<|image_pad|>",
                frame: None,
            },
            Family::Muse { .. } => Placeholder {
                token: "<|patch|>",
                frame: Some(["<|image_start|>", "<|image_end|>"]),
            },
        }
    }

    /// How many embeddings an image has.
    pub fn tokens(&self, patches: &Patches) -> usize {
        self.grid_tokens(patches.grid)
    }

    fn grid_tokens(&self, grid: [usize; 3]) -> usize {
        grid.iter().product::<usize>() / (self.merge * self.merge)
    }

    /// `get_image_size_with_most_features`: the patches of an image that
    /// takes the most tokens, and how many (`get_max_image_tokens`).
    pub fn largest(&self) -> Result<([usize; 3], usize), ProcessorError> {
        let unit = self.patch * self.merge;
        let pixels = match self.family {
            Family::Qwen(pixels) => pixels,
            Family::Muse { most } => {
                // `get_mm_max_tokens_per_item`; the picture is a square.
                let side = (1..).take_while(|side| side * side <= most).last();
                let side = unit * side.unwrap_or(1);
                let (height, width) = self.size(side, side)?;
                return Ok(([1, height / self.patch, width / self.patch], most));
            }
        };
        let most = pixels.max / (unit * unit) as u64;
        let most = usize::try_from(most).unwrap_or(usize::MAX);
        // The pair of factors that are the closest to each other, for the
        // largest number that has them close enough
        let factors = |tokens: usize| {
            let sides = (1..).take_while(|side| side * side <= tokens);
            let down = sides.filter(|side| tokens % side == 0).last();
            down.map(|down| (down, tokens / down))
        };
        let (down, across) = (1..=most)
            .rev()
            .filter_map(factors)
            .find(|&(down, across)| across as f64 / down as f64 <= MAX_RATIO)
            .ok_or_else(|| {
                let max = pixels.max;
                ProcessorError::Image(format!("no image of up to {max} pixels has a token"))
            })?;
        let (height, width) = self.size(unit * down, unit * across)?;
        let grid = [1, height / self.patch, width / self.patch];
        Ok((grid, self.grid_tokens(grid)))
    }

    /// `smart_resize`: height and width as multiples of what a token covers,
    /// with a number of pixels or tokens within the limits.
    pub fn size(&self, height: usize, width: usize) -> Result<(usize, usize), ProcessorError> {
        let Pixels { min, max } = match self.family {
            Family::Qwen(pixels) => pixels,
            Family::Muse { most } => {
                let unit = self.patch * self.merge;
                let (down, across) = closest_grid(height, width, unit, most);
                return Ok((down * unit, across * unit));
            }
        };
        let (long, short) = (height.max(width) as f64, height.min(width) as f64);
        if long / short > MAX_RATIO {
            return Err(ProcessorError::Image(format!(
                "absolute aspect ratio must be smaller than 200, got {:?}",
                long / short
            )));
        }
        let unit = (self.patch * self.merge) as f64;
        let sides = [height, width].map(|side| side as f64);
        let area = (height as u64 * width as u64) as f64;
        // The reference has whole numbers here, which `f64` holds exactly.
        let rounded = sides.map(|side| (side / unit).round_ties_even() * unit);
        let pixels = rounded[0] * rounded[1];
        let made = if pixels > max as f64 {
            let beta = (area / max as f64).sqrt();
            sides.map(|side| unit.max((side / beta / unit).floor() * unit))
        } else if pixels < min as f64 {
            let beta = (min as f64 / area).sqrt();
            sides.map(|side| (side * beta / unit).ceil() * unit)
        } else {
            rounded
        };
        Ok((made[0] as usize, made[1] as usize))
    }

    /// `_preprocess` for one image
    pub fn run(&self, image: &Image) -> Result<Patches, ProcessorError> {
        let (height, width) = self.size(image.height, image.width)?;
        let planes = planes(image);
        let planes = if (height, width) == (image.height, image.width) {
            planes
        } else {
            let operator = match self.family {
                Family::Qwen(_) => "aten::_upsample_bicubic2d_aa",
                Family::Muse { .. } => "aten::_upsample_lanczos2d_aa",
            };
            let sides = [[image.height, image.width], [height, width]];
            resize(operator, &planes, sides)?
        };
        Ok(match self.family {
            Family::Qwen(_) => self.patches(&planes, height, width),
            Family::Muse { .. } => self.rows_of_patches(&planes, height, width),
        })
    }

    /// `patchify`: the patches of one token follow each other.
    fn patches(&self, planes: &[u8], height: usize, width: usize) -> Patches {
        let Self { patch, merge, .. } = *self;
        let grid = [1, height / patch, width / patch];
        let mut pixels = Vec::with_capacity(planes.len() * self.frames);
        for down in (0..grid[1]).step_by(merge) {
            for across in (0..grid[2]).step_by(merge) {
                for part in 0..merge * merge {
                    let top = (down + part / merge) * patch;
                    let left = (across + part % merge) * patch;
                    for plane in planes.chunks_exact(height * width) {
                        for _ in 0..self.frames {
                            for row in plane.chunks_exact(width).skip(top).take(patch) {
                                pixels.extend_from_slice(&row[left..left + patch]);
                            }
                        }
                    }
                }
            }
        }
        Patches { grid, pixels }
    }

    /// `patchify` of Muse Glimmer: the patches row by row, each frame with
    /// all its channels.
    fn rows_of_patches(&self, planes: &[u8], height: usize, width: usize) -> Patches {
        let patch = self.patch;
        let grid = [1, height / patch, width / patch];
        let mut pixels = Vec::with_capacity(planes.len() * self.frames);
        for top in (0..height).step_by(patch) {
            for left in (0..width).step_by(patch) {
                let start = pixels.len();
                for plane in planes.chunks_exact(height * width) {
                    for row in plane.chunks_exact(width).skip(top).take(patch) {
                        pixels.extend_from_slice(&row[left..left + patch]);
                    }
                }
                let end = pixels.len();
                for _ in 1..self.frames {
                    pixels.extend_from_within(start..end);
                }
            }
        }
        Patches { grid, pixels }
    }
}

/// `smart_resize` of Muse Glimmer: the grid of tokens, down and across, whose
/// shape is the closest to the image's, with at most `most` tokens of `unit`
/// pixels a side.
fn closest_grid(height: usize, width: usize, unit: usize, most: usize) -> (usize, usize) {
    let (height, width) = (height as f64, width as f64);
    let mut down = height / unit as f64;
    let mut across = width / unit as f64;
    let ratio = if down > 0.0 { across / down } else { 1.0 };
    if down * across > most as f64 {
        // Python's `** 0.5` calls `pow`, which the compiler must not turn
        // into a square root.
        down = (most as f64 / ratio).powf(std::hint::black_box(0.5));
        across = down * ratio;
    }
    // Of grids that fit equally well, such as all of a square's, the first
    // one counts in the order of Python's set.
    let mut grids = PairSet::default();
    for down in [down.floor(), down.ceil()] {
        for across in [across.floor(), across.ceil()] {
            grids.add((down as usize, across as usize));
        }
    }
    let misfit = |&(down, across): &(usize, usize)| {
        let shape: f64 = down as f64 / across as f64 - height / width;
        shape.abs()
    };
    let fits = |&(down, across): &(usize, usize)| down >= 1 && across >= 1 && down * across <= most;
    let mut best: Option<(usize, usize)> = None;
    for grid in grids.slots.into_iter().flatten().filter(fits) {
        if best.map_or(true, |best| misfit(&grid) < misfit(&best)) {
            best = Some(grid);
        }
    }
    best.unwrap_or_else(|| {
        let side = |side: f64| (side.round_ties_even() as usize).max(1);
        (side(down), side(across))
    })
}

/// The table of a Python set of up to four pairs of small numbers, for the
/// order in which it returns them (CPython 3.12, `Objects/setobject.c` and
/// `tuplehash` in `Objects/tupleobject.c`).
#[derive(Default)]
struct PairSet {
    slots: [Option<(usize, usize)>; 8],
}

impl PairSet {
    fn add(&mut self, pair: (usize, usize)) {
        let mask = self.slots.len() as u64 - 1;
        let hash = pair_hash(pair);
        let (mut perturb, mut at) = (hash, hash & mask);
        loop {
            let slot = &mut self.slots[at as usize];
            if slot.map_or(true, |held| held == pair) {
                *slot = Some(pair);
                return;
            }
            // The table is too small for the linear probes.
            perturb >>= 5;
            at = (at.wrapping_mul(5).wrapping_add(1).wrapping_add(perturb)) & mask;
        }
    }
}

/// `hash((a, b))` of two small numbers, which are their own hashes.
fn pair_hash((a, b): (usize, usize)) -> u64 {
    const PRIME_1: u64 = 11_400_714_785_074_694_791;
    const PRIME_2: u64 = 14_029_467_366_897_019_727;
    const PRIME_5: u64 = 2_870_177_450_012_600_261;
    let mut hash = PRIME_5;
    for lane in [a, b] {
        hash = hash.wrapping_add((lane as u64).wrapping_mul(PRIME_2));
        hash = hash.rotate_left(31).wrapping_mul(PRIME_1);
    }
    match hash.wrapping_add(2 ^ PRIME_5 ^ 3_527_539) {
        u64::MAX => 1_546_275_796,
        hash => hash,
    }
}

/// A side of `size`, which counts pixels in spite of its name.
fn edge(size: &Value, name: &str) -> Result<Option<u64>, String> {
    count(size.get(name).unwrap_or(&Value::Null), name)
}

fn count(value: &Value, name: &str) -> Result<Option<u64>, String> {
    if value.is_null() {
        return Ok(None);
    }
    // Far more than any image has, and still exact in `f64`.
    let value = value.as_u64().filter(|n| (1..1 << 40).contains(n));
    let value = value.ok_or_else(|| format!("{name} must be a positive number"))?;
    Ok(Some(value))
}

/// `pil_to_tensor`: one color after the other.
fn planes(image: &Image) -> Vec<u8> {
    let mut planes = Vec::with_capacity(image.rgb.len());
    for channel in 0..CHANNELS {
        planes.extend(image.rgb.iter().skip(channel).step_by(CHANNELS));
    }
    planes
}

/// `torchvision.transforms.v2.functional.resize` for 8-bit pixels, with
/// antialiasing, by the same `operator` of libtorch.
fn resize(
    operator: &str,
    planes: &[u8],
    [from, to]: [[usize; 2]; 2],
) -> Result<Vec<u8>, ProcessorError> {
    let sizes = [1, CHANNELS as i64, from[0] as i64, from[1] as i64];
    let input = Tensor::from_bytes(planes, &sizes, DType::U8, Device::Cpu)?;
    let resize = Operator::find(operator, "")?;
    let made = resize.call(&[
        Arg::Tensor(&input),
        Arg::IntList(&to.map(|side| side as i64)),
        // `align_corners`, then the scales, which follow from the sizes
        Arg::Bool(false),
        Arg::None,
        Arg::None,
    ])?;
    match made.as_slice() {
        [vllm_sys::Value::Tensor(made)] => Ok(made.to_bytes()?),
        other => Err(ProcessorError::Internal(format!(
            "{} returned {} values",
            resize.name(),
            other.len()
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn processor() -> Processor {
        Processor::from_config(&json!({
            "image_processor_type": "Qwen2VLImageProcessorFast",
            "patch_size": 16,
            "temporal_patch_size": 2,
            "merge_size": 2,
            "size": {"shortest_edge": 65536, "longest_edge": 16777216},
        }))
        .unwrap()
    }

    fn muse() -> Processor {
        Processor::from_config(&json!({
            "processor_class": "MuseGlimmerProcessor",
            "image_processor": {
                "image_processor_type": "MuseGlimmerImageProcessor",
                "max_image_tokens": 4096,
                "merge_size": 2,
                "patch_size": 14,
                "resample": 1,
                "temporal_patch_size": 2,
            },
        }))
        .unwrap()
    }

    #[test]
    fn options_replace_the_sizes_of_the_checkpoint() {
        let pixels = |options: Value| match processor().with_options(&options).unwrap().family {
            Family::Qwen(pixels) => (pixels.min, pixels.max),
            Family::Muse { .. } => unreachable!(),
        };
        assert_eq!(pixels(json!({})), (65536, 16777216));
        assert_eq!(pixels(json!({"size": {"longest_edge": 9}})), (65536, 9));
        assert_eq!(
            pixels(json!({"size": {"longest_edge": 9, "shortest_edge": 5}, "max_pixels": 8})),
            (5, 8)
        );
        let scoped = json!({"min_pixels": 1, "max_pixels": 2, "images_kwargs": {"min_pixels": 3}});
        assert_eq!(pixels(scoped), (3, 2));
        for bad in [
            json!([]),
            json!({"fps": 2}),
            json!({"images_kwargs": {"images_kwargs": {}}}),
            json!({"size": 7}),
            json!({"size": {"longest_edge": 0}}),
            json!({"min_pixels": -1}),
            json!({"min_pixels": 1.5}),
        ] {
            assert!(processor().with_options(&bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn halves_round_to_even_multiples() {
        // 1.5 and 2.5 times 32, then with more than enough pixels
        let mut processor = processor();
        processor.family = Family::Qwen(Pixels {
            min: 1,
            max: 1 << 24,
        });
        assert_eq!(processor.size(48, 80), Ok((64, 64)));
        // Nothing is left of a side that is too short.
        assert_eq!(processor.size(16, 64), Ok((32, 32)));
    }

    #[test]
    fn a_token_covers_four_patches_in_a_row() {
        let mut processor = processor();
        (processor.patch, processor.frames) = (1, 2);
        // Two tokens beside each other, one color only
        let patches = processor.patches(&[0, 1, 2, 3, 4, 5, 6, 7], 2, 4);
        assert_eq!(patches.grid, [1, 2, 4]);
        assert_eq!(
            patches.pixels,
            [0, 0, 1, 1, 4, 4, 5, 5, 2, 2, 3, 3, 6, 6, 7, 7]
        );
        assert_eq!(processor.tokens(&patches), 2);
    }

    #[test]
    fn muse_takes_another_number_of_tokens() {
        assert_eq!(muse().largest(), Ok(([1, 128, 128], 4096)));
        let options = json!({"images_kwargs": {"max_image_tokens": 5}, "max_image_tokens": 6});
        let small = muse().with_options(&options).unwrap();
        assert_eq!(small.largest(), Ok(([1, 4, 4], 5)));
        for bad in [json!({"size": {}}), json!({"max_image_tokens": 0})] {
            assert!(muse().with_options(&bad).is_err(), "{bad}");
        }
        assert!(processor()
            .with_options(&json!({"max_image_tokens": 5}))
            .is_err());
    }

    #[test]
    fn muse_has_whole_frames_in_a_patch() {
        let mut processor = muse();
        (processor.patch, processor.frames) = (1, 2);
        // Two patches down, two across, two channels
        let patches = processor.rows_of_patches(&[0, 1, 2, 3, 4, 5, 6, 7], 2, 2);
        assert_eq!(patches.grid, [1, 2, 2]);
        assert_eq!(
            patches.pixels,
            [0, 4, 0, 4, 1, 5, 1, 5, 2, 6, 2, 6, 3, 7, 3, 7]
        );
        assert_eq!(processor.tokens(&patches), 1);
    }
}
