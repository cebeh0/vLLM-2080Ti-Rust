// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! An image to the patches the vision tower takes: `Qwen2VLImageProcessor` of
//! transformers 5.22.2 (`models/qwen2_vl/image_processing_qwen2_vl.py`,
//! Apache-2.0, Copyright 2024 The Qwen team, Alibaba Group and the HuggingFace
//! Inc. team) with vLLM's options for it (`_get_vision_size` in
//! `vllm/model_executor/models/qwen2_vl.py`).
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
    /// `pixel_values`: for each patch its channels, for each of them two
    /// equal frames.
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
    pub tokens: usize,
    pub patches: Arc<Patches>,
}

/// `Qwen2VLImageProcessor`
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Processor {
    patch: usize,
    /// Patches in time, for videos; an image is repeated.
    frames: usize,
    /// The vision tower makes one token of this many patches in a square.
    merge: usize,
    pixels: Pixels,
}

impl Processor {
    /// Reads `preprocessor_config.json` of a checkpoint.
    pub fn from_config(config: &Value) -> Result<Self, String> {
        match config["image_processor_type"].as_str() {
            Some("Qwen2VLImageProcessor" | "Qwen2VLImageProcessorFast") => {}
            other => return Err(format!("the image processor {other:?} is not supported")),
        }
        let number = |key: &str| {
            config[key]
                .as_u64()
                .filter(|n| (1..=1024).contains(n))
                .map(|n| n as usize)
                .ok_or_else(|| format!("{key} is {}", config[key]))
        };
        Ok(Self {
            patch: number("patch_size")?,
            frames: number("temporal_patch_size")?,
            merge: number("merge_size")?,
            pixels: Pixels {
                min: edge(&config["size"], "shortest_edge")?.ok_or("size has no shortest_edge")?,
                max: edge(&config["size"], "longest_edge")?.ok_or("size has no longest_edge")?,
            },
        })
    }

    /// Applies `--mm-processor-kwargs`: `size`, `min_pixels` and `max_pixels`,
    /// by themselves or in `images_kwargs`, which goes first.
    pub fn with_options(mut self, options: &Value) -> Result<Self, String> {
        const KEYS: [&str; 3] = ["size", "min_pixels", "max_pixels"];
        let object = |value: &Value, name: &str, more: Option<&str>| {
            let object = value
                .as_object()
                .ok_or_else(|| format!("{name} must be an object"))?;
            for key in object.keys() {
                if !KEYS.contains(&key.as_str()) && Some(key.as_str()) != more {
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
        let size = option("size");
        if !size.is_null() && !size.is_object() {
            return Err(format!("size is {size}"));
        }
        for (pixels, name, alias) in [
            (&mut self.pixels.min, "shortest_edge", "min_pixels"),
            (&mut self.pixels.max, "longest_edge", "max_pixels"),
        ] {
            let alias = count(option(alias), alias)?;
            if let Some(value) = alias.or(edge(size, name)?) {
                *pixels = value;
            }
        }
        Ok(self)
    }

    pub fn pixels(&self) -> Pixels {
        self.pixels
    }

    /// How many tokens stand for an image in the prompt.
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
        let most = self.pixels.max / (unit * unit) as u64;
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
                let max = self.pixels.max;
                ProcessorError::Image(format!("no image of up to {max} pixels has a token"))
            })?;
        let (height, width) = self.size(unit * down, unit * across)?;
        let grid = [1, height / self.patch, width / self.patch];
        Ok((grid, self.grid_tokens(grid)))
    }

    /// `smart_resize`: height and width as multiples of what a token covers,
    /// with a number of pixels within the limits.
    pub fn size(&self, height: usize, width: usize) -> Result<(usize, usize), ProcessorError> {
        let (long, short) = (height.max(width) as f64, height.min(width) as f64);
        if long / short > MAX_RATIO {
            return Err(ProcessorError::Image(format!(
                "absolute aspect ratio must be smaller than 200, got {:?}",
                long / short
            )));
        }
        let unit = (self.patch * self.merge) as f64;
        let Pixels { min, max } = self.pixels;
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
            resize(&planes, [image.height, image.width], [height, width])?
        };
        Ok(self.patches(&planes, height, width))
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
    let value = value.ok_or_else(|| format!("{name} must be a positive number of pixels"))?;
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

/// `torchvision.transforms.v2.functional.resize` for 8-bit pixels: bicubic
/// with antialiasing, by the same kernel of libtorch.
fn resize(planes: &[u8], from: [usize; 2], to: [usize; 2]) -> Result<Vec<u8>, ProcessorError> {
    let sizes = [1, CHANNELS as i64, from[0] as i64, from[1] as i64];
    let input = Tensor::from_bytes(planes, &sizes, DType::U8, Device::Cpu)?;
    let resize = Operator::find("aten::_upsample_bicubic2d_aa", "")?;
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

    #[test]
    fn options_replace_the_sizes_of_the_checkpoint() {
        let pixels = |options: Value| {
            let pixels = processor().with_options(&options).unwrap().pixels();
            (pixels.min, pixels.max)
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
        processor.pixels.min = 1;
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
}
