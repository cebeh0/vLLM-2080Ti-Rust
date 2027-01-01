// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The images of the runner's requests (`EncoderRunner` and `EncoderCache`
//! in `v1/worker/gpu/mm`): a step embeds the images the scheduler lists, in
//! one run of the vision tower, and the embeddings stay under the image's
//! identifier until the scheduler frees them. Each step puts the rows of its
//! tokens in the places of the placeholders.
//!
//! [`ImageSettings`] is what the scheduler and the memory profile need to
//! know of the images a server takes (`MultiModalBudget`).

use std::collections::HashMap;
use std::sync::Arc;

use vllm_media::processor::{Patches, Processor};
use vllm_model::model::ImageEmbeds;
use vllm_model::rope::{ImagePlace, RequestPositions};
use vllm_model::vision::VisionInput;
use vllm_model::{ops, Runtime};
use vllm_sys::dist::TpCommunicator;
use vllm_sys::{Error, Result, Tensor};

use crate::route::Route;
use crate::target_model::VisionModel;

/// The images a server takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageSettings {
    /// `--limit-mm-per-prompt` for images, at least 1.
    pub per_prompt: usize,
    /// The patches of the largest image, down and across, and
    pub largest: [usize; 3],
    /// the tokens it takes in the prompt.
    pub largest_tokens: usize,
    /// Whether the memory profile embeds images (not with
    /// `--skip-mm-profiling`).
    pub profiled: bool,
}

impl ImageSettings {
    /// The settings of a server that takes up to `per_prompt` images made by
    /// `processor`; `None` if it takes none.
    pub fn new(per_prompt: usize, processor: &Processor, profiled: bool) -> Result<Option<Self>> {
        if per_prompt == 0 {
            return Ok(None);
        }
        let (largest, largest_tokens) =
            (processor.largest()).map_err(|e| Error::new(format!("the image processor: {e}")))?;
        Ok(Some(Self {
            per_prompt,
            largest,
            largest_tokens,
            profiled,
        }))
    }

    /// `compute_mm_encoder_budget`: the tokens of images a step may embed,
    /// and those the encoder cache holds.
    pub fn encoder_budget(&self, max_num_batched_tokens: usize) -> usize {
        max_num_batched_tokens.max(self.largest_tokens)
    }

    /// `get_dummy_encoder_profile_inputs`: the patches of the images the
    /// memory profile embeds, as many of the largest as a step may.
    pub fn profile(&self, route: &Route) -> Result<Vec<[usize; 3]>> {
        if !self.profiled {
            return Ok(Vec::new());
        }
        let tokens = self.largest_tokens;
        let route_size = |v: i64| usize::try_from(v).map_err(|_| Error::new(format!("size {v}")));
        if tokens == 0 || self.per_prompt == 0 {
            return Err(Error::new(format!("a server for images with {self:?}")));
        }
        let budget = self.encoder_budget(route_size(route.max_num_batched_tokens)?);
        let in_prompt = self
            .per_prompt
            .min(route_size(route.max_model_len)? / tokens);
        let in_batch = route.max_num_seqs * in_prompt.max(1);
        Ok(vec![self.largest; (budget / tokens).min(in_batch).max(1)])
    }
}

/// An image of a new request (`MultiModalFeatureSpec` without its data).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RequestImage {
    /// Images with the same one have the same embeddings.
    pub identifier: Arc<str>,
    /// The first token that stands for an embedding of it.
    pub offset: i64,
    /// `image_grid_thw`
    pub grid: [i64; 3],
}

/// An image that a step embeds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodeImage {
    pub identifier: Arc<str>,
    pub patches: Arc<Patches>,
}

/// Patches as the tower counts them.
pub(crate) fn patch_grid(grid: [usize; 3]) -> Result<[i64; 3]> {
    let mut patches = [0; 3];
    for (to, from) in patches.iter_mut().zip(grid) {
        *to = i64::try_from(from).map_err(|_| Error::new(format!("a grid of {grid:?}")))?;
    }
    Ok(patches)
}

/// Where an image of a running request is.
#[derive(Debug)]
struct Placed {
    identifier: Arc<str>,
    offset: i64,
    tokens: i64,
}

/// The images of a running request, in their order.
#[derive(Debug)]
pub(crate) struct RequestImages {
    images: Vec<Placed>,
}

/// The vision tower and the embeddings it made.
#[derive(Debug)]
pub(crate) struct Images<'m, 'w> {
    tower: Option<VisionModel<'m, 'w>>,
    embeds: HashMap<Arc<str>, Tensor>,
}

impl<'m, 'w> Images<'m, 'w> {
    pub fn new(tower: Option<VisionModel<'m, 'w>>) -> Self {
        Self {
            tower,
            embeds: HashMap::new(),
        }
    }

    fn tower(&self) -> Result<VisionModel<'m, 'w>> {
        self.tower
            .ok_or_else(|| Error::new("an image for a runner without the vision tower"))
    }

    /// The places of the images of a prompt of `prompt_len` tokens, and the
    /// positions of the prompt with them.
    pub fn of_request(
        &self,
        images: &[RequestImage],
        prompt_len: i64,
    ) -> Result<(RequestImages, RequestPositions)> {
        if images.is_empty() {
            return Ok((
                RequestImages { images: Vec::new() },
                RequestPositions::text(),
            ));
        }
        let tower = self.tower()?;
        let mut placed = Vec::with_capacity(images.len());
        let mut places = Vec::with_capacity(images.len());
        for image in images {
            let tokens = tower.tokens(image.grid);
            if image.offset + tokens > prompt_len {
                return Err(Error::new(format!(
                    "an image of {tokens} tokens at {} of a prompt of {prompt_len}",
                    image.offset
                )));
            }
            placed.push(Placed {
                identifier: image.identifier.clone(),
                offset: image.offset,
                tokens,
            });
            places.extend(
                tower
                    .positions(image.grid)
                    .map(|[height, width]| ImagePlace {
                        offset: image.offset,
                        height,
                        width,
                    }),
            );
        }
        Ok((
            RequestImages { images: placed },
            RequestPositions::new(&places)?,
        ))
    }

    /// An image of `grid` patches with nothing on it (`_get_dummy_images`).
    pub fn blank(&self, grid: [usize; 3]) -> Result<Patches> {
        let patches: usize = grid.iter().product();
        let bytes = usize::try_from(self.tower()?.patch_bytes())
            .map_err(|_| Error::new("negative bytes"))?;
        Ok(Patches {
            grid,
            pixels: vec![0; patches * bytes],
        })
    }

    /// `execute_mm_encoder`: one run of the tower over those of `images`
    /// that have no embeddings yet.
    pub fn encode(
        &mut self,
        rt: &Runtime,
        comm: &TpCommunicator,
        images: &[EncodeImage],
    ) -> Result<()> {
        let new: Vec<&EncodeImage> = images
            .iter()
            .filter(|image| !self.embeds.contains_key(&image.identifier))
            .collect();
        if new.is_empty() {
            return Ok(());
        }
        let inputs = new
            .iter()
            .map(|image| {
                Ok(VisionInput {
                    grid: patch_grid(image.patches.grid)?,
                    pixels: &image.patches.pixels,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let embeds = self.tower()?.embed(rt, comm, &inputs)?;
        for (image, embeds) in new.iter().zip(embeds) {
            self.embeds.insert(image.identifier.clone(), embeds);
        }
        Ok(())
    }

    /// How many images have their embeddings here.
    pub fn len(&self) -> usize {
        self.embeds.len()
    }

    /// `free_encoder_cache`
    pub fn free(&mut self, identifiers: &[Arc<str>]) {
        for identifier in identifiers {
            self.embeds.remove(identifier);
        }
    }

    /// `gather_mm_embeddings` for one request: the rows for its tokens
    /// `first..first + len`, which start at `start` in the step.
    pub fn gather(
        &self,
        request: &RequestImages,
        first: i64,
        len: i64,
        start: i64,
        into: &mut Vec<ImageEmbeds>,
    ) -> Result<()> {
        for image in &request.images {
            let from = (first - image.offset).max(0);
            let to = (first + len - image.offset).min(image.tokens);
            if from >= to {
                continue;
            }
            let embeds = self.embeds.get(&image.identifier).ok_or_else(|| {
                Error::new(format!("Encoder cache miss for {}.", image.identifier))
            })?;
            let rows = embeds.sizes()?.first().copied();
            if rows != Some(image.tokens) {
                return Err(Error::new(format!(
                    "{rows:?} embeddings for the {} tokens of {}",
                    image.tokens, image.identifier
                )));
            }
            into.push(ImageEmbeds {
                start: start + image.offset + from - first,
                embeds: ops::narrow(embeds, 0, from, to - from)?,
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::route::{Route, FP8_KV, FP8_KV_4X};

    #[test]
    fn the_profile_embeds_as_many_images_as_a_step_may() {
        let settings = |per_prompt, tokens: usize| ImageSettings {
            per_prompt,
            largest: [1, 2, 2 * tokens],
            largest_tokens: tokens,
            profiled: true,
        };
        let count = |settings: ImageSettings, route| settings.profile(route).unwrap().len();
        // Smaller steps and a shorter context than any route of Qwen4 has
        let small = Route {
            max_num_batched_tokens: 2048,
            max_model_len: 208_896,
            ..FP8_KV
        };
        // As the reference logged it for the launcher's limits
        assert_eq!(count(settings(64, 1024), &FP8_KV), 4);
        assert_eq!(count(settings(4, 1024), &small), 2);
        // Fewer than fit into the budget, for one request and for four
        assert_eq!(count(settings(1, 1024), &FP8_KV), 1);
        assert_eq!(count(settings(1, 512), &FP8_KV_4X), 4);
        // Images that are larger than the budget, or than the context
        assert_eq!(count(settings(64, 16_384), &FP8_KV), 1);
        assert_eq!(settings(64, 16_384).encoder_budget(4096), 16_384);
        assert_eq!(count(settings(64, 1 << 20), &small), 1);
        assert_eq!(settings(64, 1024).encoder_budget(4096), 4096);
        assert!(settings(0, 1024).profile(&FP8_KV).is_err());
        assert!(settings(1, 0).profile(&FP8_KV).is_err());
        let skipped = ImageSettings {
            profiled: false,
            ..settings(64, 1024)
        };
        assert_eq!(count(skipped, &FP8_KV), 0);
    }

    #[test]
    fn a_server_may_take_no_images() {
        let config = serde_json::json!({
            "image_processor_type": "Qwen2VLImageProcessorFast",
            "patch_size": 16, "temporal_patch_size": 2, "merge_size": 2,
            "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
            "size": {"shortest_edge": 50_176, "longest_edge": 1_048_576},
        });
        let processor = Processor::from_config(&config).unwrap();
        let images = |per_prompt| ImageSettings::new(per_prompt, &processor, true).unwrap();
        assert_eq!(images(0), None);
        let want = ImageSettings {
            per_prompt: 1,
            largest: [1, 64, 64],
            largest_tokens: 1024,
            profiled: true,
        };
        assert_eq!(images(1), Some(want));
    }
}
