// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The images of a chat: from the URLs in its messages to the patches and
//! the places in the prompt that the engine gets (`resolve_items` of
//! `renderers/chat_utils/item_tracker.py`, `_process_multimodal` and
//! `_truncate_expanded_prompt` of `renderers/base.py`, `_apply_prompt_updates`
//! of `multimodal/processing/processor.py`).
//!
//! The reference keeps processed images in a cache, where a client can name
//! them by a `uuid` instead of sending them again. This server has none: it
//! processes each image it gets, and answers to a `uuid` alone as the
//! reference does to one that is not in the cache.

use std::path::Path;
use std::sync::Arc;

use futures_util::future::join_all;
use tokio::sync::Semaphore;
use tokio::task::spawn_blocking;
use vllm_media::load::{Budget, Kind, LoadError, Loader, Settings};
use vllm_media::processor::{Patches, Processor, ProcessorError, PromptImage};
use vllm_text::{ClientError, MediaItem, MediaLimits, Modality, TokenizeParams, Tokenizer};

use crate::error::Failure;

/// The placeholder of an image in the prompt.
const IMAGE_PAD: &str = "<|image_pad|>";

/// The connections of the reference's HTTP client (`aiohttp`'s
/// `DEFAULT_LIMIT`).
const DOWNLOADS: usize = 100;

/// What the server does with images.
#[derive(Debug, Clone)]
pub struct MediaConfig {
    /// `--limit-mm-per-prompt`
    pub limits: MediaLimits,
    /// That of the checkpoint, with `--mm-processor-kwargs`.
    pub processor: Processor,
    pub loading: Settings,
    /// `--allowed-media-domains`; none means all.
    pub allowed_domains: Vec<String>,
    /// Whether the engine can take images. If not, a chat with images is
    /// refused where it would go to the engine; `/tokenize` takes it.
    pub in_engine: bool,
}

/// Reads the image processor of a checkpoint and applies
/// `--mm-processor-kwargs`.
pub fn image_processor(model: &Path, options: &serde_json::Value) -> Result<Processor, String> {
    let path = model.join("preprocessor_config.json");
    let fail = |error: String| format!("{}: {error}", path.display());
    let config = std::fs::read(&path).map_err(|e| fail(e.to_string()))?;
    let config = serde_json::from_slice(&config).map_err(|e| fail(e.to_string()))?;
    let processor = Processor::from_config(&config).map_err(fail)?;
    processor.with_options(options)
}

/// An item of a request: `None` if the client names it only by its `uuid` or
/// with an empty URL.
#[derive(Debug)]
pub(crate) struct Loaded {
    patches: Option<Result<Patches, ProcessorError>>,
    has_uuid: bool,
}

#[derive(Debug)]
pub(crate) struct Media {
    loader: Arc<Loader>,
    processor: Processor,
    downloads: Arc<Semaphore>,
    /// Work on images takes a processor each.
    workers: Arc<Semaphore>,
}

impl Media {
    pub fn new(config: &MediaConfig) -> Self {
        Self {
            processor: config.processor.clone(),
            downloads: Arc::new(Semaphore::new(DOWNLOADS)),
            workers: Arc::new(Semaphore::new(
                config.loading.threads.min(Semaphore::MAX_PERMITS),
            )),
            loader: Arc::new(Loader::new(
                config.loading.clone(),
                config.allowed_domains.clone(),
            )),
        }
    }

    /// `resolve_items`: loads the images side by side. If several fail, the
    /// client reads about the first of them in the order of the request.
    ///
    /// They become patches in the same go. What the processor has to say
    /// waits until [`Media::place`], as in the reference.
    pub async fn load(&self, items: Vec<MediaItem>) -> Result<Vec<Loaded>, Failure> {
        if items.iter().any(|item| item.modality != Modality::Image) {
            return Err(ClientError::of("messages", "This server does not support videos.").into());
        }
        let budget = Arc::new(Budget::default());
        let loads = items.into_iter().map(|item| self.load_item(item, &budget));
        join_all(loads).await.into_iter().collect()
    }

    async fn load_item(&self, item: MediaItem, budget: &Arc<Budget>) -> Result<Loaded, Failure> {
        let patches = match item.url.filter(|url| !url.is_empty()) {
            Some(url) => Some(self.load_image(url, budget).await?),
            None => None,
        };
        Ok(Loaded {
            patches,
            has_uuid: item.uuid.is_some(),
        })
    }

    async fn load_image(
        &self,
        url: String,
        budget: &Arc<Budget>,
    ) -> Result<Result<Patches, ProcessorError>, Failure> {
        let url: Arc<str> = url.into();
        let failure = |error| failure(&url, error);
        // A file that is in the URL needs no connection.
        let data = if Loader::is_inline(&url) {
            None
        } else {
            let (loader, url, budget) = (self.loader.clone(), url.clone(), budget.clone());
            let read = in_background(&self.downloads, move || loader.read(&url, &budget));
            Some(read.await?.map_err(failure)?)
        };
        let (loader, budget) = (self.loader.clone(), budget.clone());
        let (own, processor) = (url.clone(), self.processor.clone());
        let work = in_background(&self.workers, move || {
            let data = data.map_or_else(|| loader.read(&own, &budget), Ok)?;
            let image = loader.decode(&data, &budget)?;
            drop(data);
            Ok(processor.run(&image))
        });
        work.await?.map_err(failure)
    }

    /// Puts the images in the places of their placeholders, then truncates
    /// the prompt once more, which has become longer.
    pub fn place(
        &self,
        tokenizer: &Tokenizer,
        ids: Vec<u32>,
        items: Vec<Loaded>,
        params: &TokenizeParams,
    ) -> Result<(Vec<u32>, Vec<PromptImage>), Failure> {
        if items.is_empty() {
            return Ok((ids, Vec::new()));
        }
        let is_nothing = |item: &Loaded| item.patches.is_none() && !item.has_uuid;
        if let Some(place) = items.iter().position(is_nothing) {
            return Err(ClientError::of(
                "multi_modal_uuids",
                format!(
                    "multi_modal_data['image'][{place}] is empty but \
                     multi_modal_uuids['image'][{place}] is missing."
                ),
            )
            .into());
        }
        // The reference finds these in its cache, or not.
        if let Some(place) = items.iter().position(|item| item.patches.is_none()) {
            return Err(ClientError::new(format!(
                "Cache miss for image at index {place} but data is not provided."
            ))
            .into());
        }
        let images = items.into_iter().filter_map(|item| item.patches);
        let images: Vec<Patches> = images
            .map(|patches| {
                patches.map_err(|error| match error {
                    ProcessorError::Image(message) => ClientError::new(message).into(),
                    ProcessorError::Internal(message) => Failure::Internal(message),
                })
            })
            .collect::<Result<_, _>>()?;
        let counts: Vec<usize> = images.iter().map(|p| self.processor.tokens(p)).collect();
        let (mut ids, offsets) = expand(tokenizer, ids, &counts)?;
        let mut images: Vec<PromptImage> = images
            .into_iter()
            .zip(offsets)
            .zip(counts)
            .map(|((patches, offset), tokens)| PromptImage {
                offset,
                tokens,
                patches: Arc::new(patches),
            })
            .collect();
        truncate(&mut ids, &mut images, params)?;
        Ok((ids, images))
    }
}

/// Runs `work`, which blocks, once `slots` has room for it. It keeps its slot
/// to its end, even if nobody waits for it anymore.
async fn in_background<T: Send + 'static>(
    slots: &Arc<Semaphore>,
    work: impl FnOnce() -> T + Send + 'static,
) -> Result<T, Failure> {
    let slot = slots.clone().acquire_owned().await;
    let slot = slot.map_err(|e| Failure::Internal(e.to_string()))?;
    let work = spawn_blocking(move || {
        let made = work();
        drop(slot);
        made
    });
    // It panicked, and the panic is on the standard error already.
    work.await
        .map_err(|_| Failure::Internal("Internal server error".into()))
}

fn failure(url: &str, error: LoadError) -> Failure {
    match error.kind {
        Kind::Invalid => Failure::Client(ClientError::new(error.message)),
        Kind::NotImplemented => Failure::NotImplemented(error.message),
        Kind::Unprocessable => {
            Failure::Unprocessable(ClientError::of("image_url", error.message).with_value(url))
        }
        Kind::Internal => Failure::Internal(error.message),
    }
}

/// `_apply_prompt_updates`: the n-th placeholder becomes as many as the n-th
/// image has tokens. Returns the prompt and where each image starts.
fn expand(
    tokenizer: &Tokenizer,
    ids: Vec<u32>,
    counts: &[usize],
) -> Result<(Vec<u32>, Vec<usize>), Failure> {
    let pad = tokenizer.special_id(IMAGE_PAD);
    let pad = pad.ok_or_else(|| Failure::Internal(format!("no token {IMAGE_PAD}")))?;
    let places: Vec<usize> = (ids.iter().enumerate())
        .filter(|(_, &id)| id == pad)
        .map(|(place, _)| place)
        .take(counts.len())
        .collect();
    if places.len() < counts.len() {
        return expand_text(tokenizer, &ids, pad, counts);
    }
    let mut expanded = Vec::with_capacity(ids.len() + counts.iter().sum::<usize>());
    let mut offsets = Vec::with_capacity(counts.len());
    let mut rest = 0;
    for (&place, &count) in places.iter().zip(counts) {
        expanded.extend_from_slice(&ids[rest..place]);
        offsets.push(expanded.len());
        expanded.resize(expanded.len() + count, pad);
        rest = place + 1;
    }
    expanded.extend_from_slice(&ids[rest..]);
    Ok((expanded, offsets))
}

/// `_apply_prompt_updates_via_text`: truncation has cut placeholders off, so
/// the reference looks for them in the text of the prompt. It finds some only
/// if a message itself writes one out, and then makes tokens of the whole
/// text again.
fn expand_text(
    tokenizer: &Tokenizer,
    ids: &[u32],
    pad: u32,
    counts: &[usize],
) -> Result<(Vec<u32>, Vec<usize>), Failure> {
    let text = tokenizer
        .decode(ids)
        .map_err(|id| Failure::Internal(format!("token id {id}")))?;
    let mut parts = text.splitn(counts.len() + 1, IMAGE_PAD);
    let mut expanded = parts.next().unwrap_or_default().to_owned();
    for (item, &count) in counts.iter().enumerate() {
        let Some(part) = parts.next() else {
            return Err(Failure::Internal(format!(
                "Failed to apply prompt replacement for mm_items['image'][{item}]"
            )));
        };
        expanded.push_str(&IMAGE_PAD.repeat(count));
        expanded.push_str(part);
    }
    let ids = tokenizer.encode(&expanded, true)?;
    // `_find_mm_placeholders`: all placeholders before an image belong to
    // those before it.
    let mut offsets = Vec::with_capacity(counts.len());
    let mut next = 0;
    for &count in counts {
        let start = ids[next..].iter().position(|&id| id == pad);
        let start = next + start.unwrap_or(ids.len() - next);
        offsets.push(start);
        next = (start + count).min(ids.len());
    }
    Ok((ids, offsets))
}

/// `_truncate_expanded_prompt`
fn truncate(
    ids: &mut Vec<u32>,
    images: &mut [PromptImage],
    params: &TokenizeParams,
) -> Result<(), ClientError> {
    let count = ids.len();
    let Some(kept) = params.truncation(count) else {
        return Ok(());
    };
    let limit = params.truncate_prompt_tokens().unwrap_or(0);
    for image in &mut *images {
        let end = image.offset + image.tokens;
        if image.offset < kept.start || end > kept.end {
            return Err(ClientError::of(
                "truncate_prompt_tokens",
                format!(
                    "truncate_prompt_tokens={limit} would split or drop a(n) image item, which \
                     spans tokens {} to {end} of the {count}-token prompt. Multimodal \
                     placeholders expand after truncation is applied, so the limit must leave \
                     every multimodal item intact. Please raise truncate_prompt_tokens or \
                     shorten the multimodal input.",
                    image.offset
                ),
            )
            .with_value(limit));
        }
        image.offset -= kept.start;
    }
    ids.truncate(kept.end);
    ids.drain(..kept.start);
    Ok(())
}
