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
use sha2::{Digest, Sha256};
use tokio::sync::Semaphore;
use tokio::task::spawn_blocking;
use vllm_media::load::{Budget, Kind, LoadError, Loader, Settings};
use vllm_media::processor::{Patches, Placeholder, Processor, ProcessorError, PromptImage};
use vllm_text::{ClientError, MediaItem, MediaLimits, Modality, TokenizeParams, Tokenizer};

use crate::error::Failure;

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
    /// `mm_encoder_cache_size`: the tokens of images that the engine keeps
    /// the embeddings of.
    pub encoder_cache_size: usize,
}

/// Reads the image processor of a checkpoint, which has a file of its own or
/// is in that of the whole processor, and applies `--mm-processor-kwargs`.
pub fn image_processor(model: &Path, options: &serde_json::Value) -> Result<Processor, String> {
    let own = model.join("preprocessor_config.json");
    let whole = model.join("processor_config.json");
    let path = if own.exists() || !whole.exists() {
        own
    } else {
        whole
    };
    let fail = |error: String| format!("{}: {error}", path.display());
    let config = std::fs::read(&path).map_err(|e| fail(e.to_string()))?;
    let config = serde_json::from_slice(&config).map_err(|e| fail(e.to_string()))?;
    let processor = Processor::from_config(&config).map_err(fail)?;
    processor.with_options(options)
}

/// What an image is known by in the engine (`get_mm_hashes`): the `uuid` the
/// client gives it, else its file.
///
/// The reference hashes the name of the model and the options of the image
/// processor as well. Here these are the same for all images, and nobody sees
/// the value: all that counts is which images have the same one.
#[derive(Debug, Clone, Copy)]
enum Named<'a> {
    Uuid(&'a str),
    File(&'a [u8]),
}

impl Named<'_> {
    fn identifier(self) -> Arc<str> {
        let (kind, name) = match self {
            Self::Uuid(uuid) => ("uuid", uuid.as_bytes()),
            Self::File(data) => ("file", data),
        };
        let hash = Sha256::new().chain_update(kind).chain_update(name);
        let hash = hash.finalize();
        let hash: String = hash.iter().map(|byte| format!("{byte:02x}")).collect();
        hash.into()
    }
}

/// An image that was loaded.
#[derive(Debug)]
struct Image {
    identifier: Arc<str>,
    patches: Result<Patches, ProcessorError>,
}

/// An item of a request: without an image if the client names it only by its
/// `uuid` or with an empty URL.
#[derive(Debug)]
pub(crate) struct Loaded {
    image: Option<Image>,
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
        let has_uuid = item.uuid.is_some();
        let image = match item.url.filter(|url| !url.is_empty()) {
            Some(url) => Some(self.load_image(url, item.uuid, budget).await?),
            None => None,
        };
        Ok(Loaded { image, has_uuid })
    }

    async fn load_image(
        &self,
        url: String,
        uuid: Option<String>,
        budget: &Arc<Budget>,
    ) -> Result<Image, Failure> {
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
            let named = uuid.as_deref().map_or(Named::File(&data), Named::Uuid);
            let identifier = named.identifier();
            drop(data);
            let patches = processor.run(&image);
            Ok(Image {
                identifier,
                patches,
            })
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
        let is_nothing = |item: &Loaded| item.image.is_none() && !item.has_uuid;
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
        if let Some(place) = items.iter().position(|item| item.image.is_none()) {
            return Err(ClientError::new(format!(
                "Cache miss for image at index {place} but data is not provided."
            ))
            .into());
        }
        let images = items.into_iter().filter_map(|item| item.image);
        let images: Vec<(Arc<str>, Patches)> = images
            .map(|image| match image.patches {
                Ok(patches) => Ok((image.identifier, patches)),
                Err(ProcessorError::Image(message)) => Err(ClientError::new(message).into()),
                Err(ProcessorError::Internal(message)) => Err(Failure::Internal(message)),
            })
            .collect::<Result<_, _>>()?;
        let counts = images.iter().map(|(_, p)| self.processor.tokens(p));
        let counts: Vec<usize> = counts.collect();
        let marks = Marks::new(tokenizer, self.processor.placeholder())?;
        let (mut ids, offsets) = marks.expand(tokenizer, ids, &counts)?;
        let mut images: Vec<PromptImage> = images
            .into_iter()
            .zip(offsets)
            .zip(counts)
            .map(|(((identifier, patches), offset), tokens)| PromptImage {
                identifier,
                offset,
                tokens,
                frame: marks.frame.map_or(0, |_| 1),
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

/// The special tokens that stand for an image.
#[derive(Debug, Clone, Copy)]
struct Marks {
    names: Placeholder,
    token: u32,
    frame: Option<[u32; 2]>,
}

impl Marks {
    fn new(tokenizer: &Tokenizer, names: Placeholder) -> Result<Self, Failure> {
        let id = |name: &str| {
            let id = tokenizer.special_id(name);
            id.ok_or_else(|| Failure::Internal(format!("no token {name}")))
        };
        let frame = match names.frame {
            Some([start, end]) => Some([id(start)?, id(end)?]),
            None => None,
        };
        Ok(Self {
            names,
            token: id(names.token)?,
            frame,
        })
    }

    /// Adds the tokens for an image of `count` embeddings.
    fn push(&self, ids: &mut Vec<u32>, count: usize) {
        ids.extend(self.frame.map(|[start, _]| start));
        ids.resize(ids.len() + count, self.token);
        ids.extend(self.frame.map(|[_, end]| end));
    }

    /// `_apply_prompt_updates`: the n-th placeholder becomes the tokens for
    /// the n-th image. Returns the prompt and where each image starts.
    fn expand(
        &self,
        tokenizer: &Tokenizer,
        ids: Vec<u32>,
        counts: &[usize],
    ) -> Result<(Vec<u32>, Vec<usize>), Failure> {
        let places: Vec<usize> = (ids.iter().enumerate())
            .filter(|(_, &id)| id == self.token)
            .map(|(place, _)| place)
            .take(counts.len())
            .collect();
        if places.len() < counts.len() {
            return self.expand_text(tokenizer, &ids, counts);
        }
        let more = counts.iter().map(|count| count + 2).sum::<usize>();
        let mut expanded = Vec::with_capacity(ids.len() + more);
        let mut offsets = Vec::with_capacity(counts.len());
        let mut rest = 0;
        for (&place, &count) in places.iter().zip(counts) {
            expanded.extend_from_slice(&ids[rest..place]);
            offsets.push(expanded.len());
            self.push(&mut expanded, count);
            rest = place + 1;
        }
        expanded.extend_from_slice(&ids[rest..]);
        Ok((expanded, offsets))
    }

    /// `_apply_prompt_updates_via_text`: truncation has cut placeholders off,
    /// so the reference looks for them in the text of the prompt. It finds
    /// some only if a message itself writes one out, and then makes tokens of
    /// the whole text again.
    fn expand_text(
        &self,
        tokenizer: &Tokenizer,
        ids: &[u32],
        counts: &[usize],
    ) -> Result<(Vec<u32>, Vec<usize>), Failure> {
        let text = tokenizer
            .decode(ids)
            .map_err(|id| Failure::Internal(format!("token id {id}")))?;
        let [start, end] = self.names.frame.unwrap_or_default();
        let mut parts = text.splitn(counts.len() + 1, self.names.token);
        let mut expanded = parts.next().unwrap_or_default().to_owned();
        for (item, &count) in counts.iter().enumerate() {
            let Some(part) = parts.next() else {
                return Err(Failure::Internal(format!(
                    "Failed to apply prompt replacement for mm_items['image'][{item}]"
                )));
            };
            expanded.push_str(start);
            expanded.push_str(&self.names.token.repeat(count));
            expanded.push_str(end);
            expanded.push_str(part);
        }
        let ids = tokenizer.encode(&expanded, true)?;
        // `_find_mm_placeholders`: the first place after the image before that
        // has all tokens of the image.
        let mut offsets = Vec::with_capacity(counts.len());
        let mut next = 0;
        for &count in counts {
            let mut tokens = Vec::with_capacity(count + 2);
            self.push(&mut tokens, count);
            let mut places = ids[next..].windows(tokens.len().max(1));
            let start = places.position(|place| place == tokens);
            let start = next + start.unwrap_or(ids.len() - next);
            offsets.push(start);
            next = (start + tokens.len()).min(ids.len());
        }
        Ok((ids, offsets))
    }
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
        let end = image.end();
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

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use vllm_text::params::{TokenizeRequest, TruncationSide};

    use super::*;

    #[test]
    fn a_uuid_stands_for_the_file() {
        let file = |data: &[u8]| Named::File(data).identifier();
        let uuid = |uuid: &str| Named::Uuid(uuid).identifier();
        assert_eq!(file(b"a"), file(b"a"));
        assert_ne!(file(b"a"), file(b"b"));
        assert_eq!(uuid("a"), uuid("a"));
        assert_ne!(uuid("a"), uuid(""));
        // A name is not the file that reads like it.
        assert_ne!(uuid("a"), file(b"a"));
    }

    #[test]
    fn work_keeps_its_slot_to_its_end() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let slots = Arc::new(Semaphore::new(1));
            let (go, wait) = std::sync::mpsc::channel();
            let work = in_background(&slots, move || wait.recv().is_ok());
            // Nobody waits for it any longer.
            let given_up = tokio::time::timeout(Duration::from_millis(20), work).await;
            assert!(given_up.is_err());
            assert_eq!(slots.available_permits(), 0);
            go.send(()).unwrap();
            assert!(in_background(&slots, || true).await.unwrap());
            assert_eq!(slots.available_permits(), 1);
        });
    }

    /// What is left of ten tokens, of which the image has those from 3 to 7,
    /// and where the image is then.
    fn truncated(keep: i64, side: TruncationSide) -> Result<(Vec<u32>, usize), String> {
        let bare = truncated_with(0, keep, side);
        assert_eq!(bare, truncated_with(1, keep, side));
        bare
    }

    /// [`truncated`] for an image with `frame` of its tokens at each end.
    fn truncated_with(
        frame: usize,
        keep: i64,
        side: TruncationSide,
    ) -> Result<(Vec<u32>, usize), String> {
        let params = TokenizeParams::new(TokenizeRequest {
            truncate_prompt_tokens: Some(keep),
            truncation_side: Some(side),
            ..TokenizeRequest::default()
        });
        let mut ids: Vec<u32> = (0..10).collect();
        let mut images = [PromptImage {
            identifier: "".into(),
            offset: 3,
            tokens: 4 - 2 * frame,
            frame,
            patches: Arc::new(Patches {
                grid: [1, 4, 4],
                pixels: Vec::new(),
            }),
        }];
        truncate(&mut ids, &mut images, &params.unwrap()).map_err(|e| e.to_string())?;
        Ok((ids, images[0].offset))
    }

    #[test]
    fn a_truncated_prompt_keeps_whole_images() {
        use TruncationSide::{Left, Right};
        assert_eq!(truncated(10, Left), Ok(((0..10).collect(), 3)));
        assert_eq!(truncated(8, Left), Ok(((2..10).collect(), 1)));
        // The image is the first of what is left, or the last.
        assert_eq!(truncated(7, Left), Ok(((3..10).collect(), 0)));
        assert_eq!(truncated(7, Right), Ok(((0..7).collect(), 3)));
        for side in [Left, Right] {
            let refused = truncated(6, side).unwrap_err();
            assert!(
                refused.contains("spans tokens 3 to 7 of the 10-token"),
                "{refused}"
            );
        }
    }
}
