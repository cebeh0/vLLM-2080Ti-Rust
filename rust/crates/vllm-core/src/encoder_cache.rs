// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Which image embeddings the worker holds (`v1/core/encoder_cache_manager.py`).
//!
//! An embedding stays while a request refers to it, and after that until its
//! space is needed: a later request with the same image then runs no vision
//! tower for it. The cache counts in embeddings, one for each token an image
//! takes in the prompt. This is bookkeeping only; the worker keeps the
//! tensors and drops those that [`EncoderCacheManager::take_freed`] names.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::Arc;

use crate::request::{PromptSpan, Request};

/// An embedding in the cache.
#[derive(Clone, Debug, Default)]
struct Entry {
    embeds: usize,
    /// The requests that refer to it. Without any it is in `freeable`.
    requests: BTreeSet<String>,
}

/// What a request refers to.
#[derive(Clone, Debug, Default)]
struct References {
    /// The places of its images among the images of the request.
    inputs: BTreeSet<usize>,
    /// How many of them have the same embedding.
    uses: BTreeMap<Arc<str>, usize>,
}

#[derive(Clone, Debug)]
pub struct EncoderCacheManager {
    size: usize,
    /// Space that no embedding takes.
    free: usize,
    /// That, and what embeddings take that nobody refers to.
    reclaimable: usize,
    cached: HashMap<Arc<str>, Entry>,
    requests: HashMap<String, References>,
    /// Embeddings nobody refers to, the first of them to go first.
    freeable: VecDeque<Arc<str>>,
    /// Embeddings that went since the last [`EncoderCacheManager::take_freed`].
    freed: Vec<Arc<str>>,
}

impl EncoderCacheManager {
    pub fn new(size: usize) -> Self {
        Self {
            size,
            free: size,
            reclaimable: size,
            cached: HashMap::new(),
            requests: HashMap::new(),
            freeable: VecDeque::new(),
            freed: Vec::new(),
        }
    }

    pub fn size(&self) -> usize {
        self.size
    }

    /// `num_free_slots` and `num_freeable_slots`.
    pub fn space(&self) -> (usize, usize) {
        (self.free, self.reclaimable)
    }

    /// The embeddings nobody refers to, the first of them to go first.
    pub fn freeable(&self) -> impl Iterator<Item = &str> {
        self.freeable.iter().map(|identifier| &**identifier)
    }

    /// The size of a cached embedding (`get_cached_num_encoder_embeds`).
    pub fn cached_embeds(&self, identifier: &str) -> Option<usize> {
        self.cached.get(identifier).map(|entry| entry.embeds)
    }

    /// Whether the embedding of image `input` is there; the request then
    /// refers to it (`check_and_update_cache`).
    pub fn check_and_update(&mut self, request: &Request, input: usize) -> bool {
        let identifier = &request.images()[input].identifier;
        let Some(entry) = self.cached.get_mut(identifier) else {
            return false;
        };
        if entry.requests.is_empty() {
            self.freeable.retain(|other| other != identifier);
            self.reclaimable -= entry.embeds;
        }
        entry.requests.insert(request.request_id.clone());
        self.refer(request, input);
        true
    }

    /// Whether there is space for the embedding of `image` besides
    /// `scheduled` others of this step, within the step's `budget`. Makes the
    /// space if need be (`can_allocate`).
    pub fn can_allocate(&mut self, image: &PromptSpan, budget: usize, scheduled: usize) -> bool {
        if image.length > budget {
            return false;
        }
        let needed = image.length + scheduled;
        if needed <= self.free {
            return true;
        }
        if needed > self.reclaimable {
            return false;
        }
        while needed > self.free {
            let Some(oldest) = self.freeable.pop_front() else {
                return false;
            };
            if let Some(entry) = self.cached.remove(&oldest) {
                self.free += entry.embeds;
            }
            self.freed.push(oldest);
        }
        true
    }

    /// Takes the space for the embedding of image `input`, which
    /// [`EncoderCacheManager::can_allocate`] has found (`allocate`).
    pub fn allocate(&mut self, request: &Request, input: usize) {
        let image = &request.images()[input];
        let entry = self
            .cached
            .entry(image.identifier.clone())
            .or_insert_with(|| Entry {
                embeds: image.length,
                requests: BTreeSet::new(),
            });
        debug_assert_eq!(entry.embeds, image.length);
        debug_assert!(self.free >= image.length && self.reclaimable >= image.length);
        entry.requests.insert(request.request_id.clone());
        self.free -= image.length;
        self.reclaimable -= image.length;
        self.refer(request, input);
    }

    fn refer(&mut self, request: &Request, input: usize) {
        let references = self.requests.entry(request.request_id.clone()).or_default();
        if references.inputs.insert(input) {
            let identifier = request.images()[input].identifier.clone();
            *references.uses.entry(identifier).or_default() += 1;
        }
    }

    /// The images of a request whose embeddings it refers to, in the order of
    /// the prompt.
    fn inputs_of(&self, request_id: &str) -> Vec<usize> {
        self.requests
            .get(request_id)
            .map(|references| references.inputs.iter().copied().collect())
            .unwrap_or_default()
    }

    /// The request no longer needs image `input` (`free_encoder_input`). It
    /// refers to an embedding once, however many of its images have it: it
    /// lets go with the last of them.
    fn free_input(&mut self, request: &Request, input: usize) {
        let id = &request.request_id;
        let identifier = &request.images()[input].identifier;
        if let Some(references) = self.requests.get_mut(id) {
            if references.inputs.remove(&input) {
                if let Some(uses) = references.uses.get_mut(identifier) {
                    *uses -= 1;
                    if *uses > 0 {
                        return;
                    }
                }
                references.uses.remove(identifier);
                if references.inputs.is_empty() {
                    self.requests.remove(id);
                }
            }
        }
        let Some(entry) = self.cached.get_mut(identifier) else {
            return;
        };
        if entry.requests.remove(id) && entry.requests.is_empty() {
            self.freeable.push_back(identifier.clone());
            self.reclaimable += entry.embeds;
        }
    }

    /// The request goes, or starts over (`free`).
    ///
    /// The reference goes through a Python set of the images; which of
    /// several embeddings is the first to go later follows from its order.
    /// Here it is that of the prompt.
    pub fn free(&mut self, request: &Request) {
        for input in self.inputs_of(&request.request_id) {
            self.free_input(request, input);
        }
    }

    /// `_free_encoder_inputs` of the scheduler: the request no longer needs
    /// the images within its first `done` tokens, which are in the KV cache.
    /// In the order of the prompt, as [`EncoderCacheManager::free`].
    pub fn free_before(&mut self, request: &Request, done: usize) {
        for input in self.inputs_of(&request.request_id) {
            if request.images()[input].end() <= done {
                self.free_input(request, input);
            }
        }
    }

    /// The embeddings that went since the last call, but for those that came
    /// back since (`get_freed_mm_hashes`).
    pub fn take_freed(&mut self) -> Vec<Arc<str>> {
        let freed = std::mem::take(&mut self.freed);
        (freed.into_iter())
            .filter(|identifier| !self.cached.contains_key(identifier))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::request::StopParams;

    /// A request with images of (name, tokens), one text token before each.
    fn request(id: &str, images: &[(&str, usize)]) -> Request {
        let mut spans = Vec::new();
        let mut at = 0;
        for &(name, length) in images {
            spans.push(PromptSpan {
                identifier: name.into(),
                offset: at + 1,
                length,
            });
            at += 1 + length;
        }
        let stop = StopParams::max_tokens(1);
        Request::new(id, vec![0; at + 1], stop, None, None, None).with_images(spans)
    }

    fn names(freed: &[Arc<str>]) -> Vec<&str> {
        freed.iter().map(|name| &**name).collect()
    }

    #[test]
    fn embeddings_stay_until_their_space_is_needed() {
        let mut cache = EncoderCacheManager::new(100);
        let a = request("a", &[("x", 40), ("y", 40)]);
        assert!(!cache.check_and_update(&a, 0));
        assert!(cache.can_allocate(&a.images()[0], 100, 0));
        cache.allocate(&a, 0);
        assert!(cache.can_allocate(&a.images()[1], 60, 0));
        cache.allocate(&a, 1);
        assert_eq!(cache.space(), (20, 20));
        // Too large for the step, too large for the cache.
        let b = request("b", &[("z", 30)]);
        assert!(!cache.can_allocate(&b.images()[0], 29, 0));
        assert!(!cache.can_allocate(&b.images()[0], 100, 0));
        cache.free(&a);
        assert_eq!(cache.space(), (20, 100));
        assert!(cache.take_freed().is_empty());
        // The oldest goes, and only as much as needed.
        assert!(cache.can_allocate(&b.images()[0], 100, 0));
        assert_eq!(names(&cache.take_freed()), ["x"]);
        cache.allocate(&b, 0);
        assert_eq!(cache.space(), (30, 70));
        // Somebody refers to it again: it cannot go.
        let c = request("c", &[("y", 40), ("v", 60)]);
        assert!(cache.check_and_update(&c, 0));
        assert_eq!(cache.space(), (30, 30));
        assert!(!cache.can_allocate(&c.images()[1], 100, 0));
    }

    #[test]
    fn a_repeated_image_goes_with_its_last_place() {
        let mut cache = EncoderCacheManager::new(100);
        let a = request("a", &[("x", 10), ("y", 10), ("x", 10)]);
        assert!(cache.can_allocate(&a.images()[0], 100, 0));
        assert!(cache.can_allocate(&a.images()[1], 90, 10));
        cache.allocate(&a, 0);
        cache.allocate(&a, 1);
        assert!(cache.check_and_update(&a, 2));
        assert_eq!(cache.space(), (80, 80));
        cache.free_before(&a, 21);
        assert_eq!(cache.space(), (80, 80), "the end of y is at 22");
        cache.free_before(&a, 22);
        assert_eq!(cache.space(), (80, 90), "x is still needed");
        cache.free_before(&a, 33);
        assert_eq!(cache.space(), (80, 100));
        assert!(cache.requests.is_empty(), "nothing stays of a request");
        cache.free(&a);
        assert_eq!(cache.space(), (80, 100));
    }

    #[test]
    fn what_comes_back_in_the_same_step_stays_with_the_worker() {
        let mut cache = EncoderCacheManager::new(20);
        let a = request("a", &[("x", 10), ("y", 10)]);
        for input in 0..2 {
            assert!(cache.can_allocate(&a.images()[input], 20, 0));
            cache.allocate(&a, input);
        }
        cache.free(&a);
        let b = request("b", &[("z", 20)]);
        assert!(cache.can_allocate(&b.images()[0], 20, 0));
        assert!(cache.can_allocate(&a.images()[1], 20, 0));
        cache.allocate(&a, 1);
        assert_eq!(names(&cache.take_freed()), ["x"]);
        assert!(cache.take_freed().is_empty());
    }
}
