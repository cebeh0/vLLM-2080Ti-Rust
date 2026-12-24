// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! What a step does for the images of a request
//! (`Scheduler._try_schedule_encoder_inputs`).

use crate::encoder_cache::EncoderCacheManager;
use crate::request::{PromptSpan, Request};

#[derive(Debug, Default)]
pub(super) struct ImagePlan {
    /// The images whose embeddings the step computes.
    pub inputs: Vec<usize>,
    /// Images that have the embedding of one of them.
    pub duplicates: Vec<usize>,
    /// The tokens the request gets: fewer if an image has to wait.
    pub num_new_tokens: usize,
    /// What the step can still compute, in embeddings.
    pub budget: usize,
    /// An image has the identifier of another one with a different size: the
    /// request cannot go on (`_reject_on_encoder_cache_embed_mismatch`).
    pub mismatch: bool,
}

/// Plans the images with tokens among the next `num_new_tokens` after the
/// first `num_computed_tokens`, and among the `lookahead` tokens after these,
/// which a drafter reads. An image is computed as a whole, in the step that
/// gets to its first token. One that the budget or the cache has no space for
/// ends the request's tokens before it.
///
/// The request refers to the embeddings found in the cache from here on,
/// whether or not the step then takes place, as in the reference.
pub(super) fn plan(
    cache: &mut EncoderCacheManager,
    req: &Request,
    num_computed_tokens: usize,
    num_new_tokens: usize,
    lookahead: usize,
    budget: usize,
) -> ImagePlan {
    let mut plan = ImagePlan {
        num_new_tokens,
        budget,
        ..ImagePlan::default()
    };
    if num_new_tokens == 0 {
        return plan;
    }
    let images = req.images();
    let mut scheduled = 0;
    let end = num_computed_tokens + num_new_tokens + lookahead;
    for i in PromptSpan::in_window(images, num_computed_tokens, end) {
        let image = &images[i];
        let same = (plan.inputs.iter())
            .map(|&other| &images[other])
            .find(|other| other.identifier == image.identifier);
        let known = match same {
            Some(other) => Some(other.length),
            None => cache.cached_embeds(&image.identifier),
        };
        if known.is_some_and(|embeds| embeds != image.length) {
            return ImagePlan {
                budget,
                mismatch: true,
                ..ImagePlan::default()
            };
        }
        if same.is_some() {
            plan.duplicates.push(i);
            continue;
        }
        if cache.check_and_update(req, i) {
            continue;
        }
        if !cache.can_allocate(image, plan.budget, scheduled) {
            // A prefix hit can end inside of an image: then there is nothing
            // before it to compute. An image that only the drafter reaches
            // leaves the tokens as they are.
            plan.num_new_tokens =
                num_new_tokens.min(image.offset.saturating_sub(num_computed_tokens));
            break;
        }
        scheduled += image.length;
        plan.budget -= image.length;
        plan.inputs.push(i);
    }
    plan
}

/// Takes the space for the embeddings of a plan that takes place
/// (`_allocate_encoder_inputs`).
pub(super) fn allocate(cache: &mut EncoderCacheManager, req: &Request, plan: &ImagePlan) {
    for &input in &plan.inputs {
        cache.allocate(req, input);
    }
    for &input in &plan.duplicates {
        cache.check_and_update(req, input);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::request::StopParams;

    #[test]
    fn an_image_is_planned_with_its_first_token() {
        let image = PromptSpan {
            identifier: "x".into(),
            offset: 3,
            length: 4,
        };
        let stop = StopParams::max_tokens(1);
        let req = Request::new("a", vec![0; 9], stop, None, None, None).with_images(vec![image]);
        let ahead = |computed, new, lookahead| {
            let mut cache = EncoderCacheManager::new(10);
            let plan = plan(&mut cache, &req, computed, new, lookahead, 10);
            assert_eq!(plan.num_new_tokens, new);
            plan.inputs
        };
        let inputs = |computed, new| ahead(computed, new, 0);
        assert!(inputs(0, 3).is_empty());
        assert_eq!(inputs(0, 4), [0]);
        assert_eq!(inputs(3, 1), [0]);
        // A prefix hit ends inside of the image.
        assert_eq!(inputs(6, 1), [0]);
        assert!(inputs(7, 2).is_empty());
        // Without tokens there is no image either.
        assert!(inputs(5, 0).is_empty());
        // A drafter reads the token after the step's last one.
        assert!(ahead(0, 2, 1).is_empty());
        assert_eq!(ahead(0, 3, 1), [0]);
        assert!(ahead(7, 1, 1).is_empty());
        // It does not hold back the tokens before an image without space.
        let mut full = EncoderCacheManager::new(10);
        let plan = plan(&mut full, &req, 0, 3, 1, 3);
        assert_eq!((plan.num_new_tokens, plan.inputs.len()), (3, 0));
    }
}
