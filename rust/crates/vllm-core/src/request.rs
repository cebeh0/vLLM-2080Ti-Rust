// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! A request as the scheduler and the KV-cache manager see it
//! (`vllm/v1/request.py`): its tokens, its progress and its block hashes.
//! Baustein 3 holds what the manager reads; the scheduler (Baustein 4) adds
//! sampling parameters and stop state.

use crate::kv::hash::{BlockHash, BlockHasher};

/// `RequestStatus` of the reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RequestStatus {
    Waiting,
    Running,
    Preempted,
    FinishedStopped,
    FinishedLengthCapped,
    FinishedAborted,
    FinishedIgnored,
    FinishedError,
}

impl RequestStatus {
    pub fn is_finished(self) -> bool {
        matches!(
            self,
            Self::FinishedStopped
                | Self::FinishedLengthCapped
                | Self::FinishedAborted
                | Self::FinishedIgnored
                | Self::FinishedError
        )
    }
}

#[derive(Clone, Debug)]
pub struct Request {
    pub request_id: String,
    all_token_ids: Vec<u32>,
    num_prompt_tokens: usize,
    /// Tokens whose KV is computed or scheduled (advanced at scheduling).
    pub num_computed_tokens: usize,
    /// Scheduled tokens whose step has not reported back yet (asynchronous
    /// scheduling).
    pub num_in_flight_tokens: usize,
    /// Sampled tokens scheduled but not yet appended (asynchronous
    /// scheduling).
    pub num_output_placeholders: usize,
    /// The block-aligned end of a shared prefix that a state group has not
    /// cached yet (`get_computed_blocks`), 0 if none.
    pub shared_prefix_boundary: usize,
    pub status: RequestStatus,
    /// Leading tokens that may be read from the prefix cache: `Some(0)` when
    /// the request skips cache reads, the first scored prompt row with prompt
    /// logprobs, `None` when unbounded.
    pub prefix_cache_hit_limit: Option<usize>,
    cache_salt: Option<String>,
    block_hashes: Vec<BlockHash>,
    hasher: Option<BlockHasher>,
}

impl Request {
    pub fn new(
        request_id: impl Into<String>,
        prompt_token_ids: Vec<u32>,
        cache_salt: Option<String>,
        prefix_cache_hit_limit: Option<usize>,
        hasher: Option<BlockHasher>,
    ) -> Self {
        let num_prompt_tokens = prompt_token_ids.len();
        let mut req = Self {
            request_id: request_id.into(),
            all_token_ids: prompt_token_ids,
            num_prompt_tokens,
            num_computed_tokens: 0,
            num_in_flight_tokens: 0,
            num_output_placeholders: 0,
            shared_prefix_boundary: 0,
            status: RequestStatus::Waiting,
            prefix_cache_hit_limit,
            cache_salt,
            block_hashes: Vec::new(),
            hasher,
        };
        req.update_block_hashes();
        req
    }

    /// Appends sampled tokens and hashes the blocks they complete.
    pub fn append_output_token_ids(&mut self, token_ids: &[u32]) {
        self.all_token_ids.extend_from_slice(token_ids);
        self.update_block_hashes();
    }

    fn update_block_hashes(&mut self) {
        if let Some(hasher) = &self.hasher {
            let new = hasher.hash_new_blocks(
                &self.all_token_ids,
                &self.block_hashes,
                self.cache_salt.as_deref(),
            );
            self.block_hashes.extend(new);
        }
    }

    pub fn num_tokens(&self) -> usize {
        self.all_token_ids.len()
    }

    pub fn num_prompt_tokens(&self) -> usize {
        self.num_prompt_tokens
    }

    pub fn num_output_tokens(&self) -> usize {
        self.all_token_ids.len() - self.num_prompt_tokens
    }

    pub fn all_token_ids(&self) -> &[u32] {
        &self.all_token_ids
    }

    pub fn block_hashes(&self) -> &[BlockHash] {
        &self.block_hashes
    }

    pub fn cache_salt(&self) -> Option<&str> {
        self.cache_salt.as_deref()
    }

    /// The longest prefix-cache hit allowed, optionally tightened by
    /// `bound`: the last token is always recomputed for its logits.
    pub fn get_max_cache_hit_length(&self, bound: Option<usize>) -> usize {
        let mut limit = self.num_tokens().saturating_sub(1);
        if let Some(l) = self.prefix_cache_hit_limit {
            limit = limit.min(l);
        }
        if let Some(b) = bound {
            limit = limit.min(b);
        }
        limit
    }
}
