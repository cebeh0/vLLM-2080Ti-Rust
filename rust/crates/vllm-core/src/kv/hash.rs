// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Block hashes for prefix caching (`kv_cache_utils.get_request_block_hasher`,
//! `hash_block_tokens`, `generate_block_hash_extra_keys`).
//!
//! As in the reference, every full block of `hash_block_size` tokens gets a
//! hash chained over the whole prefix: SHA-256 of the parent's hash (a fixed
//! root for the first block), the block's tokens and its extra keys. The
//! encoding is the port's own (the reference hashes a pickle of a Python
//! tuple); PLAN §3 compares hit lengths and block lists, not hash values.
//! The extra keys on the served routes are the images with tokens in the block,
//! each with its place from the block's start, and the cache salt of the first
//! block.

use sha2::{Digest, Sha256};

use crate::request::PromptSpan;

/// The hash of one block of tokens and its whole prefix.
pub type BlockHash = [u8; 32];

/// A block hash with the KV-cache group it was cached for
/// (`BlockHashWithGroupId`): the same tokens are cached once per group.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct HashKey {
    pub hash: BlockHash,
    pub group: usize,
}

impl HashKey {
    pub fn new(hash: BlockHash, group: usize) -> Self {
        Self { hash, group }
    }
}

/// Computes the hashes of a request's full blocks
/// (`get_request_block_hasher` with no lookahead tokens).
#[derive(Clone, Debug)]
pub struct BlockHasher {
    block_size: usize,
    root: BlockHash,
}

impl BlockHasher {
    pub fn new(hash_block_size: usize) -> Self {
        assert!(hash_block_size > 0, "hash block size must be positive");
        // The parent of the first block (`NONE_HASH`, random per process in
        // the reference; fixed here, the hashes never leave the process).
        let root: BlockHash = Sha256::digest(b"vllm-rust/block-hash/none").into();
        Self {
            block_size: hash_block_size,
            root,
        }
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// The hashes of the full blocks of `tokens` after the `known` ones.
    /// `images` are sorted by place.
    pub fn hash_new_blocks(
        &self,
        tokens: &[u32],
        known: &[BlockHash],
        images: &[PromptSpan],
        cache_salt: Option<&str>,
    ) -> Vec<BlockHash> {
        let mut start = known.len() * self.block_size;
        let mut parent = known.last().copied().unwrap_or(self.root);
        let mut out = Vec::new();
        while start + self.block_size <= tokens.len() {
            let end = start + self.block_size;
            let mut h = Sha256::new();
            h.update(parent);
            h.update((self.block_size as u64).to_le_bytes());
            for &t in &tokens[start..end] {
                h.update(t.to_le_bytes());
            }
            // Extra keys, each after its kind: the images in the block, then
            // the cache salt on the first block only, if set.
            for image in &images[PromptSpan::in_window(images, start, end)] {
                h.update([2u8]);
                h.update((image.identifier.len() as u64).to_le_bytes());
                h.update(image.identifier.as_bytes());
                h.update((image.offset as i64 - start as i64).to_le_bytes());
            }
            match cache_salt {
                Some(salt) if start == 0 && !salt.is_empty() => {
                    h.update([1u8]);
                    h.update((salt.len() as u64).to_le_bytes());
                    h.update(salt.as_bytes());
                }
                _ => {}
            }
            h.update([0u8]);
            let hash: BlockHash = h.finalize().into();
            out.push(hash);
            parent = hash;
            start = end;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hashes_chain_over_full_blocks_only() {
        let hasher = BlockHasher::new(4);
        let tokens: Vec<u32> = (0..10).collect();
        let all = hasher.hash_new_blocks(&tokens, &[], &[], None);
        assert_eq!(all.len(), 2);
        // Appending computes only the new blocks, chained to the old ones.
        let first = hasher.hash_new_blocks(&tokens[..7], &[], &[], None);
        assert_eq!(first, all[..1]);
        let rest = hasher.hash_new_blocks(&tokens, &first, &[], None);
        assert_eq!(rest, all[1..]);
        // The last block counts as soon as it is full.
        assert_eq!(hasher.hash_new_blocks(&tokens[..8], &[], &[], None), all);
        // A different first block changes every later hash.
        let mut other = tokens.clone();
        other[0] = 99;
        let changed = hasher.hash_new_blocks(&other, &[], &[], None);
        assert_ne!(changed[1], all[1]);
        // The salt keys the first block and so the chain.
        let salted = hasher.hash_new_blocks(&tokens, &[], &[], Some("s"));
        assert_ne!(salted[0], all[0]);
        assert_ne!(salted[1], all[1]);
        let other = hasher.hash_new_blocks(&tokens, &[], &[], Some("t"));
        assert_ne!(salted[0], other[0]);
        assert_eq!(hasher.hash_new_blocks(&tokens, &[], &[], Some("")), all);
    }

    #[test]
    fn images_key_the_blocks_they_have_tokens_in() {
        let hasher = BlockHasher::new(4);
        let tokens = vec![7; 16];
        let image = |identifier: &str, offset, length| PromptSpan {
            identifier: identifier.into(),
            offset,
            length,
            frame: 0,
        };
        let hash = |images: &[PromptSpan]| hasher.hash_new_blocks(&tokens, &[], images, None);
        let plain = hash(&[]);
        let one = hash(&[image("a", 5, 3)]);
        assert_eq!(one[0], plain[0]);
        assert_ne!(one[1], plain[1]);
        // Another image in the same place, and the same one elsewhere.
        assert_ne!(hash(&[image("b", 5, 3)])[1], one[1]);
        assert_ne!(hash(&[image("a", 4, 3)])[1], one[1]);
        // The place counts, not the number of tokens in the block.
        assert_eq!(hash(&[image("a", 5, 2)])[1], one[1]);
        // One that goes on into the next block keys that one too.
        let long = hash(&[image("a", 5, 6)]);
        assert_eq!(long[1], one[1]);
        assert_ne!(long[2], one[2]);
        // Two images in one block, and blocks hashed later.
        let two = [image("a", 5, 1), image("b", 7, 4)];
        let all = hash(&two);
        assert_ne!(all[1], one[1]);
        let first = hasher.hash_new_blocks(&tokens[..9], &[], &two, None);
        assert_eq!(first, all[..2]);
        let rest = hasher.hash_new_blocks(&tokens, &first, &two, None);
        assert_eq!(rest, all[2..]);
    }
}
