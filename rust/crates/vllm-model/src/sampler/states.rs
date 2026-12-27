// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! `SamplingStates` (`v1/worker/gpu/sample/states.py`): temperature, top-k,
//! top-p, min-p, seed and the number of logprobs of every request slot.
//!
//! A request without a seed gets one at random. The reference draws it with
//! `np.random.randint` from NumPy's global generator (seeded with the
//! engine seed at start and also drawn from by the sampler warmup); the
//! port draws from a SplitMix64 stream seeded with the engine seed. Both
//! give every unseeded request an arbitrary 64-bit seed; they are not the
//! same seeds (`docs/rust-port/FINDINGS-PHASE3.md`, decision 1).

use vllm_sys::{Device, Result, Tensor};

use super::buffers::{len_i64, SlotValues};
use super::gumbel::{apply_min_p, apply_temperature};
use super::params::SamplingParams;
use crate::ops;
use crate::runtime::Runtime;

/// `NO_LOGPROBS`.
pub const NO_LOGPROBS: i32 = -1;

/// SplitMix64 (Steele, Lea, Flood 2014).
#[derive(Debug, Clone)]
pub struct SeedSource {
    state: u64,
}

impl SeedSource {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_seed(&mut self) -> i64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        i64::from_ne_bytes((z ^ (z >> 31)).to_ne_bytes())
    }
}

#[derive(Debug)]
pub struct SamplingStates {
    vocab_size: i64,
    pub temperature: SlotValues<f32>,
    pub top_k: SlotValues<i32>,
    pub top_p: SlotValues<f32>,
    pub min_p: SlotValues<f32>,
    pub seeds: SlotValues<i64>,
    seeds_set: Vec<bool>,
    num_logprobs: Vec<i32>,
    seed_source: SeedSource,
}

/// The int32 element of a top-k.
fn top_k_i32(k: i64) -> Result<i32> {
    i32::try_from(k).map_err(|_| vllm_sys::Error::new(format!("top_k {k} does not fit int32")))
}

impl SamplingStates {
    pub fn new(slots: usize, vocab_size: i64, engine_seed: u64, device: Device) -> Result<Self> {
        Ok(Self {
            vocab_size,
            temperature: SlotValues::new(slots, 0.0, device)?,
            // 0 is an invalid value for top_k and top_p.
            top_k: SlotValues::new(slots, top_k_i32(vocab_size)?, device)?,
            top_p: SlotValues::new(slots, 1.0, device)?,
            min_p: SlotValues::new(slots, 0.0, device)?,
            seeds: SlotValues::new(slots, 0, device)?,
            seeds_set: vec![false; slots],
            num_logprobs: vec![NO_LOGPROBS; slots],
            seed_source: SeedSource::new(engine_seed),
        })
    }

    /// `add_request`: whether the request's logits need processing.
    pub fn add_request(&mut self, slot: usize, params: &SamplingParams) -> Result<bool> {
        let temperature = params.temperature;
        let mut top_k = params.top_k;
        let top_p = params.top_p;
        let min_p = params.min_p;
        // float64 to float32 rounds to nearest, as NumPy's assignment.
        #[allow(clippy::cast_possible_truncation)]
        {
            self.temperature.host[slot] = temperature as f32;
            self.top_p.host[slot] = top_p as f32;
            self.min_p.host[slot] = min_p as f32;
        }
        if top_k <= 0 || top_k > self.vocab_size {
            top_k = self.vocab_size;
        }
        self.top_k.host[slot] = top_k_i32(top_k)?;
        self.seeds_set[slot] = params.seed.is_some();
        self.seeds.host[slot] = match params.seed {
            Some(seed) => seed,
            None => self.seed_source.next_seed(),
        };
        self.num_logprobs[slot] = match params.logprobs {
            None => NO_LOGPROBS,
            Some(-1) => i32::try_from(self.vocab_size)
                .map_err(|_| vllm_sys::Error::new("vocabulary does not fit int32"))?,
            Some(n) => {
                i32::try_from(n).map_err(|_| vllm_sys::Error::new(format!("{n} logprobs")))?
            }
        };
        Ok(temperature != 0.0
            && (temperature != 1.0 || min_p != 0.0 || top_k != self.vocab_size || top_p != 1.0))
    }

    pub fn apply_staged_writes(&mut self) -> Result<()> {
        self.temperature.upload()?;
        self.top_p.upload()?;
        self.top_k.upload()?;
        self.min_p.upload()?;
        self.seeds.upload()
    }

    pub fn apply_temperature(
        &self,
        rt: &Runtime,
        logits: &Tensor,
        expanded_idx_mapping: &Tensor,
        slots: &[usize],
    ) -> Result<()> {
        if slots
            .iter()
            .all(|&s| self.temperature.host[s] == 0.0 || self.temperature.host[s] == 1.0)
        {
            // No request requires temperature. Skip the kernel launch.
            return Ok(());
        }
        apply_temperature(rt, logits, expanded_idx_mapping, self.temperature.gpu())
    }

    pub fn apply_min_p(
        &self,
        rt: &Runtime,
        logits: &Tensor,
        expanded_idx_mapping: &Tensor,
        slots: &[usize],
    ) -> Result<()> {
        if slots.iter().all(|&s| self.min_p.host[s] == 0.0) {
            // No request uses min_p. Skip the kernel launch.
            return Ok(());
        }
        apply_min_p(rt, logits, expanded_idx_mapping, self.min_p.gpu())
    }

    /// `get_top_k_top_p`: the per-row top-k (int32) and top-p (float32) of
    /// the batch if any request uses them, and whether some row has top-p
    /// without top-k.
    pub fn get_top_k_top_p(
        &self,
        expanded_idx_mapping: &Tensor,
        slots: &[usize],
        vocab_size: i64,
    ) -> Result<(Option<Tensor>, Option<Tensor>, bool)> {
        let k_of = |s: usize| i64::from(self.top_k.host[s]);
        let p_of = |s: usize| self.top_p.host[s];
        let do_top_k = slots.iter().any(|&s| k_of(s) != self.vocab_size);
        let do_top_p = slots.iter().any(|&s| p_of(s) != 1.0);
        let top_k = if do_top_k {
            Some(ops::index(self.top_k.gpu(), &[Some(expanded_idx_mapping)])?)
        } else {
            None
        };
        let top_p = if do_top_p {
            Some(ops::index(self.top_p.gpu(), &[Some(expanded_idx_mapping)])?)
        } else {
            None
        };
        let has_topp_only_rows = do_top_p
            && slots
                .iter()
                .any(|&s| k_of(s) >= vocab_size && p_of(s) < 1.0);
        Ok((top_k, top_p, has_topp_only_rows))
    }

    /// `masks_logits`: whether min-p, top-k or top-p can set some of this
    /// request's logits to -inf.
    pub fn masks_logits(&self, slot: usize) -> bool {
        self.temperature.host[slot] != 0.0
            && (self.min_p.host[slot] != 0.0
                || i64::from(self.top_k.host[slot]) != self.vocab_size
                || self.top_p.host[slot] != 1.0)
    }

    pub fn any_greedy(&self, slots: &[usize]) -> bool {
        slots.iter().any(|&s| self.temperature.host[s] == 0.0)
    }

    pub fn any_explicit_seed(&self, slots: &[usize]) -> bool {
        slots.iter().any(|&s| self.seeds_set[s])
    }

    pub fn max_num_logprobs(&self, slots: &[usize]) -> i32 {
        slots
            .iter()
            .map(|&s| self.num_logprobs[s])
            .max()
            .unwrap_or(NO_LOGPROBS)
    }

    pub fn slots(&self) -> Result<i64> {
        len_i64(self.seeds_set.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitmix64_matches_the_reference_values() {
        // SplitMix64 with seed 1234567 (Vigna's reference implementation).
        let mut source = SeedSource::new(1_234_567);
        let expected: [u64; 3] = [
            6_457_827_717_110_365_317,
            3_203_168_211_198_807_973,
            9_817_491_932_198_370_423,
        ];
        for e in expected {
            assert_eq!(source.next_seed(), i64::from_ne_bytes(e.to_ne_bytes()));
        }
    }
}
