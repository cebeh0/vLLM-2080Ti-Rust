// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! What rank 0 sends the other ranks, as bytes: the plan of each step, and
//! the end of the run. The reference's executor hands the scheduler output
//! to its workers over a shared-memory queue that the workers poll; the port
//! sends it down the process group's sockets ([`vllm_sys::dist::ProcessGroup::broadcast`]
//! from rank 0), where an idle rank blocks in its read.
//!
//! The encoding is the port's own: little-endian integers, strings and lists
//! with a length in front, token ids as 32-bit integers and a request's
//! sampling parameters as JSON ([`SamplingParams::to_json`]). The patches of
//! an image go with the step that embeds it, not with the request.

use std::sync::Arc;

use serde_json::Value as Json;
use vllm_media::processor::Patches;
use vllm_model::sampler::SamplingParams;
use vllm_sys::{Error, Result};

use crate::images::{EncodeImage, RequestImage};
use crate::runner::{CachedRequest, NewRequest, StepPlan, ZeroBlocks};

/// A message of rank 0 to the other ranks.
#[derive(Debug, Clone, PartialEq)]
pub enum RankMessage {
    /// Run this step.
    Step(Box<StepPlan>),
    /// The engine stopped: leave the loop.
    Shutdown,
}

const STEP: u8 = 0;
const SHUTDOWN: u8 = 1;

struct Writer(Vec<u8>);

impl Writer {
    fn u8(&mut self, v: u8) {
        self.0.push(v);
    }

    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }

    fn i64(&mut self, v: i64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }

    fn len(&mut self, n: usize) {
        self.u64(n as u64);
    }

    fn bool(&mut self, v: bool) {
        self.u8(u8::from(v));
    }

    fn str(&mut self, s: &str) {
        self.bytes(s.as_bytes());
    }

    fn strs(&mut self, items: &[String]) {
        self.len(items.len());
        for s in items {
            self.str(s);
        }
    }

    /// Token or block ids, which fit 32 bits.
    fn ids(&mut self, ids: impl ExactSizeIterator<Item = i64>) -> Result<()> {
        self.len(ids.len());
        for id in ids {
            let id =
                i32::try_from(id).map_err(|_| Error::new(format!("id {id} beyond 32 bits")))?;
            self.0.extend_from_slice(&id.to_le_bytes());
        }
        Ok(())
    }

    fn bytes(&mut self, bytes: &[u8]) {
        self.len(bytes.len());
        self.0.extend_from_slice(bytes);
    }

    fn tokens(&mut self, tokens: &[i64]) -> Result<()> {
        self.ids(tokens.iter().copied())
    }

    fn blocks(&mut self, groups: &[Vec<i32>]) -> Result<()> {
        self.len(groups.len());
        for ids in groups {
            self.ids(ids.iter().map(|&b| i64::from(b)))?;
        }
        Ok(())
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .at
            .checked_add(n)
            .filter(|&end| end <= self.bytes.len())
            .ok_or_else(|| Error::new(format!("a plan cut off at byte {}", self.at)))?;
        let out = &self.bytes[self.at..end];
        self.at = end;
        Ok(out)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut out = [0u8; N];
        out.copy_from_slice(self.take(N)?);
        Ok(out)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.array::<1>()?[0])
    }

    fn i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.array()?))
    }

    /// A length, checked against the bytes left at `unit` bytes per item.
    fn len(&mut self, unit: usize) -> Result<usize> {
        let n = u64::from_le_bytes(self.array()?);
        usize::try_from(n)
            .ok()
            .filter(|&n| n.saturating_mul(unit.max(1)) <= self.bytes.len() - self.at)
            .ok_or_else(|| Error::new(format!("a plan with a list of {n} at byte {}", self.at)))
    }

    fn bool(&mut self) -> Result<bool> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            v => Err(Error::new(format!("flag {v} in a plan"))),
        }
    }

    fn str(&mut self) -> Result<String> {
        String::from_utf8(self.bytes()?)
            .map_err(|_| Error::new("a plan with a string that is not UTF-8"))
    }

    fn strs(&mut self) -> Result<Vec<String>> {
        let n = self.len(8)?;
        (0..n).map(|_| self.str()).collect()
    }

    fn ids(&mut self) -> Result<Vec<i32>> {
        let n = self.len(4)?;
        let bytes = self.take(n * 4)?;
        Ok(bytes
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    fn bytes(&mut self) -> Result<Vec<u8>> {
        let n = self.len(1)?;
        Ok(self.take(n)?.to_vec())
    }

    fn tokens(&mut self) -> Result<Vec<i64>> {
        Ok(self.ids()?.into_iter().map(i64::from).collect())
    }

    fn blocks(&mut self) -> Result<Vec<Vec<i32>>> {
        let n = self.len(8)?;
        (0..n).map(|_| self.ids()).collect()
    }
}

fn write_new(w: &mut Writer, r: &NewRequest) -> Result<()> {
    w.str(&r.id);
    w.tokens(&r.prefill_token_ids)?;
    w.i64(r.prompt_len);
    w.len(r.images.len());
    for image in &r.images {
        w.str(&image.identifier);
        w.i64(image.offset);
        for patches in image.grid {
            w.i64(patches);
        }
    }
    w.str(&serde_json::to_string(&r.params.to_json()?).map_err(|e| Error::new(e.to_string()))?);
    w.blocks(&r.block_ids)?;
    w.i64(r.num_computed_tokens);
    match &r.forced_output {
        None => w.bool(false),
        Some(tokens) => {
            w.bool(true);
            w.tokens(tokens)?;
        }
    }
    w.bool(r.record);
    Ok(())
}

fn read_new(r: &mut Reader<'_>) -> Result<NewRequest> {
    let id = r.str()?;
    let prefill_token_ids = r.tokens()?;
    let prompt_len = r.i64()?;
    let n = r.len(40)?;
    let images = (0..n)
        .map(|_| {
            Ok(RequestImage {
                identifier: r.str()?.into(),
                offset: r.i64()?,
                grid: [r.i64()?, r.i64()?, r.i64()?],
            })
        })
        .collect::<Result<_>>()?;
    let params: Json = serde_json::from_str(&r.str()?)
        .map_err(|e| Error::new(format!("sampling parameters of {id} in a plan: {e}")))?;
    let params = SamplingParams::from_json(&params)?;
    let block_ids = r.blocks()?;
    let num_computed_tokens = r.i64()?;
    let forced_output = if r.bool()? { Some(r.tokens()?) } else { None };
    let record = r.bool()?;
    Ok(NewRequest {
        id,
        prefill_token_ids,
        prompt_len,
        images,
        params,
        block_ids,
        num_computed_tokens,
        forced_output,
        record,
    })
}

fn write_encode(w: &mut Writer, image: &EncodeImage) {
    w.str(&image.identifier);
    for patches in image.patches.grid {
        w.len(patches);
    }
    w.bytes(&image.patches.pixels);
}

fn read_encode(r: &mut Reader<'_>) -> Result<EncodeImage> {
    let identifier = r.str()?.into();
    let mut grid = [0; 3];
    for patches in &mut grid {
        // Each patch has its pixels in the message.
        *patches = r.len(1)?;
    }
    let pixels = r.bytes()?;
    Ok(EncodeImage {
        identifier,
        patches: Arc::new(Patches { grid, pixels }),
    })
}

/// The bytes of [`RankMessage::Shutdown`].
pub fn encode_shutdown() -> Vec<u8> {
    vec![SHUTDOWN]
}

/// The bytes of [`RankMessage::Step`] with `plan`.
pub fn encode_step(plan: &StepPlan) -> Result<Vec<u8>> {
    let mut w = Writer(Vec::new());
    w.u8(STEP);
    w.len(plan.new.len());
    for r in &plan.new {
        write_new(&mut w, r)?;
    }
    w.len(plan.cached.len());
    for c in &plan.cached {
        w.str(&c.id);
        w.i64(c.num_computed_tokens);
        match &c.new_block_ids {
            None => w.bool(false),
            Some(groups) => {
                w.bool(true);
                w.blocks(groups)?;
            }
        }
    }
    w.len(plan.num_scheduled_tokens.len());
    for (id, n) in &plan.num_scheduled_tokens {
        w.str(id);
        w.i64(*n);
    }
    w.len(plan.num_draft_tokens.len());
    for (id, n) in &plan.num_draft_tokens {
        w.str(id);
        w.i64(*n);
    }
    w.bool(plan.skip_drafts);
    w.strs(&plan.finished);
    w.strs(&plan.preempted);
    match &plan.zero_block_ids {
        None => w.bool(false),
        Some(ZeroBlocks::Shared(ids)) => {
            w.bool(true);
            w.bool(false);
            w.ids(ids.iter().map(|&b| i64::from(b)))?;
        }
        Some(ZeroBlocks::PerGroup(groups)) => {
            w.bool(true);
            w.bool(true);
            w.blocks(groups)?;
        }
    }
    w.len(plan.encode.len());
    for image in &plan.encode {
        write_encode(&mut w, image);
    }
    w.len(plan.free_images.len());
    for identifier in &plan.free_images {
        w.str(identifier);
    }
    Ok(w.0)
}

impl RankMessage {
    pub fn encode(&self) -> Result<Vec<u8>> {
        match self {
            Self::Shutdown => Ok(encode_shutdown()),
            Self::Step(plan) => encode_step(plan),
        }
    }

    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let mut r = Reader { bytes, at: 0 };
        let message = match r.u8()? {
            SHUTDOWN => Self::Shutdown,
            STEP => {
                let n = r.len(8)?;
                let new = (0..n).map(|_| read_new(&mut r)).collect::<Result<_>>()?;
                let n = r.len(8)?;
                let cached = (0..n)
                    .map(|_| {
                        let id = r.str()?;
                        let num_computed_tokens = r.i64()?;
                        let new_block_ids = if r.bool()? { Some(r.blocks()?) } else { None };
                        Ok(CachedRequest {
                            id,
                            num_computed_tokens,
                            new_block_ids,
                        })
                    })
                    .collect::<Result<_>>()?;
                let n = r.len(16)?;
                let num_scheduled_tokens = (0..n)
                    .map(|_| Ok((r.str()?, r.i64()?)))
                    .collect::<Result<_>>()?;
                let n = r.len(16)?;
                let num_draft_tokens = (0..n)
                    .map(|_| Ok((r.str()?, r.i64()?)))
                    .collect::<Result<_>>()?;
                let skip_drafts = r.bool()?;
                let finished = r.strs()?;
                let preempted = r.strs()?;
                let zero_block_ids = if !r.bool()? {
                    None
                } else if r.bool()? {
                    Some(ZeroBlocks::PerGroup(r.blocks()?))
                } else {
                    Some(ZeroBlocks::Shared(r.ids()?))
                };
                let n = r.len(40)?;
                let encode = (0..n).map(|_| read_encode(&mut r)).collect::<Result<_>>()?;
                let free_images = r.strs()?.into_iter().map(Arc::from).collect();
                Self::Step(Box::new(StepPlan {
                    new,
                    cached,
                    num_scheduled_tokens,
                    num_draft_tokens,
                    skip_drafts,
                    finished,
                    preempted,
                    zero_block_ids,
                    encode,
                    free_images,
                }))
            }
            tag => return Err(Error::new(format!("a message of kind {tag} for a rank"))),
        };
        if r.at != bytes.len() {
            return Err(Error::new(format!(
                "{} bytes after the end of a plan",
                bytes.len() - r.at
            )));
        }
        Ok(message)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan() -> StepPlan {
        let mut params = SamplingParams::default();
        params.temperature = 0.6;
        params.top_k = 20;
        params.stop_token_ids = vec![7];
        params.logprobs = Some(3);
        params.prompt_logprobs = Some(1);
        params.seed = Some(5);
        let params = params.finalize().unwrap();
        StepPlan {
            new: vec![
                NewRequest {
                    id: "a".to_owned(),
                    prefill_token_ids: vec![248_045, 1, 2, 3],
                    prompt_len: 3,
                    images: vec![
                        RequestImage {
                            identifier: "one".into(),
                            offset: 1,
                            grid: [1, 2, 4],
                        },
                        RequestImage {
                            identifier: "ä".into(),
                            offset: 1 << 40,
                            grid: [1, 64, 62],
                        },
                    ],
                    params: params.clone(),
                    block_ids: vec![vec![0, 0, 5], vec![9], vec![]],
                    num_computed_tokens: 2112,
                    forced_output: Some(vec![11, 12]),
                    record: true,
                },
                NewRequest {
                    id: "ü".to_owned(),
                    prefill_token_ids: vec![4],
                    prompt_len: 1,
                    images: Vec::new(),
                    params: SamplingParams::default(),
                    block_ids: vec![vec![1]],
                    num_computed_tokens: 0,
                    forced_output: None,
                    record: false,
                },
            ],
            cached: vec![
                CachedRequest {
                    id: "b".to_owned(),
                    num_computed_tokens: 77,
                    new_block_ids: Some(vec![vec![], vec![3]]),
                },
                CachedRequest {
                    id: "c".to_owned(),
                    num_computed_tokens: 1,
                    new_block_ids: None,
                },
            ],
            num_scheduled_tokens: vec![("b".to_owned(), 8), ("a".to_owned(), 4096)],
            num_draft_tokens: vec![("b".to_owned(), 7)],
            skip_drafts: true,
            finished: vec!["x".to_owned(), String::new()],
            preempted: vec!["y".to_owned()],
            zero_block_ids: Some(ZeroBlocks::Shared(vec![5, 3])),
            encode: vec![EncodeImage {
                identifier: "one".into(),
                patches: Arc::new(Patches {
                    grid: [1, 2, 4],
                    pixels: (0..=255).collect(),
                }),
            }],
            free_images: vec!["old".into(), "ä".into()],
        }
    }

    fn plan_with_group_pools() -> StepPlan {
        StepPlan {
            zero_block_ids: Some(ZeroBlocks::PerGroup(vec![vec![], vec![5, 3], vec![1]])),
            ..plan()
        }
    }

    #[test]
    fn plans_survive_the_trip_to_the_ranks() {
        for message in [
            RankMessage::Step(Box::new(plan())),
            RankMessage::Step(Box::new(plan_with_group_pools())),
            RankMessage::Step(Box::default()),
            RankMessage::Shutdown,
        ] {
            let bytes = message.encode().unwrap();
            assert_eq!(RankMessage::decode(&bytes).unwrap(), message);
        }
    }

    #[test]
    fn broken_plans_are_refused() {
        let bytes = RankMessage::Step(Box::new(plan())).encode().unwrap();
        for cut in [0, 1, 9, bytes.len() / 2, bytes.len() - 1] {
            assert!(RankMessage::decode(&bytes[..cut]).is_err(), "cut at {cut}");
        }
        let mut longer = bytes.clone();
        longer.push(0);
        assert!(RankMessage::decode(&longer).is_err());
        assert!(RankMessage::decode(&[9]).is_err());
        // A list longer than the bytes left is refused before it is read.
        let mut huge = vec![STEP];
        huge.extend_from_slice(&u64::MAX.to_le_bytes());
        assert!(RankMessage::decode(&huge).is_err());
        // Ids beyond 32 bits cannot be sent.
        let mut wide = plan();
        wide.new[0].prefill_token_ids.push(1 << 40);
        assert!(RankMessage::Step(Box::new(wide)).encode().is_err());
    }
}
