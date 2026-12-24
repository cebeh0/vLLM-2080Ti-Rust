// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Speculative decoding as the scheduler sees it: its settings, whether a
//! step has to make drafts, and the counts of verified drafts
//! (`v1/spec_decode/metrics.py`, `RequestSpecDecodeMetrics` in
//! `v1/metrics/stats.py`).

use crate::request::Request;

use super::{invalid, SchedError};

/// How much a request counts of its drafts
/// (`--per-request-spec-decode-metrics`; the launcher sets `detailed` with
/// DFlash).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DraftMetricsLevel {
    #[default]
    None,
    Summary,
    /// With the counts of every step.
    Detailed,
}

/// The settings of a drafter that proposes the same number of drafts in
/// every step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpecDecoding {
    /// `num_speculative_tokens`: the drafts of a step.
    pub num_tokens: usize,
    /// `num_lookahead_tokens`: the places in the KV cache the drafter writes
    /// after the tokens of a step.
    pub num_lookahead_tokens: usize,
    /// `num_prefill_lookahead_tokens`: how many tokens after a chunk the
    /// drafter reads.
    pub num_prefill_lookahead_tokens: usize,
    pub metrics: DraftMetricsLevel,
}

impl SpecDecoding {
    /// DFlash2 (`v1/worker/gpu/spec_decode/dflash/config.py`): its pass has a
    /// row for each draft and one more, and it reads the next token.
    pub fn dflash(num_tokens: usize, metrics: DraftMetricsLevel) -> Self {
        Self {
            num_tokens,
            num_lookahead_tokens: num_tokens + 1,
            num_prefill_lookahead_tokens: 1,
            metrics,
        }
    }

    /// Refuses what the scheduler cannot plan.
    pub(super) fn check(&self, max_num_batched_tokens: usize) -> Result<(), SchedError> {
        if self.num_tokens == 0 {
            return Err(invalid("speculative decoding without drafts"));
        }
        if self.num_prefill_lookahead_tokens > 1 {
            return Err(SchedError::Unsupported(
                "a drafter that reads more than the next token of a prefill".into(),
            ));
        }
        if max_num_batched_tokens <= self.num_lookahead_tokens {
            return Err(invalid(format!(
                "max_num_batched_tokens ({max_num_batched_tokens}) has no room for a token and {} \
                 of the drafter",
                self.num_lookahead_tokens
            )));
        }
        Ok(())
    }

    /// `max_num_draft_seqs`: the most requests the drafter's pass has room
    /// for, one row for each place it writes.
    pub(super) fn max_num_seqs(&self, max_num_batched_tokens: usize) -> usize {
        match self.num_lookahead_tokens {
            0 => usize::MAX,
            rows => max_num_batched_tokens / rows,
        }
    }
}

/// `_drafts_unused`: whether no step will verify the drafts made after a step
/// that computes `num_new_tokens` more of the request. A chunk that ends
/// before the request's last token samples nothing; and after a step that
/// reaches `max_tokens` even with every draft rejected there is none. (A stop
/// token cannot be foreseen.)
pub(super) fn unused(req: &Request, num_computed_tokens: usize, num_new_tokens: usize) -> bool {
    if num_computed_tokens + num_new_tokens < req.num_tokens() {
        return true;
    }
    // This step samples one token, and so does one still in flight.
    let sampled = 1 + usize::from(req.num_output_placeholders > 0);
    req.num_output_tokens() + sampled >= req.stop.max_tokens
}

/// The drafts of all requests since the start (`SpecDecodingStats`, summed
/// up as the server's counters are).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DraftTotals {
    /// Steps of a request that verified drafts.
    pub num_drafts: usize,
    pub num_draft_tokens: usize,
    pub num_accepted_tokens: usize,
    /// The accepted drafts by their place in the step.
    pub num_accepted_tokens_per_pos: Vec<usize>,
}

impl DraftTotals {
    pub(super) fn new(num_spec_tokens: usize) -> Self {
        Self {
            num_accepted_tokens_per_pos: vec![0; num_spec_tokens],
            ..Self::default()
        }
    }

    pub(super) fn observe(&mut self, num_draft_tokens: usize, num_accepted: usize) {
        self.num_drafts += 1;
        self.num_draft_tokens += num_draft_tokens;
        self.num_accepted_tokens += num_accepted;
        for count in self
            .num_accepted_tokens_per_pos
            .iter_mut()
            .take(num_accepted)
        {
            *count += 1;
        }
    }
}

/// The drafts of a request (`RequestSpecDecodeMetrics`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftMetrics {
    /// The request's steps by how many drafts they accepted, from none to
    /// all.
    pub histogram: Vec<usize>,
    pub num_draft_tokens: usize,
    /// The accepted drafts of each step, and
    pub per_step_accepted: Vec<usize>,
    /// how many it verified. Both only with [`DraftMetricsLevel::Detailed`].
    pub per_step_drafted: Vec<usize>,
}

impl DraftMetrics {
    pub(super) fn new(num_spec_tokens: usize) -> Self {
        Self {
            histogram: vec![0; num_spec_tokens + 1],
            num_draft_tokens: 0,
            per_step_accepted: Vec::new(),
            per_step_drafted: Vec::new(),
        }
    }

    pub(super) fn observe(&mut self, num_draft_tokens: usize, num_accepted: usize, detailed: bool) {
        if let Some(steps) = self.histogram.get_mut(num_accepted) {
            *steps += 1;
        }
        self.num_draft_tokens += num_draft_tokens;
        if detailed {
            self.per_step_accepted.push(num_accepted);
            self.per_step_drafted.push(num_draft_tokens);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dflash_writes_one_place_more_than_it_drafts() {
        let spec = SpecDecoding::dflash(7, DraftMetricsLevel::Detailed);
        assert_eq!(spec.num_lookahead_tokens, 8);
        assert_eq!(spec.num_prefill_lookahead_tokens, 1);
        assert_eq!(spec.max_num_seqs(4096), 512);
    }

    #[test]
    fn settings_the_scheduler_cannot_plan_are_refused() {
        let spec = SpecDecoding::dflash(7, DraftMetricsLevel::None);
        assert!(spec.check(9).is_ok());
        assert!(matches!(spec.check(8), Err(SchedError::Invalid(_))));
        let none = SpecDecoding::dflash(0, DraftMetricsLevel::None);
        assert!(matches!(none.check(4096), Err(SchedError::Invalid(_))));
        let far = SpecDecoding {
            num_prefill_lookahead_tokens: 2,
            ..spec
        };
        assert!(matches!(far.check(4096), Err(SchedError::Unsupported(_))));
    }

    #[test]
    fn drafts_are_counted_by_their_place() {
        let mut totals = DraftTotals::new(3);
        let mut detailed = DraftMetrics::new(3);
        let mut summary = DraftMetrics::new(3);
        for (drafts, accepted) in [(3, 3), (3, 0), (2, 1)] {
            totals.observe(drafts, accepted);
            detailed.observe(drafts, accepted, true);
            summary.observe(drafts, accepted, false);
        }
        assert_eq!((totals.num_drafts, totals.num_draft_tokens), (3, 8));
        assert_eq!(totals.num_accepted_tokens, 4);
        assert_eq!(totals.num_accepted_tokens_per_pos, [2, 1, 1]);
        assert_eq!(detailed.histogram, [1, 1, 0, 1]);
        assert_eq!(detailed.per_step_accepted, [3, 0, 1]);
        assert_eq!(detailed.per_step_drafted, [3, 3, 2]);
        // Without the steps, the same sums.
        assert_eq!(summary.histogram, detailed.histogram);
        assert_eq!(summary.num_draft_tokens, 8);
        assert!(summary.per_step_accepted.is_empty() && summary.per_step_drafted.is_empty());
    }
}
