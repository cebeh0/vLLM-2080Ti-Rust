// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The top logprobs the completions API serves for a sampled token: the
//! engine's logprob dict (`v1/engine/logprobs.py`) and the serving layer's
//! cut (`entrypoints/openai/completion/serving.py`) over the sampler's
//! `compute_topk_scores` (raw-logprobs mode on the route).

/// The floor the serving layer clamps logprobs to (`max(lp, -9999.0)`).
const LOGPROB_FLOOR: f64 = -9999.0;

/// The request's columns of a sampled row as a dict, clamped to the floor,
/// as the server sends them. `append_logprobs_for_next_position` zips the
/// row with `num_logprobs + 1` ranks (all columns for -1, the whole
/// vocabulary): the row is as wide as the batch's largest request needs, so
/// it is cut first. In the dict a repeated token keeps its first place and
/// takes the later value.
pub(crate) fn served_entries(ids: &[i64], logprobs: &[f32], num_logprobs: i64) -> Vec<(i64, f64)> {
    let columns = usize::try_from(num_logprobs).map_or(ids.len(), |n| n + 1);
    let mut entries: Vec<(i64, f64)> = Vec::with_capacity(columns.min(ids.len()));
    for (&id, &lp) in ids.iter().zip(logprobs).take(columns) {
        let lp = f64::from(lp);
        match entries.iter_mut().find(|(t, _)| *t == id) {
            Some(entry) => entry.1 = lp,
            None => entries.push((id, lp)),
        }
    }
    for entry in &mut entries {
        entry.1 = entry.1.max(LOGPROB_FLOOR);
    }
    entries
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sampled_token_leads_and_is_not_repeated() {
        // Greedy: the sampled token is the first of the top-k.
        let ids = [220, 220, 19, 7];
        let lps = [-0.25f32, -0.25, -1.5, -20_000.0];
        assert_eq!(
            served_entries(&ids, &lps, 3),
            vec![(220, -0.25), (19, -1.5), (7, LOGPROB_FLOOR)]
        );
        // A sampled token outside the top-k keeps its place and all top-k
        // entries follow, up to num_logprobs + 1.
        let ids = [5, 1, 2, 3];
        let lps = [-9.0f32, -0.5, -1.0, -2.0];
        assert_eq!(
            served_entries(&ids, &lps, 2),
            vec![(5, -9.0), (1, -0.5), (2, -1.0)]
        );
        // A row wider than the request asked for (a neighbour in the batch
        // wants more): the sampled token among the request's own top tokens
        // is not replaced by a further one.
        let ids = [1, 1, 2, 3, 4];
        let lps = [-0.5f32, -0.5, -1.0, -2.0, -3.0];
        assert_eq!(served_entries(&ids, &lps, 2), vec![(1, -0.5), (2, -1.0)]);
        // -1: every column.
        assert_eq!(served_entries(&ids, &lps, -1).len(), 4);
        // f32 values widen exactly.
        let ids = [220];
        let lps = [-0.001_791_064_4_f32];
        assert_eq!(
            served_entries(&ids, &lps, 0)[0].1,
            f64::from(-0.001_791_064_4_f32)
        );
    }
}
