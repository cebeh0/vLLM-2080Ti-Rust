# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Compares a candidate run of the parity set with several reference runs
(reference.py format), split at the QSA indexer budget (deviation A6,
docs/rust-port/FINDINGS-PHASE2.md section 1).

Up to the budget (prompt plus reference output at most --budget tokens) the
reference runs agree bitwise, and so must the candidate: identical prompt and
output token IDs, identical top logprobs and, with speculative decoding, the
same accepted and verified drafts in every step. Above it the prompt still has
to be the same, with as many tokens from the prefix cache and of images.

Above the budget `persistent_topk` makes the reference scatter against
itself. There the candidate counts as one more sample of the reference: per
prompt the script sets the candidate's distances to the references beside
the references' distances to each other. Two distances: the largest
|dlogprob| at output position 0 over the tokens both top-20 lists hold, and
the first output position where the token sequences part.

If the candidate is a sample like the others, every one of the
1 + 2 + ... + n pairs among n references plus candidate has the same chance
of being the farthest pair; n of the n(n+1)/2 pairs hold the candidate. So
the candidate is farthest in about a fraction 2/(n+1) of the prompts. The
script counts it and gives the binomial tail probability of a count at least
that high. A low tail probability means the candidate is farther from the
references than they are from each other. With speculative decoding it also
gives each run's accepted share of the drafts above the budget: other tokens
bring other drafts, so the shares only have to be near each other.

A request that samples without a seed draws other tokens in every process, so
neither part can judge it; it is listed and left to engine_compare.py
--unseeded. Only the records of engine_load.py carry the sampling settings.

Usage: spread.py CANDIDATE.jsonl REF.jsonl REF.jsonl [REF.jsonl ...] [--budget 2048]
Exit status 0 when every prompt up to the budget is bitwise equal and every
prompt of the references is in the candidate.
"""
import argparse
import itertools
import json
import math
import sys


def load(path: str) -> dict[str, dict]:
    with open(path, encoding="utf-8") as f:
        return {r["id"]: r for r in map(json.loads, f)}


def same_prompt(a: dict, b: dict) -> bool:
    """The prompt's token ids and, where both records have a usage, what it says
    of the prompt: tokens from the prefix cache and of images."""
    def of_prompt(record):
        return {k: v for k, v in record["usage"].items() if k.startswith("prompt_")}

    if a["prompt_token_ids"] != b["prompt_token_ids"] or a.get("images") != b.get("images"):
        return False
    return not (a.get("usage") and b.get("usage")) or of_prompt(a) == of_prompt(b)


def unseeded(r: dict) -> bool:
    body = r.get("body", {"temperature": 0})
    return body.get("temperature") != 0 and body.get("seed") is None


def logprob_dist0(a: dict, b: dict) -> float:
    """Largest |dlogprob| at output position 0 over tokens both list."""
    da, db = dict(map(tuple, a["top_logprobs"][0])), dict(map(tuple, b["top_logprobs"][0]))
    return max((abs(da[t] - db[t]) for t in da.keys() & db.keys()), default=math.inf)


def parting(a: dict, b: dict) -> int | None:
    """First output position where the sequences differ; None if equal."""
    oa, ob = a["output_token_ids"], b["output_token_ids"]
    first = next((i for i, (x, y) in enumerate(zip(oa, ob)) if x != y), None)
    if first is None and len(oa) != len(ob):
        first = min(len(oa), len(ob))
    return first


def accepted_share(records: list[dict]) -> str | None:
    steps = [step for r in records for step in r.get("drafts", ())]
    accepted, drafted = (sum(step[i] for step in steps) for i in (0, 1))
    return f"{accepted} of {drafted} ({100 * accepted / drafted:.1f} %)" if drafted else None


def binomial_tail(k: int, n: int, p: float) -> float:
    return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k, n + 1))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("candidate")
    ap.add_argument("refs", nargs="+")
    ap.add_argument("--budget", type=int, default=2048)
    args = ap.parse_args()
    if len(args.refs) < 2:
        ap.error("need at least two reference runs")
    cand = load(args.candidate)
    refs = [load(p) for p in args.refs]
    ok = True

    below, above = [], []
    for pid, r0 in refs[0].items():
        if pid not in cand:
            print(f"{pid}: missing in {args.candidate}")
            ok = False
            continue
        if unseeded(r0):
            print(f"{pid}: samples without a seed, not judged here")
            continue
        context = len(r0["prompt_token_ids"]) + len(r0["output_token_ids"])
        (below if context <= args.budget else above).append((pid, context))

    print(f"Up to {args.budget} tokens of context: candidate against every reference run")
    n_equal = 0
    for pid, context in below:
        c = cand[pid]
        same = all(
            same_prompt(c, r[pid])
            and c["output_token_ids"] == r[pid]["output_token_ids"]
            and c["top_logprobs"] == r[pid]["top_logprobs"]
            and c.get("drafts") == r[pid].get("drafts")
            for r in refs
        )
        n_equal += same
        if not same:
            ok = False
            print(f"  {pid:>24} {context:>7}  DIFF")
    print(f"  bitwise equal: {n_equal}/{len(below)}")

    n = len(refs)
    pairs = list(itertools.combinations(range(n), 2))
    print(f"\nAbove {args.budget} tokens: distances at output position 0 (max |dlogprob|) and "
          "first parting position (- = never)")
    print(f"  {'id':>24} {'context':>7}  {'refs: dlogp0':>14} {'cand: dlogp0':>14}  "
          f"{'refs: parting':>14} {'cand: parting':>14}  farthest")
    far_lp = far_part = top1_same = 0
    fmt_part = lambda v: "-" if v is None else str(v)  # noqa: E731
    for pid, context in above:
        c = cand[pid]
        rs = [r[pid] for r in refs]
        if any(not same_prompt(c, r) for r in rs):
            ok = False
            print(f"  {pid:>24} prompt token IDs, pictures or usage differ")
            continue
        ref_lp = [logprob_dist0(rs[i], rs[j]) for i, j in pairs]
        cand_lp = [logprob_dist0(c, r) for r in rs]
        ref_part = [parting(rs[i], rs[j]) for i, j in pairs]
        cand_part = [parting(c, r) for r in rs]
        top1_same += all(c["output_token_ids"][0] == r["output_token_ids"][0] for r in rs)
        lp_far = max(cand_lp) > max(ref_lp)
        # An earlier parting is a larger distance; never parting is the smallest.
        key = lambda v: math.inf if v is None else v  # noqa: E731
        part_far = min(map(key, cand_part)) < min(map(key, ref_part))
        far_lp += lp_far
        far_part += part_far
        span = lambda vs: f"{min(vs):.3f}-{max(vs):.3f}"  # noqa: E731
        pspan = lambda vs: f"{fmt_part(min(vs, key=key))}..{fmt_part(max(vs, key=key))}"  # noqa: E731
        print(f"  {pid:>24} {context:>7}  {span(ref_lp):>14} {span(cand_lp):>14}  "
              f"{pspan(ref_part):>14} {pspan(cand_part):>14}  "
              f"{'dlogp0 ' if lp_far else ''}{'parting' if part_far else ''}")
    m = len(above)
    p = 2 / (n + 1)
    print(f"\n  top-1 token at position 0 equal to every reference: {top1_same}/{m}")
    print(f"  candidate farthest by dlogp0: {far_lp}/{m} (expected {p * m:.1f} for one more "
          f"sample; P(>= {far_lp}) = {binomial_tail(far_lp, m, p):.3f})")
    print(f"  candidate parts first:        {far_part}/{m} (ties count as not first; "
          f"P(>= {far_part}) = {binomial_tail(far_part, m, p):.3f})")
    shares = [accepted_share([run[pid] for pid, _ in above]) for run in (cand, *refs)]
    if any(shares):
        print(f"  accepted drafts: candidate {shares[0]}, references {', '.join(map(str, shares[1:]))}")
    print(f"\nresult={'PASS' if ok else 'FAIL'} (bitwise part and completeness)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
