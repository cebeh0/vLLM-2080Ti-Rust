# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Compares two result files of the parity set (reference.py format).

Per prompt it reports whether the prompt (its token IDs and, for the chats of
image_set.py, its pictures and usage) and the output token IDs are identical,
the first differing output position, and over the common positions the largest
absolute difference of the log-probabilities of the tokens both sides list in
their top 20. With speculative decoding (Phase 6) the first step whose accepted
or verified drafts differ is in the last column. Exit status 0 only when every
prompt of the first file is in the second, with identical prompt and output
token IDs, the same drafts in every step and logprob differences within
--tolerance (default 0: bitwise). A first file without a prompt fails.

Usage: compare.py A.jsonl B.jsonl [--tolerance X]
"""
import argparse
import json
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


def logprob_diff(a: list, b: list, upto: int) -> tuple[float, int]:
    """Largest |a-b| over tokens listed on both sides, and the number of positions
    whose top-20 sets differ."""
    worst, set_diffs = 0.0, 0
    for pa, pb in zip(a[:upto], b[:upto]):
        da, db = dict((t, v) for t, v in pa), dict((t, v) for t, v in pb)
        if set(da) != set(db):
            set_diffs += 1
        for t in da.keys() & db.keys():
            worst = max(worst, abs(da[t] - db[t]))
    return worst, set_diffs


def drafts_part(a: dict, b: dict) -> int | None:
    """The first step with other drafts; None if every step has the same."""
    da, db = a.get("drafts"), b.get("drafts")
    if da == db:
        return None
    pairs = zip(da or [], db or [])
    return next((i for i, (x, y) in enumerate(pairs) if x != y), min(len(da or []), len(db or [])))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--tolerance", type=float, default=0.0)
    args = ap.parse_args()
    a, b = load(args.a), load(args.b)
    ok = bool(a)
    worst_all = 0.0
    n_tok = n_same = n_drafts = n_accepted = 0
    print(f"{'id':>22} {'prompt':>7} {'out':>9} {'first-diff':>10} {'max|dlogp|':>11} {'top20-set':>9} "
          f"{'drafts':>6}")
    for pid, ra in a.items():
        rb = b.get(pid)
        if rb is None:
            print(f"{pid:>22} missing in {args.b}")
            ok = False
            continue
        prompt_equal = same_prompt(ra, rb)
        oa, ob = ra["output_token_ids"], rb["output_token_ids"]
        first = next((i for i, (x, y) in enumerate(zip(oa, ob)) if x != y), None)
        if first is None and len(oa) != len(ob):
            first = min(len(oa), len(ob))
        common = len(oa) if first is None else first + 1
        worst, set_diffs = logprob_diff(ra["top_logprobs"], rb["top_logprobs"], common)
        worst_all = max(worst_all, worst)
        n_tok += len(oa)
        n_same += len(oa) if first is None else first
        step = drafts_part(ra, rb)
        n_drafts += sum(n for _, n in ra.get("drafts", ()))
        n_accepted += sum(n for n, _ in ra.get("drafts", ()))
        good = prompt_equal and first is None and worst <= args.tolerance and step is None
        ok &= good
        print(f"{pid:>22} {'same' if prompt_equal else 'DIFF':>7} {len(oa):>4}/{len(ob):<4} "
              f"{'-' if first is None else first:>10} {worst:>11.3g} {set_diffs:>9} "
              f"{'-' if step is None else step:>6}{'' if good else '  <-'}")
    print(f"prompts={len(a)} identical_tokens={n_same}/{n_tok} max|dlogp|={worst_all:.3g} "
          f"drafts={n_accepted}/{n_drafts} tolerance={args.tolerance} result={'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
