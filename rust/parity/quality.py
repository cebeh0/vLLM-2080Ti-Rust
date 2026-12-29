# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Compares two runs of the quality tests for new GPU kernels (Phase 9, building
block 2), A with the original's kernels and B with those under test:

    quality.py scores A.jsonl B.jsonl     two outputs of rustport-score
    quality.py gsm8k A.jsonl B.jsonl      two outputs of gsm8k.py
    quality.py drafts A.json B.json       the status page's numbers after them
                                          (dashboard.json of run_http.sh)

`scores` compares per token the logprob of the text's own token. The first token
of a text is left out: its prompt's prefill gave it, whatever the shape.
- `worse by`: the mean of A - B in nats, positive if B finds the texts less
  likely, with its standard error from the means of the texts;
- `apart`: the mean of |A - B|, how far the two are from each other either way;
- `top`: the share of places where both have the same likeliest token.
The row `others` leaves out the answers, which the model wrote itself: they are
the likeliest tokens of the kernels that wrote them, so all others find them a
little less likely. `worse by` counts there."""
import json
import math
import sys


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def pairs(a, b, key):
    """The rows of both runs with the same `id`, whose `key` must be the same."""
    b = {r["id"]: r for r in b}
    found = [(r, b[r["id"]]) for r in a if r["id"] in b]
    if not found or any(x[key] != y[key] for x, y in found):
        raise SystemExit("the two runs did not read the same texts")
    return found


def scores(a, b):
    kinds = {}
    for x, y in pairs(read(a), read(b), "token_ids"):
        diffs = [p - q for p, q in zip(x["logprobs"][1:], y["logprobs"][1:])]
        same = sum(p == q for p, q in zip(x["top"][1:], y["top"][1:]))
        for kind in (x["kind"], "all") + (("others",) if x["kind"] != "answer" else ()):
            kinds.setdefault(kind, []).append((diffs, same, sum(x["logprobs"][1:])))
    print(f"{'kind':>8} {'texts':>5} {'tokens':>6} {'logprob A':>9} {'worse by':>9} {'+-':>8} {'apart':>8} "
          f"{'99 %':>7} {'most':>7} {'equal':>7} {'top':>8}")
    for kind, rows in kinds.items():
        diffs = [d for r in rows for d in r[0]]
        n = len(diffs)
        mean = sum(diffs) / n
        # The tokens of a text are not independent of each other: the texts are the sample.
        error = math.sqrt(sum((sum(d) - mean * len(d)) ** 2 for d, *_ in rows)) / n
        far = sorted(map(abs, diffs))
        print(f"{kind:>8} {len(rows):5} {n:6} {sum(r[2] for r in rows) / n:9.4f} {mean:+9.5f} {error:8.5f} "
              f"{sum(far) / n:8.5f} {far[int(0.99 * n)]:7.3f} {far[-1]:7.3f} {far.count(0) / n:7.2%} "
              f"{sum(r[1] for r in rows) / n:8.3%}")


def drafts(a, b, per_step=7):
    for side, path in zip("AB", (a, b)):
        with open(path, encoding="utf-8") as f:
            engine = json.load(f)["engine"]
        steps = engine["draft_tokens"] / per_step
        decode = engine["busy_seconds"] - engine["prefill_seconds"]
        print(f"{side}: {steps:.0f} steps with drafts, {engine['accepted_draft_tokens'] / steps:.3f} of {per_step} "
              f"accepted, {1000 * decode / steps:.2f} ms per step")


def gsm8k(a, b):
    found = pairs(read(a), read(b), "expected")
    n = len(found)
    right = [sum(r[side]["right"] for r in found) for side in (0, 1)]
    lost = sum(x["right"] and not y["right"] for x, y in found)
    won = sum(y["right"] and not x["right"] for x, y in found)
    same = sum(x["output_token_ids"] == y["output_token_ids"] for x, y in found)
    # McNemar's exact test: the questions that change sides fall either way with 1/2.
    moved = lost + won
    tail = sum(math.comb(moved, k) for k in range(min(lost, won) + 1)) / 2**moved
    print(f"{n} questions: A {right[0]} right ({right[0] / n:.2%}), B {right[1]} ({right[1] / n:.2%}), "
          f"B - A {100 * (right[1] - right[0]) / n:+.2f} points")
    print(f"only A right {lost}, only B right {won}: p = {min(1.0, 2 * tail):.3f}")
    print(f"the same answer, token by token: {same} ({same / n:.1%})")
    for side, name in enumerate("AB"):
        cut = sum(r[side]["finish_reason"] != "stop" for r in found)
        tokens = sum(len(r[side]["output_token_ids"]) for r in found) / n
        print(f"{name}: {tokens:.0f} tokens per answer, {cut} without an end")


if __name__ == "__main__":
    tests = {"scores": scores, "gsm8k": gsm8k, "drafts": drafts}
    if len(sys.argv) != 4 or sys.argv[1] not in tests:
        raise SystemExit(__doc__)
    tests[sys.argv[1]](*sys.argv[2:])
