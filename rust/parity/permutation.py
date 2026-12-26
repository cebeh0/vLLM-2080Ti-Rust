# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Permutation test for runs that scatter: are the port's runs farther from
the reference's than runs of one side are from each other?

spread.py sets one candidate beside the references. With several runs of both
sides this test says more. Its distance is spread.py's: the largest |dlogprob|
at output position 0. If both sides are samples of the same thing, any split of
the runs into two groups of these sizes is as good as the true one. For every
split the script takes two numbers over all prompts:
  mean      mean distance between the groups minus mean distance within them
  farthest  prompts whose farthest pair of runs lies between the groups
and prints the share of splits that reach at least the true split's. A low share
means the two sides differ. The smallest one possible is one over the number of
splits: 1/35 for three runs against four.

Usage: permutation.py --port FILE.jsonl [FILE.jsonl ...]
                      --reference FILE.jsonl [FILE.jsonl ...] [--above 2048]
  --above    only prompts with more tokens of context than this (default 2048,
             the QSA indexer budget; 0 for INT4, which repeats itself at no
             length)
  --answers  the files hold single answers (http_answers.py,
             http_image_answers.py): the distance is 1 if http_compare.py calls
             two answers different, else 0
"""
import argparse
import itertools
import sys

sys.path.insert(0, __file__.replace("\\", "/").rsplit("/", 1)[0])
import http_compare  # noqa: E402
from spread import load, logprob_dist0, unseeded  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", nargs="+", required=True)
    ap.add_argument("--reference", nargs="+", required=True)
    ap.add_argument("--above", type=int, default=2048)
    ap.add_argument("--answers", action="store_true")
    a = ap.parse_args()
    runs = [(http_compare.load if a.answers else load)(path) for path in a.port + a.reference]
    if len(runs) < 3:
        ap.error("need at least three runs")
    if any(run.keys() != runs[0].keys() for run in runs):
        ap.error("the runs hold different prompts")
    if a.answers:
        ids = list(runs[0])
    else:
        ids = [i for i, r in runs[0].items()
               if len(r["prompt_token_ids"]) + len(r["output_token_ids"]) > a.above and not unseeded(r)]
    if not ids:
        ap.error("no prompt that long")

    def distance(x: dict, y: dict) -> float:
        return float(http_compare.compare(x, y)[0] == "differs") if a.answers else logprob_dist0(x, y)

    pairs = {(i, j): [distance(runs[i][k], runs[j][k]) for k in ids]
             for i, j in itertools.combinations(range(len(runs)), 2)}

    def of_split(group: set[int]) -> tuple[float, int]:
        between = [d for (i, j), d in pairs.items() if (i in group) != (j in group)]
        within = [d for (i, j), d in pairs.items() if (i in group) == (j in group)]
        mean = sum(map(sum, between)) / len(between) - sum(map(sum, within)) / len(within)
        farthest = sum(max(b) > max(w) for b, w in zip(zip(*between), zip(*within)))
        return mean / len(ids), farthest

    n = len(a.port)
    true = of_split(set(range(n)))
    splits = [of_split(set(group)) for group in itertools.combinations(range(len(runs)), n)]
    print(f"{len(ids)} prompts, {n} runs of the port, {len(a.reference)} of the reference, {len(splits)} splits")
    for what, value, others in zip(("mean", "farthest"), true, zip(*splits)):
        share = sum(o >= value - 1e-12 for o in others) / len(others)
        print(f"  {what + ':':<10} {value:8.4f}  share of splits at least that high: {share:.3f}")
    for name, of in (("port", lambda i, j: j < n), ("reference", lambda i, j: i >= n),
                     ("between", lambda i, j: i < n <= j)):
        means = [sum(d) / len(d) for (i, j), d in pairs.items() if of(i, j)]
        if means:
            print(f"  mean distance {name + ':':<10} {sum(means) / len(means):.3f} "
                  f"({min(means):.3f} to {max(means):.3f} over {len(means)} pairs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
