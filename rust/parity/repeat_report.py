# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Compares runs of run_repeat.sh (Phase 6, building block 1): does the
reference with DFlash2 repeat itself?

Every later run is compared with the first one, in the steps both have, and
each run's pass-2 with its own pass-1. What is compared:

  pass-1, pass-2, sampling   tokens, finish reason and the top-20 logprobs
      (bitwise), split at the QSA indexer budget: with the prompt, the output
      and the drafts of the last step within --budget tokens every step sees
      at most 512 blocks and the selection is fixed; above it the reference
      selects at random among ties (docs/rust-port/FINDINGS-PHASE2.md).
  answers    http_compare.py's rules, answer by answer
  counters   vllm:spec_decode_*_total of the steps that stay within the
      budget, as the difference between the metrics pages before and after
  tape       with probes/rp_spec.py in both runs: the steps of the requests
      within the budget, request by request, drafts and accepted tokens; of
      a run with more steps of run_repeat.sh the last requests count

Usage: repeat_report.py RUN RUN [RUN ...] [--budget 2048]
  RUN is a directory of run_repeat.sh.
Exit status 0 when everything within the budget is equal.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, __file__.replace("\\", "/").rsplit("/", 1)[0])
import http_compare  # noqa: E402

DRAFTS = 7


def load(path: Path) -> dict[str, dict]:
    with open(path, encoding="utf-8") as f:
        return {r["id"]: r for r in map(json.loads, f)}


def context(r: dict) -> int:
    return len(r["prompt_token_ids"]) + len(r["output_token_ids"]) + DRAFTS


def parting(a: list, b: list) -> int | None:
    first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    return min(len(a), len(b)) if first is None and len(a) != len(b) else first


def difference(a: dict, b: dict) -> str:
    """Nothing for equal records, else what differs."""
    if a["prompt_token_ids"] != b["prompt_token_ids"]:
        return "prompt"
    at = parting(a["output_token_ids"], b["output_token_ids"])
    if at is not None:
        return f"tokens part at {at} of {len(a['output_token_ids'])}"
    if a["finish_reason"] != b["finish_reason"]:
        return "finish reason"
    tops = list(zip(a["top_logprobs"], b["top_logprobs"]))
    off = [i for i, (x, y) in enumerate(tops) if x != y]
    if not off:
        return ""
    worst = max(abs(v - dict(map(tuple, y))[t]) for i in off
                for x, y in [tops[i]] for t, v in x if t in dict(map(tuple, y)))
    return f"logprobs differ at {len(off)} positions, from {off[0]} on, by up to {worst:.3g}"


def results(name: str, a: dict, b: dict, budget: int) -> bool:
    common = [k for k in a if k in b]
    below = [k for k in common if max(context(a[k]), context(b[k])) <= budget]
    above = [k for k in common if k not in below]
    diffs = {k: difference(a[k], b[k]) for k in common}
    bad = [k for k in below if diffs[k]]
    same_above = sum(not diffs[k] for k in above)
    tokens_above = sum(parting(a[k]["output_token_ids"], b[k]["output_token_ids"]) is None for k in above)
    print(f"  {name}: within the budget {len(below) - len(bad)}/{len(below)} bitwise equal"
          + (f"; above it {same_above}/{len(above)} bitwise, {tokens_above}/{len(above)} same tokens"
             if above else ""))
    for k in bad:
        print(f"      {k} ({context(a[k])} tokens): {diffs[k]}")
    return not bad


def answers(a: dict, b: dict) -> bool:
    ok = True
    counts: dict[str, int] = {}
    for name in a:
        kind, what = http_compare.judge(a[name], [b[name]])
        counts[kind] = counts.get(kind, 0) + 1
        if kind == "differs":
            ok = False
            print(f"      {name}: {what[:400]}")
    print("  answers: " + ", ".join(f"{n} {k}" for k, n in counts.items()))
    return ok


def spec_counters(run: Path) -> dict[str, dict[str, float]]:
    """Per step after pass-1 the growth of the spec_decode counters."""
    found, before = {}, None
    for step in ("pass-1", "pass-2", "sampling", "answers"):
        page = run / f"metrics-{step}.txt"
        if not page.exists():
            return found
        now = {k.split("{")[0].removeprefix("vllm:spec_decode_") + (
                   "[" + k.split('position="')[1].split('"')[0] + "]" if 'position="' in k else ""): v
               for k, v in http_compare.counters(str(page)).items() if "spec_decode" in k}
        if before is not None:
            found[step] = {k: v - before.get(k, 0) for k, v in now.items()}
        before = now
    return found


def steps_by_request(run: Path) -> list[list[dict]] | None:
    """The tape's steps, one list per request in the order of their first step."""
    tape = run / "trace/spec/rank0.jsonl"
    if not tape.exists():
        return None
    found: dict[str, list[dict]] = {}
    with open(tape, encoding="utf-8") as f:
        for r in map(json.loads, f):
            for i, req in enumerate(r["reqs"]):
                found.setdefault(req, []).append(
                    {k: r[k][i] for k in ("computed", "tokens", "drafts", "input", "sampled", "rejected",
                                          "proposed")} | {"graphs": r["graphs"], "batch": len(r["reqs"])})
    return list(found.values())


def tapes(a: list, b: list, budget: int) -> bool:
    def reach(steps):
        return max(s["computed"] + s["tokens"] for s in steps)

    if len(a) != len(b):
        print(f"  tape: {len(a)} and {len(b)} requests, the last {min(len(a), len(b))} of both")
        a, b = a[-min(len(a), len(b)):], b[-min(len(a), len(b)):]
    below = [i for i in range(len(a)) if max(reach(a[i]), reach(b[i])) <= budget]
    bad = [i for i in below if a[i] != b[i]]
    verified = [s for i in below for s in a[i] if s["drafts"]]
    accepted = sum(len(s["sampled"]) - 1 for s in verified)
    print(f"  tape: within the budget {len(below) - len(bad)}/{len(below)} requests with equal steps; "
          f"{len(verified)} steps with drafts, {accepted} of {sum(s['drafts'] for s in verified)} accepted")
    for i in bad[:10]:
        at = next((j for j, (x, y) in enumerate(zip(a[i], b[i])) if x != y), min(len(a[i]), len(b[i])))
        print(f"      request {i}: step {at} of {len(a[i])} and {len(b[i])}")
        for side in (a[i], b[i]):
            if at < len(side):
                print(f"        {json.dumps(side[at])[:300]}")
    return not bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--budget", type=int, default=2048)
    args = ap.parse_args()
    first, ok = args.runs[0], True
    for run in args.runs:
        if (run / "pass-1.jsonl").exists() and (run / "pass-2.jsonl").exists():
            print(f"{run.name}, second pass against its first")
            ok &= results("pass-2", load(run / "pass-2.jsonl"), load(run / "pass-1.jsonl"), args.budget)
    for run in args.runs[1:]:
        print(f"{run.name} against {first.name}")
        for name in ("pass-1", "pass-2", "sampling"):
            files = [r / f"{name}.jsonl" for r in (first, run)]
            if all(f.exists() for f in files):
                ok &= results(name, load(files[0]), load(files[1]), args.budget)
        files = [r / "answers.jsonl" for r in (first, run)]
        if all(f.exists() for f in files):
            ok &= answers(load(files[0]), load(files[1]))
        # The launcher turns the statistics off in every mode but safe.
        x, y = spec_counters(first), spec_counters(run)
        for step in x:
            if not x[step] or step not in y:
                continue
            same = x[step] == y[step]
            ok &= same
            brief = {k: int(v) for k, v in x[step].items() if "[" not in k}
            print(f"  counters of {step}: {'equal' if same else 'DIFFER'} {brief}"
                  + ("" if same else f" and { {k: int(v) for k, v in y[step].items() if '[' not in k} }"))
        x, y = steps_by_request(first), steps_by_request(run)
        if x is not None and y is not None:
            ok &= tapes(x, y, args.budget)
    print(f"result={'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
