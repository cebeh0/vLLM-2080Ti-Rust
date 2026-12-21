# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Summary of a schedule tape (probes/rp_schedule.py).

Reads <trace-dir>/schedule/*.jsonl and prints, per workload phase and in
total, what the reference scheduler really did:
  steps          schedule() calls, and those with no tokens
  batch          steps by number of requests (requests with tokens)
  mixed          steps with prefill and decode requests together
  prefills/step  steps by number of prefill requests
  chunks         prefill chunk sizes (tokens of one request in one step),
                 as a count of distinct sizes and the sizes seen next to
                 decodes
  hits           new requests that started with computed tokens (prefix
                 hits), with their lengths
  preempted      preemptions; zero/copies: steps with blocks to zero and
                 block copies; errors: error records of the probe
A request is in prefill while its computed tokens are below its prompt length
(from its add record).

Usage: schedule_summary.py TRACE_DIR [--json OUT]
"""
import argparse
import collections
import glob
import json
import os
import sys


def load(trace_dir: str) -> list[dict]:
    records = []
    for path in sorted(glob.glob(os.path.join(trace_dir, "schedule", "*.jsonl"))):
        with open(path, encoding="utf-8") as f:
            records.extend(json.loads(line) for line in f)
    records.sort(key=lambda r: r["time"])
    return records


def summarize(records: list[dict]) -> dict:
    prompt_len = {}
    out = collections.defaultdict(lambda: {
        "steps": 0, "empty": 0, "batch": collections.Counter(), "mixed": 0,
        "prefills_per_step": collections.Counter(), "chunks": collections.Counter(),
        "chunks_next_to_decodes": collections.Counter(), "hits": [], "preempted": 0,
        "zero": 0, "copies": 0, "errors": 0, "requests": 0,
    })
    for r in records:
        for key in (r.get("phase") or "", "all"):
            s = out[key]
            kind = r["kind"]
            if kind == "error":
                s["errors"] += 1
            elif kind == "add":
                if key == "all":
                    prompt_len[r["req"]] = r["prompt_len"]
                s["requests"] += 1
            elif kind == "schedule":
                s["steps"] += 1
                computed = {n["req"]: n["computed"] for n in r["new"]}
                computed.update({c["req"]: c["computed"] for c in r["cached"]})
                tokens = dict(r["tokens"])
                if not tokens:
                    s["empty"] += 1
                    continue
                prefill = {q: n for q, n in tokens.items()
                           if computed.get(q, 0) < prompt_len.get(q, 0)}
                decodes = len(tokens) - len(prefill)
                s["batch"][len(tokens)] += 1
                s["prefills_per_step"][len(prefill)] += 1
                if prefill and decodes:
                    s["mixed"] += 1
                for n in prefill.values():
                    s["chunks"][n] += 1
                    if decodes:
                        s["chunks_next_to_decodes"][n] += 1
                s["hits"].extend(n["computed"] for n in r["new"] if n["computed"])
                s["preempted"] += len(r["preempted"])
                s["zero"] += bool(r["zero"])
                s["copies"] += bool(r["copies"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace_dir")
    ap.add_argument("--json", help="also write the summary as JSON")
    args = ap.parse_args()
    summary = summarize(load(args.trace_dir))
    plain = {}
    for phase, s in summary.items():
        plain[phase] = {
            **{k: v for k, v in s.items() if not isinstance(v, (collections.Counter, list))},
            "batch": dict(sorted(s["batch"].items())),
            "prefills_per_step": dict(sorted(s["prefills_per_step"].items())),
            "distinct_chunks": len(s["chunks"]),
            "chunks_next_to_decodes": dict(sorted(s["chunks_next_to_decodes"].items())),
            "hits": sorted(s["hits"]),
        }
        p = plain[phase]
        print(f"== {phase or '<none>'}: {p['requests']} requests, {p['steps']} steps "
              f"({p['empty']} empty), batch {p['batch']}, mixed {p['mixed']}, "
              f"prefills/step {p['prefills_per_step']}, {p['distinct_chunks']} chunk sizes, "
              f"hits {len(p['hits'])} {p['hits'][:12]}, preempted {p['preempted']}, "
              f"zero {p['zero']}, copies {p['copies']}, errors {p['errors']}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(plain, f, indent=1, sort_keys=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
