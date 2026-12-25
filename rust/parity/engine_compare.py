# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Compares two engine parity runs (Phase 5, building block 6): run_engine.sh
output of the reference, or the port's (rustport-engine).

Schedule: the tapes' plans and outputs must agree event by event: arrivals and
their places, new and running requests with computed tokens (the prefix hits)
and block lists, tokens per request, finished and preempted requests, blocks
to zero, and the order of all of these. The server appends random characters
to every request id; they are left out. The reference also takes requests in
while it waits for a step's output (EngineCore._wait_for_output); the next plan
comes after that output either way, so such an arrival counts as one right
after the output. Sampled tokens are compared per
request below, not in the schedule: above the indexer budget they may differ
while the schedule is the same.

Requests: every request whose prompt and output stay within the QSA indexer
budget must be equal bit by bit (tokens, finish reason, top logprobs, prompt
logprobs). Above it the reference scatters against itself (deviation A6); with
--exact (both runs used the same block selections) those must be equal too,
without it the script counts them. Requests without a seed sample from the
global generator, which the port does not reproduce (decision of Phase 3: exact
only with a seed). With --unseeded such a request may draw other tokens; up to
and including the position where the tokens part, both runs saw the same
context, so there the tokens both lists hold must have the same logprobs.

Drafts: with speculative decoding both runs have a tape of it (probes/
rp_spec.py), whose steps must agree too: requests, input, drafts, accepted
tokens and the next drafts. Without --exact a load with requests above the
budget cannot pass: what they accept moves the steps of the others.

Usage: engine_compare.py CANDIDATE_DIR REFERENCE_DIR [--exact] [--unseeded]
         [--budget 2048]
Exit status 0 when everything that must be equal is.
"""
import argparse
import glob
import json
import os
import re
import sys

RANDOM = re.compile(r"^(cmpl-.+-\d+)-[0-9a-f]{8}$")


def load_tape(run: str) -> list[dict]:
    paths = glob.glob(os.path.join(run, "trace", "schedule", "*.jsonl")) or \
        glob.glob(os.path.join(run, "schedule", "*.jsonl"))
    if len(paths) != 1:
        raise SystemExit(f"{run}: {len(paths)} schedule tapes")
    with open(paths[0], encoding="utf-8") as f:
        events = [json.loads(line) for line in f]
    # The server's shutdown aborts whatever still runs: nothing.
    return [e for e in events if e["kind"] != "finish" or e["reqs"]]


def name(req: str) -> str:
    m = RANDOM.match(req)
    if not m:
        raise SystemExit(f"unexpected request id {req}")
    return m.group(1)


def normalized(e: dict) -> dict:
    """An event without time, process, random ids and sampled tokens."""
    # kv_bytes and kv_groups: the reference's tapes have them since Phase 6.
    out = {k: v for k, v in e.items()
           if k not in ("time", "pid", "phase", "kv_bytes", "kv_groups")}
    if "req" in out:
        out["req"] = name(out["req"])
    for key in ("new", "cached", "outs"):
        if key in out:
            out[key] = [{**r, "req": name(r["req"])} for r in out[key]]
    for key in ("tokens", "spec"):
        if key in out:
            out[key] = [[name(r), n] for r, n in out[key]]
    for key in ("finished", "preempted", "reqs"):
        if key in out:
            out[key] = [name(r) for r in out[key]]
    for r in out.get("outs", ()):
        r["tokens"] = len(r["tokens"])
    return out


def settled(events: list) -> list:
    """The events with every arrival inside a step (the next event that is no
    arrival is an output) moved behind that output."""
    out, held = [], []
    for e in events:
        if e["kind"] == "add":
            held.append(e)
            continue
        if e["kind"] == "output":
            out.append(e)
            out += [{**a, "updates": a["updates"] + 1} for a in held]
        else:
            out += held
            out.append(e)
        held = []
    return out + held


def shorten(v) -> str:
    s = json.dumps(v)
    return s if len(s) <= 300 else s[:300] + " ..."


def compare_tapes(cand: list, ref: list) -> int:
    a, b = [settled([normalized(e) for e in t]) for t in (cand, ref)]
    kinds = {}
    for e in b:
        kinds[e["kind"]] = kinds.get(e["kind"], 0) + 1
    scheds = [e for e in b if e["kind"] == "schedule"]
    hits = [r["computed"] for e in scheds for r in e["new"] if r["computed"]]
    print(f"schedule: {len(b)} events {kinds}, {len(hits)} admissions with cached tokens "
          f"({sum(hits)} tokens), {sum(len(e['preempted']) for e in scheds)} preemptions, "
          f"batches up to {max((len(e['tokens']) for e in scheds), default=0)}")
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            print(f"schedule: DIFFERENT from event {i} ({y['kind']} of step {y.get('step')}) on")
            for k in sorted(x.keys() | y.keys()):
                if x.get(k) != y.get(k):
                    print(f"  {k}: candidate {shorten(x.get(k))}\n  {'':{len(k)}}  reference {shorten(y.get(k))}")
            return 1
    if len(a) != len(b):
        print(f"schedule: DIFFERENT length, candidate {len(a)}, reference {len(b)} events")
        return 1
    print("schedule: equal")
    return 0


def load_spec(run: str) -> list[dict] | None:
    paths = [os.path.join(run, *p) for p in (("trace", "spec", "rank0.jsonl"), ("spec", "port.jsonl"))]
    path = next((p for p in paths if os.path.exists(p)), None)
    if path is None:
        return None
    with open(path, encoding="utf-8") as f:
        steps = [json.loads(line) for line in f]
    # Graphs and the place in the selection tape are the run's own.
    return [{**{k: v for k, v in s.items() if k not in ("graphs", "topk")},
             "reqs": [name(r) for r in s["reqs"]]} for s in steps]


def compare_spec(cand: list | None, ref: list | None) -> int:
    if cand is None and ref is None:
        return 0
    if cand is None or ref is None:
        print(f"drafts: no tape of the {'candidate' if cand is None else 'reference'}")
        return 1
    drafted = sum(d for s in ref for d in s["drafts"])
    refused = sum(n for s in ref for n in s["rejected"])
    print(f"drafts: {len(ref)} steps, {drafted - refused} of {drafted} accepted")
    for x, y in zip(cand, ref):
        if x != y:
            print(f"drafts: DIFFERENT from step {y['step']} on")
            for i, req in enumerate(y["reqs"]):
                keys = [k for k in y if k != "step" and (
                    x["reqs"] != y["reqs"] or x[k][i] != y[k][i])]
                if keys:
                    print(f"  {req} at {y['computed'][i]} + {y['tokens'][i]} tokens: {', '.join(keys)}")
            return 1
    if len(cand) != len(ref):
        print(f"drafts: DIFFERENT length, candidate {len(cand)}, reference {len(ref)} steps")
        return 1
    print("drafts: equal in every step")
    return 0


def load_requests(run: str) -> dict:
    with open(os.path.join(run, "requests.jsonl"), encoding="utf-8") as f:
        return {r["id"]: r for r in map(json.loads, f)}


def unseeded(r: dict) -> bool:
    return r["body"].get("temperature") != 0 and r["body"].get("seed") is None


def differences(x: dict, y: dict) -> list[str]:
    out = []
    if x["output_token_ids"] != y["output_token_ids"]:
        pairs = zip(x["output_token_ids"], y["output_token_ids"])
        at = next((i for i, (p, q) in enumerate(pairs) if p != q), "the end")
        out.append(f"tokens from {at}")
    if x["finish_reason"] != y["finish_reason"]:
        out.append(f"finish {x['finish_reason']}/{y['finish_reason']}")
    for key in ("top_logprobs", "prompt_logprobs"):
        p, q = x.get(key), y.get(key)
        if p != q:
            if p is None or q is None or len(p) != len(q):
                out.append(f"{key} of another length")
                continue
            at = [i for i, (u, v) in enumerate(zip(p, q)) if u != v]
            delta = max((abs(dict((e[0], e[1]) for e in p[i])[t] - v[1])
                         for i in at if p[i] and q[i]
                         for v in q[i] for t in [v[0]] if any(e[0] == t for e in p[i])),
                        default=0.0)
            out.append(f"{key} at {len(at)}/{len(q)} positions, first {at[0]}, max |d| {delta:.3g}")
    return out


def until_parting(x: dict, y: dict) -> list[str]:
    """Where the logprobs differ although the tokens so far are the same."""
    for i, (p, q) in enumerate(zip(x["top_logprobs"], y["top_logprobs"])):
        p, q = dict(map(tuple, p)), dict(map(tuple, q))
        if any(p[t] != q[t] for t in p.keys() & q.keys()):
            return [f"top_logprobs at {i} with the same context"]
        if x["output_token_ids"][i] != y["output_token_ids"][i]:
            print(f"{y['id']}: no seed, tokens part at {i}, logprobs equal up to there")
            break
    return []


def compare_requests(cand: dict, ref: dict, a) -> int:
    bad = 0
    if cand.keys() != ref.keys():
        print(f"requests: DIFFERENT sets, only in one: {sorted(cand.keys() ^ ref.keys())}")
        bad += 1
    tally = {}
    for rid, y in ref.items():
        if rid not in cand:
            continue
        x = cand[rid]
        for key in ("prompt_token_ids", "body", "salt"):
            if x[key] != y[key]:
                print(f"{rid}: DIFFERENT {key}")
                bad += 1
        n = len(y["prompt_token_ids"]) + len(y["output_token_ids"])
        side = "within" if n <= a.budget else "above"
        if unseeded(y):
            side = "unseeded"
        must = a.exact or side != "above"
        diff = differences(x, y)
        if side == "unseeded" and a.unseeded and n <= a.budget:
            diff = until_parting(x, y)
        ok, total = tally.get(side, (0, 0))
        tally[side] = (ok + (not diff), total + 1)
        if diff:
            bad += must
            print(f"{rid} ({n} tokens): {'DIFFERENT ' if must else 'differs (allowed) '}{'; '.join(diff)}")
    for side, (ok, total) in tally.items():
        what = "equal up to where the tokens part" if side == "unseeded" and a.unseeded else "bitwise equal"
        print(f"requests {side}: {ok} of {total} {what}")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("candidate")
    ap.add_argument("reference")
    ap.add_argument("--exact", action="store_true")
    ap.add_argument("--unseeded", action="store_true")
    ap.add_argument("--budget", type=int, default=2048)
    a = ap.parse_args()
    bad = compare_tapes(load_tape(a.candidate), load_tape(a.reference))
    bad += compare_spec(load_spec(a.candidate), load_spec(a.reference))
    bad += compare_requests(load_requests(a.candidate), load_requests(a.reference), a)
    print("equal" if not bad else f"{bad} DIFFERENCES")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
