# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Client of run_engine.sh: sends a load (engine_set.py) to the reference.

Natural run: the phases of the load one after the other, each with a fixed
number of requests in flight (--in-flight). When a request enters a step is
up to HTTP and the server; the schedule tape records it.

Repeated run (--repeat DIR, the output of an earlier run): the same requests
with the prompts the earlier run sent, all at once. The arrivals come from
its schedule tape through probes/rp_arrivals.py, which releases each request
where the tape has it.

Output, one line per request in the load's order:
  id, kind, prompt_token_ids, body, salt, output_token_ids, finish_reason,
  top_logprobs     per output position [[token_id, logprob], ...], server order
  prompt_logprobs  per prompt position null or [[token_id, logprob, rank], ...]
  usage, sent_s, done_s

Usage: engine_load.py --model-dir DIR --served-name NAME --trace-dir DIR --out FILE
         (--load main|tight|preempt|long|plp|short|single --in-flight N --max-model-len N | --repeat DIR)
         [--topk] [--speculative] [--port 8000]
"""
import argparse
import concurrent.futures
import glob
import json
import os
import re
import sys
import threading
import time

import requests

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import reference  # noqa: E402

REQUEST_ID = re.compile(r"^cmpl-(.+)-\d+-[0-9a-f]{8}$")


def complete(base: str, served: str, r: dict) -> dict:
    payload = {"model": served, "prompt": r["prompt_token_ids"], **r["body"],
               "return_tokens_as_token_ids": True, "return_token_ids": True}
    if r["salt"] is not None:
        payload["cache_salt"] = r["salt"]
    res = requests.post(f"{base}/v1/completions", json=payload, timeout=14400,
                        headers={"X-Request-Id": r["id"]})
    if res.status_code != 200:
        raise RuntimeError(f"{r['id']}: HTTP {res.status_code}: {res.text[:500]}")
    body = res.json()
    choice = body["choices"][0]
    lp = choice["logprobs"]
    if [reference.token_id(t) for t in lp["tokens"]] != choice["token_ids"]:
        raise RuntimeError(f"{r['id']}: logprob tokens differ from token_ids")
    prompt_lp = choice.get("prompt_logprobs")
    return {
        "output_token_ids": choice["token_ids"],
        "finish_reason": choice["finish_reason"],
        "top_logprobs": [[[reference.token_id(k), v] for k, v in pos.items()]
                         for pos in lp["top_logprobs"]],
        "prompt_logprobs": prompt_lp and [
            pos and [[int(t), v["logprob"], v["rank"]] for t, v in pos.items()]
            for pos in prompt_lp],
        "usage": body.get("usage"),
    }


class Run:
    def __init__(self, base: str, served: str):
        self.base, self.served = base, served
        self.start = time.perf_counter()
        self.cond = threading.Condition()
        self.done = {}
        self.failed = {}

    def send(self, r: dict) -> None:
        """Sends one request of a load, after the one it continues."""
        try:
            if r.get("follow"):
                parent, ids = r["follow"]
                with self.cond:
                    self.cond.wait_for(lambda: parent in self.done or parent in self.failed)
                    if parent in self.failed:
                        raise RuntimeError(f"{r['id']}: {parent} failed")
                    p = self.done[parent]
                r = {**r, "prompt": p["prompt_token_ids"] + p["output_token_ids"] + ids}
            rec = {"id": r["id"], "kind": r["kind"], "prompt_token_ids": r["prompt"],
                   "body": r["body"], "salt": r["salt"]}
            sent = time.perf_counter() - self.start
            rec.update(complete(self.base, self.served, rec))
            rec["sent_s"] = round(sent, 3)
            rec["done_s"] = round(time.perf_counter() - self.start, 3)
            with self.cond:
                self.done[r["id"]] = rec
                self.cond.notify_all()
            print(f"{r['id']:>36}: {len(rec['prompt_token_ids']):>7} + "
                  f"{len(rec['output_token_ids']):>4} {rec['finish_reason']:<6} "
                  f"{rec['sent_s']:8.1f} .. {rec['done_s']:8.1f} s", flush=True)
        except Exception as e:  # noqa: BLE001 - reported at the end of the run
            with self.cond:
                self.failed[r["id"]] = repr(e)
                self.cond.notify_all()
            print(f"{r['id']:>36}: FAILED {e!r}"[:600], flush=True)

    def phase(self, requests_: list, in_flight: int, spacing: float) -> None:
        with concurrent.futures.ThreadPoolExecutor(in_flight) as pool:
            sent = []
            for r in requests_:
                sent.append(pool.submit(self.send, r))
                time.sleep(spacing)
            for s in sent:
                s.result()


def recorded_arrivals(source: str) -> list:
    """The arrivals of a run's schedule tape."""
    paths = glob.glob(os.path.join(source, "schedule", "*.jsonl"))
    if len(paths) != 1:
        raise RuntimeError(f"{source}: {len(paths)} schedule tapes")
    out = []
    with open(paths[0], encoding="utf-8") as f:
        for line in f:
            e = json.loads(line)
            if e["kind"] == "add":
                name = REQUEST_ID.match(e["req"]).group(1)
                out.append({"id": name, "schedules": e["step"], "updates": e["updates"]})
    return out


def model_type(model_dir: str) -> str:
    with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
        return json.load(f)["model_type"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--served-name", required=True)
    ap.add_argument("--trace-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--load", default="main")
    ap.add_argument("--in-flight", type=int, default=4)
    ap.add_argument("--max-model-len", type=int, default=0)
    ap.add_argument("--speculative", action="store_true",
                    help="the server decodes speculatively (engine_set.py, probes/rp_spec.py)")
    ap.add_argument("--repeat", default="")
    ap.add_argument("--topk", action="store_true", help="record the QSA block selections")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    base = f"http://127.0.0.1:{a.port}"
    if a.repeat:
        with open(os.path.join(a.repeat, "requests.jsonl"), encoding="utf-8") as f:
            source = [json.loads(line) for line in f]
        reqs = [{"id": r["id"], "kind": r["kind"], "prompt": r["prompt_token_ids"],
                 "body": r["body"], "salt": r["salt"]} for r in source]
        arrivals = recorded_arrivals(a.repeat)
        if sorted(x["id"] for x in arrivals) != sorted(r["id"] for r in reqs):
            raise RuntimeError("the source run's tape and requests name different requests")
        with open(os.path.join(a.trace_dir, "ARRIVALS.json"), "w", encoding="utf-8") as f:
            json.dump({"arrivals": arrivals}, f)
        phases = [("repeat", reqs)]
        in_flight, spacing = len(reqs), 0.0
    else:
        from transformers import AutoTokenizer

        import engine_set

        tok = AutoTokenizer.from_pretrained(a.model_dir, trust_remote_code=True)
        phases, skipped = engine_set.build(
            a.load, tok, lambda p: reference.tokenize(base, a.served_name, p), a.max_model_len,
            a.speculative, muse=model_type(a.model_dir) == "muse_glimmer")
        in_flight, spacing = a.in_flight, engine_set.SPACING.get(a.load, 0.0)
        for name, n in skipped:
            print(f"{name:>36}: {n:>7} tokens, skipped (max_model_len {a.max_model_len})", flush=True)
    if a.topk:
        open(os.path.join(a.trace_dir, "TOPK"), "w").close()
    if a.speculative:
        open(os.path.join(a.trace_dir, "SPEC"), "w").close()
    run = Run(base, a.served_name)
    for name, reqs in phases:
        print(f"== {name}: {len(reqs)} requests, {in_flight} in flight", flush=True)
        run.phase(reqs, in_flight, spacing)
    with open(a.out, "w", encoding="utf-8") as out:
        for _, reqs in phases:
            for r in reqs:
                if r["id"] in run.done:
                    out.write(json.dumps(run.done[r["id"]]) + "\n")
    print(f"done: {len(run.done)} requests, {len(run.failed)} failed, "
          f"{time.perf_counter() - run.start:.1f} s", flush=True)
    return 1 if run.failed else 0


if __name__ == "__main__":
    sys.exit(main())
