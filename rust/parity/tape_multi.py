# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Client of run_tape.sh for steps with several requests (Phase 5, blocks 2
and 3).

For each scenario it arms the tape hook through <trace-dir>/TAPE with the
scenario's label and flags (skip 0: the tape starts with the first step of
the first request), sends the scenario's requests and disarms the hook once
all have finished. A request starts at once or when another request has
streamed a number of tokens or has ended; under the tape hook a step takes
seconds, so requests sent together land in the same step. The tape's `plan`
and `slots` events (tape/sitecustomize.py) record which requests each step
ran; this client only shapes the load.

Scenarios:
  multi-short    flags dv: every module output of every step. Three short
                 chat prompts together (one greedy with streaming, one
                 greedy, one seeded with top-k/top-p), a fourth (greedy,
                 penalties) once the first has two tokens, a fifth (seeded,
                 min-p) once the first has ended: steps with several
                 prefills, pure decode batches, decodes with a prefill, and a
                 freed slot taken again.
  multi-medium   flags v plus the logits and the text model's output only:
                 a short prompt with streaming, then three prompts of 1500
                 tokens at its first token. They do not fit the step budget
                 (4096) together; prefix caching with `align` (the multi
                 routes) cuts a prompt only at multiples of the block size
                 (2112), so the last one waits a step. Steps with a decode
                 and prefills of 1500 tokens. Contexts stay under the QSA
                 indexer budget (2048), where the block selection is
                 deterministic, and under the block size, where `align`
                 moves no state.
  align-chunks   (block 3) flags v plus the logits, the text model's output
                 and the QSA block selections: one prompt of 6334 tokens and
                 6 output tokens without eos. `align` cuts it into chunks of
                 2112, 2112 and 2110 tokens, so the GDN and PLE states move
                 to the next block before the second and the third chunk,
                 and once more in the decode that reaches token 6337. Above
                 the indexer budget the reference selects blocks
                 nondeterministically; the Rust test replays the recorded
                 selections.
  align-prefix   (block 3) the same flags: a prompt of 4500 tokens with 2
                 output tokens; once it has ended, a prompt sharing its first
                 4300 tokens (then 200 of another file) and a fresh prompt of
                 2200 tokens. The second starts from a prefix-cache hit of
                 4224 tokens (two blocks; the first request cached the state
                 at that boundary) and copies that state to its next block;
                 `align` cuts the third into chunks of 2112 and 88 tokens.

Every request asks for logprobs 5 with token ids. Output: one line per
request with the scenario, name, prompt token ids, request parameters,
output token ids, top logprobs, finish reason and times.

Usage: tape_multi.py --model-dir DIR --served-name NAME --trace-dir DIR --out FILE
                     [--scenarios multi-short,multi-medium] [--port 8000]
"""
import argparse
import json
import os
import sys
import threading
import time

import requests
from transformers import AutoTokenizer

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import prompts  # noqa: E402
import reference  # noqa: E402

LOGPROBS = 5
# The module outputs multi-medium dumps: the logits and the text model's.
CHUNKED_DUMPS = ["language_model.logits_processor", "language_model.model"]

# name, prompt id (a trailing * takes the next unused prompt of that prefix
# with at least `cut` tokens; a list of (id, tokens) joins the first tokens of
# each), prompt length cut (None: whole), max_tokens, sampling, start: None
# (at once), ("tokens", name, n) or ("end", name); stream
SCENARIOS = {
    "multi-short": {
        "control": {"dump": True, "values": True},
        "requests": [
            ("a", "short-sky-blue", None, 10, {"temperature": 0.0}, None, True),
            ("b", "short-lovelace", None, 14, {"temperature": 0.0}, None, False),
            ("c", "short-planets", None, 12,
             {"temperature": 0.7, "top_k": 20, "top_p": 0.9, "seed": 1234}, None, False),
            ("d", "short-system", None, 6,
             {"temperature": 0.0, "presence_penalty": 0.5, "repetition_penalty": 1.1},
             ("tokens", "a", 2), False),
            ("e", "short-iso-date-regex", None, 4,
             {"temperature": 1.0, "min_p": 0.1, "seed": 99}, ("end", "a"), False),
        ],
    },
    "multi-medium": {
        "control": {"values": True, "dump_only": CHUNKED_DUMPS},
        "requests": [
            ("a", "short-summary", None, 24, {"temperature": 0.0}, None, True),
            ("b", "medium-*", 1500, 4, {"temperature": 0.0}, ("tokens", "a", 1), False),
            ("c", "medium-*", 1500, 4, {"temperature": 0.0}, ("tokens", "a", 1), False),
            ("d", "medium-*", 1500, 4, {"temperature": 0.0}, ("tokens", "a", 1), False),
        ],
    },
    "align-chunks": {
        "control": {"values": True, "dump_only": CHUNKED_DUMPS, "dump_topk": True},
        "requests": [
            ("a", "long-8k", 6334, 6, {"temperature": 0.0, "ignore_eos": True}, None, True),
        ],
    },
    "align-prefix": {
        "control": {"values": True, "dump_only": CHUNKED_DUMPS, "dump_topk": True},
        "requests": [
            ("a", "long-6k", 4500, 2, {"temperature": 0.0}, None, False),
            ("b", [("long-6k", 4300), ("medium-05", 200)], None, 4, {"temperature": 0.0},
             ("end", "a"), False),
            ("c", "long-4k", 2200, 4, {"temperature": 0.0}, ("end", "a"), False),
        ],
    },
}


class Progress:
    """Tokens streamed and the end of each request, for the start triggers."""

    def __init__(self):
        self.cond = threading.Condition()
        self.tokens = {}
        self.ended = set()

    def add(self, name, n):
        with self.cond:
            self.tokens[name] = self.tokens.get(name, 0) + n
            self.cond.notify_all()

    def end(self, name):
        with self.cond:
            self.ended.add(name)
            self.cond.notify_all()

    def wait(self, start):
        with self.cond:
            if start[0] == "tokens":
                self.cond.wait_for(lambda: self.tokens.get(start[1], 0) >= start[2]
                                   or start[1] in self.ended)
            else:
                self.cond.wait_for(lambda: start[1] in self.ended)


def payload(served, ids, max_tokens, sampling, stream):
    return {"model": served, "prompt": ids, "max_tokens": max_tokens, "logprobs": LOGPROBS,
            "return_tokens_as_token_ids": True, "return_token_ids": True, "stream": stream,
            **sampling}


def collect(choice, tokens, top):
    lp = choice.get("logprobs") or {}
    tokens.extend(reference.token_id(t) for t in lp.get("tokens") or [])
    top.extend([[reference.token_id(k), v] for k, v in pos.items()]
               for pos in lp.get("top_logprobs") or [])


def send(base, body, name, progress):
    """Sends one completion; returns output ids, top logprobs and finish."""
    tokens, top, finish = [], [], None
    url = f"{base}/v1/completions"
    if not body["stream"]:
        res = reference.post(url, body)
        choice = res["choices"][0]
        collect(choice, tokens, top)
        if choice.get("token_ids") != tokens:
            raise RuntimeError(f"{name}: logprob tokens differ from token_ids")
        return tokens, top, choice["finish_reason"]
    with requests.post(url, json=body, stream=True, timeout=7200) as r:
        if r.status_code != 200:
            raise RuntimeError(f"{url}: HTTP {r.status_code}: {r.text[:500]}")
        for line in r.iter_lines():
            if not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            for choice in chunk.get("choices") or []:
                before = len(tokens)
                collect(choice, tokens, top)
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
                if len(tokens) > before:
                    progress.add(name, len(tokens) - before)
    return tokens, top, finish


def pick(base, served, by_id, prefix, cut, used):
    """The first prompt of `prefix` (by id) not in `used` with at least
    `cut` tokens, with its token ids."""
    for pid in sorted(by_id):
        if pid.startswith(prefix) and pid not in used:
            ids = reference.tokenize(base, served, by_id[pid])
            if len(ids) >= (cut or 0):
                return pid, ids
    raise RuntimeError(f"no unused {prefix}* prompt with {cut} tokens")


def run_scenario(base, served, label, scenario, by_id, out, lock):
    progress = Progress()
    results = {}
    errors = []
    prepared = []
    used = set()
    for name, pid, cut, max_tokens, sampling, start, stream in scenario["requests"]:
        if isinstance(pid, list):
            ids = []
            for part, tokens in pid:
                part_ids = reference.tokenize(base, served, by_id[part])
                if len(part_ids) < tokens:
                    raise RuntimeError(f"{part}: {len(part_ids)} tokens, fewer than {tokens}")
                ids += part_ids[:tokens]
            pid = "+".join(f"{part}[:{tokens}]" for part, tokens in pid)
        elif pid.endswith("*"):
            pid, ids = pick(base, served, by_id, pid[:-1], cut, used)
        else:
            ids = reference.tokenize(base, served, by_id[pid])
        used.add(pid)
        if cut is not None:
            if len(ids) < cut:
                raise RuntimeError(f"{pid}: {len(ids)} tokens, fewer than {cut}")
            ids = ids[:cut]
        prepared.append((name, pid, ids, payload(served, ids, max_tokens, sampling, stream), start))

    def worker(name, pid, ids, body, start):
        try:
            if start is not None:
                progress.wait(start)
            sent = time.perf_counter()
            tokens, top, finish = send(base, body, name, progress)
            results[name] = {"scenario": label, "name": name, "prompt_id": pid,
                             "prompt_token_ids": ids,
                             "request": {k: v for k, v in body.items() if k not in ("prompt", "model")},
                             "output_token_ids": tokens, "top_logprobs": top,
                             "finish_reason": finish, "sent_s": round(sent - t0, 3),
                             "done_s": round(time.perf_counter() - t0, 3)}
        except Exception as e:  # reported after the scenario
            errors.append(f"{name}: {e!r}")
        finally:
            progress.end(name)

    t0 = time.perf_counter()
    threads = [threading.Thread(target=worker, args=p) for p in prepared]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise RuntimeError(f"{label}: " + "; ".join(errors))
    with lock:
        for name, *_ in scenario["requests"]:
            r = results[name]
            out.write(json.dumps(r) + "\n")
            print(f"{label:>14} {name}: {len(r['prompt_token_ids']):>5} + "
                  f"{len(r['output_token_ids'])} ({r['finish_reason']}) "
                  f"sent {r['sent_s']:.1f}s done {r['done_s']:.1f}s", flush=True)
        out.flush()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--served-name", required=True)
    ap.add_argument("--trace-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scenarios", default="multi-short,multi-medium")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    base = f"http://127.0.0.1:{a.port}"
    tok = AutoTokenizer.from_pretrained(a.model_dir, trust_remote_code=True)
    by_id = {p["id"]: p for p in prompts.build(tok)}
    control = os.path.join(a.trace_dir, "TAPE")
    lock = threading.Lock()
    with open(a.out, "w", encoding="utf-8") as out:
        for label in a.scenarios.split(","):
            scenario = SCENARIOS[label]
            with open(control, "w") as f:
                json.dump({"label": label, "skip": 0, "steps": 1000, **scenario["control"]}, f)
            time.sleep(0.5)
            try:
                run_scenario(base, a.served_name, label, scenario, by_id, out, lock)
            finally:
                with open(control, "w") as f:
                    json.dump({"label": ""}, f)
            time.sleep(0.5)
    return 0


if __name__ == "__main__":
    sys.exit(main())
