# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Client of run_tape.sh for steps with several requests (Phase 5, blocks 2
and 3; Phase 6, block 5).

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

With DFlash2 (Phase 6, block 5: RUSTPORT_REF_DRAFT=1, blocks of 2304 tokens)
every scenario also records the drafts each step verified, how many it
accepted, and digests of the GDN and PLE states it left:
  spec-short     flags dv: every module output of every step. Prompts of
                 28, 5, 1 and 32 tokens together, then a late one: steps of
                 prefills only, of eight tokens per request, both mixed, and
                 a prompt of one token beside drafts.
  spec-medium    flags v plus the logits, the text model's output and its
                 DFlash states: decodes with drafts beside prefills of 1500
                 tokens.
  spec-blocks    the same flags and the QSA block selections: eight prompts
                 of a repeating text, 2290 to 2304 tokens long, 16 output
                 tokens each. Every request passes the end of its first cache
                 block with drafts, each from another offset, so the state
                 at that boundary comes from another of the eight slots.
  spec-prefix    the same flags: a prompt of 2295 tokens that passes the
                 block end while decoding; then its text and output again with
                 60 more tokens, which starts over: the block manager caches
                 states only at the ends of prompts; a prompt of 2305 tokens,
                 whose last token runs as a decode without drafts; and one of
                 2900 tokens, cut at the block end.
  spec-hit       the same flags: a prompt of 2295 tokens that passes the
                 block end while decoding; its text and output with 2400 more
                 tokens; and that text once more, which starts from the state
                 the second request's prompt left at token 4608.
  spec-slots     the same flags: beside a decoding request a prompt of 2308
                 tokens, then a prompt of one token and one of 2305 tokens
                 with 2304 of them cached, each after the one before has
                 ended. Both have one token to compute, which the scheduler
                 fills up to eight rows; the reference reads the positions of
                 the seven behind the prompt from the slot's row of prompt
                 positions, where the first of the three left its own.
  spec-mixed     the same flags: beside a decoding request a prompt of 9000
                 tokens, and while its chunks run a prompt of one token and
                 one of eight. The scheduler does not fill the one token up,
                 as another request is still in its prefill; the eight are as
                 many as a decode with drafts has.
  spec-alone     flags dv, for a route of one request without prefix caching
                 (mamba mode `none`): two short prompts, one after the other.
  spec-alone-long  the flags of spec-blocks: a prompt of 2290 tokens alone.

The draft model (Phase 6, block 6), flags v plus "draft": every module output
of the draft model and what each step gives it. Since block 8 also the flags
of spec-blocks, for the runner that drafts by itself:
  draft-short    the requests of spec-short: batches of one to four requests,
                 prefills beside decodes, and every number of accepted drafts
                 up to seven.
  draft-window   beside a decoding request a prompt of 9000 tokens, whose
                 chunks ask for no token, and one of 4590 tokens that passes
                 two block ends while decoding: contexts longer than the
                 draft's window of 2048 tokens and the 2304 of a block, with
                 blocks behind the window given back.
  draft-alone    for a route of one request: a short prompt, then one of 4600
                 tokens.
  muse-draft     the requests of draft-alone for Muse Glimmer, which has no
                 states and no block selections: with the text model's output
                 and the logits.

Mode fast (Phase 6, block 12: RUSTPORT_REF_MODE=fast). Steps in a CUDA graph
record no module output and no block selections, only the plan, the drafts, the
tokens and the states. Prompts beyond the indexer budget therefore end with
their first token:
  fast-short     flags dv and the block selections: a prompt of 151 tokens
                 alone, whose 151 rows do not divide over two ranks; two of
                 100 and 90 tokens beside its decodes; then one of 60, a step
                 of too few tokens to share out the rows.
  fast-alone     the same for a route of one request: 151, then 60 tokens.
  fast-medium    the flags of spec-blocks: prompts of 1500 and 2200 tokens
                 beside a decoding request, then one of 4000 alone.
  fast-long      the flags of spec-blocks: a prompt of 19900 tokens alone, for
                 the scores of the indexer in long contexts.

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
# each, "@name" for the prompt and output of an earlier request, whole with
# tokens None), prompt length cut (None: whole), max_tokens, sampling, start:
# None (at once), ("tokens", name, n), ("end", name) or ("sent", name, s),
# s seconds after that request; stream
GREEDY = {"temperature": 0.0, "ignore_eos": True}
SPEC_LONG = {"values": True, "dump_only": CHUNKED_DUMPS, "dump_topk": True, "states": True}
DRAFT = {**SPEC_LONG, "draft": True}
# Muse Glimmer's text model is the root module.
MUSE_DRAFT = {"values": True, "dump_only": ["", "logits_processor"], "draft": True}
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
    "spec-short": {
        "control": {"dump": True, "values": True, "states": True},
        "requests": [
            ("a", "short-sky-blue", None, 24, {"temperature": 0.0}, None, True),
            ("b", "short-lovelace", 5, 12, GREEDY, None, False),
            ("c", "raw-single", None, 16, GREEDY, None, False),
            ("d", "raw-repeat-4k", 32, 24, GREEDY, None, False),
            ("e", "short-planets", None, 12,
             {"temperature": 0.7, "top_k": 20, "top_p": 0.9, "seed": 1234}, ("end", "b"), False),
        ],
    },
    "spec-medium": {
        "control": {"values": True, "dump_only": CHUNKED_DUMPS, "states": True},
        "requests": [
            ("a", "short-summary", None, 32, GREEDY, None, True),
            ("b", "medium-*", 1500, 10, GREEDY, ("tokens", "a", 4), False),
            ("c", "medium-*", 1500, 10, GREEDY, ("tokens", "a", 4), False),
            ("d", "medium-*", 1500, 10, GREEDY, ("tokens", "a", 4), False),
        ],
    },
    "spec-blocks": {
        "control": SPEC_LONG,
        "requests": [
            (f"r{n}", [(first, 6), ("raw-repeat-4k", n - 6)], None, 16, GREEDY, start, False)
            for n, first, start in [
                (2290, "short-sheep", None), (2294, "short-haiku", None),
                (2297, "short-palindrome", None), (2299, "short-arithmetic", None),
                (2300, "short-e-auto", ("end", "r2290")),
                (2301, "short-great-wall", ("end", "r2294")),
                (2303, "short-translate-fr", ("end", "r2297")),
                (2304, "short-fibonacci-rs", ("end", "r2299")),
            ]
        ],
    },
    "spec-prefix": {
        "control": SPEC_LONG,
        "requests": [
            ("a", [("short-sheep", 6), ("raw-repeat-4k", 2289)], None, 20, GREEDY, None, False),
            ("b", [("@a", None), ("medium-05", 60)], None, 12, GREEDY, ("end", "a"), False),
            ("c", [("short-haiku", 6), ("raw-repeat-4k", 2299)], None, 12, GREEDY,
             ("end", "a"), False),
            ("d", "long-4k", 2900, 8, GREEDY, ("end", "a"), False),
        ],
    },
    "spec-hit": {
        "control": SPEC_LONG,
        "requests": [
            ("a", [("short-haiku", 6), ("raw-repeat-4k", 2289)], None, 20, GREEDY, None, False),
            ("b", [("@a", None), ("raw-repeat-4k", 2400)], None, 2, GREEDY, ("end", "a"), False),
            ("c", [("@b", None), ("medium-05", 20)], None, 8, GREEDY, ("end", "b"), False),
        ],
    },
    "spec-slots": {
        "control": SPEC_LONG,
        "requests": [
            ("a", "short-planets", None, 200, GREEDY, None, True),
            ("b", [("short-haiku", 6), ("raw-repeat-4k", 2302)], None, 4, GREEDY,
             ("tokens", "a", 1), False),
            ("c", "raw-single", None, 10, GREEDY, ("end", "b"), False),
            ("d", [("short-haiku", 6), ("raw-repeat-4k", 2299)], None, 10, GREEDY,
             ("end", "c"), False),
        ],
    },
    "spec-mixed": {
        "control": SPEC_LONG,
        "requests": [
            ("a", "short-planets", None, 100, GREEDY, None, True),
            ("b", "raw-repeat-9k", 9000, 8, GREEDY, ("tokens", "a", 1), False),
            ("c", "raw-single", None, 24, GREEDY, ("sent", "b", 3.5), False),
            ("d", "raw-repeat-4k", 8, 24, GREEDY, ("sent", "b", 3.5), False),
        ],
    },
    "spec-alone": {
        "control": {"dump": True, "values": True, "states": True},
        "requests": [
            ("a", "short-sky-blue", None, 24, GREEDY, None, False),
            ("b", "raw-repeat-4k", 32, 24, GREEDY, ("end", "a"), False),
        ],
    },
    "spec-alone-long": {
        "control": SPEC_LONG,
        "requests": [
            ("a", [("short-sheep", 6), ("raw-repeat-4k", 2284)], None, 32, GREEDY, None, False),
        ],
    },
    "draft-window": {
        "control": DRAFT,
        "requests": [
            ("a", "short-planets", None, 60, GREEDY, None, True),
            ("b", "long-12k", 9000, 24, GREEDY, ("tokens", "a", 1), False),
            ("c", "raw-repeat-9k", 4590, 60, GREEDY, ("tokens", "a", 1), False),
        ],
    },
    "draft-alone": {
        "control": DRAFT,
        "requests": [
            ("a", "short-sky-blue", None, 24, GREEDY, None, False),
            ("b", "raw-repeat-9k", 4600, 24, GREEDY, ("end", "a"), False),
        ],
    },
}
ALL_MODULES = {"dump": True, "values": True, "dump_topk": True, "states": True}
SCENARIOS |= {
    "fast-short": {
        "control": ALL_MODULES,
        "requests": [
            ("a", "medium-*", 151, 60, GREEDY, None, True),
            ("b", "medium-*", 100, 10, GREEDY, ("tokens", "a", 4), False),
            ("c", "medium-*", 90, 10, GREEDY, ("tokens", "a", 4), False),
            ("d", "medium-*", 60, 10, GREEDY, ("end", "b"), False),
        ],
    },
    "fast-alone": {
        "control": ALL_MODULES,
        "requests": [
            ("a", "medium-*", 151, 24, GREEDY, None, False),
            ("b", "medium-*", 60, 24, GREEDY, ("end", "a"), False),
        ],
    },
    "fast-medium": {
        "control": SPEC_LONG,
        "requests": [
            ("a", "short-planets", None, 100, GREEDY, None, True),
            ("b", "medium-*", 1500, 10, GREEDY, ("tokens", "a", 4), False),
            ("c", "long-4k", 2200, 1, GREEDY, ("tokens", "a", 4), False),
            ("d", "long-6k", 4000, 1, GREEDY, ("end", "a"), False),
        ],
    },
    "fast-long": {
        "control": SPEC_LONG,
        "requests": [
            ("a", [("long-12k", 11000), ("raw-repeat-9k", 8900)], None, 1, GREEDY, None, False),
        ],
    },
}
SCENARIOS["draft-short"] = {**SCENARIOS["spec-short"], "control": DRAFT}
SCENARIOS["muse-draft"] = {**SCENARIOS["draft-alone"], "control": MUSE_DRAFT}


class Progress:
    """Tokens streamed, the start and the end of each request, for the start
    triggers."""

    def __init__(self):
        self.cond = threading.Condition()
        self.tokens = {}
        self.sent = set()
        self.ended = set()

    def start(self, name):
        with self.cond:
            self.sent.add(name)
            self.cond.notify_all()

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
            elif start[0] == "sent":
                self.cond.wait_for(lambda: start[1] in self.sent)
            else:
                self.cond.wait_for(lambda: start[1] in self.ended)
        if start[0] == "sent":
            time.sleep(start[2])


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
            # The ids, or the name of the request whose ids belong here.
            ids = []
            for part, tokens in pid:
                if part.startswith("@"):
                    ids.append(part[1:])
                    continue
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

    def resolve(part):
        """A token id, or the prompt and output ids of a request that ended."""
        if isinstance(part, int):
            return [part]
        return results[part]["prompt_token_ids"] + results[part]["output_token_ids"]

    def worker(name, pid, ids, body, start):
        try:
            if start is not None:
                progress.wait(start)
            ids = [t for part in ids for t in resolve(part)]
            body["prompt"] = ids
            sent = time.perf_counter()
            progress.start(name)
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
