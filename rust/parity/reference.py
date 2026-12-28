# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Greedy results of a running server for the parity set (prompts.py).

Each prompt is tokenized by the server itself (/tokenize, with the chat
template for chat prompts), then generated through /v1/completions from those
token IDs with temperature 0 and the top-20 log-probabilities of every output
position. One JSON line per prompt:

  id, kind, prompt_token_ids, max_tokens, ignore_eos,
  output_token_ids, finish_reason,
  top_logprobs   per output position: [[token_id, logprob], ...] in server order
  drafts         with speculative decoding: per step of the request
                 [accepted, verified] drafts (Phase 6)
  wall_s

The Rust runtime writes the same format, so compare.py checks both against
each other.

With --max-model-len, a prompt whose tokens plus max_tokens exceed the
route's context is skipped (and named on stdout): the NVFP4-KV route serves
208896 tokens, less than very-long-256k needs.

RUSTPORT_CHAT_KWARGS, a JSON object, adds chat template arguments to every chat
prompt: Muse's template writes today's date into the prompt unless it gets one.

Usage: reference.py --model-dir DIR --served-name NAME --out FILE
                    [--port 8000] [--only ID,...] [--max-model-len N]
"""
import argparse
import json
import os
import sys
import time

import requests
from transformers import AutoTokenizer

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import prompts  # noqa: E402

TOP_LOGPROBS = 20


def post(url: str, payload: dict) -> dict:
    r = requests.post(url, json=payload, timeout=7200)
    if r.status_code != 200:
        raise RuntimeError(f"{url}: HTTP {r.status_code}: {r.text[:500]}")
    return r.json()


def tokenize(base: str, served: str, p: dict) -> list[int]:
    if "messages" in p:
        payload = {"model": served, "messages": p["messages"], "add_generation_prompt": True}
        kwargs = json.loads(os.environ.get("RUSTPORT_CHAT_KWARGS") or "{}") | p.get("chat_template_kwargs", {})
        if kwargs:
            payload["chat_template_kwargs"] = kwargs
    else:
        payload = {"model": served, "prompt": p["text"], "add_special_tokens": True}
    return post(f"{base}/tokenize", payload)["tokens"]


def token_id(key: str) -> int:
    prefix = "token_id:"
    if not key.startswith(prefix):
        raise RuntimeError(f"logprob key without token id: {key!r}")
    return int(key[len(prefix):])


def drafts_of(body: dict) -> dict:
    """The drafts of an answer's steps as a server with speculative decoding
    and --per-request-spec-decode-metrics detailed reports them."""
    counts = (body.get("metrics") or {}).get("speculative_decoding")
    if counts is None:
        return {}
    accepted, drafted = counts["per_step_accepted"], counts["per_step_drafted"]
    if len(accepted) != len(drafted):
        raise RuntimeError(f"{len(accepted)} steps accepted drafts, {len(drafted)} verified some")
    return {"drafts": [list(step) for step in zip(accepted, drafted)]}


def generate(base: str, served: str, p: dict, prompt_ids: list[int]) -> dict:
    payload = {
        "model": served,
        "prompt": prompt_ids,
        "max_tokens": p["max_tokens"],
        "ignore_eos": p["ignore_eos"],
        "temperature": 0.0,
        "logprobs": TOP_LOGPROBS,
        "return_tokens_as_token_ids": True,
        "return_token_ids": True,
    }
    body = post(f"{base}/v1/completions", payload)
    choice = body["choices"][0]
    out_ids = choice["token_ids"]
    lp = choice["logprobs"]
    sampled = [token_id(t) for t in lp["tokens"]]
    if sampled != out_ids:
        raise RuntimeError(f"{p['id']}: logprob tokens differ from token_ids")
    if choice.get("prompt_token_ids") != prompt_ids:
        raise RuntimeError(f"{p['id']}: server did not echo the prompt token ids unchanged")
    top = [[[token_id(k), v] for k, v in pos.items()] for pos in lp["top_logprobs"]]
    return {"output_token_ids": out_ids, "finish_reason": choice["finish_reason"], "top_logprobs": top,
            **drafts_of(body)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--served-name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--only", default="")
    ap.add_argument("--max-model-len", type=int, default=0,
                    help="skip prompts whose tokens plus max_tokens exceed it (0: none)")
    a = ap.parse_args()
    base = f"http://127.0.0.1:{a.port}"
    tok = AutoTokenizer.from_pretrained(a.model_dir, trust_remote_code=True)
    todo = prompts.build(tok)
    if a.only:
        wanted = set(a.only.split(","))
        todo = [p for p in todo if p["id"] in wanted]
    with open(a.out, "w", encoding="utf-8") as out:
        for p in todo:
            start = time.perf_counter()
            ids = tokenize(base, a.served_name, p)
            if a.max_model_len and len(ids) + p["max_tokens"] > a.max_model_len:
                print(f"{p['id']:>22}: {len(ids):>7} + {p['max_tokens']:>4} skipped "
                      f"(max_model_len {a.max_model_len})", flush=True)
                continue
            res = generate(base, a.served_name, p, ids)
            rec = {"id": p["id"], "kind": p["kind"], "prompt_token_ids": ids,
                   "max_tokens": p["max_tokens"], "ignore_eos": p["ignore_eos"], **res,
                   "wall_s": round(time.perf_counter() - start, 3)}
            out.write(json.dumps(rec) + "\n")
            out.flush()
            print(f"{p['id']:>22}: {len(ids):>7} + {len(res['output_token_ids']):>4} "
                  f"{res['finish_reason']:<6} {rec['wall_s']:8.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
