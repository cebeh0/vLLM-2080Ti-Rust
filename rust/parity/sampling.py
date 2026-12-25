# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Results of a running server for the sampling set (sampling_set.py).

Like reference.py: each prompt is tokenized by the server (/tokenize, once per
distinct prompt), then generated through /v1/completions from those token IDs,
one request at a time, with the request's sampling fields and the top-20
log-probabilities of every output position. One JSON line per request in the
format of reference.py plus

  config    the name of the sampling configuration
  sampling  every sampling field of the request body (max_tokens, ignore_eos
            and logprobs included), as the port needs them
  check     forced | distribution | exact

Usage: sampling.py --model-dir DIR --served-name NAME --out FILE
                   [--port 8000] [--only-check forced,distribution,exact]
                   [--only ID,...] [--skip-config NAME,...]
                   [--max-model-len N]
"""
import argparse
import json
import sys
import time

from transformers import AutoTokenizer

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import reference  # noqa: E402
import sampling_set  # noqa: E402


def generate(base: str, served: str, p: dict, prompt_ids: list[int], sampling: dict) -> dict:
    payload = {"model": served, "prompt": prompt_ids, **sampling,
               "return_tokens_as_token_ids": True, "return_token_ids": True}
    body = reference.post(f"{base}/v1/completions", payload)
    choice = body["choices"][0]
    out_ids = choice["token_ids"]
    lp = choice["logprobs"]
    sampled = [reference.token_id(t) for t in lp["tokens"]]
    if sampled != out_ids:
        raise RuntimeError(f"{p['id']}: logprob tokens differ from token_ids")
    if choice.get("prompt_token_ids") != prompt_ids:
        raise RuntimeError(f"{p['id']}: server did not echo the prompt token ids unchanged")
    top = [[[reference.token_id(k), v] for k, v in pos.items()] for pos in lp["top_logprobs"]]
    return {"output_token_ids": out_ids, "finish_reason": choice["finish_reason"], "top_logprobs": top,
            **reference.drafts_of(body)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--served-name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--only-check", default="")
    ap.add_argument("--only", default="")
    ap.add_argument("--skip-config", default="",
                    help="leave out the requests with these configurations")
    ap.add_argument("--max-model-len", type=int, default=0,
                    help="skip prompts whose tokens plus max_tokens exceed it (0: none)")
    a = ap.parse_args()
    base = f"http://127.0.0.1:{a.port}"
    tok = AutoTokenizer.from_pretrained(a.model_dir, trust_remote_code=True)
    todo = sampling_set.build(tok)
    if a.skip_config:
        skipped = set(a.skip_config.split(","))
        todo = [p for p in todo if p["config"] not in skipped]
    if a.only_check:
        wanted = set(a.only_check.split(","))
        todo = [p for p in todo if p["check"] in wanted]
    if a.only:
        wanted = set(a.only.split(","))
        todo = [p for p in todo if p["id"] in wanted]
        if len(todo) != len(wanted):
            raise RuntimeError(f"--only names {len(wanted)} requests, {len(todo)} found")
    tokenized: dict[str, list[int]] = {}
    with open(a.out, "w", encoding="utf-8") as out:
        for p in todo:
            start = time.perf_counter()
            key = json.dumps([p.get("messages"), p.get("text"), p.get("chat_template_kwargs")])
            if key not in tokenized:
                tokenized[key] = reference.tokenize(base, a.served_name, p)
            ids = tokenized[key]
            if a.max_model_len and len(ids) + p["max_tokens"] > a.max_model_len:
                continue
            sampling = {"max_tokens": p["max_tokens"], "ignore_eos": p["ignore_eos"],
                        "logprobs": reference.TOP_LOGPROBS, **p["sampling"]}
            res = generate(base, a.served_name, p, ids, sampling)
            rec = {"id": p["id"], "kind": p["kind"], "prompt_token_ids": ids,
                   "max_tokens": p["max_tokens"], "ignore_eos": p["ignore_eos"], **res,
                   "wall_s": round(time.perf_counter() - start, 3),
                   "config": p["config"], "sampling": sampling, "check": p["check"]}
            out.write(json.dumps(rec) + "\n")
            out.flush()
            if p["check"] != "distribution":
                print(f"{p['id']:>32}: {len(ids):>7} + {len(res['output_token_ids']):>4} "
                      f"{res['finish_reason']:<6} {rec['wall_s']:8.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
