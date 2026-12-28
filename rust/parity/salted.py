# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Does a running server repeat a prefill?

Sends the first N tokens of one text, for several N, a few times each. Every
request has its own `cache_salt`, so none finds an earlier one in the prefix
cache and every prefill is computed. Prints, per N, how many different results
came back, and writes one JSON line per request:

  length, repetition, output_token_ids, top_logprobs (of --tokens tokens)

With --compare it reads two such files, of two starts of the server, and sends
nothing.

Usage: salted.py --model-dir DIR --served-name NAME --out FILE [--port 8000]
                 [--repeat 5] [--tokens 1] [--lengths N,...]
       salted.py --compare FILE FILE
"""
import argparse
import json
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])

LENGTHS = (8, 16, 24, 28, 32, 36, 40, 48, 64, 96, 128, 192, 256, 512, 1024, 2048, 4096)


def spread(results: list[list]) -> str:
    """How many different results, and how far the first token's logprobs are apart."""
    kinds = {json.dumps(r) for r in results}
    if len(kinds) == 1:
        return f"{len(results)} results, all the same"
    values = {}
    for r in results:
        for token, logprob in r[0]:
            values.setdefault(token, []).append(logprob)
    apart = max(max(v) - min(v) for v in values.values())
    return f"{len(results)} results, {len(kinds)} different, first token's logprobs up to {apart:.4f} apart"


def compare(files: list[str]) -> int:
    runs = [[json.loads(line) for line in open(f, encoding="utf-8")] for f in files]
    for length in dict.fromkeys(r["length"] for r in runs[0]):
        print(f"{length:>6} tokens: {spread([r['top_logprobs'] for run in runs for r in run if r['length'] == length])}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", nargs=2)
    ap.add_argument("--model-dir")
    ap.add_argument("--served-name")
    ap.add_argument("--out")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--tokens", type=int, default=1)
    ap.add_argument("--lengths", default=",".join(map(str, LENGTHS)))
    a = ap.parse_args()
    if a.compare:
        return compare(a.compare)

    import prompts
    from reference import TOP_LOGPROBS, post, token_id
    from transformers import AutoTokenizer

    base = f"http://127.0.0.1:{a.port}"
    tok = AutoTokenizer.from_pretrained(a.model_dir, trust_remote_code=True)
    (chat,) = [p for p in prompts.build(tok) if p["id"] == "long-6k"]
    ids = post(f"{base}/tokenize", {"model": a.served_name, "prompt": chat["messages"][-1]["content"]})["tokens"]
    with open(a.out, "w", encoding="utf-8") as out:
        for length in map(int, a.lengths.split(",")):
            if length > len(ids):
                raise RuntimeError(f"the text has {len(ids)} tokens only")
            results = []
            for repetition in range(a.repeat):
                body = post(f"{base}/v1/completions", {
                    "model": a.served_name, "prompt": ids[:length], "max_tokens": a.tokens, "ignore_eos": True,
                    "temperature": 0.0, "logprobs": TOP_LOGPROBS, "return_tokens_as_token_ids": True,
                    "return_token_ids": True, "cache_salt": f"salted-{length}-{repetition}",
                })
                cached = ((body["usage"].get("prompt_tokens_details") or {}).get("cached_tokens")) or 0
                if cached:
                    raise RuntimeError(f"{cached} tokens came from the prefix cache")
                (choice,) = body["choices"]
                top = [[[token_id(k), v] for k, v in pos.items()] for pos in choice["logprobs"]["top_logprobs"]]
                results.append(top)
                out.write(json.dumps({"length": length, "repetition": repetition,
                                      "output_token_ids": choice["token_ids"], "top_logprobs": top}) + "\n")
            print(f"{length:>6} tokens: {spread(results)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
