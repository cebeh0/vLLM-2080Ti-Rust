# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Time to the first token for real texts (Phase 6, building block 18;
run_texts.sh starts the server).

The prompts of the launcher's test repeat a short text, so they need few
different rows of the n-gram table, which both sides read from the checkpoint
at every step. Real texts need up to 16 new ones per token. Each text is asked
twice: `cold` right after the checkpoint left the page cache (cold_cache.py),
`warm` once more with another first line, so that the prefix cache does not help
but nearly all rows are in the page cache.

Usage: text_ttft.py run --served-name NAME --checkpoint DIR --out FILE TEXT...
       text_ttft.py report REFERENCE.jsonl[,...] PORT.jsonl[,...]
"""
import argparse
import json
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent


def ask(a, prompt: str) -> dict:
    body = {
        "model": a.served_name, "prompt": prompt, "max_tokens": 8, "temperature": 0, "ignore_eos": True,
        "stream": True, "stream_options": {"include_usage": True},
    }
    request = urllib.request.Request(
        f"http://127.0.0.1:{a.port}/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    time.sleep(0.3)  # IDLE_S of bench_client.py: the last step of the request before
    start, first, usage = time.perf_counter(), None, None
    with urllib.request.urlopen(request, timeout=600) as response:
        for line in response:
            if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                continue
            event = json.loads(line[6:])
            if first is None and event.get("choices"):
                first = time.perf_counter() - start
            usage = event.get("usage") or usage
    return {"ttft_s": first, "prompt_tokens": usage["prompt_tokens"]}


def run(a) -> None:
    ask(a, "Hello there")  # the first request of a server may take longer
    with open(a.out, "x", encoding="utf-8") as out:
        for path in map(Path, a.texts):
            text = path.read_text(encoding="utf-8")[: a.chars]
            for state in ("cold", "warm"):
                if state == "cold":
                    # What another process has mapped may stay.
                    subprocess.run(
                        [sys.executable, "-I", HERE / "cold_cache.py", "--stay-under", "1e9", a.checkpoint],
                        check=True, stdout=subprocess.DEVNULL)
                row = {"text": path.name, "cache": state, **ask(a, f"{state}, {path.name}\n{text}")}
                out.write(json.dumps(row) + "\n")
                print(f"{path.name:24} {state} {row['prompt_tokens']:5} tokens {row['ttft_s'] * 1000:6.0f} ms", flush=True)


def report(a) -> None:
    sides = []
    for files in (a.reference, a.port):
        rows: dict = {}
        for file in files.split(","):
            for line in open(file, encoding="utf-8"):
                row = json.loads(line)
                rows.setdefault((row["text"], row["prompt_tokens"], row["cache"]), []).append(row["ttft_s"] * 1000)
        sides.append(rows)
    reference, port = sides
    if reference.keys() != port.keys():
        sys.exit("the runs have different texts")
    print("median in ms, reference / port\n| text | tokens | cold | warm |\n|---|---:|---:|---:|")
    for text, tokens in dict.fromkeys(key[:2] for key in reference):
        cells = (f"{statistics.median(reference[text, tokens, state]):.0f} / {statistics.median(port[text, tokens, state]):.0f}"
                 for state in ("cold", "warm"))
        print(f"| {text} | {tokens} | " + " | ".join(cells) + " |")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(required=True)
    p = sub.add_parser("run")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--served-name", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--chars", type=int, default=12000, help="of each text")
    p.add_argument("--out", required=True)
    p.add_argument("texts", nargs="+")
    p.set_defaults(do=run)
    p = sub.add_parser("report")
    p.add_argument("reference")
    p.add_argument("port")
    p.set_defaults(do=report)
    a = ap.parse_args()
    a.do(a)


if __name__ == "__main__":
    main()
