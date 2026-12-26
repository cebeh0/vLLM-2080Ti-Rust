# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Throughput with several requests at a time (Phase 6, building block 18).

The launcher's performance test sends one request after the other. Here as
many clients as the route has slots each send their next request when their
last one ends, so every slot stays busy until the last requests of a lane.
Two lanes, each --repeats times:
  filler   REQUESTS prompts of 4,096 tokens in the launcher's repeating
           pattern, 128 tokens each. The draft model guesses the pattern, so
           nearly every draft is accepted
  chat     the short chats of the parity set (prompts.py), 256 tokens each.
           Up to the QSA indexer budget both sides generate the same tokens
           when a request runs alone, so they verify about the same drafts
Every prompt of the filler lane starts with its own words: none finds blocks of
another in the prefix cache.

One JSON line per lane and repeat: the output tokens per second over all
requests (from the first one sent to the last one done), the times to the
first token, each request's decode rate and, with the processes in RP_PIDS
(run_bench.sh), the server's CPU time. A request that ends early or a filler
answer that leaves the pattern fails the run.

Usage: bench_parallel.py --served-name NAME --slots N --out FILE
                         [--repeats 3] [--port 8000]
"""
import argparse
import itertools
import json
import os
import sys
import threading
import time

import requests

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import prompts  # noqa: E402
import reference  # noqa: E402

REQUESTS = 12
FILLER = (4096, 128)
CHAT_TOKENS = 256
CLOCK = os.sysconf("SC_CLK_TCK")


def cpu_seconds() -> float | None:
    """User and system time of the processes in RP_PIDS (pid:name;...)."""
    pids = [item.split(":", 1)[0] for item in os.environ.get("RP_PIDS", "").split(";") if item]
    if not pids:
        return None
    ticks = 0
    for pid in pids:
        with open(f"/proc/{pid}/stat", encoding="utf-8") as f:
            fields = f.read().rsplit(")", 1)[1].split()
        ticks += int(fields[11]) + int(fields[12])
    return ticks / CLOCK


def stream(base: str, served: str, ids: list[int], max_tokens: int) -> dict:
    """Sends one request and reads its stream: when tokens came, and which."""
    sent = time.perf_counter()
    body = {"model": served, "prompt": ids, "max_tokens": max_tokens, "temperature": 0, "ignore_eos": True,
            "stream": True, "return_token_ids": True}
    arrivals, tokens = [], []
    with requests.post(f"{base}/v1/completions", json=body, stream=True, timeout=7200) as answer:
        if answer.status_code != 200:
            raise RuntimeError(f"HTTP {answer.status_code}: {answer.text[:300]}")
        for line in answer.iter_lines(chunk_size=None):
            if not line.startswith(b"data: {"):
                continue
            event = json.loads(line[6:])
            if "error" in event:
                raise RuntimeError(f"stream: {event}")
            new = [t for choice in event["choices"] for t in choice.get("token_ids") or ()]
            if new:
                arrivals.append((time.perf_counter(), len(new)))
                tokens += new
    if len(tokens) != max_tokens:
        raise RuntimeError(f"{len(tokens)} tokens instead of {max_tokens}")
    (first, count), (last, _) = arrivals[0], arrivals[-1]
    decode = (len(tokens) - count) / (last - first) if last > first else None
    return {"ttft_s": first - sent, "decode_tok_s": decode, "end": last, "tokens": tokens}


def filler_lane(base: str, served: str, repeat: int) -> list[tuple]:
    """(prompt, tokens to generate, expected tokens) of each request."""
    length, more = FILLER

    def ids(text):
        return reference.post(f"{base}/tokenize", {"model": served, "prompt": text,
                                                   "add_special_tokens": False})["tokens"]
    pattern = ids(" 1 2 3 4")
    lane = []
    for i in range(REQUESTS):
        head = ids(f"parallel-{repeat}-{i}\n")
        rest = list(itertools.islice(itertools.cycle(pattern), length - len(head) + more))
        lane.append((head + rest[:-more], more, rest[-more:]))
    return lane


def chat_lane(base: str, served: str) -> list[tuple]:
    return [(reference.tokenize(base, served, p), CHAT_TOKENS, None) for p in prompts.short_prompts()]


def run_lane(base: str, served: str, slots: int, lane: list[tuple]) -> dict:
    results, errors = [None] * len(lane), []
    queue = iter(range(len(lane)))
    lock = threading.Lock()

    def client():
        while not errors:
            with lock:
                i = next(queue, None)
            if i is None:
                return
            ids, max_tokens, expected = lane[i]
            try:
                results[i] = stream(base, served, ids, max_tokens)
                if expected is not None and results[i]["tokens"] != expected:
                    raise RuntimeError("the answer leaves the prompt's pattern")
            except Exception as e:  # noqa: BLE001 - reported by the main thread
                errors.append(f"request {i}: {e}")

    cpu = cpu_seconds()
    start = time.perf_counter()
    clients = [threading.Thread(target=client) for _ in range(slots)]
    for thread in clients:
        thread.start()
    for thread in clients:
        thread.join()
    if errors:
        raise SystemExit("; ".join(errors))
    wall = max(r["end"] for r in results) - start
    if cpu is not None:
        cpu = cpu_seconds() - cpu
    tokens = sum(len(r["tokens"]) for r in results)
    return {"requests": len(lane), "prompt_tokens": sum(len(ids) for ids, _, _ in lane), "output_tokens": tokens,
            "wall_s": wall, "output_tok_s": tokens / wall, "ttft_s": [r["ttft_s"] for r in results],
            "decode_tok_s": [r["decode_tok_s"] for r in results], "server_cpu_s": cpu}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", help="taken for the common client arguments, not read")
    ap.add_argument("--served-name", required=True)
    ap.add_argument("--slots", type=int, required=True, help="the route's max_num_seqs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    base = f"http://127.0.0.1:{a.port}"
    with open(a.out, "w", encoding="utf-8") as out:
        # The first repeat only warms up.
        for repeat in range(a.repeats + 1):
            for name, lane in (("filler", filler_lane(base, a.served_name, repeat)),
                               ("chat", chat_lane(base, a.served_name))):
                record = {"lane": name, "repeat": repeat, "slots": a.slots,
                          **run_lane(base, a.served_name, a.slots, lane)}
                if repeat:
                    out.write(json.dumps(record) + "\n")
                    out.flush()
                print(f"{name} {repeat or 'warm-up'}: {record['requests']} requests, {a.slots} at a time, "
                      f"{record['output_tok_s']:.1f} tok/s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
