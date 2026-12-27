#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""What an open status page costs in speed.

Sends the same request to a running server of the port three times a round,
in changing order: with a page open, without, and without once more. The
third shows how far two equal requests differ anyway. An open page is what
dashboard.html does: one GET of /dashboard/data a second. Every request has a
cache_salt of its own, so nothing comes from the prefix cache, while the
prompt is the same within a round. Long prompts do not always get the same
text twice, and the accepted drafts, so the decode, depend on the text.

A server under the agreed power limit, and no other work on the machine.

Usage: dashboard_cost.py --served-name NAME [--port 8000] [--rounds 9] [--out FILE]
"""

import argparse
import http.client
import json
import random
import statistics
import sys
import threading
import time

ARMS = ("closed", "open", "control")
LANES = {"4K": (4096, 768), "32K": (32768, 512)}


class Page:
    """An open page, while the block runs."""

    def __init__(self, port: int, is_open: bool):
        self.port, self.is_open = port, is_open
        self.end = threading.Event()
        self.took: list[float] = []

    def poll(self) -> None:
        while not self.end.is_set():
            begin = time.perf_counter()
            connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
            connection.request("GET", "/dashboard/data")
            answer = connection.getresponse()
            data = json.loads(answer.read())
            if answer.status != 200 or data["cards_error"]:
                raise RuntimeError(f"{answer.status} {data}")
            self.took.append(time.perf_counter() - begin)
            connection.close()
            self.end.wait(1.0)

    def __enter__(self):
        self.thread = threading.Thread(target=self.poll)
        if self.is_open:
            self.thread.start()
        return self

    def __exit__(self, *_):
        self.end.set()
        if self.is_open:
            self.thread.join()


def request(port: int, name: str, prompt: list[int], tokens: int, salt: str) -> dict:
    """The speed of prefill and decode of one request, and its text."""
    body = {
        "model": name, "prompt": prompt, "max_tokens": tokens, "temperature": 0,
        "ignore_eos": True, "stream": True, "cache_salt": salt,
        "stream_options": {"include_usage": True},
    }
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    begin = time.perf_counter()
    connection.request("POST", "/v1/completions", json.dumps(body), {"Content-Type": "application/json"})
    answer = connection.getresponse()
    if answer.status != 200:
        raise RuntimeError(f"{answer.status} {answer.read()[:300]}")
    first = last = usage = None
    text = []
    for line in answer:
        if not line.startswith(b"data: {"):
            continue
        event = json.loads(line[6:])
        if event.get("choices"):
            last = time.perf_counter()
            first = first or last
            text.append(event["choices"][0]["text"])
        usage = event.get("usage") or usage
    connection.close()
    details = usage.get("prompt_tokens_details") or {}
    if usage["completion_tokens"] != tokens or details.get("cached_tokens"):
        raise RuntimeError(f"not the request that was meant: {usage}")
    return {
        "prefill": len(prompt) / (first - begin),
        "decode": (tokens - 1) / (last - first),
        "text": "".join(text),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--served-name", required=True)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--rounds", type=int, default=9)
    ap.add_argument("--out")
    args = ap.parse_args()
    results = []
    for lane, (length, tokens) in LANES.items():
        for number in range(-1, args.rounds):
            # The same prompts in every run.
            source = random.Random(f"{lane} {number}")
            prompt = [source.randrange(1000, 20000) for _ in range(256)] * (length // 256)
            arms = {}
            for arm in ARMS[number % 3 :] + ARMS[: number % 3]:
                with Page(args.port, arm == "open") as page:
                    arms[arm] = request(args.port, args.served_name, prompt, tokens, str(time.time_ns()))
                arms[arm]["polls"] = page.took
            if number >= 0:  # Before that it is the warm-up.
                results.append({"lane": lane, "round": number} | arms)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as out:
            json.dump(results, out, indent=1)
    polls = [took for r in results for took in r["open"]["polls"]]
    print(f"{args.rounds} rounds, {len(polls)} polls, median {1000 * statistics.median(polls):.0f} ms\n")
    print("| Prompt | | Closed, tok/s | Open, tok/s | Open / closed | Range | Control / closed | Range |")
    print("|---|---|---:|---:|---:|---|---:|---|")
    for lane in LANES:
        rows = [r for r in results if r["lane"] == lane]
        for what in ("prefill", "decode"):
            speeds = {arm: [r[arm][what] for r in rows] for arm in ARMS}
            cells = [f"{statistics.median(speeds[arm]):.1f}" for arm in ("closed", "open")]
            for arm in ("open", "control"):
                ratios = [a / b for a, b in zip(speeds[arm], speeds["closed"])]
                cells += [f"{statistics.median(ratios):.4f}", f"{min(ratios):.3f}–{max(ratios):.3f}"]
            print(f"| {lane} | {what} | " + " | ".join(cells) + " |")
        for arm in ("open", "control"):
            same = sum(r[arm]["text"] == r["closed"]["text"] for r in rows)
            print(f"{lane}: {arm} has the text of closed in {same} of {len(rows)} rounds", file=sys.stderr)


if __name__ == "__main__":
    main()
