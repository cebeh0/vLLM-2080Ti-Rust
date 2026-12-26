# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""CPU time of the server's threads per generated token and per step, and the
latency of a step, for one request at a time (Phase 6, building block 14).

Reads /proc/<pid>/task/<tid>/schedstat (time on a CPU in nanoseconds) of every
process whose program or first argument matches --match, from the second chunk
of the stream to its end. Every step gives one chunk; the tokens of a chunk are taken
to be the average. No benchmark: it says where the host's time goes, not how
fast the server is.

Usage: python3 cpu_profile.py --served-model-name NAME [--tokens 512] [--runs 3]
           [--match "(?i)vllm"]   the reference's processes
"""

import argparse
import json
import pathlib
import re
import time
import urllib.request

PROMPT = (
    "Explain in detail how a four-stroke petrol engine works, step by step, "
    "and what happens to the fuel in each stroke.\n\n"
)


def pids(match):
    for proc in pathlib.Path("/proc").iterdir():
        if proc.name.isdigit():
            try:
                argv = (proc / "cmdline").read_bytes().split(b"\0")
            except OSError:
                continue
            if re.search(match, b" ".join(argv[:2]).decode(errors="replace")):
                yield int(proc.name)


def cpu_times(processes):
    """Nanoseconds on a CPU by process, thread name and thread."""
    times = {}
    for pid in processes:
        for task in pathlib.Path(f"/proc/{pid}/task").iterdir():
            try:
                name = (task / "comm").read_text().strip()
                spent = int((task / "schedstat").read_text().split()[0])
            except OSError:
                continue
            times[pid, name, task.name] = spent
    return times


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--served-model-name", required=True)
    ap.add_argument("--match", default="rustport-server")
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--threads", type=int, default=8, help="list so many of the busiest threads")
    args = ap.parse_args()
    processes = sorted(pids(args.match))
    assert processes, f"no process {args.match}"
    print(f"{len(processes)} processes")
    for run in range(args.runs):
        body = {"model": args.served_model_name, "prompt": PROMPT, "max_tokens": args.tokens,
                "temperature": 0, "ignore_eos": True, "stream": True}
        request = urllib.request.Request(f"{args.url}/v1/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        arrivals = []
        before, count_before = None, None
        with urllib.request.urlopen(request) as answer:
            for line in answer:
                if line.startswith(b"data: {"):
                    arrivals.append(time.monotonic())
                    # From the second chunk on: decode steps alone.
                    if len(arrivals) == 2:
                        before = cpu_times(processes)
            after = cpu_times(processes)
        wall = arrivals[-1] - arrivals[1]
        steps = len(arrivals) - 2
        tokens = args.tokens * steps / (len(arrivals) - 1)
        spent = {k: after[k] - before.get(k, 0) for k in after}
        total = sum(spent.values())
        gaps = sorted(b - a for a, b in zip(arrivals[1:], arrivals[2:]))
        print(f"run {run}: {steps} steps, about {tokens:.0f} tokens, {wall:.2f} s; "
              f"step median {gaps[len(gaps) // 2] * 1e3:.2f} ms, "
              f"95 % {gaps[len(gaps) * 95 // 100] * 1e3:.2f} ms; "
              f"CPU {total / 1e6 / tokens:.2f} ms per token, {total / 1e6 / steps:.2f} ms per step, "
              f"{total / 1e9 / wall:.2f} cores")
        busiest = sorted(spent.items(), key=lambda item: -item[1])[:args.threads]
        for (pid, name, tid), ns in busiest:
            print(f"    pid {pid} {name:<18} {tid}: {ns / 1e6 / steps:7.3f} ms per step, "
                  f"{ns / 1e9 / wall:.2f} cores")


if __name__ == "__main__":
    main()
