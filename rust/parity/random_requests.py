# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Random requests at the same time against a running server.

The port has only the kernel variants that its recipes name, and stops at the
first one that is missing. Which ones a step needs depends on which requests
meet in it. This sends requests whose lengths, cached prefixes, sampling
settings and ends are drawn at random (always the same ones, but they meet
differently every time), one more at a time than the server runs, and drops
some of them in the middle of the answer. It says nothing about the answers;
those the comparisons with the reference check.

Usage: random_requests.py [--port 8000] [--at-once N] [--seconds 60] [--seed 7]
Exit status 1 if a request failed.
"""
import argparse
import http.client
import json
import random
import threading
import time

BLOCK = 2304  # tokens of a KV block of Qwen4's routes with a draft model
CHUNK = 128  # tokens of a prompt in a step beside other requests


def draw(rng: random.Random, prefixes: list) -> tuple:
    """A request's body and whether to drop it in the middle of the answer."""
    length = rng.choice([
        1, 2, 3, 7, 8, 9,
        rng.randrange(1, 40), rng.randrange(1, 300), rng.randrange(100, 3000), rng.randrange(2000, 9000),
        CHUNK * rng.randrange(1, 20) + rng.randrange(-1, 3),
        BLOCK * rng.randrange(1, 4) + rng.randrange(-1, 3),
    ])
    prompt = [rng.randrange(1000, 60000) for _ in range(length)]
    if rng.random() < 0.3:
        known = rng.choice([BLOCK, 2 * BLOCK, 3 * BLOCK, rng.randrange(1, 9000)])
        prompt = rng.choice(prefixes)[:known] + prompt[:rng.choice([0, 1, 2, 9, 200])]
    body = {
        "prompt": prompt,
        "temperature": rng.choice([0, 0, 0.7, 1.0]),
        "max_tokens": rng.choice([1, 2, 7, 8, 9, 30, 100, 250]),
        "ignore_eos": rng.random() < 0.8,
    }
    for name, share, values in (
        ("top_k", 0.5, [0, 1, 20, 50]),
        ("top_p", 0.5, [0.5, 0.9, 1.0]),
        ("logprobs", 0.2, [1, 5, 15, 16, 20]),
        ("repetition_penalty", 0.2, [1.1]),
        ("seed", 0.5, list(range(99))),
    ):
        if rng.random() < share:
            body[name] = rng.choice(values)
    return body, rng.random() < 0.1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--at-once", type=int, default=1, help="the route's MAX_NUM_SEQS; one more is sent")
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    prefixes = [[rng.randrange(1000, 60000) for _ in range(9000)] for _ in range(4)]
    lock = threading.Lock()
    counts = {"answered": 0, "dropped": 0}
    failed: list[str] = []

    def connect() -> http.client.HTTPConnection:
        return http.client.HTTPConnection("127.0.0.1", args.port, timeout=120)

    connection = connect()
    connection.request("GET", "/v1/models")
    model = json.load(connection.getresponse())["data"][0]["id"]
    end = time.monotonic() + args.seconds

    def one() -> None:
        with lock:
            body, drop = draw(rng, prefixes)
            pause = rng.random() * 0.3
        time.sleep(pause)
        connection = connect()
        what = {k: v for k, v in body.items() if k != "prompt"} | {"prompt tokens": len(body["prompt"])}
        try:
            connection.request("POST", "/v1/completions", json.dumps({"model": model, "stream": drop} | body),
                               {"Content-Type": "application/json"})
            answer = connection.getresponse()
            text = answer.read(40 if drop else None)
            error = None if answer.status == 200 else f"HTTP {answer.status} {text[:200]!r}"
        except (OSError, http.client.HTTPException) as e:
            error = f"{type(e).__name__}: {e}"
        finally:
            connection.close()
        with lock:
            if error:
                failed.append(f"{error} for {what}")
            else:
                counts["dropped" if drop else "answered"] += 1

    def send() -> None:
        while time.monotonic() < end and len(failed) < 5:
            one()

    threads = [threading.Thread(target=send) for _ in range(args.at_once + 1)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    print(f"{counts['answered']} answered, {counts['dropped']} dropped, {len(failed)} failed")
    for line in failed[:5]:
        print("  ", line)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
