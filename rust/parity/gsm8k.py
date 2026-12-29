# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Puts the test questions of GSM8K to a running server, greedy and one after the
other, with --at-once several at a time (Phase 9, building block 2;
run_http.sh, step g). The questions are test.jsonl of
github.com/openai/grade-school-math (MIT). Per question one line with the
answer's text and tokens, its number and whether it is right. quality.py
compares two such runs.

RUSTPORT_CHAT_KWARGS adds chat template arguments as in reference.py,
RUSTPORT_QUIET_KWARGS those with which the model thinks as little as it can
(without it: enable_thinking off, for Qwen4): the answers are shorter, so more
questions fit into the time, and a slip is not thought over again."""
import argparse
import hashlib
import json
import os
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal

QUESTIONS_SHA256 = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
TASK = "\n\nSolve this step by step. Then write the result in a last line of the form \"Answer: <number>\"."
NUMBER = r"-?\$?\s*-?\d[\d,]*(?:\.\d+)?"


def number(text):
    """`text`, a match of NUMBER, as a Decimal."""
    return Decimal(re.sub(r"[\s$,]", "", text))


def result(text):
    """The number of the last `Answer:` line, else the last number; None without one."""
    text = text.replace("*", "").replace("\\", "")
    found = re.findall(rf"Answer:[^\d\n-]*({NUMBER})", text) or re.findall(NUMBER, text)
    return number(found[-1]) if found else None


def ask(a, question, kwargs):
    body = {
        "model": a.served_name, "messages": [{"role": "user", "content": question + TASK}],
        "temperature": 0, "max_tokens": a.max_tokens, "return_token_ids": True, "chat_template_kwargs": kwargs,
    }
    request = urllib.request.Request(
        f"http://127.0.0.1:{a.port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir")  # of the client() of server.sh
    p.add_argument("--served-name", required=True)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--questions", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--first", type=int, help="only the first so many questions")
    p.add_argument("--at-once", type=int, default=1, help="so many questions at a time")
    a = p.parse_args()
    with open(a.questions, "rb") as f:
        data = f.read()
    if hashlib.sha256(data).hexdigest() != QUESTIONS_SHA256:
        raise SystemExit(f"{a.questions} is not the test set this was written for")
    questions = [json.loads(line) for line in data.decode().splitlines()][: a.first]
    kwargs = json.loads(os.environ.get("RUSTPORT_CHAT_KWARGS") or "{}")
    kwargs |= json.loads(os.environ.get("RUSTPORT_QUIET_KWARGS") or '{"enable_thinking": false}')
    right = tokens = 0
    start = time.monotonic()
    with open(a.out, "x", encoding="utf-8") as out, ThreadPoolExecutor(a.at_once) as pool:
        answers = pool.map(lambda q: ask(a, q["question"], kwargs), questions)
        for i, (q, got) in enumerate(zip(questions, answers)):
            expected = number(q["answer"].rsplit("####", 1)[1].strip())
            choice = got["choices"][0]
            text = choice["message"].get("content") or ""
            found = result(text) if choice["finish_reason"] == "stop" else None
            right += found == expected
            tokens += got["usage"]["completion_tokens"]
            row = {
                "id": i, "expected": str(expected), "result": None if found is None else str(found),
                "right": found == expected, "finish_reason": choice["finish_reason"], "text": text,
                "prompt_token_ids": got["prompt_token_ids"], "output_token_ids": choice["token_ids"],
            }
            print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
            if (i + 1) % 100 == 0 or i + 1 == len(questions):
                print(f"{i + 1} questions: {right} right ({100 * right / (i + 1):.2f} %), {tokens} tokens, "
                      f"{time.monotonic() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
