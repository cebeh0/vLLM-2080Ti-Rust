# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""A long run against one server (run_soak.sh): does it stay the same?

Sends the same round again and again: the prompts of prompts.py up to --longest
tokens, the short chats with images of image_set.py, and one long request whose
client leaves in the middle of the answer. Every round has a cache salt of its
own, so it computes everything anew while the KV cache fills up and gives
blocks back. Tokens and top-20 log probabilities must be those of the first
round.

With --full FILE it sends the request of that file at the end, a line of
requests.jsonl of run_engine.sh, and compares the answer with the recorded one:
the full context on a server that has worked for hours.

rounds.jsonl gets one line per round. --report DIR prints them with the memory
that run_soak.sh has noted in memory.csv.

Usage: soak.py --model-dir DIR --served-name NAME --out FILE --minutes N
               [--longest N] [--full FILE] [--port 8000]
       soak.py --report DIR
Exit status 0 when every answer was the same.
"""
import argparse
import hashlib
import json
import sys
import time

sys.path.insert(0, __file__.rsplit("/", 1)[0])


def digest(answer: dict) -> str:
    return hashlib.sha256(json.dumps([answer["output_token_ids"], answer["top_logprobs"]]).encode()).hexdigest()


def leave(base: str, served: str, ids: list, salt: str) -> None:
    """Asks for a long answer and closes the connection after a few pieces of it."""
    import requests

    body = {"model": served, "prompt": ids, "max_tokens": 2000, "ignore_eos": True, "stream": True, "cache_salt": salt}
    with requests.post(f"{base}/v1/completions", json=body, stream=True, timeout=600) as answer:
        answer.raise_for_status()
        for i, _ in enumerate(answer.iter_lines()):
            if i == 10:
                return
    raise RuntimeError("the answer ended before the client left")


def run(a: argparse.Namespace) -> int:
    import image_set
    import prompts
    import reference
    from engine_load import complete
    from transformers import AutoTokenizer

    base = f"http://127.0.0.1:{a.port}"
    tokenizer = AutoTokenizer.from_pretrained(a.model_dir, trust_remote_code=True)
    texts = [(p, reference.tokenize(base, a.served_name, p)) for p in prompts.build(tokenizer)]
    texts = [(p, ids) for p, ids in texts if len(ids) + p["max_tokens"] <= a.longest]
    chats = list(image_set.short_chats())
    longest = max((ids for _, ids in texts), key=len)
    greedy = {"temperature": 0.0, "logprobs": reference.TOP_LOGPROBS}
    first: dict[str, str] = {}
    ok, number, end = True, 0, time.time() + 60 * a.minutes
    with open(a.out, "w", encoding="utf-8") as out:

        def note(record: dict) -> None:
            out.write(json.dumps(record) + "\n")
            out.flush()
            print(json.dumps(record), flush=True)

        while time.time() < end:
            start, salt, other, tokens = time.time(), f"round-{number}", [], 0
            answers = [(p["id"], lambda p=p, ids=ids: complete(base, a.served_name, {
                "id": p["id"], "prompt_token_ids": ids, "salt": salt,
                "body": {**greedy, "max_tokens": p["max_tokens"], "ignore_eos": p["ignore_eos"]}}))
                for p, ids in texts]
            answers += [(name, lambda chat=chat, n=n, more=more: image_set.ask(
                base, a.served_name, chat, n, {**more, "cache_salt": salt})) for name, chat, n, more in chats]
            for name, ask in answers:
                answer = ask()
                tokens += len(answer["output_token_ids"])
                if first.setdefault(name, digest(answer)) != digest(answer):
                    other.append(name)
            leave(base, a.served_name, longest, salt)
            ok &= not other
            note({"round": number, "start": start, "end": time.time(), "requests": len(answers), "tokens": tokens,
                  "other_than_first": other})
            number += 1
        if a.full:
            with open(a.full, encoding="utf-8") as f:
                recorded = json.loads(f.readline())
            start = time.time()
            answer = complete(base, a.served_name, {**recorded, "salt": "full"})
            same = digest(answer) == digest(recorded)
            ok &= same
            note({"round": "full", "start": start, "end": time.time(), "requests": 1,
                  "tokens": len(answer["output_token_ids"]), "prompt_tokens": len(recorded["prompt_token_ids"]),
                  "other_than_first": [] if same else [recorded["id"]]})
    return 0 if ok and number > 1 else 1


def report(run_dir: str) -> int:
    with open(f"{run_dir}/rounds.jsonl", encoding="utf-8") as f:
        rounds = [json.loads(line) for line in f]
    with open(f"{run_dir}/memory.csv", encoding="utf-8") as f:
        names = next(f).strip().split(",")
        samples = [dict(zip(names, map(float, line.split(",")))) for line in f]
    shown = names[1:]
    print(f"{'round':>6} {'minutes':>8} {'requests':>8} {'tokens':>7} {'other':>6}  most of " + ", ".join(shown))
    for r in rounds:
        during = [s for s in samples if r["start"] <= s["time"] <= r["end"]]
        most = ", ".join(f"{max(s[n] for s in during):.0f}" for n in shown) if during else "no sample"
        print(f"{r['round']:>6} {(r['end'] - r['start']) / 60:8.1f} {r['requests']:>8} {r['tokens']:>7} "
              f"{len(r['other_than_first']):>6}  {most}")
    other = sorted({name for r in rounds for name in r["other_than_first"]})
    print(f"{len(rounds)} rounds, {sum(r['requests'] for r in rounds)} requests, "
          + (f"other answers: {', '.join(other)}" if other else "every answer the same"))
    return 1 if other else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report")
    ap.add_argument("--model-dir")
    ap.add_argument("--served-name")
    ap.add_argument("--out")
    ap.add_argument("--minutes", type=float)
    ap.add_argument("--longest", type=int, default=50_000)
    ap.add_argument("--full")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    return report(a.report) if a.report else run(a)


if __name__ == "__main__":
    sys.exit(main())
