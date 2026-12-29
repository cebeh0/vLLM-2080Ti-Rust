# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""A long run against one server (run_soak.sh): does it stay the same?

Sends the same round again and again: the prompts of prompts.py up to --longest
tokens, the short chats with images of image_set.py, and one long request whose
client leaves in the middle of the answer. Every round has a cache salt of its
own, so it computes everything anew while the KV cache fills up and gives
blocks back. From the second round on, tokens and top-20 log probabilities must
be those of the second round. The first one may differ: it starts with an empty
cache of image embeddings, and a picture that another chat has left there may
have been computed together with others, which changes its last bits.

With --full FILE it sends the request of that file at the end, a line of
requests.jsonl of run_engine.sh, and compares the answer with the recorded one:
the full context on a server that has worked for hours.

rounds.jsonl gets one line per round, with a digest of every answer. --report DIR
prints them with the memory that run_soak.sh has noted in memory.csv. With the
directory of a second run it also compares the rounds of both, one by one.

Usage: soak.py --model-dir DIR --served-name NAME --out FILE --minutes N
               [--longest N] [--full FILE] [--port 8000]
       soak.py --report DIR [DIR]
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
    number, end = 0, time.time() + 60 * a.minutes
    with open(a.out, "w", encoding="utf-8") as out:

        def note(record: dict) -> None:
            out.write(json.dumps(record) + "\n")
            out.flush()
            print({k: v for k, v in record.items() if k != "answers"}, flush=True)

        while time.time() < end:
            start, salt, digests, tokens = time.time(), f"round-{number}", {}, 0
            answers = [(p["id"], lambda p=p, ids=ids: complete(base, a.served_name, {
                "id": p["id"], "prompt_token_ids": ids, "salt": salt,
                "body": {**greedy, "max_tokens": p["max_tokens"], "ignore_eos": p["ignore_eos"]}}))
                for p, ids in texts]
            answers += [(name, lambda chat=chat, n=n, more=more: image_set.ask(
                base, a.served_name, chat, n, {**more, "cache_salt": salt})) for name, chat, n, more in chats]
            for name, ask in answers:
                answer = ask()
                tokens += len(answer["output_token_ids"])
                digests[name] = digest(answer)
            leave(base, a.served_name, longest, salt)
            note({"round": number, "start": start, "end": time.time(), "tokens": tokens, "answers": digests})
            number += 1
        if a.full:
            with open(a.full, encoding="utf-8") as f:
                recorded = json.loads(f.readline())
            start = time.time()
            answer = complete(base, a.served_name, {**recorded, "salt": "full"})
            note({"round": "full", "start": start, "end": time.time(), "tokens": len(answer["output_token_ids"]),
                  "prompt_tokens": len(recorded["prompt_token_ids"]), "answers": {recorded["id"]: digest(answer)},
                  "recorded": {recorded["id"]: digest(recorded)}})
    return 0


def other(answers: dict, expected: dict) -> list:
    return [name for name in answers if answers[name] != expected.get(name)]


def report(run_dir: str, against: str | None) -> int:
    def rounds_of(directory: str) -> list:
        with open(f"{directory}/rounds.jsonl", encoding="utf-8") as f:
            return [json.loads(line) for line in f]

    rounds = rounds_of(run_dir)
    if len(rounds) < 3:
        print(f"{len(rounds)} rounds: nothing to compare the second one with")
        return 1
    with open(f"{run_dir}/memory.csv", encoding="utf-8") as f:
        names = next(f).strip().split(",")
        samples = [dict(zip(names, map(float, line.split(",")))) for line in f]
    print(f"{'round':>6} {'minutes':>8} {'requests':>8} {'tokens':>7} {'other':>6}  most of " + ", ".join(names[1:]))
    ok = True
    for i, r in enumerate(rounds):
        differ = other(r["answers"], r.get("recorded") or rounds[1]["answers"])
        ok &= not differ or i == 0
        during = [s for s in samples if r["start"] <= s["time"] <= r["end"]]
        most = ", ".join(f"{max(s[n] for s in during):.0f}" for n in names[1:]) if during else "no sample"
        print(f"{r['round']:>6} {(r['end'] - r['start']) / 60:8.1f} {len(r['answers']):>8} {r['tokens']:>7} "
              f"{len(differ):>6}  {most}" + (f"  {' '.join(differ)}" if differ else ""))
    print(f"{len(rounds)} rounds, {sum(len(r['answers']) for r in rounds)} requests: from the second round on "
          + ("every answer the same" if ok else "OTHER ANSWERS"))
    if against:
        pairs = [(a, b) for a, b in zip(rounds, rounds_of(against)) if a["round"] == b["round"]]
        differ = [f"{a['round']}/{name}" for a, b in pairs for name in other(a["answers"], b["answers"])]
        print(f"against {against}: {len(pairs)} rounds, {sum(len(a['answers']) for a, _ in pairs)} requests, "
              + (f"different: {' '.join(differ)}" if differ else "all the same, round by round"))
        ok &= bool(pairs) and not differ
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", nargs="+")
    ap.add_argument("--model-dir")
    ap.add_argument("--served-name")
    ap.add_argument("--out")
    ap.add_argument("--minutes", type=float)
    ap.add_argument("--longest", type=int, default=50_000)
    ap.add_argument("--full")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    return report(a.report[0], (a.report[1:] or [None])[0]) if a.report else run(a)


if __name__ == "__main__":
    sys.exit(main())
