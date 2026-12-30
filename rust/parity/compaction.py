# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Long chats that are compacted, several at the same time, against a running server.

What a coding agent does: a chat grows to a part of the context, then the whole
of it goes to the server once more under another system prompt, to be summarized,
and the chat goes on with the summary. No cached prefix helps with that, and the
other chats go on meanwhile. Some requests are dropped while the prompt is read
or in the middle of the answer, and sent again, as a client does that gave up.

Usage: compaction.py [--port 8000] [--at-once N] [--seconds 240] [--fill 0.25]
Exit status 1 if a request failed or the server is gone.
"""
import argparse
import http.client
import json
import random
import threading
import time

WORDS = """the of server request token cache kernel memory function return value error file line test
build model layer weight batch step queue block prefix chat answer client stream index table count
buffer thread process signal graph node edge path root branch commit merge patch review config option
setting default number string object array list map key hash lock wait read write open close start""".split()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--at-once", type=int, default=3, help="the route's MAX_NUM_SEQS; one more chat is held")
    ap.add_argument("--seconds", type=float, default=240)
    ap.add_argument("--fill", type=float, default=0.25, help="the part of the context at which a chat is compacted")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    def connect() -> http.client.HTTPConnection:
        return http.client.HTTPConnection("127.0.0.1", args.port, timeout=600)

    connection = connect()
    connection.request("GET", "/v1/models")
    served = json.load(connection.getresponse())["data"][0]
    model, context = served["id"], served["max_model_len"]
    end = time.monotonic() + args.seconds
    lock = threading.Lock()
    failed: list[str] = []
    done: list[tuple] = []  # kind, prompt tokens, cached tokens, answer tokens, first token (s), all (s)
    dropped = {"while reading": 0, "in the answer": 0}

    def text(rng, tokens):
        return " ".join(rng.choices(WORDS, k=max(1, int(tokens / 1.05))))

    def ask(kind, messages, max_tokens, drop=None, after=0.0):
        """The answer, None if it failed or was dropped (after so many seconds of reading)."""
        body = {"model": model, "messages": messages, "max_tokens": max_tokens, "stream": True,
                "stream_options": {"include_usage": True}, "temperature": 0.7}
        connection, start, first, usage, said = connect(), time.monotonic(), None, {}, []
        try:
            connection.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
            if drop == "while reading":
                time.sleep(after)
                with lock:
                    dropped[drop] += 1
                return None
            answer = connection.getresponse()
            if answer.status != 200:
                raise OSError(f"HTTP {answer.status} {answer.read()[:300]!r}")
            ended = False
            for line in answer:
                if not line.startswith(b"data: "):
                    continue
                if line.startswith(b"data: [DONE]"):
                    ended = True
                    break
                chunk = json.loads(line[6:])
                if "error" in chunk:
                    raise OSError(f"error in the stream: {str(chunk)[:300]}")
                usage = chunk.get("usage") or usage
                for choice in chunk.get("choices", []):
                    delta = choice["delta"]
                    piece = delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if piece and first is None:
                        first = time.monotonic() - start
                    said.append(piece)
                if drop == "in the answer" and len(said) > 20:
                    with lock:
                        dropped[drop] += 1
                    return None
            if not ended:
                raise OSError("the stream ended without its end")
        except (OSError, http.client.HTTPException, ValueError) as e:
            with lock:
                failed.append(f"{kind}: {type(e).__name__}: {e}")
            return None
        finally:
            connection.close()
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        with lock:
            done.append((kind, usage.get("prompt_tokens"), cached, usage.get("completion_tokens"),
                         first or 0, time.monotonic() - start))
        return "".join(said)

    def chat(number):
        rng = random.Random(args.seed * 100 + number)
        summary = ""
        while time.monotonic() < end and len(failed) < 5:
            system = {"role": "system", "content": f"You are a coding agent, chat {number}. {text(rng, 1500)}"}
            goal = context * args.fill * rng.uniform(0.6, 1.4)
            messages = [system, {"role": "user", "content": summary + text(rng, goal * rng.uniform(0.7, 0.95))}]
            held = goal * 0.85
            while held < goal and time.monotonic() < end:
                said = ask("chat", messages, rng.choice([60, 200, 400]))
                if said is None:
                    break
                more = rng.randrange(300, 9000)
                held += more
                messages += [{"role": "assistant", "content": said or "."}, {"role": "user", "content": text(rng, more)}]
            compact = [{"role": "system", "content": "Summarize the chat below. Keep every decision and open task."},
                       *messages[1:], {"role": "user", "content": "Write the summary now."}]
            if rng.random() < 0.35:
                ask("compaction", compact, 2000, rng.choice(["while reading", "in the answer"]), rng.uniform(0.2, 6))
            summary = (ask("compaction", compact, rng.choice([500, 1500, 3000])) or "") + "\n"

    threads = [threading.Thread(target=chat, args=(n,)) for n in range(args.at_once + 1)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    try:
        connection = connect()
        connection.request("GET", "/health")
        alive = connection.getresponse().status == 200
    except OSError:
        alive = False
    for kind in ("chat", "compaction"):
        some = [d for d in done if d[0] == kind]
        if some:
            prompts, firsts = sorted(d[1] or 0 for d in some), sorted(d[4] for d in some)
            print(f"{kind}: {len(some)} answered, prompts {prompts[0]}-{prompts[-1]} tokens (median {prompts[len(some) // 2]}), "
                  f"first token after {firsts[len(some) // 2]:.1f} s, at most {firsts[-1]:.1f} s, "
                  f"{sum(d[3] or 0 for d in some)} tokens written")
    print(f"dropped: {dropped}, failed: {len(failed)}, the server answers: {alive}")
    for line in failed[:5]:
        print("  ", line)
    return 0 if alive and not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
