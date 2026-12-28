# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Records the raw answers of a running server to a fixed list of requests
(Phase 5, building block 11).

One request at a time, each on its own connection: status, every header and
the whole body as the server sent them. reference.py checks the tokens of
the parity set; this checks what a client sees around them with the real
model: reasoning and tool parser, streaming, logprobs, stop strings, seeded
sampling, usage and errors. http_compare.py compares two recordings.

Every request that samples has a seed or temperature 0, and stays below the
QSA indexer budget of 2,048 tokens, where the reference repeats itself
bitwise. The exceptions are the two "hit" requests: their prompt fills more
than one KV block (2,112 tokens, with speculative decoding 2,304), so the
second one shows the prefix cache in its usage. They generate one token.

A request with two prompts or two choices (TWO_SEQUENCES) comes while the
engine prefills another one, which ends with its first token. Both of its
sequences then start in the same step. Put to an idle engine, the second one
starts one or two steps after the first, as its arrival falls: on a route
that serves several requests at a time every step computes another batch
then, and the reference itself gives different answers.

RUSTPORT_CHAT_KWARGS adds chat template arguments to every chat, as in
reference.py, RUSTPORT_QUIET_KWARGS to those that are to think as little as the
model can: Qwen4 not at all, Muse Glimmer with a low effort.

Left out is what the port rejects (FINDINGS-PHASE5.md section 16.5): beam search
and whatever needs a grammar. http_image_answers.py asks about images.

Usage: http_answers.py --model-dir DIR --served-name NAME --out FILE
                       --max-model-len N [--port 8000] [--end TEXT]
"""
import argparse
import http.client
import json
import os
import sys
import threading
import time

WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather of a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "Name of the city"},
                "days": {"type": "integer", "description": "Days to forecast"},
            },
            "required": ["city"],
        },
    },
}
RHINE = [{"role": "user", "content": "Nenne drei deutsche Städte am Rhein."}]
SUM = [{"role": "user", "content": "What is 2+2? Think briefly."}]
ASK_WEATHER = [{"role": "user", "content": "What is the weather in Köln for the next 3 days?"}]
TWO_CITIES = [{"role": "user", "content": "Compare the current weather in Paris and in 東京. "
                                          "Call the tool once for each city."}]
AFTER_TOOL = ASK_WEATHER + [
    {"role": "assistant", "content": None, "tool_calls": [
        {"id": "call_1", "type": "function",
         "function": {"name": "get_weather", "arguments": '{"city": "Köln", "days": 3}'}}]},
    {"role": "tool", "tool_call_id": "call_1", "content": '{"forecast": ["12 °C rain", "14 °C", "15 °C sun"]}'},
]
TURNS = [
    {"role": "system", "content": "You are a terse assistant."},
    {"role": "user", "content": "Name a primary colour."},
    {"role": "assistant", "content": "Red."},
    {"role": "user", "content": [{"type": "text", "text": "Another "}, {"type": "text", "text": "one."}]},
]
TWO_SEQUENCES = ("text-two-prompts", "text-n2", "text-n2-stream", "chat-n2")
# The request before them: its prefill takes a few hundred milliseconds.
AHEAD = {"prompt": [1000 + i for i in range(1500)], "max_tokens": 1, "temperature": 0}
CHAT_KWARGS = json.loads(os.environ.get("RUSTPORT_CHAT_KWARGS") or "{}")
QUIET = {"chat_template_kwargs": json.loads(os.environ.get("RUSTPORT_QUIET_KWARGS") or '{"enable_thinking": false}')}
USAGE = {"stream": True, "stream_options": {"include_usage": True}}
EACH_USAGE = {"stream": True, "stream_options": {"include_usage": True, "continuous_usage_stats": True}}


def with_kwargs(body):
    """A request, if it is a chat, with the arguments of RUSTPORT_CHAT_KWARGS."""
    if not CHAT_KWARGS or not isinstance(body, dict) or "messages" not in body:
        return body
    return {**body, "chat_template_kwargs": CHAT_KWARGS | body.get("chat_template_kwargs", {})}


def cases(model: str, max_model_len: int, end: str):
    """(id, method, path, body) of every request, in order. `end` is the text
    of the token that ends a turn."""
    greedy = {"model": model, "temperature": 0}

    def complete(prompt, max_tokens, **more):
        return "POST", "/v1/completions", {**greedy, "prompt": prompt, "max_tokens": max_tokens, **more}

    def chat(messages, max_tokens, **more):
        return "POST", "/v1/chat/completions", {**greedy, "messages": messages, "max_tokens": max_tokens, **more}

    france = "Die Hauptstadt von Frankreich ist"
    count = "Zähle weiter: 1, 2, 3, 4,"
    seeded = {"temperature": 0.9, "seed": 11}
    long = "".join(f"Zeile {i}: Der Wert ist {i * i}.\n" for i in range(220))
    yield "health", "GET", "/health", None
    yield "ping", "GET", "/ping", None
    yield "models", "GET", "/v1/models", None
    yield "version", "GET", "/version", None
    yield "load", "GET", "/load", None

    yield "tokenize-text", "POST", "/tokenize", {"model": model, "prompt": "Grüße, 世界! 🚀", "return_token_strs": True}
    yield "tokenize-chat", "POST", "/tokenize", {"model": model, "messages": TURNS, "tools": [WEATHER]}
    yield "detokenize", "POST", "/detokenize", {"model": model, "tokens": [9419, 11, 1814, 0]}

    yield "text", *complete(france, 24)
    yield "text-stream", *complete(france, 24, stream=True)
    yield "text-stream-usage", *complete(france, 24, **USAGE)
    yield "text-stream-each-usage", *complete(france, 12, **EACH_USAGE)
    yield "text-logprobs", *complete(france, 12, logprobs=5)
    yield "text-stream-logprobs", *complete(france, 12, logprobs=3, stream=True)
    yield "text-echo", *complete(france, 6, echo=True, logprobs=2)
    yield "text-prompt-logprobs", *complete(france, 4, prompt_logprobs=3)
    yield "text-ids", *complete([9419, 11, 1814], 12, return_token_ids=True)
    yield "text-two-prompts", *complete([france, "The capital of Italy is"], 12)
    yield "text-n2", *complete("Es war einmal", 24, n=2, **seeded)
    yield "text-n2-stream", *complete("Es war einmal", 16, n=2, **seeded, **USAGE)
    yield "text-stop", *complete(count, 40, stop=[" 9", "12"])
    yield "text-stop-kept", *complete(count, 40, stop=["9"], include_stop_str_in_output=True)
    yield "text-stop-stream", *complete(count, 40, stop=["9, 10"], stream=True)
    yield "text-sampled", *complete("Once upon a time", 48, temperature=0.8, seed=5, top_p=0.9, top_k=40,
                                    min_p=0.02, presence_penalty=0.3, frequency_penalty=0.2,
                                    repetition_penalty=1.05)
    yield "text-bias", *complete(france, 8, logit_bias={"11751": -100})
    yield "text-ignore-eos", *complete("Answer: yes." + end, 16, ignore_eos=True, skip_special_tokens=False)

    yield "chat", *chat(SUM, 300)
    yield "chat-stream", *chat(SUM, 300, **USAGE)
    yield "chat-cut-in-reasoning", *chat(RHINE, 24)
    yield "chat-budget", *chat(RHINE, 160, thinking_token_budget=24)
    yield "chat-quiet", *chat(RHINE, 96, **QUIET)
    yield "chat-quiet-stream", *chat(RHINE, 96, **QUIET, **EACH_USAGE)
    yield "chat-sampled", *chat(RHINE, 96, **QUIET, temperature=None, seed=7)
    yield "chat-n2", *chat(RHINE, 24, n=2, **QUIET, **seeded)
    yield "chat-logprobs", *chat(SUM, 16, logprobs=True, top_logprobs=3, **QUIET)
    yield "chat-stream-logprobs", *chat(SUM, 16, logprobs=True, top_logprobs=2, stream=True, **QUIET)
    # The logprob kernels come in one variant per width: 16 columns, and ids
    # of the request's own choice.
    yield "text-logprobs-15", *complete(france, 8, logprobs=15)
    yield "chat-logprobs-15", *chat(SUM, 8, logprobs=True, top_logprobs=15, **QUIET)
    yield "text-one-token-id", *complete(france, 8, logprobs=1, logprob_token_ids=[11751])
    yield "chat-five-token-ids", *chat(SUM, 8, logprobs=True, logprob_token_ids=[15, 16, 17, 18, 19], **QUIET)
    yield "chat-all-token-ids", *chat(SUM, 4, logprobs=True, logprob_token_ids=list(range(128)), **QUIET)
    yield "chat-turns", *chat(TURNS, 32, **QUIET)
    yield "chat-stop", *chat(RHINE, 96, stop=["\n"], **QUIET)
    yield "chat-one-token", "POST", "/v1/chat/completions", {
        **greedy, "messages": RHINE, "max_completion_tokens": 1, **QUIET}
    yield "tool", *chat(ASK_WEATHER, 200, tools=[WEATHER], **QUIET)
    yield "tool-stream", *chat(ASK_WEATHER, 200, tools=[WEATHER], **QUIET, **USAGE)
    yield "tool-thinking", *chat(ASK_WEATHER, 400, tools=[WEATHER])
    yield "tool-thinking-stream", *chat(ASK_WEATHER, 400, tools=[WEATHER], stream=True)
    yield "tool-two", *chat(TWO_CITIES, 300, tools=[WEATHER], **QUIET)
    yield "tool-two-stream", *chat(TWO_CITIES, 300, tools=[WEATHER], **QUIET, stream=True)
    yield "tool-none", *chat(ASK_WEATHER, 64, tools=[WEATHER], tool_choice="none", **QUIET)
    yield "tool-result", *chat(AFTER_TOOL, 96, tools=[WEATHER], **QUIET)

    yield "hit-first", *complete(long, 1)
    yield "hit-second", *complete(long, 1)

    yield "wrong-model", "POST", "/v1/completions", {"model": "other", "prompt": "a"}
    # One token too many: the prompt fills the context. (Too large a max_tokens
    # is no error: the reference cuts it to what the context leaves.)
    yield "too-long", *complete([1000] * max_model_len, 1)
    yield "bad-temperature", *chat(RHINE, 4, temperature=-1)
    yield "no-messages", "POST", "/v1/chat/completions", {"model": model}
    yield "broken-json", "POST", "/v1/completions", '{"model": '
    yield "wrong-method", "GET", "/v1/completions", None
    yield "no-route", "GET", "/v1/nothing", None


def ask(port: int, method: str, path: str, body) -> dict:
    data = body if body is None or isinstance(body, str) else json.dumps(body)
    headers = {} if data is None else {"Content-Type": "application/json"}
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    try:
        connection.request(method, path, data, headers)
        answer = connection.getresponse()
        text = answer.read().decode("utf-8")
        return {"status": answer.status, "headers": answer.getheaders(), "body": text}
    finally:
        connection.close()


def ask_behind(port: int, model: str, *request) -> dict:
    """`ask` while the engine is at AHEAD's prefill."""
    ahead = {}
    body = {"model": model, **AHEAD}
    thread = threading.Thread(target=lambda: ahead.update(ask(port, "POST", "/v1/completions", body)))
    thread.start()
    time.sleep(0.1)
    answer = ask(port, *request)
    thread.join()
    if ahead.get("status") != 200:
        raise RuntimeError(f"the request ahead failed: {ahead}")
    return answer


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", help="taken for the common client arguments, not read")
    ap.add_argument("--served-name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-model-len", type=int, required=True)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--end", default="<|im_end|>", help="the token that ends a turn")
    a = ap.parse_args()
    with open(a.out, "w", encoding="utf-8") as out:
        for name, method, path, body in cases(a.served_name, a.max_model_len, a.end):
            body = with_kwargs(body)
            start = time.perf_counter()
            if name in TWO_SEQUENCES:
                answer = ask_behind(a.port, a.served_name, method, path, body)
            else:
                answer = ask(a.port, method, path, body)
            wall = round(time.perf_counter() - start, 3)
            record = {"id": name, "method": method, "path": path, "request": body,
                      "behind": AHEAD if name in TWO_SEQUENCES else None, **answer, "wall_s": wall}
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            print(f"{name:>24}: HTTP {answer['status']}, {len(answer['body'])} characters, {wall:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
