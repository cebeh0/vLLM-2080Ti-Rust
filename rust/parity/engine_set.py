# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""The loads of the engine parity runs (Phase 5, building block 6).

A load is a list of phases; a phase is a list of requests the client sends in
order, keeping a fixed number of them in flight (engine_load.py). A request:

  id        "<phase>-<number>-<name>", sent as X-Request-Id. The runner frees
            the slots of requests that end together in the order of their ids,
            so the number keeps that order the same in every run
  kind      short | medium | long | very-long | raw | shared | sampled
  prompt    token ids, or
  follow    (id, token ids): the prompt and the answer of an earlier request
            of the phase, then these tokens
  body      the sampling fields of /v1/completions
  salt      cache_salt, or None

Loads:
  main      plain   the 50 prompts of the Phase-2 parity set (prompts.py), as
                    far as the route's context holds them, in a fixed shuffled
                    order: no two share a prefix. Among them requests with a
                    seed and with penalties, two without a seed, and two with
                    prompt logprobs, one of them over more than 1024 rows
            prefix  requests that share prefixes: documents of 4,500 to 20,000
                    tokens asked several times, a shorter part of one of them,
                    the same prompt twice, one with a cache salt, one with
                    prompt logprobs (reads nothing from the cache), prompts of
                    exactly two blocks and one token more, continued answers,
                    and short chats with a common system prompt below a block
  tight     four long prompts and short ones for a KV cache that cannot hold
            them all: admissions that wait for free blocks
  preempt   for a KV cache of 140 blocks, with speculative decoding 235: three
            long prompts whose outputs grow past the blocks left next to short
            sampled requests, then the same next to one with prompt logprobs:
            preemption and resumption
  long      a prompt that nearly fills the route's max_model_len next to short
            and long ones, then its document again with another question
  plp       one long prompt with prompt logprobs, alone and next to decodes,
            for a server with the profile's own KV cache size
  short     the requests of main that stay within the QSA indexer budget and
            whose samples do not depend on the global generator (Phase 6):
            with speculative decoding a long request that scatters accepts
            other drafts, which changes the steps the short ones run in

  single    the requests of main without prompt logprobs, for fp8kv1x: with
            speculative decoding the reference has no memory left for them
            there and ends, even with the fewest KV blocks its context needs

Lengths: above the QSA indexer budget (2048 tokens of context) the reference
is not deterministic (deviation A6), so a request whose prompt and max_tokens
pass it ignores eos. Its length, and with it the schedule, then does not
depend on what it samples. A prompt just below the budget gets fewer output
tokens instead of crossing it.

With speculative decoding (Phase 6) a KV block holds 2,304 tokens instead of
2,112, the reference refuses min_p, and a step looks at up to seven drafts
past the last token, so the budget ends that much earlier.

Muse Glimmer (Phase 8) has no such indexer, so nothing there ignores eos for
that reason, and its KV blocks hold 64 tokens.
"""
from __future__ import annotations

import random

import prompts

BUDGET = 2048
DRAFTS = 7

QUESTIONS = [
    "Summarize the code above in three sentences.",
    "Which function above would you test first, and why?",
    "Name two classes from the code above and explain them briefly.",
    "What does the first file above depend on?",
]
SYSTEM = (
    "You are the assistant of a small workshop that repairs bicycles, sewing machines and radios. "
    "Answer in at most three sentences. Name the tool first, then the step. Never recommend working "
    "on a plugged-in device. If a part is missing, say which one and where such parts are usually "
    "sold. Prices are in euros and only estimates. The workshop opens at nine and closes at six; on "
    "Saturdays it closes at one. Repairs that take longer than an hour need an appointment. "
)
CHATS = [
    "The chain of my bicycle keeps jumping. What can I do?",
    "My sewing machine skips stitches on thick fabric.",
    "The radio hums as soon as I touch the antenna.",
    "Can I bring a tandem on Saturday afternoon?",
    "How do I find a slow leak in a tube?",
    "Which oil is right for an old sewing machine?",
]


def greedy(max_tokens: int, ignore_eos: bool, **extra) -> dict:
    return {"max_tokens": max_tokens, "ignore_eos": ignore_eos, "temperature": 0.0,
            "logprobs": 20, **extra}


class Builder:
    """Numbers the requests of a load."""

    def __init__(self, tokenizer, tokenize, max_model_len: int, speculative: bool, muse: bool):
        self.tok = tokenizer
        self.tokenize = tokenize  # request dict of prompts.py -> token ids
        self.max_model_len = max_model_len
        self.speculative = speculative
        self.budget = BUDGET - DRAFTS if speculative else BUDGET
        self.block = 2304 if speculative else 2112
        if muse:
            self.budget, self.block = max_model_len, 64
        self.src = prompts.Sources(tokenizer)
        self.out = []
        self.skipped = []

    def bounded(self, ids: list[int], max_tokens: int, ignore_eos: bool, **extra) -> dict:
        """A greedy body that stays on one side of the indexer budget."""
        n = len(ids)
        if n + max_tokens > self.budget:
            if n + 32 <= self.budget:
                max_tokens = self.budget - n
            else:
                ignore_eos = True
        return greedy(max_tokens, ignore_eos, **extra)

    def phase(self, name: str) -> list[dict]:
        self.name, self.requests = name, []
        self.out.append((name, self.requests))
        return self.requests

    def add(self, name: str, kind: str, prompt: list[int] | None, body: dict, *,
            follow: tuple | None = None, salt: str | None = None) -> str:
        rid = f"{self.name}-{len(self.requests):03d}-{name}"
        if prompt is not None and len(prompt) + body["max_tokens"] > self.max_model_len:
            self.skipped.append((name, len(prompt)))
            return ""
        self.requests.append({"id": rid, "kind": kind, "prompt": prompt, "follow": follow,
                              "body": body, "salt": salt})
        return rid

    def chat(self, content: str, system: str | None = None) -> list[int]:
        messages = [{"role": "user", "content": content}]
        if system is not None:
            messages.insert(0, {"role": "system", "content": system})
        return self.tokenize({"messages": messages})

    def raw(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False)


def min_p(b: Builder) -> dict:
    """min_p of the sampled requests, which speculative decoding refuses."""
    return {} if b.speculative else {"min_p": 0.05}


def main_load(b: Builder) -> None:
    b.phase("plain")
    items = []
    for p in prompts.build(b.tok):
        ids = b.tokenize(p)
        items.append((p["id"], p["kind"], ids, b.bounded(ids, p["max_tokens"], p["ignore_eos"])))
    short = {p["id"]: p for p in prompts.short_prompts()}

    def sampled(name, pid, **body):
        ids = b.tokenize(short[pid])
        items.append((name, "sampled", ids, {"logprobs": 5, **body}))

    sampled("seed-topk-topp", "short-planets", max_tokens=128, ignore_eos=False,
            temperature=0.7, top_k=20, top_p=0.9, seed=1234)
    sampled("seed-topp", "short-sky-blue", max_tokens=128, ignore_eos=False,
            temperature=1.0, top_k=0, top_p=0.9, seed=12)
    sampled("seed-minp-penalties", "short-e-auto", max_tokens=128, ignore_eos=False,
            temperature=1.0, seed=99, presence_penalty=0.5, frequency_penalty=0.5, **min_p(b))
    sampled("greedy-repetition", "short-haiku", max_tokens=128, ignore_eos=False,
            temperature=0.0, repetition_penalty=1.1)
    sampled("free-a", "short-lovelace", max_tokens=96, ignore_eos=True, temperature=1.0)
    sampled("free-b", "short-palindrome", max_tokens=96, ignore_eos=True, temperature=0.8, top_k=40)
    doc, _ = b.src.document(200, 1500)
    ids = b.chat(doc + QUESTIONS[0])
    items.append(("prompt-logprobs-1k", "sampled", ids, b.bounded(ids, 8, False, prompt_logprobs=20)))
    doc, _ = b.src.document(230, 3600)
    ids = b.chat(doc + QUESTIONS[1])
    items.append(("prompt-logprobs-3k", "sampled", ids, b.bounded(ids, 8, False, prompt_logprobs=20)))
    random.Random(20261222).shuffle(items)
    for name, kind, ids, body in items:
        b.add(name, kind, ids, body)

    b.phase("prefix")
    docs = {}
    start = 300
    for name, target in (("d4k", 4500), ("d9k", 9000), ("d13k", 13000), ("d20k", 20000)):
        docs[name], start = b.src.document(start, target)
        start += 7

    def ask(doc: str, q: int, max_tokens: int = 64, **extra) -> str:
        salt = extra.pop("salt", None)
        ids = b.chat(docs[doc] + QUESTIONS[q])
        return b.add(f"{doc}-q{q}", "shared", ids, b.bounded(ids, max_tokens, False, **extra), salt=salt)

    def chat(q: int) -> str:
        ids = b.chat(CHATS[q], SYSTEM)
        return b.add(f"chat-{q}", "short", ids, b.bounded(ids, 160, False))

    ask("d4k", 0, 96)
    chat(0)
    ask("d4k", 1)
    chat(1)
    first = ask("d9k", 0, 96)
    ask("d4k", 0)
    ask("d9k", 1)
    chat(2)
    ask("d13k", 0)
    # The first 6,000 tokens of the 9k document, then other text.
    ids = b.chat(docs["d9k"] + QUESTIONS[0])[:6000] + b.raw(docs["d20k"])[:500]
    b.add("d9k-part", "shared", ids, b.bounded(ids, 64, False))
    ask("d13k", 1)
    ask("d4k", 0, salt="a")
    b.add("d9k-more", "shared", None, greedy(64, True),
          follow=(first, b.raw("\n\nNow say the same in one sentence.\n")))
    chat(3)
    ask("d13k", 0, 8, prompt_logprobs=1)
    # Three requests for a document nobody has asked for yet.
    ask("d20k", 0)
    ask("d20k", 1)
    ask("d20k", 2)
    chat(4)
    exact = b.raw(docs["d13k"])
    b.add("two-blocks", "raw", exact[:2 * b.block], greedy(32, True))
    b.add("two-blocks-again", "raw", exact[:2 * b.block], greedy(32, True))
    b.add("two-blocks-one-more", "raw", exact[:2 * b.block + 1], greedy(32, True))
    ask("d9k", 0)
    chat(5)
    ask("d20k", 3)
    ask("d4k", 3)


def tight_load(b: Builder) -> None:
    """Prompts that leave no room for the next one until a request ends."""
    b.phase("tight")
    text, start = "", 420
    for name, blocks in (("a", 31), ("b", 31), ("c", 31), ("d", 24)):
        doc, start = b.src.document(start, (blocks + 1) * b.block)
        ids = b.raw(doc)[:blocks * b.block - 60]
        b.add(f"long-{name}", "very-long", ids, greedy(160, True))
        start += 3
        text = doc
    for q in range(4):
        ids = b.chat(CHATS[q], SYSTEM)
        b.add(f"chat-{q}", "short", ids, b.bounded(ids, 160, False))
    ids = b.raw(text)[:3 * b.block - 40]
    b.add("late", "long", ids, greedy(160, True))


def preempt_load(b: Builder) -> None:
    """Three prompts of 39 blocks fit into 140 with one block each for the
    other groups and a short request beside them; their last block fills up
    during their output, and the pool has no three more. With speculative
    decoding a request holds 33 to 43 blocks more, for the states behind its
    drafts and the drafter's window: 235 blocks are then as scarce."""
    longs, start = [], 560
    for _ in range(6):
        doc, start = b.src.document(start, 40 * b.block)
        longs.append(b.raw(doc)[:39 * b.block - 60 - 40 * (len(longs) % 3)])
        start += 3
    if any(len(ids) < 38 * b.block for ids in longs):
        raise RuntimeError("a long prompt of the preemption load is too short")

    def short(q: int, name: str, **body) -> None:
        ids = b.chat(CHATS[q], SYSTEM)
        b.add(name, "sampled", ids, {"max_tokens": 200, "ignore_eos": True, "logprobs": 5, **body})

    b.phase("preempt")
    for i in range(3):
        b.add(f"long-{i}", "very-long", longs[i], greedy(300, True))
    short(0, "seed-penalties", temperature=1.0, seed=99,
          presence_penalty=0.5, frequency_penalty=0.5, **min_p(b))
    short(1, "greedy-repetition", temperature=0.0, repetition_penalty=1.1)
    short(2, "seed-topk-topp", temperature=0.7, top_k=20, top_p=0.9, seed=1234)
    short(3, "greedy", temperature=0.0)

    b.phase("preempt-plp")
    for i in range(3, 6):
        b.add(f"long-{i}", "very-long", longs[i], greedy(300, True))
    doc, _ = b.src.document(200, 1200)
    ids = b.chat(doc + QUESTIONS[0])
    b.add("prompt-logprobs-1k", "sampled", ids, greedy(200, True, prompt_logprobs=20))


def long_load(b: Builder) -> None:
    # Room for the question, the chat template and the output.
    doc, start = b.src.document(0, b.max_model_len - 1500)
    other, _ = b.src.document(start + 3, 30000)
    b.phase("long")
    ids = b.chat(doc + QUESTIONS[0])
    b.add("full-q0", "very-long", ids, greedy(256, True))
    chat = b.chat(CHATS[0], SYSTEM)
    b.add("chat-0", "short", chat, b.bounded(chat, 160, False))
    b.add("other", "long", b.chat(other + QUESTIONS[1]), greedy(256, True))
    chat = b.chat(CHATS[1], SYSTEM)
    b.add("chat-1", "short", chat, b.bounded(chat, 160, False))
    b.phase("long-again")
    b.add("full-q1", "very-long", b.chat(doc + QUESTIONS[1]), greedy(64, True))
    chat = b.chat(CHATS[2], SYSTEM)
    b.add("chat-2", "short", chat, b.bounded(chat, 160, False))


def plp_load(b: Builder) -> None:
    doc, _ = b.src.document(230, 4000)
    ids = b.chat(doc + QUESTIONS[1])
    b.phase("alone")
    b.add("prompt-logprobs-4k", "sampled", ids, greedy(4, True, prompt_logprobs=20))
    b.phase("beside")
    for q in range(3):
        c = b.chat(CHATS[q], SYSTEM)
        b.add(f"chat-{q}", "short", c, greedy(256, True))
    b.add("prompt-logprobs-4k", "sampled", ids[1:], greedy(4, True, prompt_logprobs=20))


def short_load(b: Builder) -> None:
    main_load(b)
    b.out = [(name, [r for r in reqs
                     if r["prompt"] is not None
                     and len(r["prompt"]) + r["body"]["max_tokens"] <= b.budget
                     and (r["body"]["temperature"] == 0 or "seed" in r["body"])])
             for name, reqs in b.out]


def single_load(b: Builder) -> None:
    main_load(b)
    b.out = [(name, [r for r in reqs if "prompt_logprobs" not in r["body"]]) for name, reqs in b.out]


LOADS = {"main": main_load, "tight": tight_load, "preempt": preempt_load,
         "long": long_load, "plp": plp_load, "short": short_load, "single": single_load}
# Seconds between the requests of a phase, for a load whose order of arrival
# matters: sent at once, a short prompt overtakes a long one on its way in.
SPACING = {"preempt": 0.3}


def build(load: str, tokenizer, tokenize, max_model_len: int, speculative: bool = False,
          muse: bool = False):
    """(phases, skipped prompts) of a load."""
    b = Builder(tokenizer, tokenize, max_model_len, speculative, muse)
    LOADS[load](b)
    ids = [r["id"] for _, reqs in b.out for r in reqs]
    if len(set(ids)) != len(ids):
        raise RuntimeError("request ids repeat")
    return b.out, b.skipped
