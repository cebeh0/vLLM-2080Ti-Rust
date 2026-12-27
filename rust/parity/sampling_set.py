# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""The sampling set of Phase 3, building block 8 (docs/rust-port/FINDINGS-PHASE3.md).

Three parts, in this order (the order fixes the random state of an unseeded
request in the reference, so it must not change between runs):

  forced        the 20 short prompts of prompts.py without a seed, one sampling
                configuration each. The port commits the reference's tokens
                (teacher forcing) and must give the same logprobs and processed
                logits at every position.
  distribution  one raw prompt (DIST_PROMPT) DIST_REPEATS times per distribution
                configuration, one output token each, without a seed. Only the
                distribution of the tokens is compared. The prompt was chosen
                for a broad next token whose kept sets the top-20 logprobs
                settle (top-20 mass 0.915, top-p 0.9 keeps 18 tokens).
  exact         the 50 prompts of prompts.py, each with a seed and one sampling
                configuration. Up to the QSA budget the tokens must be equal,
                above it as in deviation A6.

Every request asks for 20 logprobs. Each entry:
  id, kind, messages or text (+ chat_template_kwargs), max_tokens, ignore_eos,
  sampling   the sampling fields of the request body besides max_tokens,
             ignore_eos and logprobs
  check      forced | distribution | exact
"""
from __future__ import annotations

import copy

import prompts

SEED_BASE = 1000
DIST_REPEATS = 600
DIST_PROMPT = {"id": "raw-fruits", "kind": "raw", "text": "Fruits: apple, banana,",
               "max_tokens": 1, "ignore_eos": True}


def configs(tokenizer) -> dict[str, dict]:
    """The sampling configurations. Fields left out take the defaults of
    generation_config.json (temperature 1.0, top_k 20, top_p 0.95)."""

    def one_token(text: str) -> int:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) != 1:
            raise RuntimeError(f"{text!r} is {len(ids)} tokens")
        return ids[0]

    return {
        "default": {},
        "temp-0.7-top-p-0.9": {"temperature": 0.7, "top_k": 0, "top_p": 0.9},
        "top-k-40": {"top_k": 40, "top_p": 1.0},
        "min-p-0.05": {"top_k": 0, "top_p": 1.0, "min_p": 0.05},
        "penalties": {"repetition_penalty": 1.1, "presence_penalty": 0.3, "frequency_penalty": 0.2},
        "hot-1.3": {"temperature": 1.3, "top_k": 0, "top_p": 0.98},
        "logit-bias": {"logit_bias": {str(one_token(" the")): -3.0, str(one_token(" and")): 2.0}},
        "min-tokens-48": {"min_tokens": 48},
        "thinking-budget-32": {"thinking_token_budget": 32},
    }


# The configurations of the distribution part and the sampler path each takes
# on the FP8-KV route without a seed.
DIST_CONFIGS = {
    "default": {},  # FlashInfer, top-k and top-p
    "top-p-0.9": {"top_k": 0, "top_p": 0.9},  # FlashInfer, top-p only
    "temp-0.8-min-p-0.02": {"temperature": 0.8, "top_k": 0, "top_p": 1.0, "min_p": 0.02},  # Gumbel
}

# Configurations that only make sense for chat prompts with thinking on.
CHAT_ONLY = {"thinking-budget-32", "min-tokens-48"}


def build(tokenizer) -> list[dict]:
    conf = configs(tokenizer)
    names = list(conf)
    base = prompts.build(tokenizer)
    short = [p for p in base if p["kind"] == "short"]
    out: list[dict] = []

    def with_config(p: dict, name: str, sampling: dict, check: str, suffix: str = "") -> dict:
        q = copy.deepcopy(p)
        q["id"] = f"{check}-{p['id']}{suffix}"
        q["config"] = name
        q["sampling"] = copy.deepcopy(sampling)
        q["check"] = check
        return q

    def chat_with_thinking(p: dict) -> bool:
        return "messages" in p and p.get("chat_template_kwargs", {}).get("enable_thinking", True)

    def pick(i: int, p: dict) -> str:
        """Configurations in rotation, skipping the chat-only ones where they
        would do nothing."""
        k = i
        while True:
            name = names[k % len(names)]
            if name not in CHAT_ONLY or chat_with_thinking(p):
                return name
            k += 1

    for i, p in enumerate(short):
        name = pick(i, p)
        out.append(with_config(p, name, conf[name], "forced"))

    for name, sampling in DIST_CONFIGS.items():
        for r in range(DIST_REPEATS):
            out.append(with_config(DIST_PROMPT, name, sampling, "distribution", f"-{name}-{r:04d}"))

    for i, p in enumerate(base):
        name = pick(i, p)
        sampling = dict(conf[name], seed=SEED_BASE + i)
        out.append(with_config(p, name, sampling, "exact"))

    ids = [q["id"] for q in out]
    if len(set(ids)) != len(ids):
        raise RuntimeError("duplicate request ids in the sampling set")
    return out
