# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""The 50 prompts of the Phase-2 parity set.

Each prompt is a dict with:
  id           stable name, used to match results across runs
  kind         short | medium | long | very-long | raw
  messages     chat messages (tokenized by the server's /tokenize), or
  text         raw completion text (tokenized by the server's /tokenize)
  chat_template_kwargs  optional, passed to /tokenize
  max_tokens, ignore_eos

The medium, long and very-long prompts quote Python source files of the vLLM
package inside the reference image, so the set is fixed by the image and needs
no files of its own. File order is the sorted relative path; every long prompt
starts at a different file, so no two prompts share a prefix.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

SHORT = [
    ("process-thread", "Explain the difference between a process and a thread in two short paragraphs."),
    ("kuehlschrank", "Erkläre in einfachen Worten, wie ein Kühlschrank funktioniert."),
    ("great-wall", "请用三句话介绍长城的历史。"),
    ("arithmetic", "What is 17 * 23 + 144 / 12? Show the steps."),
    ("palindrome", "Write a Python function that checks whether a string is a palindrome, "
                   "ignoring case and punctuation."),
    ("fibonacci-rs", "Write a Rust function that returns the n-th Fibonacci number using iteration."),
    ("sheep", "A farmer has 17 sheep. All but 9 run away. How many are left? Explain."),
    ("haiku", "Write a haiku about autumn rain."),
    ("e-auto", "Nenne fünf Vorteile von Elektroautos und zwei Nachteile."),
    ("json-person", "Return a JSON object with the keys name, age and city for a fictional person. "
                    "Output only the JSON."),
    ("translate-fr", "Translate into French: The weather is nice today, let's go for a walk."),
    ("sql-top10", "Write an SQL query that returns the ten customers with the highest total order value "
                  "from the tables customers(id, name) and orders(id, customer_id, total)."),
    ("lovelace", "Who was Ada Lovelace and why is she important?"),
    ("sky-blue", "Why is the sky blue?"),
    ("planets", "List the planets of the solar system in order from the sun."),
    ("iso-date-regex", "Write a regular expression that matches ISO 8601 dates such as 2024-03-15."),
]

SUMMARY_TEXT = (
    "The printing press, developed by Johannes Gutenberg around 1440, combined movable metal type, "
    "oil-based ink and a wooden screw press adapted from wine making. Before it, books were copied by "
    "hand, which made them rare and expensive. Within fifty years presses operated in more than two "
    "hundred European cities and had produced millions of volumes. Cheaper books spread literacy, "
    "helped standardize spelling and grammar, and allowed scientists to share results quickly and "
    "accurately. Historians link the press to the Reformation, the Scientific Revolution and the rise "
    "of newspapers, although they still debate how direct these connections were."
)


def short_prompts() -> list[dict]:
    out = [{"id": f"short-{name}", "kind": "short",
            "messages": [{"role": "user", "content": text}],
            "max_tokens": 384, "ignore_eos": False} for name, text in SHORT]
    out.append({"id": "short-summary", "kind": "short",
                "messages": [{"role": "user", "content":
                              "Summarize the following paragraph in one sentence.\n\n" + SUMMARY_TEXT}],
                "max_tokens": 384, "ignore_eos": False})
    out.append({"id": "short-multi-turn", "kind": "short",
                "messages": [
                    {"role": "user", "content": "I want to learn a programming language. Which one first?"},
                    {"role": "assistant", "content": "Python is a good first choice: its syntax is simple "
                                                     "and it is used almost everywhere."},
                    {"role": "user", "content": "And after Python, what should I learn next and why?"},
                ],
                "max_tokens": 384, "ignore_eos": False})
    out.append({"id": "short-system", "kind": "short",
                "messages": [
                    {"role": "system", "content": "You are a terse assistant. Answer in at most one sentence."},
                    {"role": "user", "content": "What is the capital of Australia?"},
                ],
                "max_tokens": 384, "ignore_eos": False})
    out.append({"id": "short-no-thinking", "kind": "short",
                "messages": [{"role": "user", "content": "Give me three tips for better sleep."}],
                "chat_template_kwargs": {"enable_thinking": False},
                "max_tokens": 384, "ignore_eos": False})
    return out


def vllm_sources() -> list[tuple[str, str]]:
    """(relative path, text) of every .py file of the image's vLLM package, sorted by path."""
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("vllm package not found; run inside the reference image")
    root = Path(next(iter(spec.submodule_search_locations)))
    files = sorted(p for p in root.rglob("*.py") if p.is_file())
    return [(str(p.relative_to(root.parent)), p.read_text(encoding="utf-8")) for p in files]


def quote(path: str, text: str) -> str:
    return f"### File: {path}\n```python\n{text.rstrip()}\n```\n\n"


class Sources:
    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.files = vllm_sources()
        self._counts: dict[int, int] = {}

    def tokens(self, i: int) -> int:
        if i not in self._counts:
            path, text = self.files[i]
            self._counts[i] = len(self.tok.encode(quote(path, text), add_special_tokens=False))
        return self._counts[i]

    def document(self, start: int, target: int) -> tuple[str, int]:
        """Quotes files from index `start` on until about `target` tokens; returns the
        document and the index after the last file used. The last file is cut by lines."""
        parts, total, i = [], 0, start
        while total < target:
            path, text = self.files[i % len(self.files)]
            n = self.tokens(i % len(self.files))
            if total + n <= target:
                parts.append(quote(path, text))
                total += n
            else:
                lines = text.splitlines()
                lo, hi = 0, len(lines)
                while lo < hi:  # longest prefix of lines that still fits
                    mid = (lo + hi + 1) // 2
                    cut = quote(path, "\n".join(lines[:mid]))
                    if total + len(self.tok.encode(cut, add_special_tokens=False)) <= target:
                        lo = mid
                    else:
                        hi = mid - 1
                if lo:
                    parts.append(quote(path, "\n".join(lines[:lo])))
                total = target
            i += 1
        return "".join(parts), i


MEDIUM_TASKS = [
    "Explain what the Python module above does.",
    "List the classes and functions defined in the module above, one line each.",
    "Point out one possible bug or weakness in the code above and suggest a fix.",
]

LONG_TASKS = [
    "Summarize the purpose of the code above in five bullet points.",
    "Which of the files above is the most complex, and why?",
    "Name three functions from the code above and explain what each one does.",
]


def code_prompts(tokenizer) -> list[dict]:
    src = Sources(tokenizer)
    out = []

    # medium: 13 single files of 600-2800 tokens, evenly spread over the sorted list
    candidates = [i for i in range(0, len(src.files), 7) if 600 <= src.tokens(i) <= 2800]
    if len(candidates) < 13:
        raise RuntimeError(f"only {len(candidates)} medium-sized source files")
    step = len(candidates) / 13
    for k in range(13):
        i = candidates[int(k * step)]
        path, text = src.files[i]
        out.append({"id": f"medium-{k:02d}", "kind": "medium",
                    "messages": [{"role": "user",
                                  "content": quote(path, text) + MEDIUM_TASKS[k % len(MEDIUM_TASKS)]}],
                    "max_tokens": 256, "ignore_eos": False})

    # long and very long: documents of the given size, each starting at its own file
    sizes = [("long", 4_000, 128), ("long", 6_000, 128), ("long", 8_000, 128), ("long", 12_000, 128),
             ("long", 16_000, 128), ("long", 20_000, 128), ("long", 24_000, 128), ("long", 32_000, 128),
             ("long", 40_000, 128), ("long", 48_000, 128),
             ("very-long", 64_000, 64), ("very-long", 128_000, 64), ("very-long", 256_000, 64)]
    start = 3
    for k, (kind, target, max_tokens) in enumerate(sizes):
        doc, start = src.document(start, target)
        out.append({"id": f"{kind}-{target // 1000}k", "kind": kind,
                    "messages": [{"role": "user", "content": doc + LONG_TASKS[k % len(LONG_TASKS)]}],
                    "max_tokens": max_tokens, "ignore_eos": False})
        start += 11
    return out


def raw_prompts() -> list[dict]:
    return [
        # the benchmark prompt of tools/profile_request.py (--repeat-text " 1 2 3 4"), 8 tokens
        # per repetition: just past one 4096-token chunk, and past two chunks
        {"id": "raw-repeat-4k", "kind": "raw", "text": " 1 2 3 4" * 520,
         "max_tokens": 256, "ignore_eos": True},
        {"id": "raw-repeat-9k", "kind": "raw", "text": " 1 2 3 4" * 1160,
         "max_tokens": 128, "ignore_eos": True},
        {"id": "raw-story", "kind": "raw", "text": "Once upon a time, in a small village by the sea,",
         "max_tokens": 256, "ignore_eos": True},
        {"id": "raw-single", "kind": "raw", "text": "The",
         "max_tokens": 128, "ignore_eos": True},
    ]


def build(tokenizer) -> list[dict]:
    prompts = short_prompts() + code_prompts(tokenizer) + raw_prompts()
    ids = [p["id"] for p in prompts]
    if len(prompts) != 50 or len(set(ids)) != 50:
        raise RuntimeError(f"parity set must have 50 unique prompts, has {len(prompts)} ({len(set(ids))} unique)")
    return prompts
