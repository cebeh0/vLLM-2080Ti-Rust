# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Makes the texts that rustport-score reads (Phase 9, building block 2), with
the tokenizer of a running server. One JSON object per line with id, kind,
prompt_token_ids and output_token_ids; only the latter are scored.

    score_texts.py --source <checkout of the original, v0.3.8> \\
        --gsm8k <gsm8k.jsonl of a run with the original's kernels> --out texts.jsonl

- `answer`: the model's own answers to the first questions of GSM8K;
- `english`, `chinese`, `python`, `cuda`: pieces of the original's documents and
  sources, 960 tokens behind 64;
- `long`: 1,024 tokens behind 30,000.

With --second it makes another set in the same proportions, four times the size
and without answers: evenly spaced pieces of all those files of the original
that the first set does not touch. With it the standard error of a comparison
is half as large.

Use the same file for all runs that are compared."""
import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

PIECES = {
    "english": ["README.md", "docs/launcher-console.md", "docs/nvfp4-marlin-fp16-overflow.md"],
    "chinese": ["README.zh-CN.md", "docs/launcher-console.zh-CN.md"],
    "python": ["tools/launcher_ui.py", "docker/sm75/runtime/qwen4/dspine2/model.py"],
    "cuda": ["docker/sm75/runtime/muse/vllm_sm75_muse/w4a8.cu", "docker/sm75/runtime/qwen4/qsa_sm75_paged.cu"],
}
LONG = ["tools/launcher_console_data.py", "launcher.sh", "tools/launcher_console_pages.py"]
PER_FILE = 3
PIECE, PIECE_PROMPT = 1024, 64
LONG_PROMPT, LONG_SCORED = 30_000, 1024
# The second set: per kind the files, the folders they are in and the texts.
SECOND = {
    "english": ("*.md", (".",), 36),
    "chinese": ("*.zh-CN.md", (".",), 24),
    "python": ("*.py", ("docker",), 24),
    "cuda": ("*.cu*", (".",), 24),
    "long": ("*.py", ("tests", "tools"), 12),
}


def tokenize(a, text):
    body = {"model": a.served_name, "prompt": text, "add_special_tokens": False}
    request = urllib.request.Request(
        f"http://127.0.0.1:{a.port}/tokenize", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)["tokens"]


def texts(a):
    with open(a.gsm8k, encoding="utf-8") as f:
        for line in list(f)[: a.answers]:
            q = json.loads(line)
            yield f"gsm8k-{q['id']}", "answer", q["prompt_token_ids"], q["output_token_ids"]
    for kind, files in PIECES.items():
        for name in files:
            tokens = tokenize(a, (a.source / name).read_text(encoding="utf-8"))
            for i in range(PER_FILE):
                at = (len(tokens) - PIECE) * i // (PER_FILE - 1)
                piece = tokens[at : at + PIECE]
                yield f"{name}@{at}", kind, piece[:PIECE_PROMPT], piece[PIECE_PROMPT:]
    for name in LONG:
        tokens = tokenize(a, (a.source / name).read_text(encoding="utf-8"))[: LONG_PROMPT + LONG_SCORED]
        yield name, "long", tokens[:LONG_PROMPT], tokens[LONG_PROMPT:]


def second(a):
    used = {name for files in PIECES.values() for name in files} | set(LONG)
    for kind, (pattern, folders, want) in SECOND.items():
        prompt, size = (LONG_PROMPT, LONG_PROMPT + LONG_SCORED) if kind == "long" else (PIECE_PROMPT, PIECE)
        paths = {p.relative_to(a.source).as_posix() for f in folders for p in (a.source / f).rglob(pattern)}
        # The original's folders only, not what its launcher leaves behind.
        paths = sorted(p for p in paths - used if not p.startswith((".cache/", ".git/", "run-logs/"))
                       and (kind != "english" or not p.endswith(".zh-CN.md")))
        found = []
        joined, first = [], None
        for path in paths:
            tokens = tokenize(a, (a.source / path).read_text(encoding="utf-8"))
            if kind == "long":  # Hardly a file is that long: one after the other.
                first = first or path
                joined += tokens
                while len(joined) >= size:
                    found.append((f"{first}..{path}#{len(found)}", joined[:size]))
                    joined, first = joined[size:], path
            else:
                found += [(f"{path}@{at}", tokens[at : at + size]) for at in range(0, len(tokens) - size + 1, size)]
        want = min(want, len(found))
        for i in range(want):
            name, piece = found[i * len(found) // want]
            yield name, kind, piece[:prompt], piece[prompt:]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--served-name", required=True)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--gsm8k", help="for the first set")
    p.add_argument("--second", action="store_true")
    p.add_argument("--answers", type=int, default=100)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if not a.second and not a.gsm8k:
        p.error("the first set needs --gsm8k")
    counts = {}
    data = ""
    for name, kind, prompt, output in second(a) if a.second else texts(a):
        assert prompt and len(output) > 1, name
        n, scored = counts.get(kind, (0, 0))
        counts[kind] = n + 1, scored + len(output)
        data += json.dumps(
            {"id": name, "kind": kind, "prompt_token_ids": prompt, "output_token_ids": output}) + "\n"
    with open(a.out, "x", encoding="utf-8", newline="\n") as f:
        f.write(data)
    print({k: f"{n} texts, {t} tokens" for k, (n, t) in counts.items()})
    print("sha256", hashlib.sha256(data.encode()).hexdigest())


if __name__ == "__main__":
    main()
