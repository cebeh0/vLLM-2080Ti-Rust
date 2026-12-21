# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Compares two weight manifests in the tape's format (weights/rank<r>.jsonl):
names, kind, shape, strides, dtype, alias flag and SHA-256 of every
parameter and buffer.

Usage: compare_manifests.py <a/weights> <b/weights> <rank>...
Prints one line per difference and a summary per rank; exit status 1 if any
rank differs.

Test-time only; the Rust runtime does not use Python.
"""
import json
import sys
from pathlib import Path

FIELDS = ("kind", "T", "s", "dt", "alias", "sha256")


def load(path):
    entries = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        entries[r["name"]] = r
    return entries


def main() -> int:
    if len(sys.argv) < 4:
        print(__doc__, file=sys.stderr)
        return 64
    a_dir, b_dir = Path(sys.argv[1]), Path(sys.argv[2])
    failed = False
    for rank in sys.argv[3:]:
        a = load(a_dir / f"rank{rank}.jsonl")
        b = load(b_dir / f"rank{rank}.jsonl")
        diffs = 0
        for name in sorted(a.keys() - b.keys()):
            print(f"rank {rank}: only in a: {name} {a[name]['dt']} {a[name]['T']}")
            diffs += 1
        for name in sorted(b.keys() - a.keys()):
            print(f"rank {rank}: only in b: {name} {b[name]['dt']} {b[name]['T']}")
            diffs += 1
        for name in sorted(a.keys() & b.keys()):
            bad = [f for f in FIELDS if a[name].get(f) != b[name].get(f)]
            if bad:
                detail = ", ".join(f"{f} {a[name].get(f)} / {b[name].get(f)}" for f in bad if f != "sha256")
                print(f"rank {rank}: {name}: differs in {bad}" + (f" ({detail})" if detail else ""))
                diffs += 1
        print(f"rank {rank}: {len(a)} / {len(b)} entries, {diffs} differences")
        failed |= diffs > 0
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
