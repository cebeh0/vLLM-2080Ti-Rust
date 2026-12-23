# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Checks a run's tapes of speculative decoding (rp_spec.py) and of the QSA
block selections (rp_topk.py) against each other (Phase 6, building block 1).

The selections of a CUDA graph come from copies made inside the graph. This
shows that they are the replayed step's and not left over from the capture or
the step before. A query at position p sees p // 4 or p // 4 + 1 compressed
blocks (the indexer's compress ratio is 4), so for every step:

  - the step's range in the selection tape holds whole records, the same
    number of rows for every layer, and as many layers in every step;
  - the visible blocks of each row that belongs to a request fit its position,
    known from the spec tape: the accepted tokens up to then;
  - a row with at most 512 visible blocks lists them all, in ascending order;
    a row with more lists 512 different ones, all visible.

A step whose rows are not one record per layer (a prefill cut into chunks or
shared between the ranks) is counted apart, with the last two checks only.

Usage: tape_check.py TRACE_DIR [--rank 0]
Exit status 0 when every check holds.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

MAGIC = 0x544F504B
RATIO = 4
TOPK = 512


def selections(tape: np.ndarray, start: int, end: int):
    """(visible_blocks, block_indices) of the records in the byte range."""
    at, stop = start // 4, end // 4
    while at < stop:
        magic, rows, width = (int(x) for x in tape[at:at + 3])
        if magic != MAGIC or width != TOPK:
            raise SystemExit(f"bad record at byte {at * 4}: {magic:#x} {rows} {width}")
        at += 3
        visible = tape[at:at + rows]
        at += rows
        yield visible, tape[at:at + rows * width].reshape(rows, width)
        at += rows * width
    if at != stop:
        raise SystemExit(f"the range {start}..{end} cuts a record")


def valid(visible: np.ndarray, indices: np.ndarray) -> bool:
    small = visible <= TOPK
    columns = np.arange(TOPK)
    listed = columns[None, :] < visible[:, None]
    if not np.array_equal(np.where(listed, indices, 0)[small],
                          np.where(listed, columns[None, :], 0)[small]):
        return False
    large = np.sort(indices[~small], axis=1)
    return bool((np.diff(large, axis=1) > 0).all() and (large >= 0).all()
                and (large[:, -1] < visible[~small]).all()) if len(large) else True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace", type=Path)
    ap.add_argument("--rank", type=int, default=0)
    args = ap.parse_args()
    tape = np.memmap(args.trace / f"topk/rank{args.rank}.bin", dtype="<i4", mode="r")
    with open(args.trace / f"spec/rank{args.rank}.jsonl", encoding="utf-8") as f:
        steps = [json.loads(line) for line in f]

    position: dict[str, int] = {}  # tokens each request really has in the cache
    kinds: dict[str, list[int]] = {}
    layers = set()
    wrong = []
    above = 0
    for s in steps:
        starts = {}
        for i, req in enumerate(s["reqs"]):
            # The first step's count is exact; later ones include drafts that
            # were rejected in the meantime.
            starts[req] = position.setdefault(req, s["computed"][i])
        records = list(selections(tape, *s["topk"]))
        replayed = s["graphs"][0]
        kind = "eager" if not replayed else "one graph" if replayed == 1 else f"{replayed} segments"
        kind += ", drafts" if any(s["drafts"]) else ", no drafts"
        total = sum(s["tokens"])
        whole = [r for r in records if len(r[0]) >= total]
        counts = kinds.setdefault(kind, [0, 0, 0, 0])
        counts[0] += 1
        counts[1] += len(records)
        if not all(valid(*r) for r in records):
            wrong.append((s["step"], kind, "a selection is not a valid one"))
        above += sum(int((r[0] > TOPK).sum()) for r in records)
        if len(whole) == len(records):
            layers.add(len(records))
            counts[2] += 1
            expected = np.concatenate([starts[req] + np.arange(n) for req, n in zip(s["reqs"], s["tokens"])])
            for visible, _ in records:
                off = visible[:total] - expected // RATIO
                if off.min() < 0 or off.max() > 1:
                    wrong.append((s["step"], kind, f"positions {expected[:9].tolist()} see "
                                                   f"{visible[:total][:9].tolist()} blocks"))
                    break
        else:
            counts[3] += 1
        for i, req in enumerate(s["reqs"]):
            position[req] = starts[req] + s["tokens"][i] - s["rejected"][i]
    print(f"{'steps':>7} {'records':>8} {'whole':>7} {'cut':>5}  kind")
    for kind, (n, records, whole, cut) in sorted(kinds.items()):
        print(f"{n:>7} {records:>8} {whole:>7} {cut:>5}  {kind}")
    print(f"layers per step: {sorted(layers)}; rows with more than {TOPK} visible blocks: {above}")
    for step, kind, what in wrong[:20]:
        print(f"  step {step} ({kind}): {what}")
    ok = not wrong and len(layers) == 1
    print(f"wrong steps: {len(wrong)}  result={'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
