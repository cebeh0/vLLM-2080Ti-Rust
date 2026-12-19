# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Summarizes one recorded step of an op tape (tape/sitecustomize.py).

For STEP (<trace>/tape/<label>/rank<r>/step<k>.jsonl) it prints:

- the work per module, in call order, with consecutive decoder layers of the
  same shape folded into one block ("layers 0,1,4,5,... x30"): each torch
  op outside the aten/prims namespaces, each aten op, each Triton launch
  (name and grid), each wrapped extension call and each QSA block selection,
  indented by module depth;
- counts per category over the whole step (aten, custom ops, Triton,
  extension calls, QSA block selections);
- with the profiler trace next to it (step<k>.trace.json), the CUDA kernels
  in launch order, folded the same way, and their counts.

Usage: tape_summary.py STEP.jsonl [--no-kernels] [--aten]
  --aten  also list aten ops in the per-module sequence (always counted)
"""
import argparse
import collections
import json
import os
import re

LAYER = re.compile(r"(.*\.layers\.)(\d+)(\..*|$)")


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def describe(ev, with_aten):
    k, name = ev["k"], ev["name"]
    if k == "op":
        ns = name.split("::")[0]
        if ns in ("aten", "prims") and not with_aten:
            return None
        return f"op {name}"
    if k == "triton":
        return f"triton {name} grid={ev.get('grid')}"
    if k == "ext":
        return f"ext {name}"
    if k == "topk":
        return f"topk {name}"
    return None


def per_module(events, with_aten):
    """Lines (depth, text) with the layer index of the innermost layer module."""
    stack = []
    out = []  # (layer index or None, depth, text)
    for ev in events:
        if ev["k"] == "enter":
            stack.append(ev["name"])
            m = LAYER.match(ev["name"])
            short = ev["name"]
            if m and m.group(3) == "":
                out.append((int(m.group(2)), len(stack) - 1, f"[{ev.get('cls', '')}] {short}"))
            else:
                layer = current_layer(stack)
                out.append((layer, len(stack) - 1, f"[{ev.get('cls', '')}] {strip_layer(short)}"))
        elif ev["k"] == "exit":
            if stack:
                stack.pop()
        else:
            text = describe(ev, with_aten)
            if text:
                out.append((current_layer(stack), len(stack), text))
    return out


def current_layer(stack):
    for name in reversed(stack):
        m = LAYER.match(name)
        if m:
            return int(m.group(2))
    return None


def strip_layer(name):
    m = LAYER.match(name)
    return f"{m.group(1)}N{m.group(3)}" if m else name


def fold(lines):
    """Folds runs of layers with identical line sequences."""
    blocks = []  # (layers, lines)
    current, current_layer_idx = [], None
    order = []
    for layer, depth, text in lines:
        if layer != current_layer_idx:
            if current:
                order.append((current_layer_idx, current))
            current, current_layer_idx = [], layer
        current.append((depth, re.sub(r"\.layers\.\d+", ".layers.N", text)))
    if current:
        order.append((current_layer_idx, current))
    for layer, body in order:
        if layer is not None and blocks and blocks[-1][0][0] is not None:
            # merge with an earlier block of the same shape anywhere in the run
            for b in blocks:
                if b[0][0] is not None and b[1] == body:
                    b[0].append(layer)
                    break
            else:
                blocks.append(([layer], body))
        else:
            blocks.append(([layer], body))
    return blocks


def print_blocks(blocks):
    for layers, body in blocks:
        if layers[0] is None:
            head = "(outside layers)"
        else:
            head = f"layers {','.join(map(str, layers))}  x{len(layers)}"
        print(f"== {head}")
        for depth, text in body:
            print("  " * depth + text)


def counts(events):
    c = collections.Counter()
    for ev in events:
        if ev["k"] == "op":
            ns = ev["name"].split("::")[0]
            c[("aten" if ns in ("aten", "prims") else "custom op", ev["name"])] += 1
        elif ev["k"] == "triton":
            c[("triton", ev["name"])] += 1
        elif ev["k"] == "topk":
            c[("topk", ev["name"])] += 1
        elif ev["k"] == "ext":
            c[("ext", ev["name"])] += 1
    return c


def kernels(trace_path):
    with open(trace_path, encoding="utf-8") as f:
        trace = json.load(f)
    evs = [e for e in trace.get("traceEvents", []) if e.get("cat") == "kernel"]
    evs.sort(key=lambda e: e.get("ts", 0))
    return [e["name"] for e in evs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step")
    ap.add_argument("--no-kernels", action="store_true")
    ap.add_argument("--aten", action="store_true")
    args = ap.parse_args()
    events = load(args.step)
    print(f"# {args.step}: {len(events)} events")
    print_blocks(fold(per_module(events, args.aten)))
    print("# counts")
    for (cat, name), n in sorted(counts(events).items()):
        print(f"{n:7d}  {cat:9s}  {name}")
    trace = args.step[: -len(".jsonl")] + ".trace.json"
    if not args.no_kernels and os.path.exists(trace):
        names = kernels(trace)
        print(f"# CUDA kernels: {len(names)} launches")
        for name, n in sorted(collections.Counter(names).items(), key=lambda x: -x[1]):
            print(f"{n:7d}  {name[:200]}")


if __name__ == "__main__":
    main()
