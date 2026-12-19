# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Shows which parts of a Triton kernel's specialization vary between variants.

Triton 3.8 specializes a kernel on every constexpr value, on the type of each
scalar argument (i32 or i64 by magnitude), on 16-byte alignment of pointers
and divisibility by 16 of integers ("D" below), and on integers equal to 1
(which become constexpr 1). This script groups the specializations of
collect.py's output by kernel and prints, per kernel, the arguments that take
more than one value, with the observed values. Options (num_warps,
num_stages, ...) are listed the same way.

Usage: analyze.py SPECS.jsonl  (markdown table on stdout)
"""
import json
import sys
from collections import defaultdict


def arg_values(data):
    """Parameter name -> specialization of that parameter in one variant."""
    constants = {tuple(k): v for k, v in zip(data["constant_keys"], data["constant_vals"])}
    attrs = {tuple(k): v for k, v in zip(data["attrs_keys"], data["attrs_vals"])}
    values = {}
    for i, (name, kind) in enumerate(data["signature"].items()):
        if kind == "constexpr":
            value = constants.get((i,))
            values[name] = json.dumps(value) if isinstance(value, (dict, list)) else str(value)
        else:
            aligned = ["tt.divisibility", 16] in attrs.get((i,), [])
            values[name] = f"{kind}:D" if aligned else str(kind)
    return values


def main() -> int:
    groups = defaultdict(list)
    with open(sys.argv[1], encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            data = json.loads(r["specialization_data"])
            groups[(r["module"], r["qualname"])].append((r, data))

    print("| Kernel | Datei | Var. | variierende Argumente (beobachtete Werte) |")
    print("|---|---|---:|---|")
    for (module, qualname), items in sorted(groups.items(), key=lambda g: (-len(g[1]), g[0])):
        per_arg = defaultdict(set)
        options = defaultdict(set)
        for _, data in items:
            for name, value in arg_values(data).items():
                per_arg[name].add(value)
            for opt in ("num_warps", "num_stages", "launch_pdl", "maxnreg"):
                options[opt].add(str(data["options"].get(opt)))
        varying = [f"{n}={{{', '.join(sorted(v, key=lambda s: (len(s), s)))}}}"
                   for n, v in per_arg.items() if len(v) > 1]
        varying += [f"{o}={{{', '.join(sorted(v))}}}" for o, v in options.items() if len(v) > 1]
        path = items[0][0]["file"].split("dist-packages/")[-1]
        print(f"| `{qualname}` | `{path}` | {len(items)} | {'; '.join(varying) or '—'} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
