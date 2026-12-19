# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Merges the Triton captures of reference runs into one specialization list.

Reads <run-dir>/trace/triton/*.jsonl of every capture run
(capture/capture.sh) and writes one line per distinct specialization, sorted
by kernel and specialization data, without the run-specific fields (time,
pid, device). "modes" and "phases" list where the variant was seen; "mode" of
a run is read from its env.txt. The output is the input of build.py.

Usage: collect.py --out SPECS.jsonl RUN_DIR...
"""
import argparse
import glob
import json
import os
import re
import sys


def run_mode(run_dir: str) -> str:
    with open(os.path.join(run_dir, "env.txt"), encoding="utf-8") as f:
        match = re.search(r"\bmode=(\w+)", f.read())
    if not match:
        raise ValueError(f"{run_dir}/env.txt names no mode")
    return match.group(1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    merged = {}
    lines = 0
    for run in args.runs:
        mode = run_mode(run)
        files = sorted(glob.glob(os.path.join(run, "trace", "triton", "*.jsonl")))
        if not files:
            raise SystemExit(f"{run}: no Triton capture")
        for path in files:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    lines += 1
                    r = json.loads(line)
                    # Deduplicate on a canonical form, keep the original text: the
                    # order of "signature" is the parameter order Triton compiles.
                    canonical = json.dumps(json.loads(r["specialization_data"]), sort_keys=True)
                    key = (r["module"], r["qualname"], canonical)
                    entry = merged.setdefault(key, {
                        "module": r["module"],
                        "qualname": r["qualname"],
                        "file": r["file"],
                        "line": r["line"],
                        "env_vars": r["env_vars"],
                        "specialization_data": r["specialization_data"],
                        "modes": set(),
                        "phases": set(),
                    })
                    if (entry["file"], entry["line"], entry["env_vars"]) != (r["file"], r["line"], r["env_vars"]):
                        raise SystemExit(f"{path}: {r['module']}.{r['qualname']} differs in file, line "
                                         "or environment between captures")
                    entry["modes"].add(mode)
                    entry["phases"].add(r["phase"] or "startup")

    with open(args.out, "w", encoding="utf-8") as out:
        for key in sorted(merged):
            entry = merged[key]
            entry["modes"] = sorted(entry["modes"])
            entry["phases"] = sorted(entry["phases"])
            out.write(json.dumps(entry, sort_keys=True) + "\n")
    kernels = len({(m, q) for m, q, _ in merged})
    print(f"runs={len(args.runs)} records={lines} specializations={len(merged)} kernels={kernels}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
