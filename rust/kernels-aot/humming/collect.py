# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Collects the Humming kernels of capture runs into build.py's input layout.

A capture run (capture/capture.sh) holds
  humming/cache/<hash>/      Humming's NVRTC cache of the server container
  trace/humming/<pid>.jsonl  prepare and patch_cubin events (sitecustomize.py)

Writes DEST/ with
  kernels/<hash>/kernel.cu     the generated source
  kernels/<hash>/cmdline.json  the nvrtc_compile command Humming ran
  kernels/<hash>/patches.json  patch_cubin modes applied to the cubin, in order
  kernels/<hash>/runtime.json  the Humming kernel objects using the cubin
                               (class, dataclass fields, modes, phases)
  shims/                       the header shims, the same for every kernel
  expected.jsonl               SHA-256 and size of each reference cubin
Before writing, it checks that <hash> is Humming's hash of the cache entry's
signature.txt, and that a kernel seen in several runs has the same source,
command, cubin and patches in each. Runs in the reference image (imports
humming.utils.jit).

Usage: collect.py --dest DIR RUN_DIR...
"""
import argparse
import glob
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

from humming.utils.jit import hash_to_hex


def run_mode(run: Path) -> str:
    match = re.search(r"\bmode=(\w+)", (run / "env.txt").read_text())
    if not match:
        raise SystemExit(f"{run}/env.txt names no mode")
    return match.group(1)


def read_events(run: Path) -> list[dict]:
    traces = sorted(glob.glob(str(run / "trace" / "humming" / "*.jsonl")))
    if not traces:
        raise SystemExit(f"{run}: no Humming capture (the run predates the Humming hook)")
    events = []
    for path in traces:
        with open(path, encoding="utf-8") as f:
            events.extend(json.loads(line) for line in f)
    return sorted(events, key=lambda e: e["time"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--dest", required=True, type=Path)
    args = ap.parse_args()

    kernels, shims = {}, None
    for run in args.runs:
        mode = run_mode(run)
        patches, users = {}, {}
        for e in read_events(run):
            if e["event"] == "patch_cubin" and not e["dry_run"]:
                patches.setdefault(Path(e["cubin_path"]).parent.name, []).append(
                    {"mode": e["mode"], "patched": e["patched"]})
            elif e["event"] == "patch_cubin_bytes":
                raise SystemExit(f"{run}: patch_cubin_bytes on a Triton kernel is not covered by this build")
            elif e["event"] == "prepare":
                digest = Path(e["kernel_filename"]).parent.name
                key = json.dumps([e["class"], e["fields"]], sort_keys=True)
                user = users.setdefault(digest, {}).setdefault(key, {
                    "class": e["class"], "name": e["name"], "fields": e["fields"],
                    "kernel_expr": e["kernel_expr"], "modes": set(), "phases": set()})
                user["modes"].add(mode)
                user["phases"].add(e["phase"] or "startup")
        for cache in sorted((run / "humming" / "cache").iterdir()):
            if not (cache / "cmdline.json").exists():
                continue
            digest = cache.name
            if hash_to_hex((cache / "signature.txt").read_text()) != digest:
                raise SystemExit(f"{cache}: signature.txt does not hash to the directory name")
            entry_shims = {p.name: p.read_bytes() for p in sorted((cache / "shims").iterdir())}
            if shims is None:
                shims = entry_shims
            elif shims != entry_shims:
                raise SystemExit(f"{cache}: header shims differ from the other kernels")
            data = {
                "kernel.cu": (cache / "kernel.cu").read_bytes(),
                "cmdline.json": (cache / "cmdline.json").read_bytes(),
                "cubin": (cache / "kernel.cubin").read_bytes(),
                "patches": patches.get(digest, []),
            }
            k = kernels.setdefault(digest, {"data": data, "users": {}})
            if k["data"] != data:
                raise SystemExit(f"{digest}: source, command, cubin or patches differ between captures")
            for key, user in users.get(digest, {}).items():
                merged = k["users"].setdefault(key, {**user, "modes": set(), "phases": set()})
                merged["modes"] |= user["modes"]
                merged["phases"] |= user["phases"]

    if args.dest.exists():
        shutil.rmtree(args.dest)
    (args.dest / "shims").mkdir(parents=True)
    for name, data in shims.items():
        (args.dest / "shims" / name).write_bytes(data)
    with open(args.dest / "expected.jsonl", "w", encoding="utf-8") as expected:
        for digest, k in sorted(kernels.items()):
            if not k["users"]:
                raise SystemExit(f"{digest}: no Humming kernel object was prepared with this cubin")
            dest = args.dest / "kernels" / digest
            dest.mkdir(parents=True)
            (dest / "kernel.cu").write_bytes(k["data"]["kernel.cu"])
            (dest / "cmdline.json").write_bytes(k["data"]["cmdline.json"])
            (dest / "patches.json").write_text(json.dumps(k["data"]["patches"], indent=1) + "\n")
            users = [{**u, "modes": sorted(u["modes"]), "phases": sorted(u["phases"])}
                     for _, u in sorted(k["users"].items())]
            (dest / "runtime.json").write_text(json.dumps(users, indent=1, sort_keys=True) + "\n")
            cubin = k["data"]["cubin"]
            expected.write(json.dumps({"hash": digest, "cubin_sha256": hashlib.sha256(cubin).hexdigest(),
                                       "cubin_bytes": len(cubin)}, sort_keys=True) + "\n")
    print(f"runs={len(args.runs)} kernels={len(kernels)} "
          f"patched={sum(bool(k['data']['patches']) for k in kernels.values())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
