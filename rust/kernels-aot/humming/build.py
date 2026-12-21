# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Ahead-of-time build of Humming NVRTC kernels (kernels-aot).

Rebuilds Humming's NVRTC kernels with Humming's own precompiled
nvrtc_compile and libcubinpatch.so from the reference image, without a GPU.

Input is the directory collect.py writes:
  kernels/<hash>/kernel.cu     the generated source
  kernels/<hash>/cmdline.json  the nvrtc_compile command Humming ran
  kernels/<hash>/patches.json  patch_cubin modes applied to the cubin, in order
  kernels/<hash>/runtime.json  the Humming kernel objects using the cubin
  shims/                       the header shims named in cmdline.json
  expected.jsonl               SHA-256 and size of each reference cubin
  moe-tables.json              optional: the MoE dispatch tables by <hash>
                               (moe_tables.py), copied to DIR unchanged
  dense-tables.json            optional: the dense GEMM tables by <hash>
                               (moe_tables.py --dense-out), copied likewise
Per kernel the build replays cmdline.json at the paths it names (NVRTC gets
the source path as program name, so the paths must match), applies the patch
modes in order, checking the number of patched sites, and compares the
SHA-256 of the result with expected.jsonl.

Usage: build.py --out DIR [--jobs N] KERNELS_DIR
Writes DIR/<hash>/kernel.cubin with runtime.json, and DIR/manifest.jsonl.
Exit status 1 if a kernel fails to build or differs from the reference.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def option(cmd: list[str], name: str) -> list[str]:
    """All values of a command-line option before the "--" separator."""
    values = []
    end = cmd.index("--") if "--" in cmd else len(cmd)
    for i in range(1, end - 1):
        if cmd[i] == name:
            values.append(cmd[i + 1])
    return values


def build_one(root: Path, digest: str, expected: dict, out: Path) -> dict:
    from humming.utils.cubin import patch_cubin

    src = root / "kernels" / digest
    entry = {"hash": digest}
    try:
        cmd = json.loads((src / "cmdline.json").read_text())
        patches = json.loads((src / "patches.json").read_text())
        (source,) = option(cmd, "--input")
        (target,) = option(cmd, "--output")
        work = Path(source).parent
        if work.name != digest or Path(target).parent != work:
            raise RuntimeError(f"cmdline.json does not compile into a directory named {digest}")
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True)
        shutil.copyfile(src / "kernel.cu", source)
        for header in option(cmd, "--header"):
            name, path = header.split("=", 1)
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / "shims" / name, path)
        start = time.perf_counter()
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        elapsed = time.perf_counter() - start
        if result.returncode != 0:
            raise RuntimeError(f"nvrtc_compile exit {result.returncode}: {result.stderr[-2000:]}")
        for patch in patches:
            n = patch_cubin(cubin_path=target, mode=patch["mode"])
            if n != patch["patched"]:
                raise RuntimeError(f"patch {patch['mode']} changed {n} sites, the reference {patch['patched']}")
        cubin = Path(target).read_bytes()
        dest = out / digest
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "kernel.cubin").write_bytes(cubin)
        shutil.copyfile(src / "runtime.json", dest / "runtime.json")
        shutil.rmtree(work)
        digest_sha = sha256(cubin)
        entry.update({
            "cubin_sha256": digest_sha,
            "cubin_bytes": len(cubin),
            "patches": [p["mode"] for p in patches],
            "compile_s": round(elapsed, 1),
            "reference": "identical" if digest_sha == expected["cubin_sha256"] else "differs",
        })
    except Exception as exc:  # noqa: BLE001 - reported per kernel
        entry["error"] = f"{type(exc).__name__}: {exc}"
    return entry


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kernels", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--jobs", type=int, default=2)
    args = ap.parse_args()

    with open(args.kernels / "expected.jsonl", encoding="utf-8") as f:
        expected = {e["hash"]: e for e in map(json.loads, f)}
    present = {p.name for p in (args.kernels / "kernels").iterdir()}
    if present != set(expected):
        raise SystemExit(f"kernels/ and expected.jsonl disagree: {sorted(present ^ set(expected))}")
    tables_path = args.kernels / "moe-tables.json"
    dense_path = args.kernels / "dense-tables.json"
    if tables_path.exists():
        tables = json.loads(tables_path.read_text(encoding="utf-8"))
        named = {r["kernel"] for kind in ("w13", "w2") for r in tables[kind]}
        named |= {r[k] for r in tables["process_input"] for k in ("primary", "secondary") if r[k]}
        if not named <= set(expected):
            raise SystemExit(f"moe-tables.json names kernels outside kernels/: {sorted(named - set(expected))}")
    if dense_path.exists():
        dense = json.loads(dense_path.read_text(encoding="utf-8"))
        named = {r["kernel"] for layer in dense["layers"] for r in layer["rows"]}
        if not named <= set(expected):
            raise SystemExit(f"dense-tables.json names kernels outside kernels/: {sorted(named - set(expected))}")
    args.out.mkdir(parents=True, exist_ok=True)
    for path in (tables_path, dense_path):
        if path.exists():
            shutil.copyfile(path, args.out / path.name)
    start = time.perf_counter()
    # Each kernel is one nvrtc_compile subprocess; threads only wait for them.
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        entries = list(pool.map(lambda d: build_one(args.kernels, d, expected[d], args.out), sorted(expected)))
    wall = time.perf_counter() - start

    failed = 0
    with open(args.out / "manifest.jsonl", "w", encoding="utf-8") as f:
        for entry in entries:
            if "error" in entry:
                failed += 1
                print(f"FAILED {entry['hash']}: {entry['error']}", file=sys.stderr)
            elif entry["reference"] != "identical":
                failed += 1
                print(f"DIFFERS {entry['hash']}", file=sys.stderr)
            f.write(json.dumps(entry, sort_keys=True) + "\n")
    built = [e for e in entries if "error" not in e]
    print(f"kernels={len(entries)} built={len(built)} identical="
          f"{sum(e['reference'] == 'identical' for e in built)} "
          f"cubin_bytes={sum(e['cubin_bytes'] for e in built)} "
          f"compile_s={sum(e['compile_s'] for e in built):.1f} wall_s={wall:.1f} jobs={args.jobs}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
