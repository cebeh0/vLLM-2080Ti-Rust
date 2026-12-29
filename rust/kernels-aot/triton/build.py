# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Ahead-of-time build of Triton kernel variants (kernels-aot).

Rebuilds every specialization listed in one or more JSONL files with the
Triton of the reference image, without a GPU. Each line carries the
specialization data that Triton 3.8's jit_cache_hook passes
(serialize_specialization_data): signature, constexprs, attributes, options,
target. The file is either a capture of a reference run
(capture/sitecustomize.py) or produced from one by enumerate.py.

The compile follows JITFunction.preload() and JITFunction._do_compile() of
Triton 3.8.0 step by step, but with the target taken from the data instead of
the active GPU, and with the environment variables that invalidate Triton's
cache set exactly as in the reference process. The output directory has the
layout of a Triton cache (<base32 key>/<name>.cubin, .json, ...), so its
entries can be compared with the reference cache directory by name and bytes,
and loaded by vllm_sys::triton.

A spec line may carry "expected": {"cache_dir", "cubin_sha256",
"undated_sha256"} of the reference cubin; the build then checks key and bytes
against it. The bytes may differ in one thing, the modification times of the
source files, which ptxas writes into .debug_line: they say when the image was
built, so every build of the reference image has others (see undated()). With
--reference the build compares with reference cache directories instead, and
--annotate writes the input lines with "expected" filled in for every variant
found identical there (how the checked-in list gets its expectations).

Usage:
  build.py --out DIR [--jobs N] [--keep-ir] [--reference CACHE_DIR]...
           [--require-reference] [--annotate SPECS_OUT.jsonl] SPECS.jsonl...

Without --keep-ir only what vllm_sys::triton loads stays in each entry: the
.cubin and the .json metadata (the intermediate .ttir/.ttgir/.llir/.ptx and
the group file are removed after the build).

Writes DIR/manifest.jsonl (one line per variant, in input order) and prints a
summary. Exit status 1 if a variant fails to build, if it differs from its
"expected" entry or from the reference entry with the same key, or if it has
no reference entry when --require-reference is given.
"""
import argparse
import hashlib
import importlib
import json
import multiprocessing
import os
import sys
import time

TRITON_VERSION = "3.8.0"


def canonical(spec_text: str) -> str:
    """Specialization data in a stable form, used to deduplicate."""
    return json.dumps(json.loads(spec_text), sort_keys=True)


def load_specs(paths):
    seen = {}
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for number, line in enumerate(f, 1):
                if not line.strip():
                    continue
                record = json.loads(line)
                key = (record["module"], record["qualname"], canonical(record["specialization_data"]))
                if key in seen:
                    continue
                record["_origin"] = f"{path}:{number}"
                seen[key] = record
    return list(seen.values())


def resolve_jit(module_name: str, qualname: str):
    from triton.runtime.jit import JITFunction

    obj = importlib.import_module(module_name)
    for part in qualname.split("."):
        if part == "<locals>":
            raise ValueError(f"{module_name}.{qualname} is defined inside a function")
        obj = getattr(obj, part)
    # Decorators such as triton.heuristics wrap the JITFunction in .fn.
    while not isinstance(obj, JITFunction):
        if not hasattr(obj, "fn"):
            raise TypeError(f"{module_name}.{qualname} is not a Triton JIT function")
        obj = obj.fn
    return obj


def decode_constant(value):
    """Inverse of serialize_specialization_data for one constexpr value."""
    import triton.language as tl
    from triton.runtime.jit import _triton_jit_function_registry, convert_to_tuple_if_list

    if tl.dtype.is_dtype(value):
        return tl.dtype(value)
    if isinstance(value, dict):
        if "constexpr" in value:
            return tl.constexpr(convert_to_tuple_if_list(value["constexpr"]))
        if "jit_function" in value:
            name = value["jit_function"]
            if name not in _triton_jit_function_registry:
                raise RuntimeError(f"unknown JIT function {name}")
            return _triton_jit_function_registry[name]
    return convert_to_tuple_if_list(value)


def compile_one(record):
    """Builds one variant in this worker process. Returns a manifest entry."""
    import triton
    from triton._C.libtriton import get_cache_invalidating_env_vars
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.compiler.compiler import make_backend
    from triton.runtime.cache import _base32, get_cache_key
    from triton.runtime.jit import convert_to_tuple_if_list

    entry = {
        "module": record["module"],
        "qualname": record["qualname"],
        "file": record["file"],
        "line": record["line"],
        "origin": record["_origin"],
    }
    try:
        if triton.__version__ != TRITON_VERSION:
            raise RuntimeError(f"Triton {triton.__version__}, expected {TRITON_VERSION}")
        env_vars = get_cache_invalidating_env_vars()
        if env_vars != record["env_vars"]:
            raise RuntimeError(
                f"cache-invalidating environment {env_vars} differs from the capture {record['env_vars']}"
            )
        jit = resolve_jit(record["module"], record["qualname"])
        code = jit.fn.__code__
        if (code.co_filename, code.co_firstlineno) != (record["file"], record["line"]):
            raise RuntimeError(
                f"{record['module']}.{record['qualname']} is at {code.co_filename}:{code.co_firstlineno}, "
                f"the capture saw {record['file']}:{record['line']}"
            )
        data = json.loads(record["specialization_data"])
        if data["name"] != jit._fn_name:
            raise RuntimeError(f"specialization data is for {data['name']}, the function is {jit._fn_name}")
        target = GPUTarget(**data["target"])
        constexprs = {
            tuple(k): decode_constant(v) for k, v in zip(data["constant_keys"], data["constant_vals"])
        }
        attrs = dict(zip(map(tuple, data["attrs_keys"]), data["attrs_vals"]))
        signature = {k: convert_to_tuple_if_list(v) for k, v in data["signature"].items()}
        if list(signature) != list(jit.arg_names):
            raise RuntimeError(f"parameters {list(signature)} differ from the kernel's {jit.arg_names}")
        for param in jit.params:
            if param.is_constexpr and signature[param.name] != "constexpr":
                raise RuntimeError(f"constexpr parameter {param.name} is specialized as {signature[param.name]}")
        options = {k: tuple(v) if isinstance(v, list) else v for k, v in data["options"].items()}
        backend = make_backend(target)
        options = backend.parse_options(options)
        # JITFunction.create_binder() binds the same class as jit.ASTSource,
        # but needs an active GPU to do so.
        src = ASTSource(jit, signature, constexprs, attrs)
        key = get_cache_key(src, backend, options, env_vars=env_vars)
        cache_dir = _base32(hashlib.sha256(key.encode("utf-8")).hexdigest())
        start = time.perf_counter()
        kernel = triton.compile(src, target=target, options=options.__dict__)
        elapsed = time.perf_counter() - start
        cubin = kernel.asm["cubin"]
        meta = kernel.metadata
        entry.update(
            {
                "kernel": meta.name,
                "cache_dir": cache_dir,
                **digests(cubin),
                "cubin_bytes": len(cubin),
                "num_warps": meta.num_warps,
                "num_stages": meta.num_stages,
                "shared": meta.shared,
                "compile_s": round(elapsed, 3),
                "repr": record.get("repr", ""),
                "specialization_data": record["specialization_data"],
            }
        )
    except Exception as exc:  # noqa: BLE001 - reported per variant
        entry["error"] = f"{type(exc).__name__}: {exc}"
    return entry


def uleb128(data, at):
    value = shift = 0
    while True:
        byte = data[at]
        value |= (byte & 0x7F) << shift
        shift += 7
        at += 1
        if byte < 0x80:
            return value, at


def undated(cubin: bytes) -> bytes:
    """The cubin with the modification times of its source files set to zero.

    They are in the file table of .debug_line (DWARF 2, section 6.2.4), one per
    file after its name and directory. Everything else stays as it is.
    """
    out = bytearray(cubin)
    if cubin[:6] != b"\x7fELF\x02\x01":
        raise ValueError("no 64-bit little-endian ELF file")
    table = int.from_bytes(cubin[40:48], "little")
    entry_size, count, names_index = (int.from_bytes(cubin[i:i + 2], "little") for i in (58, 60, 62))

    def section(index):
        header = cubin[table + index * entry_size:][:64]
        name = int.from_bytes(header[:4], "little")
        return name, int.from_bytes(header[24:32], "little"), int.from_bytes(header[32:40], "little")

    names = section(names_index)[1]
    for index in range(count):
        name, at, size = section(index)
        if not cubin.startswith(b".debug_line\0", names + name):
            continue
        end = at + size
        while at + 4 < end:
            unit = at + 4 + int.from_bytes(cubin[at:at + 4], "little")
            version = int.from_bytes(cubin[at + 4:at + 6], "little")
            if version != 2 or unit > end:
                raise ValueError(f".debug_line has version {version}")
            # The header's fixed part, then a length per standard opcode.
            at += 15 + cubin[at + 14] - 1
            while cubin[at]:
                at = cubin.index(b"\0", at) + 1
            at += 1
            while cubin[at]:
                at = cubin.index(b"\0", at) + 1
                _, at = uleb128(cubin, at)
                _, after = uleb128(cubin, at)
                out[at:after] = bytes(after - at)
                _, at = uleb128(cubin, after)
            at = unit
    return bytes(out)


def compare_expected(entry, expected):
    if entry["cache_dir"] != expected["cache_dir"]:
        return "differs"
    if entry["cubin_sha256"] == expected["cubin_sha256"]:
        return "identical"
    return "redated" if entry["undated_sha256"] == expected.get("undated_sha256") else "differs"


def digests(cubin: bytes):
    return {
        "cubin_sha256": hashlib.sha256(cubin).hexdigest(),
        "undated_sha256": hashlib.sha256(undated(cubin)).hexdigest(),
    }


def compare(entry, references):
    """Byte comparison with the first reference cache holding the same key."""
    for ref in references:
        path = os.path.join(ref, entry["cache_dir"], f"{entry['kernel']}.cubin")
        if os.path.exists(path):
            with open(path, "rb") as f:
                cubin = f.read()
            expected = {"cache_dir": entry["cache_dir"], **digests(cubin)}
            return compare_expected(entry, expected), ref
    return "missing", None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("specs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--reference", action="append", default=[])
    ap.add_argument("--require-reference", action="store_true",
                    help="fail if a variant has no entry with the same key in a reference cache")
    ap.add_argument("--annotate", help="write the specs with the reference cubins as expectation")
    ap.add_argument("--keep-ir", action="store_true", help="keep Triton's intermediate files")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    # Workers inherit the cache location; the compile writes the entries.
    os.environ["TRITON_CACHE_DIR"] = os.path.abspath(args.out)
    records = load_specs(args.specs)
    start = time.perf_counter()
    # spawn: every worker imports Triton and the kernel modules itself, as the
    # reference process does.
    with multiprocessing.get_context("spawn").Pool(args.jobs) as pool:
        entries = pool.map(compile_one, records, chunksize=1)
    wall = time.perf_counter() - start

    failed = 0
    # redated: identical but for the modification times of the source files.
    counts = {"identical": 0, "redated": 0, "differs": 0, "missing": 0}
    annotated = []
    with open(os.path.join(args.out, "manifest.jsonl"), "w", encoding="utf-8") as out:
        for record, entry in zip(records, entries):
            if "error" in entry:
                failed += 1
                print(f"FAILED {entry['module']}.{entry['qualname']} ({entry['origin']}): {entry['error']}",
                      file=sys.stderr)
            else:
                if "expected" in record:
                    status = compare_expected(entry, record["expected"])
                    entry["reference"] = status
                    counts[status] += 1
                    if status == "differs":
                        failed += 1
                        print(f"DIFFERS {entry['kernel']} {entry['cache_dir']} (expected "
                              f"{record['expected']['cache_dir']})", file=sys.stderr)
                elif args.reference:
                    status, ref = compare(entry, args.reference)
                    entry["reference"] = status
                    counts[status] += 1
                    if status == "differs":
                        failed += 1
                        print(f"DIFFERS {entry['kernel']} {entry['cache_dir']} ({ref})", file=sys.stderr)
                    elif status == "missing" and args.require_reference:
                        failed += 1
                        print(f"MISSING {entry['kernel']} {entry['cache_dir']}", file=sys.stderr)
                    if status == "identical":
                        record = dict(record, expected={"cache_dir": entry["cache_dir"],
                                                        "cubin_sha256": entry["cubin_sha256"],
                                                        "undated_sha256": entry["undated_sha256"]})
            out.write(json.dumps(entry, sort_keys=True) + "\n")
            annotated.append({k: v for k, v in record.items() if k != "_origin"})
    if not args.keep_ir:
        for entry in entries:
            if "error" in entry:
                continue
            directory = os.path.join(args.out, entry["cache_dir"])
            for name in os.listdir(directory):
                if name not in (f"{entry['kernel']}.cubin", f"{entry['kernel']}.json"):
                    os.remove(os.path.join(directory, name))
    if args.annotate:
        with open(args.annotate, "w", encoding="utf-8") as f:
            for record in annotated:
                f.write(json.dumps(record, sort_keys=True) + "\n")

    built = [e for e in entries if "error" not in e]
    size = sum(e["cubin_bytes"] for e in built)
    cpu = sum(e["compile_s"] for e in built)
    print(f"variants={len(entries)} built={len(built)} failed={len(entries) - len(built)} "
          f"cubin_bytes={size} compile_cpu_s={cpu:.1f} wall_s={wall:.1f} jobs={args.jobs}")
    if args.reference or any("expected" in r for r in records):
        print("reference: " + " ".join(f"{k}={v}" for k, v in counts.items()))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
