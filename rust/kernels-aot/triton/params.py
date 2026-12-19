# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Parameter lists of the Triton kernels in a kernels-aot build (kernels-aot).

Selecting a precompiled variant at launch needs, besides the argument
values, what Triton 3.8's binder (runtime/jit.py,
create_function_from_signature) knows about each parameter: whether it is a
tl.constexpr, its annotation type, do_not_specialize,
do_not_specialize_on_alignment and the "const" pointer annotation. This
script imports every JIT function named in DIR/manifest.jsonl and writes
DIR/kernels.jsonl, one line per function:

  {"name": "<module>.<qualname>", "params": [{"name", "constexpr",
   "annotation", "do_not_specialize", "do_not_specialize_on_alignment",
   "is_const"}, ...], "wrappers": ["Heuristics", ...]}

"wrappers" lists the decorators around the JITFunction (outermost first):
their constexpr values (triton.heuristics) or configs (triton.autotune) are
chosen at launch from the arguments, which the Rust caller must reproduce.

"name" is the name Triton puts in the specialization data
(get_full_name: fn.__module__ + "." + fn.__qualname__).

Usage: params.py DIR
"""
import importlib
import json
import os
import sys


def resolve(module, qualname):
    from triton.runtime.jit import JITFunction

    obj = importlib.import_module(module)
    for part in qualname.split("."):
        obj = getattr(obj, part)
    wrappers = []
    while not isinstance(obj, JITFunction):
        # Autotuner and Heuristics wrap the JITFunction in .fn.
        wrappers.append(type(obj).__name__)
        obj = obj.fn
    return obj, wrappers


def describe(jit):
    params = []
    for p in jit.params:
        annotation = p.annotation_type
        if annotation is not None and not isinstance(annotation, str):
            raise RuntimeError(f"{jit._fn_name}: parameter {p.name} has a non-string annotation {annotation!r}")
        params.append(
            {
                "name": p.name,
                "constexpr": bool(p.is_constexpr),
                "annotation": annotation or None,
                "do_not_specialize": bool(p.do_not_specialize),
                "do_not_specialize_on_alignment": bool(p.do_not_specialize_on_alignment),
                "is_const": bool(p.is_const),
            }
        )
    return params


def main():
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    out_dir = sys.argv[1]
    seen = {}
    with open(os.path.join(out_dir, "manifest.jsonl"), encoding="utf-8") as f:
        for line in f:
            entry = json.loads(line)
            if "error" in entry:
                continue
            data = json.loads(entry["specialization_data"])
            name = data["name"]
            if name in seen:
                continue
            jit, wrappers = resolve(entry["module"], entry["qualname"])
            if jit._fn_name != name:
                raise RuntimeError(f"{entry['module']}.{entry['qualname']} resolves to {jit._fn_name}, not {name}")
            params = describe(jit)
            if [p["name"] for p in params] != list(data["signature"]):
                raise RuntimeError(f"{name}: parameters differ from the specialization data")
            seen[name] = (params, wrappers)
    with open(os.path.join(out_dir, "kernels.jsonl"), "w", encoding="utf-8") as out:
        for name in sorted(seen):
            params, wrappers = seen[name]
            out.write(json.dumps({"name": name, "params": params, "wrappers": wrappers}, sort_keys=True) + "\n")
    print(f"{len(seen)} kernels described in {os.path.join(out_dir, 'kernels.jsonl')}")


if __name__ == "__main__":
    main()
