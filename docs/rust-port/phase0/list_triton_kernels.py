# SPDX-License-Identifier: Apache-2.0
# Phase-0 helper for the Rust port of vLLM 2080 Ti Definitive Edition
# (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM.
#
# Lists hand-written Triton kernels in the installed Python packages of the
# reference image as TSV:
#   name, file, line, constexpr parameters, decorators (jit/autotune/heuristics)
# A function counts as a kernel when one of its decorators mentions jit.
# The constexpr parameters decide how many compiled variants a kernel has:
# every distinct value combination is compiled separately at run time.
import ast
import os
import sys

ROOTS = sys.argv[1:] or ["/usr/local/lib/python3.12/dist-packages"]


def deco_name(node: ast.expr) -> str:
    if isinstance(node, ast.Call):
        node = node.func
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def is_constexpr(annotation) -> bool:
    return annotation is not None and "constexpr" in ast.unparse(annotation)


for root in ROOTS:
    for dirpath, _dirs, files in os.walk(root):
        for name in files:
            if not name.endswith(".py"):
                continue
            path = os.path.join(dirpath, name)
            try:
                text = open(path, encoding="utf-8", errors="replace").read()
            except OSError:
                continue
            if "jit" not in text or "triton" not in text:
                continue
            try:
                tree = ast.parse(text)
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if not isinstance(node, ast.FunctionDef):
                    continue
                decos = [deco_name(d) for d in node.decorator_list]
                if not any(d.split(".")[-1] in ("jit", "triton_jit") for d in decos):
                    continue
                args = node.args.posonlyargs + node.args.args + node.args.kwonlyargs
                const = [a.arg for a in args if is_constexpr(a.annotation)]
                kinds = sorted({d.split(".")[-1] for d in decos})
                print("\t".join([node.name, os.path.relpath(path, root), str(node.lineno),
                                 ",".join(const), ",".join(kinds)]))
