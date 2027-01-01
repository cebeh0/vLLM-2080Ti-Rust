# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Moves recorded specializations to another release of the reference.

A specialization names the source line of its kernel, and the line counts for
Triton's cache key. In a newer image a kernel may stand somewhere else. This
writes the new lines into the lists and takes out what was expected of the
cubin where the kernel has moved: the newer reference has another one there,
if only because of the key. `build.py --reference <cache> --annotate` fills it
in again from a run of that reference.

A kernel may also have got new constants. What they are for the recorded calls
is for whoever reads the two releases to say, with `--new NAME=VALUE` (JSON).
It stops if a kernel has other new parameters, or fewer, because then a new
recording is needed (capture/capture.sh).

Runs in the new reference image without a GPU, like build.py:

  relocate.py [--new NAME=VALUE]... SPECS.jsonl...
"""
import argparse
import collections
import json
import sys

from build import resolve_jit


def entry_at(key, wanted):
    """Where the entry with this number begins in a list of tuples as text."""
    depth = count = 0
    for at, char in enumerate(key):
        if char == "(":
            if depth == 0 and count == wanted:
                return at
            count += depth == 0
            depth += 1
        elif char == ")":
            depth -= 1
    raise ValueError(f"no entry {wanted} in {key}")


def add_constants(data, jit, new):
    """Puts the kernel's new constants into the specialization data."""
    constexpr = {param.name for param in jit.params if param.is_constexpr}
    for at, name in enumerate(jit.arg_names):
        if name in data["signature"]:
            continue
        if name not in constexpr or name not in new:
            return
        for keys in ("constant_keys", "attrs_keys"):
            data[keys] = [[key[0] + (key[0] >= at), *key[1:]] for key in data[keys]]
        for keys, values, value in (("constant_keys", "constant_vals", new[name]), ("attrs_keys", "attrs_vals", [])):
            place = sum(key[0] < at for key in data[keys])
            data[keys].insert(place, [at])
            data[values].insert(place, value)
        signature = list(data["signature"].items())
        signature.insert(at, (name, "constexpr"))
        data["signature"] = dict(signature)
        # The binder's key as text: a list with one entry per parameter, then the options.
        place = entry_at(data["key"], at)
        data["key"] = f"{data['key'][:place]}{('constexpr', new[name])}, {data['key'][place:]}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--new", action="append", default=[], metavar="NAME=VALUE")
    parser.add_argument("specs", nargs="+")
    args = parser.parse_args()
    new = {name: json.loads(value) for name, value in (item.split("=", 1) for item in args.new)}
    moved = collections.Counter()
    for path in args.specs:
        with open(path, encoding="utf-8") as file:
            lines = file.read().splitlines()
        out = []
        for line in lines:
            record = json.loads(line)
            name = f"{record['module']}.{record['qualname']}"
            jit = resolve_jit(record["module"], record["qualname"])
            data = json.loads(record["specialization_data"])
            parameters = len(data["signature"])
            add_constants(data, jit, new)
            if list(data["signature"]) != list(jit.arg_names):
                sys.exit(f"{name} has other parameters now")
            added = len(data["signature"]) - parameters
            code = jit.fn.__code__
            if added or (record["file"], record["line"]) != (code.co_filename, code.co_firstlineno):
                constants = f", {added} new constants" if added else ""
                moved[f"{name}: {record['line']} -> {code.co_firstlineno}{constants}"] += 1
                if added:
                    record["specialization_data"] = json.dumps(data)
                record["file"], record["line"] = code.co_filename, code.co_firstlineno
                record.pop("expected", None)
                line = json.dumps(record, sort_keys=True)
            out.append(line)
        if out != lines:
            with open(path, "w", encoding="utf-8", newline="\n") as file:
                file.write("\n".join(out) + "\n")
    for name, count in sorted(moved.items()):
        print(f"{count:5} {name}")


if __name__ == "__main__":
    main()
