# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Completes the captured Triton specializations to the route's variant space.

A capture holds the variants a reference run happened to reach. Two kinds of
variation can leave gaps:

1. Runtime specialization. Triton specializes a non-constexpr integer on
   being 1, divisible by 16 or neither, and a pointer on 16-byte alignment.
   Where such a value comes from token, row or request counts, a later
   request can reach a combination no capture saw. A parameter counts as
   runtime-specialized when, among the captured variants of one call site
   (same constexpr values, pointer element types and launch options), it took
   more than one state. Such integers are completed to both divisibility
   states of their type, plus the value 1 where any capture passed 1 (it is a
   special value: a grid size of 1, for one, may not be reachable and may not
   compile), such pointers to both alignments, in every combination.
2. Constexprs computed from runtime values (query lengths, logprob counts).
   rules.json lists, per kernel, the values the reference code can pick, with
   the source reference. Each captured variant is a template: every config
   overrides the template's values, then (1) applies. A config can also name
   another element type for a pointer that the kernel gets from different
   tensors, and the value of an integer that goes with the constexprs (a
   width, a stride), which then takes that value's state under (1).

rules.json:
  {"<module>.<qualname>": {
     "configs": [{"<constexpr or launch option>": value,
                  "<pointer>": "*<element type>", "<integer>": value, ...}, ...]
       or "configs_expr": "<python expression giving that list>",
     "why": "<source reference and reasoning>"}}
configs_expr may use range, min, max, next_power_of_2 and cdiv.

Output has the record format of collect.py with modes and phases
["enumerated"], only variants not already in SPECS. build.py takes it
together with the captured list.

Usage: enumerate.py --rules rules.json --out ENUMERATED.jsonl SPECS.jsonl
"""
import argparse
import copy
import itertools
import json
import sys

OPTIONS = ("num_warps", "num_stages", "maxnreg")
DIVISIBLE = ["tt.divisibility", 16]


def next_power_of_2(n: int) -> int:
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


def cdiv(a: int, b: int) -> int:
    return -(-a // b)


NAMESPACE = {"next_power_of_2": next_power_of_2, "cdiv": cdiv, "min": min, "max": max,
             "range": range, "__builtins__": {}}


def decode(data: dict) -> dict:
    """Per parameter: ("const", value), ("int", type, divisible) or ("ptr", type, aligned).

    An integer Triton specialized to 1 decodes as ("const", 1).
    """
    names = list(data["signature"])
    constants = {k[0]: v for k, v in zip(data["constant_keys"], data["constant_vals"])}
    attrs = {k[0]: v for k, v in zip(data["attrs_keys"], data["attrs_vals"])}
    state = {}
    for index, name in enumerate(names):
        kind = data["signature"][name]
        divisible = DIVISIBLE in attrs.get(index, [])
        if kind == "constexpr":
            state[name] = ("const", constants.get(index))
        elif kind.startswith("*"):
            state[name] = ("ptr", kind, divisible)
        elif kind in ("i32", "i64", "u32", "u64"):
            state[name] = ("int", kind, divisible)
        else:
            state[name] = ("other", kind)
    return state


def encode(template: dict, states: dict) -> dict:
    """The template's specialization data with the given parameter states."""
    data = copy.deepcopy(template)
    names = list(data["signature"])
    constants = {k[0]: v for k, v in zip(data["constant_keys"], data["constant_vals"])}
    attrs = {k[0]: v for k, v in zip(data["attrs_keys"], data["attrs_vals"])}
    old = decode(template)
    for name, state in states.items():
        if state == old[name]:
            continue
        index = names.index(name)
        if state[0] == "const":
            data["signature"][name] = "constexpr"
            constants[index] = state[1]
            if old[name][0] == "int":
                attrs[index] = []  # how Triton records an integer equal to 1
        else:
            data["signature"][name] = state[1]
            constants.pop(index, None)
            attrs[index] = [DIVISIBLE] if state[2] else []
    # Triton lists constants and attributes in parameter order.
    data["constant_keys"] = [[k] for k in sorted(constants)]
    data["constant_vals"] = [constants[k] for k in sorted(constants)]
    data["attrs_keys"] = [[k] for k in sorted(attrs)]
    data["attrs_vals"] = [attrs[k] for k in sorted(attrs)]
    data["key"] = None  # Triton's binder key; build.py does not read it.
    return data


class Kernel:
    def __init__(self, captured: list[tuple[dict, dict]]):
        self.captured = captured
        self.states = [decode(d) for _, d in captured]
        # Integer parameters: those some variant passes as an integer; in
        # others Triton may have made a constexpr 1 of them.
        self.int_params = {n: v[1] for s in self.states for n, v in s.items() if v[0] == "int"}

    def call_site(self, data: dict, state: dict) -> tuple:
        parts = []
        for name, v in state.items():
            if v[0] == "ptr":
                parts.append((name, v[1]))
            elif name in self.int_params and v[0] in ("int", "const"):
                parts.append((name, "int"))
            else:
                parts.append((name, json.dumps(v)))
        parts.append(json.dumps({k: data["options"].get(k) for k in OPTIONS}))
        return tuple(parts)

    def runtime_domains(self) -> dict:
        sites = {}
        for (_, data), state in zip(self.captured, self.states):
            sites.setdefault(self.call_site(data, state), []).append(state)
        domains = {}
        for members in sites.values():
            for name in members[0]:
                if len({json.dumps(m[name]) for m in members}) < 2:
                    continue
                if members[0][name][0] == "ptr":
                    domains[name] = domains.get(name, set()) | {("align", False), ("align", True)}
                else:
                    # The value 1 only where some capture passed it: it is a
                    # special value (grid sizes, for one, never take it).
                    domain = domains.get(name, set())
                    for m in members:
                        if m[name][0] == "int":
                            domain |= {("int", m[name][1], False), ("int", m[name][1], True)}
                        else:
                            domain.add(("const", 1))
                    domains[name] = domain
        return domains

    def apply_config(self, data: dict, config: dict) -> dict:
        state = decode(data)
        data = copy.deepcopy(data)
        for name, value in config.items():
            if name in OPTIONS:
                data["options"][name] = value
            elif name in state and state[name][0] == "const" and name not in self.int_params:
                state[name] = ("const", value)
            elif name in state and state[name][0] == "ptr" and str(value).startswith("*"):
                state[name] = ("ptr", value, state[name][2])
            elif name in self.int_params and state[name][0] in ("int", "const") and type(value) is int:
                state[name] = ("const", 1) if value == 1 else ("int", self.int_params[name], value % 16 == 0)
            else:
                raise ValueError(f"{name} is no constexpr or integer parameter and no launch option, "
                                 f"or {value!r} is no element type of a pointer")
        return encode(data, state)


def expand(template: dict, domains: dict, int_params: dict):
    """All combinations of the runtime states this template's parameters can take.

    A parameter that is a pointer here gets the alignment states, an integer
    (or the constexpr 1 made of one) the integer states; a parameter that
    another call site passes differently keeps its value.
    """
    base = decode(template)
    axes = []
    for name in sorted(domains):
        is_ptr = base[name][0] == "ptr"
        is_int = name in int_params and base[name][0] in ("int", "const")
        values = sorted((v for v in domains[name] if (v[0] == "align") == is_ptr), key=repr)
        if (is_ptr or is_int) and values:
            axes.append((name, values))
    for combo in itertools.product(*(values for _, values in axes)):
        state = dict(base)
        for (name, _), value in zip(axes, combo):
            state[name] = ("ptr", base[name][1], value[1]) if value[0] == "align" else value
        yield encode(template, state)


def canonical(record: dict, data: dict) -> tuple:
    return (record["module"], record["qualname"], json.dumps(dict(data, key=None), sort_keys=True))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("specs")
    ap.add_argument("--rules", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(args.rules, encoding="utf-8") as f:
        rules = json.load(f)
    by_kernel, seen = {}, set()
    with open(args.specs, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            data = json.loads(r["specialization_data"])
            seen.add(canonical(r, data))
            by_kernel.setdefault(f"{r['module']}.{r['qualname']}", []).append((r, data))
    unknown = set(rules) - set(by_kernel)
    if unknown:
        raise SystemExit(f"rules for kernels without a captured template: {sorted(unknown)}")

    out_records, report = [], []
    for name, captured in sorted(by_kernel.items()):
        kernel = Kernel(captured)
        domains = kernel.runtime_domains()
        templates = list(captured)
        rule = rules.get(name)
        if rule:
            configs = rule["configs"] if "configs" in rule else eval(rule["configs_expr"], NAMESPACE)
            templates += [(r, kernel.apply_config(d, c)) for r, d in captured for c in configs]
        added = 0
        for r, template in templates:
            for data in expand(template, domains, kernel.int_params):
                key = canonical(r, data)
                if key in seen:
                    continue
                seen.add(key)
                added += 1
                out_records.append({
                    "module": r["module"], "qualname": r["qualname"], "file": r["file"],
                    "line": r["line"], "env_vars": r["env_vars"],
                    "specialization_data": json.dumps(data),
                    "modes": ["enumerated"], "phases": ["enumerated"],
                })
        if added or domains:
            report.append((name, len(captured), added, sorted(domains)))
    with open(args.out, "w", encoding="utf-8") as out:
        for record in out_records:
            out.write(json.dumps(record, sort_keys=True) + "\n")
    for name, captured, added, params in report:
        print(f"{captured:5d} +{added:5d}  {name}  runtime: {', '.join(params) or '-'}")
    print(f"enumerated={len(out_records)} kernels_extended={sum(1 for r in report if r[2])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
