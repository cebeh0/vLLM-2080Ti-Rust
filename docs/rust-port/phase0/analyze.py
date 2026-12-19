# SPDX-License-Identifier: Apache-2.0
# Phase-0 analysis for the Rust port of vLLM 2080 Ti Definitive Edition
# (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM.
#
# Reads one run directory written by measure.sh and writes summary.json:
#   requests  : documented lanes (prefill/decode tok/s, TTFT, server CPU)
#   gpu       : VRAM peak, power, SM clock from the 500 ms nvidia-smi log
#   python    : functions per process role and phase (tracer output)
#   torch     : ops and kernels per profile window and rank, GPU busy share
# Standard library only (runs with the host's python3).
import csv
import glob
import gzip
import json
import os
import re
import statistics
import sys
from collections import Counter, defaultdict

SITE = re.compile(r".*/(?:dist|site)-packages/")


def role_of(cmdline: str) -> str:
    for key, name in (
        ("Worker_TP0", "worker_tp0"),
        ("Worker_TP1", "worker_tp1"),
        ("EngineCore", "engine_core"),
        ("resource_tracker", "mp_resource_tracker"),
        ("APIServer", "api_server"),
        ("vllm serve", "api_server"),
        ("vllm/entrypoints", "api_server"),
    ):
        if key in cmdline:
            return name
    if "multiprocessing.spawn" in cmdline:
        return "mp_spawn_other"
    return "other:" + cmdline[:40]


def module_of(filename: str) -> str:
    if filename.startswith("<"):
        return filename
    rel = SITE.sub("", filename)
    if rel == filename:
        rel = re.sub(r"^/usr/lib/python3\.\d+/", "stdlib/", filename)
    return rel[:-3].replace("/", ".") if rel.endswith(".py") else rel


def summarize_requests(run: str) -> dict:
    path = os.path.join(run, "requests.jsonl")
    if not os.path.exists(path):
        return {}
    recs = [json.loads(line) for line in open(path, encoding="utf-8")]
    lanes = defaultdict(list)
    for r in recs:
        lanes[re.sub(r"-\d+$", "", r["label"])].append(r)

    def med(rows, key):
        vals = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
        return round(statistics.median(vals), 3) if vals else None

    out = {}
    for lane, rows in lanes.items():
        cpu = defaultdict(float)
        rss, hwm = defaultdict(float), defaultdict(float)
        for r in rows:
            for k, v in (r.get("server_cpu_s") or {}).items():
                cpu[role_of(k.split(":", 1)[1])] += v
            for k, v in (r.get("server_mem_mib") or {}).items():
                role = role_of(k.split(":", 1)[1])
                rss[role] = max(rss[role], v["VmRSS"])
                hwm[role] = max(hwm[role], v["VmHWM"])
        gen = sum(r.get("completion_tokens") or 0 for r in rows)
        wall = sum(r.get("wall_s") or 0 for r in rows)
        out[lane] = {
            "n": len(rows),
            "prompt_tokens": rows[0].get("prompt_tokens"),
            "completion_tokens": rows[0].get("completion_tokens"),
            "prefill_tok_s_median": med(rows, "prefill_tok_s"),
            "decode_tok_s_median": med(rows, "decode_tok_s"),
            "ttft_s_median": med(rows, "ttft_s"),
            "prefill_tok_s_all": [r.get("prefill_tok_s") and round(r["prefill_tok_s"], 1) for r in rows],
            "decode_tok_s_all": [r.get("decode_tok_s") and round(r["decode_tok_s"], 1) for r in rows],
            "errors": [r.get("error") for r in rows if r.get("error")],
            "repeat_text_matches": [r.get("repeat_text_matches") for r in rows if "repeat_text_matches" in r],
            "image_card_correct": [r.get("image_card_correct") for r in rows if "image_card_correct" in r],
            "server_cpu_s_by_role": {k: round(v, 2) for k, v in sorted(cpu.items())},
            "server_cpu_ms_per_generated_token": round(1000 * sum(cpu.values()) / gen, 2) if gen else None,
            "server_cpu_share_of_wall": round(sum(cpu.values()) / wall, 3) if wall else None,
            "server_rss_mib_by_role": dict(sorted(rss.items())),
            "server_peak_rss_mib_by_role": dict(sorted(hwm.items())),
            "content_sample": rows[0].get("content_sample", "")[:120],
        }
    return out


def summarize_gpu(run: str) -> dict:
    path = os.path.join(run, "gpu.csv")
    if not os.path.exists(path):
        return {}
    per = defaultdict(lambda: {"mem": [], "power": [], "clock": [], "util": []})
    for row in csv.reader(open(path, encoding="utf-8")):
        if len(row) < 7:
            continue
        try:
            idx = int(row[1])
            per[idx]["mem"].append(float(row[2]))
            per[idx]["util"].append(float(row[3]))
            per[idx]["power"].append(float(row[4]))
            per[idx]["clock"].append(float(row[5]))
        except ValueError:
            continue
    return {
        f"gpu{i}": {
            "vram_peak_mib": max(v["mem"]),
            "power_max_w": max(v["power"]),
            "sm_clock_max_mhz": max(v["clock"]),
            "samples": len(v["mem"]),
        }
        for i, v in sorted(per.items())
    }


def summarize_python(run: str) -> dict:
    files = glob.glob(os.path.join(run, "trace", "py", "*.json"))
    by = defaultdict(set)
    for f in files:
        d = json.load(open(f, encoding="utf-8"))
        role = role_of(d["cmdline"])
        for fn in d["functions"]:
            by[(role, d["phase"])].add(tuple(fn))
    out = {}
    for (role, phase), fns in sorted(by.items()):
        mods = Counter(module_of(f[0]) for f in fns)
        pkgs = Counter(m.split(".")[0] for m in mods.elements())
        out[f"{role}/{phase}"] = {
            "functions": len(fns),
            "modules": len(mods),
            "packages": dict(pkgs.most_common()),
            "module_functions": dict(sorted(mods.items())),
            "function_list": sorted(f"{module_of(f[0])}:{f[1]}" for f in fns),
        }
    return out


KERNEL_CATS = ("kernel",)
OP_CATS = ("cpu_op",)


def load_trace(path: str) -> list:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("traceEvents", data if isinstance(data, list) else [])


def busy_share(intervals: list[tuple[float, float]]) -> tuple[float, float, float]:
    if not intervals:
        return 0.0, 0.0, 0.0
    intervals.sort()
    busy, cur_s, cur_e = 0.0, *intervals[0]
    for s, e in intervals[1:]:
        if s > cur_e:
            busy += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    busy += cur_e - cur_s
    span = max(e for _, e in intervals) - intervals[0][0]
    return busy, span, busy / span if span else 0.0


def summarize_torch(run: str) -> dict:
    files = sorted(
        glob.glob(os.path.join(run, "trace", "torch", "**", "*.json*"), recursive=True)
    )
    out = {}
    for path in files:
        try:
            events = load_trace(path)
        except (OSError, ValueError) as exc:
            out[os.path.basename(path)] = {"error": str(exc)}
            continue
        ops, kernels = Counter(), Counter()
        op_us, kernel_us = Counter(), Counter()
        shapes = defaultdict(Counter)
        intervals = defaultdict(list)
        runtime = Counter()
        for ev in events:
            if ev.get("ph") != "X":
                continue
            cat, name, dur = ev.get("cat"), ev.get("name", ""), float(ev.get("dur", 0))
            if cat in OP_CATS:
                ops[name] += 1
                op_us[name] += dur
                dims = (ev.get("args") or {}).get("Input Dims")
                if dims is not None and len(shapes[name]) < 50:
                    shapes[name][json.dumps(dims)] += 1
            elif cat in KERNEL_CATS:
                kernels[name] += 1
                kernel_us[name] += dur
                dev = (ev.get("args") or {}).get("device", -1)
                intervals[dev].append((float(ev["ts"]), float(ev["ts"]) + dur))
            elif cat == "cuda_runtime":
                runtime[name] += 1
        busy = {}
        for dev, iv in intervals.items():
            b, span, share = busy_share(iv)
            busy[f"device{dev}"] = {
                "kernel_busy_ms": round(b / 1000, 2),
                "span_ms": round(span / 1000, 2),
                "busy_share": round(share, 4),
            }
        out[os.path.relpath(path, run)] = {
            "events": len(events),
            "gpu_busy": busy,
            "cuda_runtime_calls": dict(runtime.most_common(15)),
            "ops": {k: {"n": ops[k], "cpu_us": round(op_us[k])} for k, _ in ops.most_common()},
            "kernels": {
                k: {"n": kernels[k], "gpu_us": round(kernel_us[k])} for k, _ in kernel_us.most_common()
            },
            "op_shapes": {k: dict(v.most_common(10)) for k, v in shapes.items()},
        }
    return out


def main() -> None:
    run = sys.argv[1]
    summary = {
        "run": os.path.basename(run.rstrip("/")),
        "env": open(os.path.join(run, "env.txt"), encoding="utf-8").read() if os.path.exists(os.path.join(run, "env.txt")) else "",
        "startup": json.load(open(os.path.join(run, "startup.json"), encoding="utf-8"))
        if os.path.exists(os.path.join(run, "startup.json"))
        else {},
        "requests": summarize_requests(run),
        "gpu": summarize_gpu(run),
        "python": summarize_python(run),
        "torch": summarize_torch(run),
    }
    with open(os.path.join(run, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: summary[k] for k in ("startup", "gpu")}, indent=1))
    for lane, v in summary["requests"].items():
        print(lane, {k: v[k] for k in ("n", "prefill_tok_s_median", "decode_tok_s_median", "ttft_s_median",
                                         "server_cpu_ms_per_generated_token", "errors")})


if __name__ == "__main__":
    main()
