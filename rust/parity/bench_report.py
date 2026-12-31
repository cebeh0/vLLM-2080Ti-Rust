# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Markdown tables of the runs of run_bench.sh (Phase 5, building block 15;
Phase 6, building block 18).

Runs of the same route, side, mode, draft setting, choice of the port's own GPU
kernels, kind of sums (FP16_SUMS), release of the reference and pace of long
prompts (RUSTPORT_PACE) count as repeats: their samples are pooled.
A cell shows the median and, with several samples, the range. Where port and reference ran the same setting, a table under the launcher's
test gives the port's median over the reference's and marks where it misses a
target of docs/rust-port/PHASE-PLAN.md. Another one compares runs with the port's
own GPU kernels to those with the original's, a third one runs with sums in FP16
to those without, a fourth one two releases of the reference and a fifth one
runs at the pace of such a release to those at the port's own. Runs with a cold start
(RUSTPORT_COLD=1) only count for the time of the start. A failed request, a
text that does not continue the prompt's pattern or a run without the
launcher's four samples ends the report with an error. An answer that does not
name the shapes of the test card is only noted: that is up to the model and the
size its route gives pictures.

RSS adds up what the server's processes have in RAM. It leaves out what the
system moved to swap, so it can be small because the RAM was full. RAM is what
the system could give away before the start and no longer can after the last
request, RAM and swap together; runs before 2026-12-31 do not have it.

Usage: bench_report.py <run-dir>...
"""
import json
import re
import statistics
import sys
from pathlib import Path

LAUNCHER = re.compile(r"(Sample \d/3\.\.\.|32K/512:) prefill ([\d.]+) tok/s, decode ([\d.]+) tok/s")
# How many tokens the KV cache holds: both sides count them the same way.
KV_REFERENCE = re.compile(r"GPU KV cache size: ([\d,]+) tokens")
KV_PORT = re.compile(r"blocks .*bytes per rank for (\d+) tokens")
PARALLEL = (("filler", "4 096 / 128, pattern"), ("chat", "short chats / 256"))
LANES = (
    ("4k", "4 096 / 128"),
    ("32k", "32 768 / 512"),
    ("short", "128 / 16"),
    ("cpu-2048", "128 / 2 048"),
    ("image", "image"),
)
SIDES = {"reference": "Reference", "port": "Port", "launcher": "Port, launcher and image"}
# The host targets of docs/rust-port/PHASE-PLAN.md as bounds of port / reference:
# at least or at most. For the throughput see decision 5 of PLAN-PHASE6.md.
TARGETS = {
    "4K Prefill": (True, 0.99),
    "4K Decode": (True, 0.99),
    "32K Prefill": (True, 0.99),
    "32K Decode": (True, 0.99),
    "TTFT 4K": (False, 1.0),
    "TTFT image": (False, 0.8),
    "CPU per token": (False, 0.5),
    "Start": (False, 0.8),
    "KV cache": (True, 1.0),
    "VRAM": (False, 1.0),
    "RSS": (False, 1.0),
    "RAM": (False, 1.0),
}


def cell(values: list[float], digits: int) -> str:
    if not values:
        return "–"
    text = f"{statistics.median(values):.{digits}f}"
    if len(values) > 1:
        text += f" ({min(values):.{digits}f}–{max(values):.{digits}f})"
    return text


def lane_of(label: str) -> str:
    return label if label == "cpu-2048" else label.split("-")[0]


def read_run(path: Path) -> dict:
    run = json.loads((path / "bench.json").read_text())
    log = (path / "launcher-checks.log").read_text()
    samples = LAUNCHER.findall(log)
    if [s[0][:3] for s in samples] != ["Sam", "Sam", "Sam", "32K"]:
        raise SystemExit(f"{path}: not the launcher's four samples: {samples}")
    run["launcher"] = [(float(p), float(d)) for _, p, d in samples]
    log, size = ("server-full.log", KV_REFERENCE) if run["side"] == "reference" else ("port.log", KV_PORT)
    kv = size.findall((path / log).read_text())
    if not kv:
        raise SystemExit(f"{path}: no size of the KV cache in the log")
    run["kv_tokens"] = int(kv[0].replace(",", ""))
    env = (path / "env.txt").read_text()
    release, pace = re.search(r"^fork=.* fork_version=(\S+)", env, re.M), re.search(r"^run=.* pace=(\S+)", env, re.M)
    run["release"] = release[1] if release and run["side"] == "reference" else ""
    run["pace"] = pace[1] if pace and run["side"] != "reference" else "own"
    taken = [re.search(rf"^ram_{when}_mib=(\d+)$", env, re.M) for when in ("before", "after")]
    run["ram"] = int(taken[1][1]) - int(taken[0][1]) if all(taken) else None
    run["requests"] = []
    if (path / "requests.jsonl").exists():
        for line in (path / "requests.jsonl").read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            if rec["error"] or not rec["stream_done"] or not rec.get("repeat_text_matches", True):
                raise SystemExit(f"{path}: {rec['label']} failed: {rec['error']} {rec['content_sample']!r}")
            if not rec.get("image_card_correct", True):
                print(f"{path}: {rec['label']}: {rec['content_sample']!r}", file=sys.stderr)
            run["requests"].append(rec)
    run["parallel"] = []
    if (path / "parallel.jsonl").exists():
        run["parallel"] = [json.loads(line) for line in (path / "parallel.jsonl").read_text().splitlines()]
    memory, power, clock, heat = {}, [], [], []
    for line in (path / "gpu.csv").read_text().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 7:
            continue
        _, gpu, used, busy, watts, mhz, celsius = parts
        memory[gpu] = max(memory.get(gpu, 0), int(used))
        heat.append(int(celsius))
        if int(busy) >= 90:
            power.append(float(watts))
            clock.append(float(mhz))
    run["memory"], run["heat"] = max(memory.values()), max(heat)
    run["power"] = statistics.median(power) if power else float("nan")
    run["clock"] = statistics.median(clock) if clock else float("nan")
    return run


def name_of(key: tuple) -> str:
    _, side, mode, draft, kernels, sums, release, pace = key
    # The port's runs of Phase 5 name no mode: safe was the only one.
    if side == "port" and mode == "port":
        return "Port"
    name = SIDES[side] + (f" v{release}" if release else "") + f" `{mode}`" + (" with DFlash2" if draft else "")
    name += {"none": "", "all": ", new kernels"}.get(kernels, f", {kernels}")
    return name + (", sums in FP16" if sums else "") + ("" if pace == "own" else f", pace of v{pace}")


def samples(runs: list[dict]) -> dict[str, list[float]]:
    """What the targets are about, in the order of TARGETS."""
    recs = [r for run in runs for r in run["requests"]]
    lanes = {lane: [r for r in recs if lane_of(r["label"]) == lane] for lane, _ in LANES}
    return {
        "4K Prefill": [s[0] for run in runs for s in run["launcher"][:3]],
        "4K Decode": [s[1] for run in runs for s in run["launcher"][:3]],
        "32K Prefill": [s[0] for run in runs for s in run["launcher"][3:]],
        "32K Decode": [s[1] for run in runs for s in run["launcher"][3:]],
        "TTFT 4K": [r["ttft_s"] for r in lanes["4k"]],
        "TTFT image": [r["ttft_s"] for r in lanes["image"]],
        "CPU per token": [sum(r["server_cpu_s"].values()) / r["completion_tokens"] for r in lanes["cpu-2048"]],
        "Start": [run["health_s"] for run in runs],
        "KV cache": [run["kv_tokens"] for run in runs],
        "VRAM": [run["memory"] for run in runs],
        "RSS": [resident(run) for run in runs if run["requests"]],
        "RAM": [run["ram"] for run in runs if run["ram"] is not None],
    }


def resident(run: dict) -> float:
    return sum(p["VmRSS"] for p in run["requests"][-1]["server_mem_mib"].values())


def against_targets(groups: dict[tuple, list[dict]]) -> None:
    """The port's medians over the reference's, next to the targets."""
    rows = []
    for key, runs in groups.items():
        if key[1] == "reference":
            continue
        for other, reference in groups.items():
            if other[1] != "reference" or (other[0], *other[2:4]) != (key[0], *key[2:4]):
                continue
            row = [key[0], name_of(key), f"v{other[6]}"]
            ours, theirs = samples(runs), samples(reference)
            for name, (at_least, bound) in TARGETS.items():
                if not ours[name] or not theirs[name]:
                    row.append("–")
                    continue
                ratio = statistics.median(ours[name]) / statistics.median(theirs[name])
                # Decision 5 of PLAN-PHASE6.md: the throughput counts in fast.
                counts = "K " not in name or key[2] == "fast"
                met = ratio >= bound if at_least else ratio <= bound
                row.append(f"{ratio:.3f}" + ("" if met or not counts else " ✗"))
            rows.append(row)
    if rows:
        print("Median of the port divided by the reference's (✗: target missed):\n")
        table(["Route", "Side", "Reference", *TARGETS], rows)
        print("Targets: " + ", ".join(
            f"{name} {'≥' if at_least else '≤'} {bound}" for name, (at_least, bound) in TARGETS.items())
            + ". The throughput counts in `fast`.\n")


def against_base(groups: dict[tuple, list[dict]], title: str, base_of) -> None:
    """The medians of runs over those of their base: base_of(key), None for a base."""
    rows = []
    for key, runs in groups.items():
        before = groups.get(base_of(key))
        if not before:
            continue
        ours, theirs = samples(runs), samples(before)
        medians = [(ours[name], theirs[name]) for name in TARGETS]
        rows.append([key[0], name_of(key)] + [
            f"{statistics.median(a) / statistics.median(b):.3f}" if a and b else "–" for a, b in medians])
    if rows:
        print(f"{title}:\n")
        table(["Route", "Side", *TARGETS], rows)


def table(head: list[str], rows: list[list[str]]) -> None:
    print("| " + " | ".join(head) + " |")
    print("|---|---|" + "---:|" * (len(head) - 2))
    for row in rows:
        print("| " + " | ".join(row) + " |")
    print()


def main() -> None:
    groups: dict[tuple, list[dict]] = {}
    cold: dict[tuple, list[dict]] = {}
    for arg in sys.argv[1:]:
        run = read_run(Path(arg))
        into = cold if run.get("cold") else groups
        key = (run["route"], run["side"], run["mode"], run["draft"], run.get("kernels", "none"),
               run.get("fp16_sums", 0), run["release"], run["pace"])
        into.setdefault(key, []).append(run)
    if not groups and not cold:
        raise SystemExit(__doc__)

    print("The launcher's benchmark (tok/s):\n")
    table(
        ["Route", "Side", "Runs", "4K Prefill", "4K Decode", "32K Prefill", "32K Decode"],
        [
            [key[0], name_of(key), str(len(runs))]
            + [
                cell([s[i] for run in runs for s in run["launcher"][part]], digits)
                for part in (slice(0, 3), slice(3, 4))
                for i, digits in ((0, 0), (1, 1))
            ]
            for key, runs in groups.items()
        ],
    )
    against_targets(groups)
    against_base(groups, "Median with new kernels divided by that with the original's",
                 lambda key: None if key[4] == "none" else (*key[:4], "none", *key[5:]))
    against_base(groups, "Median with sums in FP16 divided by that without",
                 lambda key: (*key[:5], 0, *key[6:]) if key[5] else None)
    against_base(groups, "Median of the reference v0.3.8 divided by that of v0.3.5-post8",
                 lambda key: (*key[:6], "0.3.5-post8", key[7]) if key[6] == "0.3.8" else None)
    against_base(groups, "Median at the pace of a release of the reference divided by that at the port's own",
                 lambda key: (*key[:7], "own") if key[7] != "own" else None)
    if cold:
        print("Cold start (s):\n")
        table(["Route", "Side", "Runs", "Start to /health"],
              [[key[0], name_of(key), str(len(runs)), cell([run["health_s"] for run in runs], 1)]
               for key, runs in cold.items()])
    print("Start and memory:\n")
    table(
        ["Route", "Side", "Start to /health (s)", "KV cache (tokens)", "VRAM peak (MiB)", "RSS (MiB)", "RAM (MiB)",
         "Power under load (W)", "Clock under load (MHz)", "Highest temperature (°C)"],
        [
            [
                key[0],
                name_of(key),
                cell([run["health_s"] for run in runs], 1),
                cell([run["kv_tokens"] for run in runs], 0),
                cell([run["memory"] for run in runs], 0),
                cell([resident(run) for run in runs if run["requests"]], 0),
                cell([run["ram"] for run in runs if run["ram"] is not None], 0),
                cell([run["power"] for run in runs], 0),
                cell([run["clock"] for run in runs], 0),
                cell([run["heat"] for run in runs], 0),
            ]
            for key, runs in groups.items()
        ],
    )
    rows = []
    for lane, title in LANES:
        for key, runs in groups.items():
            recs = [r for run in runs for r in run["requests"] if lane_of(r["label"]) == lane]
            if not recs:
                continue
            cpu = [1000 * sum(r["server_cpu_s"].values()) / r["completion_tokens"] for r in recs]
            rows.append(
                [
                    key[0],
                    title,
                    name_of(key),
                    str(len(recs)),
                    cell([1000 * r["ttft_s"] for r in recs], 0),
                    cell([r["prefill_tok_s"] for r in recs], 0),
                    cell([r["decode_tok_s"] for r in recs], 1),
                    cell(cpu, 1),
                ]
            )
    if rows:
        print("Single loads:\n")
        table(
            ["Route", "Prompt / output", "Side", "n", "TTFT (ms)", "Prefill (tok/s)", "Decode (tok/s)",
             "Server CPU per token (ms)"],
            rows,
        )
    rows = []
    for lane, title in PARALLEL:
        for key, runs in groups.items():
            recs = [r for run in runs for r in run["parallel"] if r["lane"] == lane]
            if not recs:
                continue
            rows.append(
                [
                    key[0],
                    title,
                    name_of(key),
                    str(recs[0]["slots"]),
                    str(len(recs)),
                    cell([r["output_tok_s"] for r in recs], 1),
                    cell([1000 * t for r in recs for t in r["ttft_s"]], 0),
                    cell([t for r in recs for t in r["decode_tok_s"] if t], 1),
                    cell([1000 * r["server_cpu_s"] / r["output_tokens"] for r in recs if r["server_cpu_s"]], 1),
                ]
            )
    if rows:
        print("Several requests at a time:\n")
        table(
            ["Route", "Prompt / output", "Side", "at a time", "n", "Output in all (tok/s)", "TTFT (ms)",
             "Decode per request (tok/s)", "Server CPU per token (ms)"],
            rows,
        )


if __name__ == "__main__":
    main()
