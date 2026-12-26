# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Markdown tables of the runs of run_bench.sh (Phase 5, building block 15;
Phase 6, building block 18).

Runs of the same route, side, mode and draft setting count as repeats: their
samples are pooled. A cell shows the median and, with several samples, the
range. Where port and reference ran the same setting, a line under the launcher's
test gives the port's median over the reference's. Runs with a cold start
(RUSTPORT_COLD=1) only count for the time of the start. A failed request, a
text that does not continue the prompt's pattern or a run without the
launcher's four samples ends the report with an error. An answer that does not
name the shapes of the test card is only noted: that is up to the model and the
size its route gives pictures.

Usage: bench_report.py <run-dir>...
"""
import json
import re
import statistics
import sys
from pathlib import Path

LAUNCHER = re.compile(r"(Sample \d/3\.\.\.|32K/512:) prefill ([\d.]+) tok/s, decode ([\d.]+) tok/s")
# What a rank keeps for the KV cache; the port names blocks and their size.
KV_REFERENCE = re.compile(r"Available KV cache memory: ([\d.]+) GiB")
KV_PORT = re.compile(r"(\d+) blocks of (\d+) bytes per rank")
KV_PORT_GROUPS = re.compile(r"blocks per KV-cache group in (\d+) bytes per rank")
PARALLEL = (("filler", "4 096 / 128, Muster"), ("chat", "kurze Chats / 256"))
LANES = (
    ("4k", "4 096 / 128"),
    ("32k", "32 768 / 512"),
    ("short", "128 / 16"),
    ("cpu-2048", "128 / 2 048"),
    ("image", "Bild"),
)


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
    if run["side"] == "port":
        log = (path / "port.log").read_text()
        kv = [int(n) * int(size) / 2**30 for n, size in KV_PORT.findall(log)]
        kv += [int(size) / 2**30 for size in KV_PORT_GROUPS.findall(log)]
    else:
        kv = [float(gib) for gib in KV_REFERENCE.findall((path / "server-full.log").read_text())]
    if not kv:
        raise SystemExit(f"{path}: no size of the KV cache in the log")
    # With NVFP4 KV the reference logs what is free, not the smaller part it takes.
    run["kv_gib"] = [] if run["side"] == "reference" and run["route"] == "nvfp4kv" else [min(kv)]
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
    _, side, mode, draft = key
    # The port's runs of Phase 5 name no mode: safe was the only one.
    if side == "port" and mode == "port":
        return "Port"
    return f"{'Port' if side == 'port' else 'Referenz'} `{mode}`" + (" mit DFlash2" if draft else "")


def against_reference(groups: dict[tuple, list[dict]]) -> None:
    """The port's medians over the reference's in the launcher's test."""
    lines = []
    for (route, side, mode, draft), runs in groups.items():
        reference = groups.get((route, "reference", mode, draft))
        if side != "port" or not reference:
            continue
        parts = []
        for name, part, i in (("4K Prefill", slice(0, 3), 0), ("4K Decode", slice(0, 3), 1),
                              ("32K Prefill", slice(3, 4), 0), ("32K Decode", slice(3, 4), 1)):
            ours, theirs = (statistics.median(s[i] for run in rs for s in run["launcher"][part])
                            for rs in (runs, reference))
            parts.append(f"{name} {100 * (ours / theirs - 1):+.1f} %")
        lines.append(f"- {route} `{mode}`{' mit DFlash2' if draft else ''}, Port gegen Referenz: {', '.join(parts)}")
    if lines:
        print("\n".join(lines) + "\n")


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
        into.setdefault((run["route"], run["side"], run["mode"], run["draft"]), []).append(run)
    if not groups and not cold:
        raise SystemExit(__doc__)

    print("Leistungstest des Launchers (tok/s):\n")
    table(
        ["Route", "Seite", "Läufe", "4K Prefill", "4K Decode", "32K Prefill", "32K Decode"],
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
    against_reference(groups)
    if cold:
        print("Kalter Start (s):\n")
        table(["Route", "Seite", "Läufe", "Start bis /health"],
              [[key[0], name_of(key), str(len(runs)), cell([run["health_s"] for run in runs], 1)]
               for key, runs in cold.items()])
    print("Start und Speicher:\n")
    table(
        ["Route", "Seite", "Start bis /health (s)", "KV-Cache je Karte (GiB)", "VRAM-Spitze (MiB)", "RSS (MiB)",
         "Leistung unter Last (W)", "Takt unter Last (MHz)", "Höchste Temperatur (°C)"],
        [
            [
                key[0],
                name_of(key),
                cell([run["health_s"] for run in runs], 1),
                cell([g for run in runs for g in run["kv_gib"]], 2),
                cell([run["memory"] for run in runs], 0),
                cell(
                    [
                        sum(p["VmRSS"] for p in run["requests"][-1]["server_mem_mib"].values())
                        for run in runs
                        if run["requests"]
                    ],
                    0,
                ),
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
        print("Einzelne Lasten:\n")
        table(
            ["Route", "Prompt / Ausgabe", "Seite", "n", "TTFT (ms)", "Prefill (tok/s)", "Decode (tok/s)",
             "Server-CPU je Token (ms)"],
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
        print("Mehrere Anfragen zugleich:\n")
        table(
            ["Route", "Prompt / Ausgabe", "Seite", "zugleich", "n", "Ausgabe gesamt (tok/s)", "TTFT (ms)",
             "Decode je Anfrage (tok/s)", "Server-CPU je Token (ms)"],
            rows,
        )


if __name__ == "__main__":
    main()
