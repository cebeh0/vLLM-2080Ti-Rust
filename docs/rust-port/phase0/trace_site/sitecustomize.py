# SPDX-License-Identifier: Apache-2.0
# Phase-0 trace collector for the Rust port of vLLM 2080 Ti Definitive Edition
# (github.com/weicj/vLLM-2080Ti-Definitive), which builds on upstream vLLM.
#
# Loaded as `sitecustomize` through PYTHONPATH in every Python process of the
# reference container (API server, engine core, TP workers). It records which
# Python functions run, separated into phases. The phase name is read from
# $RUSTPORT_TRACE_DIR/PHASE; the measurement script switches it from outside.
#
# Uses sys.monitoring (Python >= 3.12). Each code object reports once per phase
# (the callback returns DISABLE); a phase switch re-enables all events, so the
# per-phase sets are exact while the steady-state overhead stays near zero.
import atexit
import json
import os
import sys
import threading
import time

_DIR = os.environ.get("RUSTPORT_TRACE_DIR")


def _install() -> None:
    mon = sys.monitoring
    tool = mon.COVERAGE_ID
    try:
        mon.use_tool_id(tool, "rustport-phase0")
    except ValueError:
        return

    out_dir = os.path.join(_DIR, "py")
    phase_file = os.path.join(_DIR, "PHASE")
    lock = threading.Lock()
    state = {"phase": "startup", "seen": set(), "pid": os.getpid()}

    def on_start(code, _offset):
        state["seen"].add((code.co_filename, code.co_qualname, code.co_firstlineno))
        return mon.DISABLE

    def role() -> str:
        try:
            with open("/proc/self/cmdline", "rb") as f:
                return f.read().replace(b"\0", b" ").decode(errors="replace").strip()
        except OSError:
            return " ".join(sys.argv)

    def dump(phase: str, seen: set) -> None:
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, f"{os.getpid()}-{phase}.json")
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(
                {
                    "pid": os.getpid(),
                    "ppid": os.getppid(),
                    "cmdline": role(),
                    "phase": phase,
                    "written": time.time(),
                    "functions": sorted(seen),
                },
                f,
            )
        os.replace(tmp, path)

    def read_phase() -> str | None:
        try:
            with open(phase_file) as f:
                return f.read().strip() or None
        except OSError:
            return None

    def poll() -> None:
        last_dump = 0.0
        while True:
            time.sleep(0.5)
            new = read_phase()
            with lock:
                cur = state["phase"]
                if new and new != cur:
                    dump(cur, set(state["seen"]))
                    state["phase"] = new
                    state["seen"] = set()
                    mon.restart_events()
                    last_dump = time.monotonic()
                elif time.monotonic() - last_dump > 10.0:
                    dump(cur, set(state["seen"]))
                    last_dump = time.monotonic()

    def start_poller() -> None:
        initial = read_phase()
        if initial:
            state["phase"] = initial
        threading.Thread(target=poll, name="rustport-trace", daemon=True).start()

    def after_fork() -> None:
        state["seen"] = set()
        mon.restart_events()
        start_poller()

    def at_exit() -> None:
        with lock:
            dump(state["phase"], set(state["seen"]))

    mon.register_callback(tool, mon.events.PY_START, on_start)
    mon.set_events(tool, mon.events.PY_START)
    os.register_at_fork(after_in_child=after_fork)
    atexit.register(at_exit)
    start_poller()


if _DIR and hasattr(sys, "monitoring"):
    _install()
