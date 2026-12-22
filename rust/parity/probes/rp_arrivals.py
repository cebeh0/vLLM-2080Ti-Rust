# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Repeats the arrivals of an earlier reference run (Phase 5, building block 6).
#
# Over HTTP a request arrives whenever it arrives, and who shares a step with
# whom decides the bits. To compare two runs of the reference, the second one
# must see the same arrivals: this module holds every request at
# EngineCore.add_request and hands it to the scheduler at the place where the
# earlier run's schedule tape (rp_schedule.py) recorded it, between the same
# schedule() and update_from_output() calls.
#
# $RUSTPORT_TRACE_DIR/ARRIVALS.json, read with the first request, lists the
# arrivals in order: {"arrivals": [{"id", "schedules", "updates"}, ...]}, id as
# the client sent it in X-Request-Id. Without the file every request passes.
# Nothing is released before the last request of the list has come in, so the
# client can send them all at once. The hold changes when a request enters the
# scheduler, never what the engine does with it.
#
# If the engine runs out of work while the next arrival's place has not come,
# the run no longer follows the tape; the arrival is released anyway and
# written to $RUSTPORT_TRACE_DIR/arrivals-forced.jsonl (engine_compare.py then
# finds the first difference). Needs rp_schedule.py for the two counters.
# Test-time only; the Rust runtime does not use Python.
import importlib.abc
import importlib.machinery
import json
import os
import re
import sys

_DIR = os.environ.get("RUSTPORT_TRACE_DIR")
_MODULE = "vllm.v1.engine.core"
# "cmpl-<X-Request-Id>-<prompt index>-<8 random characters>"
_REQUEST_ID = re.compile(r"^cmpl-(.+)-\d+-[0-9a-f]{8}$")


class _Gate:
    """The arrivals still to come, in the tape's order."""

    def __init__(self, arrivals):
        self.arrivals = arrivals
        self.expected = {a["id"] for a in arrivals}
        self.held = {}
        self.next = 0

    def complete(self) -> bool:
        return self.next > 0 or len(self.held) == len(self.arrivals)


def _load():
    try:
        with open(os.path.join(_DIR, "ARRIVALS.json"), encoding="utf-8") as f:
            return _Gate(json.load(f)["arrivals"])
    except FileNotFoundError:
        return None


def _install(module) -> None:
    core_cls = module.EngineCore
    proc_cls = module.EngineCoreProc
    add_request = core_cls.add_request
    process_input_queue = proc_cls._process_input_queue

    def counts(self) -> tuple[int, int]:
        return (getattr(self.scheduler, "_rp_steps", 0), getattr(self.scheduler, "_rp_updates", 0))

    def release(self, gate) -> None:
        while gate.complete() and gate.next < len(gate.arrivals):
            arrival = gate.arrivals[gate.next]
            schedules, updates = counts(self)
            due = schedules >= arrival["schedules"] and updates >= arrival["updates"]
            if not due:
                if self.has_work():
                    return
                with open(os.path.join(_DIR, "arrivals-forced.jsonl"), "a", encoding="utf-8") as f:
                    f.write(json.dumps({**arrival, "at": [schedules, updates]}) + "\n")
            gate.next += 1
            add_request(self, *gate.held.pop(arrival["id"]))

    def wrapped_add_request(self, request, *args):
        if not hasattr(self, "_rp_gate"):
            self._rp_gate = _load()
        gate = self._rp_gate
        if gate is None:
            return add_request(self, request, *args)
        match = _REQUEST_ID.match(request.request_id)
        name = match.group(1) if match else None
        if name not in gate.expected or name in gate.held:
            raise RuntimeError(f"rp_arrivals: unexpected request {request.request_id}")
        gate.held[name] = (request, *args)
        release(self, gate)

    def wrapped_process_input_queue(self):
        gate = getattr(self, "_rp_gate", None)
        if gate is not None:
            release(self, gate)
        return process_input_queue(self)

    core_cls.add_request = wrapped_add_request
    proc_cls._process_input_queue = wrapped_process_input_queue


class _AfterImportFinder(importlib.abc.MetaPathFinder):
    """Installs the gate once the engine core module has executed."""

    def find_spec(self, name, path, target=None):
        if name != _MODULE:
            return None
        sys.meta_path.remove(self)
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is None or spec.loader is None:
            return spec
        exec_module = spec.loader.exec_module

        def exec_and_install(mod):
            exec_module(mod)
            _install(mod)

        spec.loader.exec_module = exec_and_install
        return spec


if _DIR:
    sys.meta_path.insert(0, _AfterImportFinder())
