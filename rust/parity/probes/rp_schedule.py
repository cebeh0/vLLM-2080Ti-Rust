# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Schedule tape of a reference run (Phase 5, building block 1).
#
# Imported by the sitecustomize of a capture or parity run (see
# probes/README.md) in every Python process of the reference container. Once
# vllm.v1.core.sched.scheduler has executed, it wraps four methods of its
# Scheduler class (AsyncScheduler inherits them) and writes one JSON line per
# event to $RUSTPORT_TRACE_DIR/schedule/<pid>.jsonl:
#
#   config    once, before the first event: the pool's block count and the
#             scheduler settings the run used.
#   add       Scheduler.add_request: the request id, the number of schedule()
#             calls (step) and update_from_output() calls (updates) before it,
#             prompt length, max_tokens, whether it carries multimodal
#             features, and its prompt token ids. The two counts place the
#             arrival between the engine's steps, so that a later run
#             (probes/rp_arrivals.py) or the port can repeat it.
#   schedule  Scheduler.schedule: the step index; the new requests with their
#             computed tokens (prefix-cache hit) and block ids per KV cache
#             group; the running requests with their computed tokens, output
#             tokens and new block ids; num_scheduled_tokens in dict order;
#             finished and preempted ids; the blocks to zero and the block
#             copies; the lengths of the running and waiting queues after the
#             step. With speculative decoding also "spec": the number of draft
#             tokens in each request's num_scheduled_tokens (their ids are on
#             the device only, see rp_spec.py), and "spec_next": how many the
#             step proposes for the next one.
#   output    Scheduler.update_from_output: the step of the scheduler output it
#             consumes, and per request the new token ids, finish reason and
#             stop reason the engine reports.
#   finish    Scheduler.finish_requests: requests finished from outside the
#             scheduler (aborts, stop strings), with the status.
#
# The wrappers record and return what the methods return; they change nothing
# in scheduling. A record that cannot be built is written as kind "error"
# instead of raising into the engine. Test- and build-time only; the Rust runtime does not use
# Python.
import importlib.abc
import importlib.machinery
import json
import os
import sys
import threading
import time

_DIR = os.environ.get("RUSTPORT_TRACE_DIR")
_LOCK = threading.Lock()
_MODULE = "vllm.v1.core.sched.scheduler"


def _phase() -> str:
    try:
        with open(os.path.join(_DIR, "PHASE")) as f:
            return f.read().strip()
    except OSError:
        return ""


def _write(record: dict) -> None:
    out_dir = os.path.join(_DIR, "schedule")
    record = {"time": time.time(), "pid": os.getpid(), "phase": _phase(), **record}
    line = json.dumps(record, separators=(",", ":")) + "\n"
    with _LOCK:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, f"{os.getpid()}.jsonl"), "a", encoding="utf-8") as f:
            f.write(line)


def _record(where: str, build) -> None:
    """Writes build(); a failure is written as an error record and never
    reaches the reference."""
    try:
        record = build()
    except Exception as exc:  # noqa: BLE001 - the probe must not break the run
        record = {"kind": "error", "where": where, "error": f"{type(exc).__name__}: {exc}"}
    try:
        _write(record)
    except OSError:
        pass


def _blocks(groups) -> list | None:
    if groups is None:
        return None
    return [list(g) for g in groups]


def _ids(values) -> list:
    return sorted(values) if values else []


def _install(module) -> None:
    sched_cls = module.Scheduler
    schedule = sched_cls.schedule
    add_request = sched_cls.add_request
    update_from_output = sched_cls.update_from_output
    finish_requests = sched_cls.finish_requests

    def steps(self) -> int:
        return getattr(self, "_rp_steps", 0)

    def spec(out) -> dict:
        """Only with speculative decoding: a tape without it stays as it was."""
        if not (out.scheduled_spec_decode_tokens or out.num_spec_tokens_to_schedule):
            return {}
        return {"spec": [[req, len(ids)] for req, ids in out.scheduled_spec_decode_tokens.items()],
                "spec_next": out.num_spec_tokens_to_schedule}

    def record_config(self):
        if getattr(self, "_rp_configured", False):
            return
        self._rp_configured = True
        manager = self.kv_cache_manager
        cfg = self.scheduler_config
        _record("config", lambda: {
            "kind": "config",
            "num_blocks": manager.block_pool.num_gpu_blocks,
            "prefix_caching": bool(manager.enable_caching),
            # The size of the whole KV allocation: divided by num_blocks, the
            # bytes a block takes. Per group its block size, layers and spec.
            "kv_bytes": max(t.size for t in self.kv_cache_config.kv_cache_tensors),
            "kv_groups": [[g.kv_cache_spec.block_size, len(g.layer_names),
                           type(g.kv_cache_spec).__name__]
                          for g in self.kv_cache_config.kv_cache_groups],
            "max_model_len": self.vllm_config.model_config.max_model_len,
            "max_num_seqs": cfg.max_num_seqs,
            "max_num_batched_tokens": cfg.max_num_batched_tokens,
            "long_prefill_token_threshold": cfg.long_prefill_token_threshold,
            "enable_chunked_prefill": bool(cfg.enable_chunked_prefill),
        })

    def wrapped_add_request(self, request):
        record_config(self)
        params = request.sampling_params
        _record("add", lambda: {
            "kind": "add",
            "step": steps(self),
            "updates": getattr(self, "_rp_updates", 0),
            "req": request.request_id,
            "prompt_len": request.num_prompt_tokens,
            "max_tokens": getattr(params, "max_tokens", None),
            "mm": bool(getattr(request, "mm_features", None)),
            "prompt": list(request.prompt_token_ids or []),
        })
        return add_request(self, request)

    def wrapped_schedule(self, *args, **kwargs):
        out = schedule(self, *args, **kwargs)
        step = steps(self)
        self._rp_steps = step + 1
        steps_of = self.__dict__.setdefault("_rp_step_of", {})
        steps_of[id(out)] = step
        cached = out.scheduled_cached_reqs
        _record("schedule", lambda: {
            "kind": "schedule",
            "step": step,
            "new": [{
                "req": r.req_id,
                "computed": r.num_computed_tokens,
                "blocks": _blocks(r.block_ids),
            } for r in out.scheduled_new_reqs],
            "cached": [{
                "req": req,
                "computed": cached.num_computed_tokens[i],
                "output": cached.num_output_tokens[i],
                "new_blocks": _blocks(cached.new_block_ids[i]),
            } for i, req in enumerate(cached.req_ids)],
            "tokens": [[req, n] for req, n in out.num_scheduled_tokens.items()],
            "total": out.total_num_scheduled_tokens,
            "finished": _ids(out.finished_req_ids),
            "preempted": _ids(out.preempted_req_ids),
            "zero": out.new_block_ids_to_zero,
            "copies": [[c.src_block_id, c.dst_block_id] for c in out.kv_cache_block_copies or []],
            "running": len(self.running),
            "waiting": len(self.waiting),
            **spec(out),
        })
        return out

    def wrapped_update_from_output(self, scheduler_output, model_runner_output):
        result = update_from_output(self, scheduler_output, model_runner_output)
        self._rp_updates = getattr(self, "_rp_updates", 0) + 1
        step = self.__dict__.get("_rp_step_of", {}).pop(id(scheduler_output), None)
        _record("output", lambda: {
            "kind": "output",
            "step": step,
            "at": steps(self),
            "outs": [{
                "req": o.request_id,
                "tokens": list(o.new_token_ids),
                "finish": None if o.finish_reason is None else str(o.finish_reason),
                "stop_reason": o.stop_reason,
            } for client_outputs in result.values() for o in client_outputs.outputs],
        })
        return result

    def wrapped_finish_requests(self, request_ids, finished_status):
        finished = finish_requests(self, request_ids, finished_status)
        _record("finish", lambda: {
            "kind": "finish",
            "step": steps(self),
            "reqs": [r.request_id for r in finished],
            "status": str(finished_status),
        })
        return finished

    sched_cls.add_request = wrapped_add_request
    sched_cls.schedule = wrapped_schedule
    sched_cls.update_from_output = wrapped_update_from_output
    sched_cls.finish_requests = wrapped_finish_requests


class _AfterImportFinder(importlib.abc.MetaPathFinder):
    """Installs the wrappers once the scheduler module has executed."""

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
