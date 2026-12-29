# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Capture of the runtime-generated kernels a reference run uses (kernels-aot).
#
# Loaded as `sitecustomize` through PYTHONPATH in every Python process of the
# reference container. Writes JSON lines below $RUSTPORT_CAPTURE_DIR, one file
# per process, each line with the run phase read from $RUSTPORT_CAPTURE_DIR/PHASE:
#
#   triton/<pid>.jsonl   Installs triton.knobs.runtime.jit_cache_hook, which
#                        Triton 3.8 calls once per process and specialization
#                        before it compiles or loads a kernel from its cache
#                        (JITFunction._do_compile). Each line holds the
#                        specialization data that JITFunction.preload()
#                        accepts, so the variant can be rebuilt bit for bit
#                        outside the run. An existing hook is chained; the
#                        hook never skips a compile.
#   humming/<pid>.jsonl  Wraps humming.jit.runtime.KernelRuntime.prepare: one
#                        line per kernel object that Humming compiles or finds
#                        in its NVRTC cache (class, dataclass fields, cubin
#                        path). Wraps humming.utils.cubin.patch_cubin and
#                        patch_cubin_bytes: one line per call with the mode,
#                        because the cubin in Humming's cache is the patched one.
#   humming-tape/<pid>.jsonl  Wraps humming.ops.launcher.launch_kernel and the
#                        preparation of humming.ops.input.process_input: the
#                        dispatch table (configs) of the first launches, in the
#                        format of the op tape (parity/tape), so that
#                        humming/moe_tables.py reads both. In a CUDA graph a
#                        launch runs Python only while it is captured; its table
#                        is the one of the layer, whatever the batch. After
#                        _TAPE_GEMMS MoE GEMMs a launch is written only if its
#                        table is new, as kind "late", which moe_tables.py
#                        refuses.
#
# With the probes of Phases 5 and 6 next to this file (capture.sh copies
# parity/probes/rp_*.py), the schedule, image and speculation probes are
# imported and add their own records (schedule/, image/, spec/).
#
# The Phase-0 trace copy of the fork (docs/rust-port/phase0/
# prepare_trace_fork.sh) forwards only RUSTPORT_TRACE_DIR into the server
# container and puts $RUSTPORT_TRACE_DIR/site on PYTHONPATH; that directory
# is used when RUSTPORT_CAPTURE_DIR is not set.
#
# A file ENV in that directory holds NAME=VALUE lines. They are set here,
# before the reference reads its environment: the launcher forwards only the
# variables it knows (capture.sh, RUSTPORT_SERVER_ENV).
#
# Neither Triton nor Humming is imported here: each hook is installed right
# after the process itself has executed the module it patches, so import order
# and environment handling of the reference stay as they are.
#
# Test- and build-time only; the Rust runtime does not use Python.
import importlib
import importlib.abc
import importlib.machinery
import json
import os
import sys
import threading
import time

_DIR = os.environ.get("RUSTPORT_CAPTURE_DIR") or os.environ.get("RUSTPORT_TRACE_DIR")

if _DIR and os.path.exists(os.path.join(_DIR, "ENV")):
    with open(os.path.join(_DIR, "ENV"), encoding="utf-8") as _f:
        os.environ.update(line.rstrip("\n").split("=", 1) for line in _f)

_LOCK = threading.Lock()


def _phase() -> str:
    try:
        with open(os.path.join(_DIR, "PHASE")) as f:
            return f.read().strip()
    except OSError:
        return ""


def _write(kind: str, record: dict) -> None:
    out_dir = os.path.join(_DIR, kind)
    record = {"time": time.time(), "pid": os.getpid(), "phase": _phase(), **record}
    line = json.dumps(record, default=repr) + "\n"
    with _LOCK:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, f"{os.getpid()}.jsonl"), "a") as f:
            f.write(line)


def _install_triton(knobs) -> None:
    previous = knobs.runtime.jit_cache_hook

    def hook(*, key, repr, fn, compile, is_manual_warmup, already_compiled):
        # Imported here: the hook is installed while the triton package initializes.
        from triton._C.libtriton import get_cache_invalidating_env_vars

        jit = fn.jit_function
        _write("triton", {
            "module": fn.module,
            "qualname": fn.name,
            "file": jit.fn.__code__.co_filename,
            "line": jit.fn.__code__.co_firstlineno,
            "repr": repr,
            "device": compile["device"],
            "is_warmup": is_manual_warmup,
            "env_vars": get_cache_invalidating_env_vars(),
            "specialization_data": compile["specialization_data"],
        })
        if previous is not None:
            return previous(
                key=key,
                repr=repr,
                fn=fn,
                compile=compile,
                is_manual_warmup=is_manual_warmup,
                already_compiled=already_compiled,
            )
        return False

    knobs.runtime.jit_cache_hook = hook


def _install_humming_runtime(runtime) -> None:
    import dataclasses

    cls = runtime.KernelRuntime
    prepare = cls.prepare

    def wrapped_prepare(self):
        prepare(self)
        fields = {}
        if dataclasses.is_dataclass(self):
            fields = {f.name: repr(getattr(self, f.name, None)) for f in dataclasses.fields(self)}
        _write("humming", {
            "event": "prepare",
            "class": f"{type(self).__module__}.{type(self).__qualname__}",
            "name": getattr(self, "name", None),
            "fields": fields,
            "sm_version": getattr(self, "sm_version_str", None),
            "disable_fast_math": getattr(self, "disable_fast_math", None),
            "kernel_expr": getattr(self, "kernel_expr", None),
            "kernel_filename": getattr(self, "kernel_filename", None),
        })

    cls.prepare = wrapped_prepare


def _install_humming_cubin(cubin) -> None:
    patch_file = cubin.patch_cubin
    patch_bytes = cubin.patch_cubin_bytes

    def wrapped_patch_cubin(cubin_path, mode, dry_run=False, backup=False):
        result = patch_file(cubin_path, mode, dry_run=dry_run, backup=backup)
        _write("humming", {"event": "patch_cubin", "cubin_path": str(cubin_path), "mode": mode,
                           "dry_run": dry_run, "patched": result})
        return result

    def wrapped_patch_cubin_bytes(data, mode, dry_run=False):
        result = patch_bytes(data, mode, dry_run=dry_run)
        _write("humming", {"event": "patch_cubin_bytes", "mode": mode, "dry_run": dry_run,
                           "bytes": len(data), "patched": result[1]})
        return result

    cubin.patch_cubin = wrapped_patch_cubin
    cubin.patch_cubin_bytes = wrapped_patch_cubin_bytes


# An even number: a MoE layer launches its w13 GEMM, then its w2 GEMM.
_TAPE_GEMMS = 400


class _HummingTape:
    events = 0
    gemms = 0
    tables = set()


def _tape_tensor(x):
    import torch

    if not isinstance(x, torch.Tensor):
        return None
    out = {"T": list(x.shape), "dt": str(x.dtype).replace("torch.", ""), "dev": x.device.type}
    if x.device.type == "cpu":
        out["v"] = x.tolist()
    return out


def _tape_launch(name: str, args: list) -> None:
    table = (name, *args[0]["v"])
    full = _HummingTape.gemms >= _TAPE_GEMMS
    if full and table in _HummingTape.tables:
        return
    _HummingTape.tables.add(table)
    _write("humming-tape", {"i": _HummingTape.events, "k": "late" if full else "op",
                            "name": name, "args": args})
    _HummingTape.events += 1


def _install_humming_launcher(launcher) -> None:
    launch = launcher.launch_kernel

    def wrapped_launch_kernel(*, configs, inputs, weight, weight_scale, sorted_ids=None, **kwargs):
        import torch

        table = configs if isinstance(configs, torch.Tensor) else torch.tensor(configs, dtype=torch.int64)
        # The argument order of humming::launch_kernel; the tape names what
        # moe_tables.py reads: configs, inputs, weight, weight_scale, sorted_ids.
        args = [None] * 17
        args[0], args[1], args[2], args[3] = map(_tape_tensor, (table, inputs, weight, weight_scale))
        args[10] = _tape_tensor(sorted_ids)
        _tape_launch("humming::launch_kernel.default", args)
        if sorted_ids is not None:
            _HummingTape.gemms += 1
        return launch(configs=configs, inputs=inputs, weight=weight, weight_scale=weight_scale,
                      sorted_ids=sorted_ids, **kwargs)

    launcher.launch_kernel = wrapped_launch_kernel


def _install_humming_input(module) -> None:
    prepare = module._prepare_process_input_op

    def wrapped_prepare(inputs, *args, **kwargs):
        out = prepare(inputs, *args, **kwargs)
        _tape_launch("humming::launch_process_input.default", [_tape_tensor(out[0]), _tape_tensor(inputs)])
        return out

    module._prepare_process_input_op = wrapped_prepare


_AFTER_IMPORT = {
    "triton.knobs": _install_triton,
    "humming.jit.runtime": _install_humming_runtime,
    "humming.utils.cubin": _install_humming_cubin,
    "humming.ops.launcher": _install_humming_launcher,
    "humming.ops.input": _install_humming_input,
}


class _AfterImportFinder(importlib.abc.MetaPathFinder):
    """Runs the hook of a module in _AFTER_IMPORT once the module has executed."""

    def find_spec(self, name, path, target=None):
        install = _AFTER_IMPORT.pop(name, None)
        if install is None:
            return None
        if not _AFTER_IMPORT:
            sys.meta_path.remove(self)
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is None or spec.loader is None:
            return spec
        exec_module = spec.loader.exec_module

        def exec_and_install(module):
            exec_module(module)
            install(module)

        spec.loader.exec_module = exec_and_install
        return spec


if _DIR:
    sys.meta_path.insert(0, _AfterImportFinder())

# The probes of Phases 5 and 6 (parity/probes/), when capture.sh copied them
# next to this file: schedule tape, image resize backend and the tape of
# speculative decoding.
if _DIR:
    for _probe in ("rp_schedule", "rp_image", "rp_spec"):
        if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), _probe + ".py")):
            importlib.import_module(_probe)
