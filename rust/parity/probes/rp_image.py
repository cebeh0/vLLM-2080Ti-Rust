# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Image resize probe of a reference run (Phase 5, building block 1).
#
# Imported by the sitecustomize of a capture or parity run (see
# probes/README.md) in every Python process of the reference container. Once
# transformers.image_processing_backends has executed, it wraps the resize
# methods of its two backends, TorchvisionBackend and PilBackend, and writes
# one JSON line per call to $RUSTPORT_TRACE_DIR/image/<pid>.jsonl: the backend,
# the class of the image processor, the input (tensor shape, dtype and device,
# or array shape and dtype), the target size, the resample filter, antialias,
# and the output shape and dtype. That shows which backend the reference really
# uses for the Qwen4 image preprocessing, on which device, with which filter.
#
# The wrappers return what the methods return; they change nothing.
# Test- and build-time only; the Rust runtime does not use Python.
import importlib.abc
import importlib.machinery
import json
import os
import sys
import threading
import time

_DIR = os.environ.get("RUSTPORT_TRACE_DIR")
_LOCK = threading.Lock()
_MODULE = "transformers.image_processing_backends"


def _phase() -> str:
    try:
        with open(os.path.join(_DIR, "PHASE")) as f:
            return f.read().strip()
    except OSError:
        return ""


def _write(record: dict) -> None:
    out_dir = os.path.join(_DIR, "image")
    record = {"time": time.time(), "pid": os.getpid(), "phase": _phase(), **record}
    line = json.dumps(record, separators=(",", ":"), default=repr) + "\n"
    with _LOCK:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, f"{os.getpid()}.jsonl"), "a", encoding="utf-8") as f:
            f.write(line)


def _describe(value) -> dict:
    shape = getattr(value, "shape", None)
    if shape is not None:
        return {
            "type": type(value).__module__ + "." + type(value).__qualname__,
            "shape": list(shape),
            "dtype": str(getattr(value, "dtype", "")),
            "device": str(getattr(value, "device", "")),
        }
    size = getattr(value, "size", None)
    return {"type": type(value).__module__ + "." + type(value).__qualname__,
            "size": list(size) if isinstance(size, tuple) else repr(size),
            "mode": getattr(value, "mode", None)}


def _wrap(cls, backend: str) -> None:
    resize = cls.resize

    def wrapped(self, *args, **kwargs):
        out = resize(self, *args, **kwargs)
        try:
            image = args[0] if args else kwargs.get("image")
            rest = dict(kwargs)
            rest.pop("image", None)
            _write({
                "backend": backend,
                "processor": type(self).__module__ + "." + type(self).__qualname__,
                "input": _describe(image),
                "args": [repr(a) for a in args[1:]],
                "kwargs": {k: repr(v) for k, v in rest.items()},
                "output": _describe(out),
            })
        except Exception as exc:  # noqa: BLE001 - the probe must not break the run
            try:
                _write({"backend": backend, "error": f"{type(exc).__name__}: {exc}"})
            except OSError:
                pass
        return out

    cls.resize = wrapped


def _install(module) -> None:
    for name in ("TorchvisionBackend", "PilBackend"):
        cls = getattr(module, name, None)
        if cls is not None:
            _wrap(cls, name)


class _AfterImportFinder(importlib.abc.MetaPathFinder):
    """Installs the wrappers once the backend module has executed."""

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
