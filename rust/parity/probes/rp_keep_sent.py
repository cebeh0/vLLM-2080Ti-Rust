# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Keeps the products of Muse Glimmer with INT4 weights until they are copied to the
other card (Phase 10, building block 6).

`PeerAllReduce.run` and `run_fused` from `vllm_sm75_muse.w4a8` start the copy of a
product on a stream of their own and return. PyTorch does not know of that stream:
once the product is out of use on the computing stream, its memory is given to the
next tensor, although it may still be read for the copy. `Tensor.record_stream` tells
PyTorch, and that is all this probe adds.

Two files in $RUSTPORT_TRACE_DIR change what it does, for control runs with the same
wrapper:

COUNT_ONLY  leaves the product as it is and only counts.
DELAY       holds the number of a card, 0 or 1. There the copy of the last layer's product
            has to wait for 40 others of 16 MiB, in the last step of a prompt only (a
            piece of other than 256 rows). A result that depends on the copy being fast shows itself.

Writes keep-sent/<pid>.txt: the 1st and the 1,000th call of each method, and the first
delayed ones.

Test only; the Rust runtime does not use Python."""
import importlib.abc
import importlib.machinery
import os
import sys

_DIR = os.environ.get("RUSTPORT_TRACE_DIR")
_MODULE = "vllm_sm75_muse.w4a8"
# The output of the attention and that of the MLP in each of the 52 layers, in this order.
_LAST = 2 * 52


def _note(text):
    os.makedirs(os.path.join(_DIR, "keep-sent"), exist_ok=True)
    with open(os.path.join(_DIR, "keep-sent", f"{os.getpid()}.txt"), "a", encoding="utf-8") as f:
        f.write(text + "\n")


class _Delay:
    """Work for the copying stream before it gets to the last layer's product."""

    def __init__(self, device):
        self.device = device
        self.layers = []
        self.buffers = None
        self.delayed = 0

    def before(self, layer, out, rows, stream):
        import torch

        if not any(layer is known for known in self.layers):
            self.layers.append(layer)
        last = len(self.layers) >= _LAST and layer is self.layers[_LAST - 1]
        if out.device.index != self.device or not last or rows % 256 == 0:
            return
        with torch.cuda.stream(stream):
            if self.buffers is None:
                self.buffers = [torch.zeros(1 << 24, dtype=torch.uint8, device=out.device) for _ in range(2)]
            for _ in range(40):
                self.buffers[0].copy_(self.buffers[1])
        self.delayed += 1
        if self.delayed <= 3:
            _note(f"delayed: {rows} rows, device={out.device}")


def _wrap(cls, method, keep, delay):
    send = getattr(cls, method)
    calls = 0

    def keeping(self, layer, codes, sums, scales, out, rows, *args, **kwargs):
        nonlocal calls
        if delay is not None:
            delay.before(layer, out, rows, self.copy_stream)
        result = send(self, layer, codes, sums, scales, out, rows, *args, **kwargs)
        if keep:
            out.record_stream(self.copy_stream)
        calls += 1
        if calls in (1, 1000):
            _note(f"{method} keep={keep} calls={calls} device={out.device}")
        return result

    setattr(cls, method, keeping)


def _install(module):
    keep = not os.path.exists(os.path.join(_DIR, "COUNT_ONLY"))
    delay = None
    if os.path.exists(os.path.join(_DIR, "DELAY")):
        with open(os.path.join(_DIR, "DELAY"), encoding="utf-8") as f:
            delay = _Delay(int(f.read()))
    _wrap(module.PeerAllReduce, "run", keep, delay)
    _wrap(module.PeerAllReduce, "run_fused", keep, delay)


class _AfterImportFinder(importlib.abc.MetaPathFinder):
    """Installs the wrapper once the module has executed."""

    def find_spec(self, name, path, target=None):
        if name != _MODULE:
            return None
        sys.meta_path.remove(self)
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is None or spec.loader is None:
            return spec
        exec_module = spec.loader.exec_module

        def exec_and_install(module):
            exec_module(module)
            _install(module)

        spec.loader.exec_module = exec_and_install
        return spec


if _DIR:
    sys.meta_path.insert(0, _AfterImportFinder())
