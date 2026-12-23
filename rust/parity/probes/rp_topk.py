# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Records every block selection of the Qwen4 QSA indexer (Phase 5, building
# block 6), for the replay of deviation A6 over a whole engine run; since
# Phase 6 also inside CUDA graphs.
#
# Above the indexer budget the reference selects blocks nondeterministically
# (torch.ops._C.persistent_topk on SM75, docs/rust-port/BEFUND-PHASE2.md). The
# port replays the recorded selections, so everything else must match bit for
# bit. In every worker process the module wraps qsa_indexer._topk; once
# $RUSTPORT_TRACE_DIR/TOPK exists (the client creates it before its first
# request, after the server's warmup) it appends each call to
# $RUSTPORT_TRACE_DIR/topk/rank<r>.bin, little-endian int32:
#
#   0x544F504B, rows, width, visible_blocks[rows], block_indices[rows * width]
#
# A replayed CUDA graph runs no Python, so the wrapper above sees only its
# capture. While a graph is captured, the wrapper therefore adds a copy of the
# selection to the graph (a tensor of the graph's pool, held by the graph
# object). After each CUDAGraph.replay() these copies are read back in the
# order of the capture and written like any other call: a graph for more rows
# than the step has gives records with the graph's rows. In a breakable graph
# (cudagraph mode PIECEWISE) every segment is a graph of its own and the
# segments run in order, so the order of the calls stays the forward's.
#
# The selection itself is unchanged; reading it back only waits for the
# device. A failed write raises: a tape with a gap cannot be replayed.
# Test-time only; the Rust runtime does not use Python.
import importlib.abc
import importlib.machinery
import os
import sys

_DIR = os.environ.get("RUSTPORT_TRACE_DIR")
_MODULE = "vllm.models.qwen4_exp.nvidia.ops.qsa_indexer"
_MAGIC = 0x544F504B


class _Tape:
    file = None
    written = 0    # bytes in the tape so far
    graph = None   # the CUDAGraph being captured


def position() -> int:
    """Bytes in this process's tape so far (rp_spec.py notes them per step)."""
    return _Tape.written


def _open():
    if _Tape.file is None and os.path.exists(os.path.join(_DIR, "TOPK")):
        import torch

        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        out_dir = os.path.join(_DIR, "topk")
        os.makedirs(out_dir, exist_ok=True)
        # Unbuffered: the server ends by a signal.
        _Tape.file = open(os.path.join(out_dir, f"rank{rank}.bin"), "xb", buffering=0)
    return _Tape.file


def _write(f, data: bytes) -> None:
    view = memoryview(data)
    while view:
        view = view[f.write(view):]
    _Tape.written += len(data)


def _record(f, visible_blocks, block_indices) -> None:
    import torch

    rows, width = block_indices.shape
    if visible_blocks.shape != (rows,):
        raise RuntimeError(f"rp_topk: visible_blocks {tuple(visible_blocks.shape)}")
    if visible_blocks.dtype != torch.int32 or block_indices.dtype != torch.int32:
        raise RuntimeError("rp_topk: the selection is not int32")
    head = torch.tensor([_MAGIC, rows, width], dtype=torch.int32)
    flat = torch.cat([head, visible_blocks.detach().cpu(),
                      block_indices.detach().contiguous().cpu().view(-1)])
    _write(f, flat.numpy().astype("<i4", copy=False).tobytes())


def _install_graphs() -> None:
    import torch

    cls = torch.cuda.CUDAGraph
    capture_begin, capture_end, replay = cls.capture_begin, cls.capture_end, cls.replay

    def recording_begin(self, *args, **kwargs):
        self._rp_topk = []
        _Tape.graph = self
        return capture_begin(self, *args, **kwargs)

    def recording_end(self):
        _Tape.graph = None
        return capture_end(self)

    def recording_replay(self):
        out = replay(self)
        copies = getattr(self, "_rp_topk", None)
        if copies:
            f = _open()
            if f is not None:
                for visible_blocks, block_indices in copies:
                    _record(f, visible_blocks, block_indices)
        return out

    cls.capture_begin = recording_begin
    cls.capture_end = recording_end
    cls.replay = recording_replay


def _install(module) -> None:
    topk = module._topk

    def recording_topk(logits, visible_blocks, token_topk, compress_ratio, block_indices,
                       topk_workspace):
        import torch

        out = topk(logits, visible_blocks, token_topk, compress_ratio, block_indices,
                   topk_workspace)
        if torch.cuda.is_current_stream_capturing():
            if _Tape.graph is None:
                raise RuntimeError("rp_topk: a capture outside torch.cuda.CUDAGraph")
            _Tape.graph._rp_topk.append((visible_blocks.detach().clone(),
                                         block_indices.detach().clone()))
            return out
        f = _open()
        if f is not None:
            _record(f, visible_blocks, block_indices)
        return out

    module._topk = recording_topk
    _install_graphs()


class _AfterImportFinder(importlib.abc.MetaPathFinder):
    """Installs the recorder once the indexer module has executed."""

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
