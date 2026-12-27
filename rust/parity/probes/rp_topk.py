# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Records every block selection of the Qwen4 QSA indexer (Phase 5, building
# block 6), for the replay of deviation A6 over a whole engine run; since
# Phase 6 also inside CUDA graphs. With a tape of an earlier run in
# $RUSTPORT_TRACE_DIR/replay/ it hands the reference that run's selections
# instead (Phase 6, building block 1): the way to tell the scatter of the
# selection from any other.
#
# Above the indexer budget the reference selects blocks nondeterministically
# (torch.ops._C.persistent_topk on SM75, docs/rust-port/FINDINGS-PHASE2.md). The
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
#
# Replay: replay/rank<r>.bin is read in the order it was written. A call
# outside a graph gets its record over the selection it just made. A graph
# captured in such a process holds, behind each selection, copies from pinned
# host memory of a record and of a flag, and takes the record where the flag is
# set; the wrapper of replay() fills them. A call whose visible blocks are not
# the record's raises: from there on the run is not the recorded one. Nothing
# is written.
# Test-time only; the Rust runtime does not use Python.
import ctypes
import importlib.abc
import importlib.machinery
import os
import sys

_DIR = os.environ.get("RUSTPORT_TRACE_DIR")
_MODULE = "vllm.models.qwen4_exp.nvidia.ops.qsa_indexer"
_MAGIC = 0x544F504B
_REPLAY = _DIR is not None and os.path.isdir(os.path.join(_DIR, "replay"))
_PINNED_BYTES = 64 << 20


class _Tape:
    file = None
    written = 0    # bytes in the tape so far; in a replay, bytes read
    graph = None   # the CUDAGraph being captured
    source = None  # in a replay, the tape being read
    pinned = None  # in a replay, host memory the graphs copy from: flag, records
    used = 0       # int32 of it in use


def position() -> int:
    """Bytes in this process's tape so far (rp_spec.py notes them per step)."""
    return _Tape.written


def _rank() -> int:
    import torch

    return torch.distributed.get_rank() if torch.distributed.is_initialized() else 0


def _source():
    if _Tape.source is None and os.path.exists(os.path.join(_DIR, "TOPK")):
        _Tape.source = open(os.path.join(_DIR, "replay", f"rank{_rank()}.bin"), "rb")
    return _Tape.source


def _read(f, rows: int, width: int):
    """The next record: visible blocks and selection, as int32 arrays."""
    import numpy as np

    size = 4 * (3 + rows + rows * width)
    data = f.read(size)
    if len(data) != size:
        raise RuntimeError(f"rp_topk: the recorded run ends at byte {_Tape.written}")
    flat = np.frombuffer(data, dtype="<i4")
    if flat[:3].tolist() != [_MAGIC, rows, width]:
        raise RuntimeError(f"rp_topk: at byte {_Tape.written} the recorded run has "
                           f"{flat[1:3].tolist()}, this one {[rows, width]}")
    _Tape.written += size
    return flat[3:3 + rows], flat[3 + rows:].reshape(rows, width)


def _same_visible(visible_blocks, recorded) -> None:
    if visible_blocks.cpu().numpy().tolist() != recorded.tolist():
        raise RuntimeError(f"rp_topk: up to byte {_Tape.written} the visible blocks are not "
                           "the recorded run's")


def _open():
    if _Tape.file is None and os.path.exists(os.path.join(_DIR, "TOPK")):
        rank = _rank()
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


def _host_copy(dst, offset: int) -> None:
    """Copies pinned host memory (offset in int32) to `dst` on the current
    stream. Not Tensor.copy_: that would note a CUDA event for the host
    allocator, and an event recorded in a capture cannot be asked later."""
    import torch

    code = _cudart().cudaMemcpyAsync(
        ctypes.c_void_p(dst.data_ptr()), ctypes.c_void_p(_Tape.pinned.data_ptr() + 4 * offset),
        ctypes.c_size_t(4 * dst.numel()), ctypes.c_int(1),
        ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
    if code != 0:
        raise RuntimeError(f"rp_topk: cudaMemcpyAsync returned {code}")


def _cudart():
    import torch

    return ctypes.CDLL(f"libcudart.so.{torch.version.cuda.split('.')[0]}")


def _captured_replay(block_indices) -> int:
    """Adds the override of one selection to the graph being captured; returns
    the place of its record in the pinned memory."""
    import torch

    rows, width = block_indices.shape
    offset = _Tape.used
    if 4 * (offset + rows * width) > _PINNED_BYTES:
        raise RuntimeError("rp_topk: no pinned memory left for the graphs' records")
    _Tape.used += rows * width
    flag = torch.empty((1,), dtype=torch.int32, device=block_indices.device)
    record = torch.empty((rows, width), dtype=torch.int32, device=block_indices.device)
    _host_copy(flag, 0)
    _host_copy(record, offset)
    block_indices.copy_(torch.where(flag != 0, record, block_indices))
    return offset


def _install_graphs() -> None:
    import torch

    cls = torch.cuda.CUDAGraph
    capture_begin, capture_end, replay = cls.capture_begin, cls.capture_end, cls.replay

    def recording_begin(self, *args, **kwargs):
        self._rp_topk = []
        _Tape.graph = self
        if _REPLAY and _Tape.pinned is None:
            _Tape.pinned = torch.zeros(_PINNED_BYTES // 4, dtype=torch.int32, pin_memory=True)
            _Tape.used = 1
        return capture_begin(self, *args, **kwargs)

    def recording_end(self):
        _Tape.graph = None
        return capture_end(self)

    def recording_replay(self):
        copies = getattr(self, "_rp_topk", None)
        if copies and _REPLAY and (f := _source()) is not None:
            # The graph's last run is over: the check below waited for it.
            records = _Tape.pinned.numpy()
            records[0] = 1
            seen = []
            for visible_blocks, block_indices, offset in copies:
                visible, indices = _read(f, *block_indices.shape)
                records[offset:offset + indices.size] = indices.reshape(-1)
                seen.append(visible)
            out = replay(self)
            for (visible_blocks, _, _), visible in zip(copies, seen):
                _same_visible(visible_blocks, visible)
            return out
        out = replay(self)
        if copies and not _REPLAY:
            f = _open()
            if f is not None:
                for visible_blocks, block_indices, _ in copies:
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
            offset = _captured_replay(block_indices) if _REPLAY else None
            _Tape.graph._rp_topk.append((visible_blocks.detach().clone(),
                                         block_indices.detach().clone(), offset))
            return out
        if _REPLAY:
            f = _source()
            if f is not None:
                visible, indices = _read(f, *block_indices.shape)
                _same_visible(visible_blocks, visible)
                block_indices.copy_(torch.from_numpy(indices.copy()))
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
