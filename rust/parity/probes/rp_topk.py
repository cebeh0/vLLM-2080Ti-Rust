# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Records every block selection of the Qwen4 QSA indexer (Phase 5, building
# block 6), for the replay of deviation A6 over a whole engine run.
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


def _install(module) -> None:
    topk = module._topk

    def recording_topk(logits, visible_blocks, token_topk, compress_ratio, block_indices,
                       topk_workspace):
        out = topk(logits, visible_blocks, token_topk, compress_ratio, block_indices,
                   topk_workspace)
        f = _open()
        if f is not None:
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
        return out

    module._topk = recording_topk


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
