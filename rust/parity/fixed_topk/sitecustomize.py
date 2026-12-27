# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Diagnostic hook, not a parity reference: fixes the block selection of the
Qwen4 QSA indexer.

docs/rust-port/FINDINGS-PHASE2.md, section 1: above the indexer budget
(2048 tokens, 512 compressed blocks), qsa_indexer._topk calls
torch.ops._C.persistent_topk. On SM75 that op returns the selected blocks in a
different order on every call and, on ties, a different set. This hook
replaces _topk with fixed_topk:

- the 512 highest scores among the visible blocks of each row;
- ties go to the lower block index (every key is unique, so the set is fixed
  whatever torch.topk does internally);
- output in ascending block order.

Rows with at most 512 visible blocks select all of them in ascending order,
as persistent_topk does (check.py), so those rows keep the exact input of the
unmodified reference. Two passes with this hook show whether the reference is
deterministic above the budget once the selection is fixed.

run_reference.sh loads it with RUSTPORT_SITE_HOOK=<this file>. Every process
that calls the hook writes calls and rows to
$RUSTPORT_TRACE_DIR/fixed_topk-<pid>.json, as proof that it ran.
"""
import importlib.abc
import importlib.machinery
import json
import os
import sys

_DIR = os.environ.get("RUSTPORT_TRACE_DIR")
_MODULE = "vllm.models.qwen4_exp.nvidia.ops.qsa_indexer"
# Upper bound on the int64 keys built at once (32 MiB).
_CHUNK_ELEMENTS = 1 << 22


def fixed_topk(logits, visible_blocks, block_indices, block_topk):
    """Writes the selection of each row of `logits` to `block_indices`.

    logits: fp32 [rows, width]; columns at or past visible_blocks[row] are not
    scores (uninitialized workspace) and are never selected.
    visible_blocks: int32 [rows]. block_indices: int32 [rows, block_topk];
    entries past min(visible, block_topk) are -1.
    """
    import torch

    rows, width = logits.shape
    k = min(block_topk, width)
    device = logits.device
    columns = torch.arange(width, device=device, dtype=torch.int64)
    # Lower 32 bits of the key: the lower block index wins a tie.
    low = (1 << 32) - 1 - columns
    visible = visible_blocks.to(torch.int64).clamp(max=width)
    floor = torch.iinfo(torch.int64).min
    block_indices.fill_(-1)
    step = max(1, _CHUNK_ELEMENTS // max(width, 1))
    for r0 in range(0, rows, step):
        r1 = min(rows, r0 + step)
        # + 0.0 turns -0.0 into +0.0: both are the same score.
        scores = logits[r0:r1].float() + 0.0
        bits = scores.contiguous().view(torch.int32).to(torch.int64)
        # Order-preserving map of IEEE fp32 onto signed integers.
        key = torch.where(bits >= 0, bits, bits ^ 0x7FFFFFFF)
        key = key * (1 << 32) + low
        key = key.masked_fill(columns[None, :] >= visible[r0:r1, None], floor)
        values, index = torch.topk(key, k, dim=1)
        index = index.masked_fill(values == floor, width)
        index = torch.sort(index, dim=1).values
        index = index.masked_fill(index >= width, -1)
        block_indices[r0:r1, :k] = index.to(torch.int32)


class _Stats:
    calls = 0
    rows = 0
    selecting_rows = 0


def _record(visible_blocks, block_topk):
    _Stats.calls += 1
    _Stats.rows += int(visible_blocks.numel())
    _Stats.selecting_rows += int((visible_blocks > block_topk).sum().item())
    if _Stats.calls & (_Stats.calls - 1) == 0 or _Stats.calls % 4096 == 0:
        path = os.path.join(_DIR, f"fixed_topk-{os.getpid()}.json")
        with open(path, "w") as f:
            json.dump({"calls": _Stats.calls, "rows": _Stats.rows,
                       "selecting_rows": _Stats.selecting_rows}, f)


def _install(module):
    def _topk(logits, visible_blocks, token_topk, compress_ratio, block_indices,
              topk_workspace):
        block_topk = token_topk // compress_ratio
        fixed_topk(logits, visible_blocks, block_indices, block_topk)
        _record(visible_blocks, block_topk)

    module._topk = _topk


class _AfterImportFinder(importlib.abc.MetaPathFinder):
    """Runs _install once the QSA indexer ops module has executed."""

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
