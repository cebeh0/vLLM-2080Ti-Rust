# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Sampler probe of the reference (parity, Phase 3, building block 8).
#
# Loaded as `sitecustomize` through PYTHONPATH in every Python process of the
# reference container, like tape/sitecustomize.py (the trace copy of the fork
# puts $RUSTPORT_TRACE_DIR/site on PYTHONPATH). Once
# vllm.v1.worker.gpu.sample.sampler has executed, it wraps Sampler.__call__
# and Sampler._sample_random. The worker of TP rank 0 appends one JSON line per
# sampler call to $RUSTPORT_TRACE_DIR/sampler-rank0.jsonl:
#
#   pos       positions of the sampled rows (input_batch.positions at the
#             logits indices)
#   sampled   the sampled token of each row
#   fused     whether the FlashInfer sampler drew them (use_fused_sampler)
#   dtype     dtype of the logits the tokens were drawn from
#   sha256    sha256 of those logits' bytes (row-major): what _sample_random
#             returns, i.e. the processed logits, on the Gumbel path after
#             top-k/top-p
#
# The calls include the dummy runs of the start-up and the discarded samples
# of earlier prompt chunks. The file is opened per line, so it can be renamed
# while the server is idle to split runs.
#
# Reading the logits back costs a device sync and a 1 MB copy per step; it
# does not change what the sampler computes. Test-time only; the Rust runtime
# does not use Python.
import hashlib
import importlib.abc
import importlib.machinery
import json
import os
import sys

_DIR = os.environ.get("RUSTPORT_TRACE_DIR")


def _install_sampler(module) -> None:
    import torch

    cls = module.Sampler
    call = cls.__call__
    sample_random = cls._sample_random

    def wrapped_sample_random(self, *args, **kwargs):
        sampled, processed = sample_random(self, *args, **kwargs)
        fused = args[7] if len(args) > 7 else kwargs["use_fused_sampler"]
        self._rustport_last = (bool(fused), processed)
        return sampled, processed

    def wrapped_call(self, logits, input_batch):
        self._rustport_last = None
        out = call(self, logits, input_batch)
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        if rank != 0 or self._rustport_last is None:
            return out
        fused, processed = self._rustport_last
        pos = input_batch.positions[input_batch.logits_indices]
        data = processed.contiguous().view(torch.uint8).cpu().numpy().tobytes()
        rec = {
            "pos": pos.tolist(),
            "sampled": out.sampled_token_ids.view(-1).tolist(),
            "fused": fused,
            "dtype": str(processed.dtype).removeprefix("torch."),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
        with open(os.path.join(_DIR, "sampler-rank0.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        return out

    cls._sample_random = wrapped_sample_random
    cls.__call__ = wrapped_call


_AFTER_IMPORT = {
    "vllm.v1.worker.gpu.sample.sampler": _install_sampler,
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
