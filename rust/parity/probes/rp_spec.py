# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Tape of speculative decoding in a reference run (Phase 6, building block 1):
# which drafts each step verified, how many it accepted and what it proposed.
#
# In every worker process the module wraps GPUModelRunner.sample and
# sample_tokens of vllm.v1.worker.gpu.model_runner. Once
# $RUSTPORT_TRACE_DIR/SPEC exists (the client creates it after the server's
# warmup) every step that samples appends one JSON line to
# $RUSTPORT_TRACE_DIR/spec/rank<r>.jsonl:
#
#   step       number of the line, from 0
#   reqs       request ids in batch order; the lists below follow it
#   computed   tokens each request had computed before the step (the
#              scheduler's count, an upper bound with asynchronous scheduling)
#   tokens     tokens scheduled for each, drafts included
#   drafts     how many of them are drafts
#   input      the input token ids of each request that verifies drafts: its
#              last token, then the drafts (null for the others)
#   sampled    the token ids each request got: accepted drafts, then the
#              corrected or the bonus token
#   rejected   drafts each request lost
#   proposed   the drafts proposed for its next step
#   graphs     CUDA graph replays since the step before: [up to sampling,
#              after it]. [0, 0] is an eager step; a full graph counts 1, a
#              breakable one its segments
#   topk       [start, end] of the step's block selections in
#              topk/rank<r>.bin, in bytes, if rp_topk.py runs as well
#
# Reading the tensors back waits for the device and changes nothing else. An
# error raises: a tape with a gap is no reference. Test-time only; the Rust
# runtime does not use Python.
import importlib.abc
import importlib.machinery
import json
import os
import sys

_DIR = os.environ.get("RUSTPORT_TRACE_DIR")
_MODULE = "vllm.v1.worker.gpu.model_runner"


class _Tape:
    file = None
    step = 0
    replays = 0
    replays_seen = 0
    topk_seen = 0


def _open():
    if _Tape.file is None and os.path.exists(os.path.join(_DIR, "SPEC")):
        import torch

        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        out_dir = os.path.join(_DIR, "spec")
        os.makedirs(out_dir, exist_ok=True)
        # Line buffered: the server ends by a signal.
        _Tape.file = open(os.path.join(out_dir, f"rank{rank}.jsonl"), "x", buffering=1,
                          encoding="utf-8")
        _Tape.replays_seen = _Tape.replays
        _Tape.topk_seen = _topk_position() or 0
    return _Tape.file


def _topk_position():
    probe = sys.modules.get("rp_topk")
    return None if probe is None else probe.position()


def _count_replays() -> None:
    import torch

    cls = torch.cuda.CUDAGraph
    replay = cls.replay

    def counting_replay(self):
        _Tape.replays += 1
        return replay(self)

    cls.replay = counting_replay


def _install(module) -> None:
    runner = module.GPUModelRunner
    execute_model = runner.execute_model
    sample = runner.sample
    sample_tokens = runner.sample_tokens
    _count_replays()

    def recording_execute_model(self, *args, **kwargs):
        # Opened before the forward, so that the first step counts whole.
        _open()
        return execute_model(self, *args, **kwargs)

    def recording_sample(self, hidden_states, input_batch, grammar_output):
        out = sample(self, hidden_states, input_batch, grammar_output)
        if _Tape.file is None:
            return out
        sampler_output, num_sampled, num_rejected = out
        n = input_batch.num_reqs
        starts = input_batch.query_start_loc_np[:n + 1].tolist()
        per_req = input_batch.num_draft_tokens_per_req
        drafts = [0] * n if per_req is None else per_req[:n].tolist()
        ids = input_batch.input_ids[:starts[-1]].tolist() if any(drafts) else []
        counts = num_sampled[:n].tolist()
        self._rp_spec = (input_batch.idx_mapping[:n], {
            "reqs": list(input_batch.req_ids),
            "computed": input_batch.num_computed_tokens_np[:n].tolist(),
            "tokens": input_batch.num_scheduled_tokens[:n].tolist(),
            "drafts": drafts,
            "input": [ids[a:b] if d else None for a, b, d in zip(starts, starts[1:], drafts)],
            "sampled": [row[:k] for row, k in
                        zip(sampler_output.sampled_token_ids[:n].tolist(), counts)],
            "rejected": num_rejected[:n].tolist(),
        }, _Tape.replays)
        return out

    def recording_sample_tokens(self, *args, **kwargs):
        out = sample_tokens(self, *args, **kwargs)
        pending = self.__dict__.pop("_rp_spec", None)
        if pending is None:
            return out
        idx_mapping, record, at_sampling = pending
        record["proposed"] = self.req_states.draft_tokens[idx_mapping].tolist()
        record["graphs"] = [at_sampling - _Tape.replays_seen, _Tape.replays - at_sampling]
        _Tape.replays_seen = _Tape.replays
        end = _topk_position()
        if end is not None:
            record["topk"] = [_Tape.topk_seen, end]
            _Tape.topk_seen = end
        line = json.dumps({"step": _Tape.step, **record}, separators=(",", ":"))
        _Tape.file.write(line + "\n")
        _Tape.step += 1
        return out

    runner.execute_model = recording_execute_model
    runner.sample = recording_sample
    runner.sample_tokens = recording_sample_tokens


class _AfterImportFinder(importlib.abc.MetaPathFinder):
    """Installs the recorder once the runner module has executed."""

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
