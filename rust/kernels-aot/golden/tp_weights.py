# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Weight manifest of one tensor-parallel rank without a server (Phase 4,
building block 2).

The reference needs one GPU per rank, so TP4 does not run on a host with two
GPUs. Loading the weights needs no other rank, though: every rank reads its
own slices from the checkpoint. This script builds the reference model in one
process on one GPU as rank RANK of a group of WORLD ranks would, and writes
what the tape run writes after loading (parity/tape/sitecustomize.py,
`_dump_model`): every parameter and buffer with shape, strides, dtype and the
SHA-256 of its bytes.

How the rank is faked:
- the engine configuration is the route's (EngineArgs), with
  `tensor_parallel_size` WORLD and `decode_context_parallel_size` DCP;
- torch.distributed runs with one process, the model-parallel groups with
  one rank each (`initialize_model_parallel(1, 1)`, with the configuration's
  TP and DCP sizes set to 1 for that call, since it sizes the Engram group
  from them; the Engram TP group is then the TP group itself);
- the TP group is then told it has WORLD ranks and that this process is RANK,
  the DCP group likewise (DCP ranks: the pairs {0, 1}, {2, 3} of
  `initialize_model_parallel` for PCP 1);
- every collective of both groups raises, so a load that needed another rank
  fails instead of reducing over one;
- then the model loader of the worker: `get_model`, which builds the model,
  loads the checkpoint and runs `process_weights_after_loading`.

The method is checked against real runs: with WORLD 2 and DCP 1 the manifests
of ranks 0 and 1 must equal those of the tape runs p2-tape (NVFP4) and
p3-tape-int4 (INT4), which the reference wrote with two processes on two GPUs
(docs/rust-port/FINDINGS-PHASE4.md, section 2.2).

Writes OUT/weights/rank<RANK>.jsonl and OUT/modules/rank<RANK>.jsonl in the
tape's format.

Test-time only; the Rust runtime does not use Python.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch

COLLECTIVES = (
    "all_reduce", "_all_reduce_out_place", "all_gather", "_all_gather_out_place",
    "all_gatherv", "reduce_scatter", "reduce_scatterv", "reduce_scatterv_into_output",
    "_reduce_scatter_out_place", "gather", "broadcast", "broadcast_object",
    "broadcast_object_list", "broadcast_tensor_dict", "send", "recv", "send_object",
    "recv_object", "isend_object", "send_tensor_dict", "isend_tensor_dict",
    "recv_tensor_dict", "irecv_tensor_dict", "barrier", "cpu_all_reduce_",
)


def fake_group(group, ranks, rank, name):
    """Makes a one-process GroupCoordinator stand for `rank` of `ranks`."""
    group.ranks = list(ranks)
    group.world_size = len(ranks)
    group.rank = rank
    group.rank_in_group = group.ranks.index(rank)

    def refuse(method):
        def call(*args, **kwargs):
            raise RuntimeError(f"collective {name}.{method} while loading the weights")
        return call

    for method in COLLECTIVES:
        if hasattr(group, method):
            setattr(group, method, refuse(method))


def summary(t):
    """The tape's `_summ(t, False)` for a tensor."""
    d = {"T": list(t.shape), "s": list(t.stride()), "dt": str(t.dtype).replace("torch.", ""),
         "dev": t.device.type, "off": t.storage_offset()}
    if t.device.type == "cuda":
        d["a16"] = t.data_ptr() % 16 == 0
    small_int = not t.is_floating_point() and not t.is_complex() and t.numel() <= 64
    if small_int and t.device.type == "cpu":
        d["v"] = t.tolist()
    elif t.device.type == "cpu" and t.numel() <= 16:
        d["v"] = t.tolist()
    return d


def dump_model(model, rank, out):
    """The tape's `_dump_model`: the weight manifest and the module list."""
    def plain(v):
        if v is None or isinstance(v, (bool, int, float, str)):
            return True
        if isinstance(v, (torch.dtype, torch.device)):
            return True
        if isinstance(v, (tuple, list)) and len(v) <= 64:
            return all(plain(x) for x in v)
        return False

    def summ(v):
        if isinstance(v, torch.Tensor):
            return summary(v)
        if isinstance(v, (list, tuple)):
            return [summ(x) for x in v]
        if isinstance(v, (torch.dtype, torch.device)):
            return str(v)
        return v

    (out / "weights").mkdir(parents=True, exist_ok=True)
    with open(out / "weights" / f"rank{rank}.jsonl", "w") as f:
        seen = set()
        for kind, items in (("param", model.named_parameters(remove_duplicate=False)),
                            ("buffer", model.named_buffers(remove_duplicate=False))):
            for name, t in items:
                rec = {"kind": kind, "name": name, **summary(t)}
                key = (t.data_ptr(), t.dtype, tuple(t.shape), tuple(t.stride()))
                rec["alias"] = key in seen
                seen.add(key)
                flat = t.detach().contiguous().reshape(-1)
                if flat.dtype == torch.bool:
                    flat = flat.to(torch.uint8)
                rec["sha256"] = hashlib.sha256(flat.view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
                f.write(json.dumps(rec) + "\n")
    (out / "modules").mkdir(parents=True, exist_ok=True)
    with open(out / "modules" / f"rank{rank}.jsonl", "w") as f:
        for name, m in model.named_modules():
            attrs = {k: summ(v) for k, v in vars(m).items() if not k.startswith("_") and plain(v)}
            extra = {}
            for k in ("quant_method", "kernel", "impl", "attn_backend", "method"):
                v = getattr(m, k, None)
                if v is not None and not plain(v):
                    extra[k] = f"{type(v).__module__}.{type(v).__qualname__}"
            f.write(json.dumps({"name": name, "cls": f"{type(m).__module__}.{type(m).__qualname__}",
                                "attrs": attrs, "refs": extra}, default=repr) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--model", required=True)
    ap.add_argument("--quantization", required=True)
    ap.add_argument("--world", type=int, required=True)
    ap.add_argument("--dcp", type=int, default=1)
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--max-model-len", type=int, required=True)
    ap.add_argument("--max-batched-tokens", type=int, default=4096)
    ap.add_argument("--port", type=int, default=29517)
    args = ap.parse_args()
    if not 0 <= args.rank < args.world or args.world % args.dcp:
        ap.error("need 0 <= rank < world and dcp dividing world")
    args.out.mkdir(parents=True, exist_ok=True)

    from vllm.config import set_current_vllm_config
    from vllm.distributed import init_distributed_environment, initialize_model_parallel
    from vllm.distributed import parallel_state
    from vllm.engine.arg_utils import EngineArgs
    from vllm.model_executor.model_loader import get_model
    from vllm.v1.worker.workspace import init_workspace_manager

    # The parity reference's arguments that reach the model (the TP2 tape
    # run's "non-default args"; launcher.sh at v0.3.5-post8 for the rest).
    engine_args = EngineArgs(
        model=args.model,
        trust_remote_code=True,
        dtype="half",
        quantization=args.quantization,
        max_model_len=args.max_model_len,
        enforce_eager=True,
        tensor_parallel_size=args.world,
        decode_context_parallel_size=args.dcp,
        distributed_executor_backend="mp",
        kv_cache_dtype="fp8",
        enable_prefix_caching=False,
        max_num_batched_tokens=args.max_batched_tokens,
        max_num_seqs=1,
        enable_chunked_prefill=True,
        engram_config={"disk_offload": True},
        kernel_config={"enable_jit_warmup": False},
        additional_config={"gdn_prefill_backend": "flashqla_legacy"},
    )
    vllm_config = engine_args.create_engine_config()
    vllm_config.parallel_config.rank = args.rank

    torch.cuda.set_device(0)
    device = torch.device("cuda", 0)
    with set_current_vllm_config(vllm_config):
        init_distributed_environment(
            world_size=1, rank=0, local_rank=0,
            distributed_init_method=f"tcp://127.0.0.1:{args.port}", backend="nccl",
        )
        # The groups are built for one process: initialize_model_parallel
        # reads the Engram group size (the TP size) from the configuration.
        parallel = vllm_config.parallel_config
        tp, dcp = parallel.tensor_parallel_size, parallel.decode_context_parallel_size
        parallel.tensor_parallel_size = parallel.decode_context_parallel_size = 1
        initialize_model_parallel(1, 1)
        parallel.tensor_parallel_size, parallel.decode_context_parallel_size = tp, dcp
        # The Engram TP group is the TP group itself (Engram size == TP size).
        assert parallel_state._ETP is parallel_state._TP
        fake_group(parallel_state.get_tp_group(), range(args.world), args.rank, "tp")
        first = args.rank - args.rank % args.dcp
        fake_group(parallel_state.get_dcp_group(), range(first, first + args.dcp), args.rank, "dcp")
        init_workspace_manager(device)
        dcp_world, dcp_rank = parallel_state.get_dcp_world_size_and_rank()
        print(f"rank {args.rank}/{args.world} dcp {args.dcp}: tp rank "
              f"{parallel_state.get_tensor_model_parallel_rank()}/"
              f"{parallel_state.get_tensor_model_parallel_world_size()}, "
              f"dcp rank {dcp_rank}/{dcp_world}", flush=True)
        model = get_model(vllm_config=vllm_config)
        torch.cuda.synchronize()
        dump_model(model, args.rank, args.out)
    used = torch.cuda.max_memory_allocated() / 2**30
    print(f"rank {args.rank}: manifest written, peak {used:.1f} GiB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
