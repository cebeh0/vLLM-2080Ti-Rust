# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Golden data of the NVFP4 routed experts and the shared expert of one TP4
rank (Phase 4, building block 7).

No host here runs four reference workers, so this script builds the
reference model from the NVFP4 checkpoint in one process on one GPU as rank
RANK of WORLD ranks with DCP would (the faked groups of tp_weights.py), and
runs the MLP of decoder layer LAYER on fixed inputs:
- `RoutedExperts.forward_modular` of `mlp.experts.routed_experts` (the
  Humming NVFP4 MoE: process_input, w13 GEMM, w2 GEMM with the router
  weights) for fixed routings, twice, so a second run shows whether the
  reference reproduces itself;
- `mlp.shared_expert` (FP16 linear layers over cuBLAS, `reduce_results`
  off, so no collective).

Humming builds its dispatch tables when the experts are created, from the
GPU it runs on (`humming.tune`: SM count and L2 size). With the hooks of
run.sh the trace directory gets the Humming kernel events and an op tape of
every forward call, from which kernels-aot/humming/collect.py and
moe_tables.py make the recipe and the tables. They hold for the GPU of the
run, not for the T10 of the 4 x T10 routes.

Writes to OUT:
  golden.safetensors  per case <m>: x.<m> (fp16 [m, H]), ids.<m> (int32
                      [m, top_k]), weights.<m> (fp32 [m, top_k]), out.<m>
                      (routed experts, fp16 [m, H], first run), shared.<m>
                      (shared expert, fp16 [m, H])
  golden.json         the shapes and per case whether the second run equals
                      the first

Test-time only; the Rust runtime does not use Python.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tp_weights import fake_group  # noqa: E402

CASES = (1, 2, 3, 8, 16, 37, 64, 128, 256, 512, 1024, 2048, 4096)


def routing(gen, m, experts, top_k):
    """Softmax top-k with renormalization (norm_topk_prob of Qwen4)."""
    logits = torch.randn(m, experts, generator=gen)
    probs = torch.softmax(logits, dim=-1)
    weights, ids = torch.topk(probs, top_k, dim=-1)
    weights = weights / weights.sum(dim=-1, keepdim=True)
    return ids.to(torch.int32), weights.float()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--model", required=True)
    ap.add_argument("--quantization", default="modelopt_mixed")
    ap.add_argument("--world", type=int, default=4)
    ap.add_argument("--dcp", type=int, default=2)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--max-model-len", type=int, default=1048576)
    ap.add_argument("--max-batched-tokens", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--port", type=int, default=29517)
    args = ap.parse_args()
    if not 0 <= args.rank < args.world or args.world % args.dcp:
        ap.error("need 0 <= rank < world and dcp dividing world")
    args.out.mkdir(parents=True, exist_ok=True)

    from safetensors.torch import save_file
    from vllm.config import set_current_vllm_config
    from vllm.distributed import init_distributed_environment, initialize_model_parallel
    from vllm.distributed import parallel_state
    from vllm.engine.arg_utils import EngineArgs
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.model_loader import get_model
    from vllm.v1.worker.workspace import init_workspace_manager

    tape = sys.modules.get("rp_tape")

    # The parity reference's arguments (tp_weights.py).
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
        parallel = vllm_config.parallel_config
        tp, dcp = parallel.tensor_parallel_size, parallel.decode_context_parallel_size
        parallel.tensor_parallel_size = parallel.decode_context_parallel_size = 1
        initialize_model_parallel(1, 1)
        parallel.tensor_parallel_size, parallel.decode_context_parallel_size = tp, dcp
        assert parallel_state._ETP is parallel_state._TP
        fake_group(parallel_state.get_tp_group(), range(args.world), args.rank, "tp")
        first = args.rank - args.rank % args.dcp
        fake_group(parallel_state.get_dcp_group(), range(first, first + args.dcp), args.rank, "dcp")
        init_workspace_manager(device)
        model = get_model(vllm_config=vllm_config)
        torch.cuda.synchronize()

        prefix = f"language_model.model.layers.{args.layer}.mlp"
        mlp = model.get_submodule(prefix)
        routed = mlp.experts.routed_experts
        shared = mlp.shared_expert
        method = routed.quant_method
        E = routed.w13_weight.shape[0]
        H = vllm_config.model_config.hf_text_config.hidden_size
        K = vllm_config.model_config.hf_text_config.num_experts_per_tok
        meta = {
            "model": args.model, "world": args.world, "dcp": args.dcp, "rank": args.rank,
            "layer": args.layer, "prefix": prefix, "experts": E, "hidden": H, "top_k": K,
            "seed": args.seed, "max_batched_tokens": args.max_batched_tokens,
            "quant_method": type(method).__name__,
            "experts_cls": str(getattr(method, "experts_cls", None)),
            "parameters": {n: [list(p.shape), str(p.dtype)] for n, p in routed.named_parameters()},
            "shared_parameters": {n: [list(p.shape), str(p.dtype)] for n, p in shared.named_parameters()},
            "sm_count": torch.cuda.get_device_properties(device).multi_processor_count,
            "cases": {},
        }
        print(f"{prefix}: {meta['quant_method']} {meta['experts_cls']} E={E} H={H} top_k={K}", flush=True)

        gen = torch.Generator().manual_seed(args.seed)
        tensors = {}
        for m in CASES:
            x = (torch.randn(m, H, generator=gen) * 0.5).to(torch.float16)
            ids, weights = routing(gen, m, E, K)
            outs = []
            for run in range(2):
                xd, idsd, wd = x.to(device), ids.to(device), weights.to(device)
                recorder = None
                if tape is not None and run == 0:
                    recorder = tape._Recorder(f"nvfp4-moe-{m}", 0, 1, False, False, {})
                    tape._State.active = recorder
                with set_forward_context(None, vllm_config, num_tokens=m):
                    if recorder is not None:
                        with tape._make_mode()():
                            out = routed.forward_modular(
                                x=xd, topk_weights=wd, topk_ids=idsd,
                                shared_experts=None, shared_experts_input=None)
                    else:
                        out = routed.forward_modular(
                            x=xd, topk_weights=wd, topk_ids=idsd,
                            shared_experts=None, shared_experts_input=None)
                torch.cuda.synchronize()
                if recorder is not None:
                    tape._State.active = None
                    recorder.close()
                if not isinstance(out, torch.Tensor):
                    raise SystemExit(f"forward_modular returned {type(out).__name__}")
                outs.append(out.detach().cpu())
            with torch.no_grad():
                shared_out = shared(x.to(device)).detach().cpu()
            diff = (outs[0].float() - outs[1].float()).abs().max().item()
            meta["cases"][str(m)] = {
                "max_abs": outs[0].float().abs().max().item(),
                "max_abs_diff_run2": diff,
                "bitwise_equal": bool(torch.equal(outs[0], outs[1])),
            }
            print(f"m={m} max|out|={meta['cases'][str(m)]['max_abs']:.4g} run2 diff={diff:.4g}", flush=True)
            tensors[f"x.{m}"] = x
            tensors[f"ids.{m}"] = ids
            tensors[f"weights.{m}"] = weights
            tensors[f"out.{m}"] = outs[0]
            tensors[f"shared.{m}"] = shared_out
        save_file({k: v.contiguous() for k, v in tensors.items()}, str(args.out / "golden.safetensors"))
        (args.out / "golden.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(f"done: {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("VLLM_SM75_PREFER_HUMMING", "1")
    sys.exit(main())
