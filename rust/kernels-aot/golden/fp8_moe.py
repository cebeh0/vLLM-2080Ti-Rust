# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Golden data of the FP8 routed experts (Phase 3, building block 11).

There is no FP8 checkpoint on the test host, so this script runs the
reference's own FP8 MoE path on synthetic weights in one process on one GPU:
- `FusedMoEFactory` with `Fp8Config` as it reads the FP8 checkpoint's
  `quantization_config` (`quant_method: fp8`, `weight_block_size: [128, 128]`,
  dynamic activations), so `Fp8MoEMethod` selects the backend
  (`select_fp8_moe_backend`);
- the parameters filled as the FusedMoE weight loader fills them at TP1;
- `process_weights_after_loading` (`convert_to_fp8_moe_kernel_format`);
- `RoutedExperts.forward_modular` on fixed inputs and routings.

The experts have the shapes of one rank: `--intermediate` is
`intermediate_size_per_partition`. The FP8 checkpoint has routes only for
4 x T10 (profiles/4xT10/qwen4-35b-a3b/fp8: TP4 with DCP2, which leaves the
MoE alone), so the default is one TP4 rank of Qwen4-35B-A3B (512 / 4 = 128),
with the routes' MAX_BATCHED_TOKENS of 4096.

Writes to OUT:
  golden.safetensors  per case <m>: x.<m> (fp16 [m, H]), ids.<m> (int32
                      [m, top_k]), weights.<m> (fp32 [m, top_k]), out.<m>
                      (fp16 [m, H], first run); the parameters as loaded
                      (w13 uint8 [E, 2I, H], w13_scale fp32 [E, 2I/128,
                      H/128], w2 uint8 [E, H, I], w2_scale fp32 [E, H/128,
                      I/128]) and as converted (w13_weight, w2_weight int32,
                      w13_weight_scale, w2_weight_scale fp16)
  golden.json         backend, configs, and per case the largest difference
                      of a second run against the first (the reference
                      itself, see FINDINGS-PHASE3.md building block 10)
With RUSTPORT_TRACE_DIR and the hooks of run.sh, the trace directory also
gets the Humming kernel events (kernels-aot/capture/sitecustomize.py) and an
op tape of the forward calls (parity/tape/sitecustomize.py) for
kernels-aot/humming/collect.py and moe_tables.py.

Test-time only; the Rust runtime does not use Python.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import torch

BLOCK = 128
CASES = (1, 2, 3, 8, 16, 37, 64, 128, 256, 512, 1024, 2048, 4096)


def synthetic_fp8(gen, experts, rows, cols):
    """float8_e4m3fn codes with float32 block scales the way a block-FP8
    checkpoint is made: weights of a per-block spread between 0.002 and
    0.05 (so some scales are below the smallest normal float16), each block
    scaled to its absolute maximum over 448."""
    std = torch.empty(experts, rows // BLOCK, 1, cols // BLOCK, 1).uniform_(0.002, 0.05, generator=gen)
    w = torch.randn(experts, rows // BLOCK, BLOCK, cols // BLOCK, BLOCK, generator=gen) * std
    amax = w.abs().amax(dim=(2, 4), keepdim=True).clamp_min(1e-12)
    scale = amax / 448.0
    q = (w / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    q = q.reshape(experts, rows, cols)
    return q, scale.reshape(experts, rows // BLOCK, cols // BLOCK).float()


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
    ap.add_argument("--experts", type=int, default=256)
    ap.add_argument("--hidden", type=int, default=2048)
    ap.add_argument("--intermediate", type=int, default=128)
    ap.add_argument("--max-batched-tokens", type=int, default=4096)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--port", type=int, default=29517)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    E, H, I, K = args.experts, args.hidden, args.intermediate, args.top_k

    from safetensors.torch import save_file
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import init_distributed_environment, initialize_model_parallel
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers.fused_moe.layer import FusedMoEFactory
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config
    from vllm.v1.worker.workspace import init_workspace_manager

    tape = sys.modules.get("rp_tape")

    torch.cuda.set_device(0)
    device = torch.device("cuda", 0)
    vllm_config = VllmConfig()
    vllm_config.scheduler_config.max_num_batched_tokens = args.max_batched_tokens
    with set_current_vllm_config(vllm_config):
        init_distributed_environment(
            world_size=1, rank=0, local_rank=0,
            distributed_init_method=f"tcp://127.0.0.1:{args.port}", backend="nccl",
        )
        initialize_model_parallel(1, 1)
        # GPUModelRunner.__init__ does this; the modular kernel takes its
        # buffers from the workspace manager.
        init_workspace_manager(device)
        quant = Fp8Config.from_config({
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [BLOCK, BLOCK],
        })
        with torch.device(device):
            runner = FusedMoEFactory(
                num_experts=E, top_k=K, hidden_size=H, intermediate_size=I,
                params_dtype=torch.float16, renormalize=True, quant_config=quant,
                tp_size=1, dp_size=1, pcp_size=1,
                prefix="language_model.model.layers.0.mlp.experts",
            )
        experts = runner.routed_experts
        method = experts.quant_method
        backend = str(getattr(method, "fp8_backend", None))
        print(f"backend={backend} experts_cls={getattr(method, 'experts_cls', None)}", flush=True)

        gen = torch.Generator().manual_seed(args.seed)
        gate, gate_s = synthetic_fp8(gen, E, I, H)
        up, up_s = synthetic_fp8(gen, E, I, H)
        down, down_s = synthetic_fp8(gen, E, H, I)
        w13 = torch.cat([gate, up], dim=1)
        w13_s = torch.cat([gate_s, up_s], dim=1)
        loaded = {
            "w13": w13.view(torch.uint8).contiguous(),
            "w13_scale": w13_s.contiguous(),
            "w2": down.view(torch.uint8).contiguous(),
            "w2_scale": down_s.contiguous(),
        }
        # FusedMoE._load_w13 / _load_w2 at TP1: gate rows then up rows, the
        # block scales of the BLOCK strategy likewise.
        with torch.no_grad():
            experts.w13_weight.copy_(w13.to(device))
            experts.w13_weight_scale_inv.copy_(w13_s.to(device))
            experts.w2_weight.copy_(down.to(device))
            experts.w2_weight_scale_inv.copy_(down_s.to(device))
        method.process_weights_after_loading(experts)
        # convert_to_fp8_moe_kernel_format (HUMMING) leaves the runtime scale
        # under both names; Fp8MoEMethod._setup_kernel then puts it back
        # under w13_/w2_weight_scale_inv.
        converted = {}
        for name in ("w13_weight", "w2_weight"):
            converted[name] = getattr(experts, name).detach().contiguous().cpu()
        for prefix in ("w13", "w2"):
            scale = getattr(experts, f"{prefix}_weight_scale_inv")
            converted[f"{prefix}_weight_scale"] = scale.detach().contiguous().cpu()

        tensors = dict(loaded)
        tensors.update(converted)
        meta = {"experts": E, "hidden": H, "intermediate": I, "top_k": K, "seed": args.seed,
                "max_batched_tokens": args.max_batched_tokens,
                "backend": backend,
                "parameters": {n: [list(p.shape), str(p.dtype)] for n, p in experts.named_parameters()},
                "converted": {n: [list(t.shape), str(t.dtype)] for n, t in converted.items()},
                "cases": {}}
        for m in CASES:
            x = (torch.randn(m, H, generator=gen) * 0.5).to(torch.float16)
            ids, weights = routing(gen, m, E, K)
            outs = []
            for run in range(2):
                xd, idsd, wd = x.to(device), ids.to(device), weights.to(device)
                recorder = None
                if tape is not None and run == 0:
                    recorder = tape._Recorder(f"fp8-moe-{m}", 0, 1, False, False, {})
                    tape._State.active = recorder
                with set_forward_context(None, vllm_config, num_tokens=m):
                    if recorder is not None:
                        with tape._make_mode()():
                            out = experts.forward_modular(
                                x=xd, topk_weights=wd, topk_ids=idsd,
                                shared_experts=None, shared_experts_input=None)
                    else:
                        out = experts.forward_modular(
                            x=xd, topk_weights=wd, topk_ids=idsd,
                            shared_experts=None, shared_experts_input=None)
                torch.cuda.synchronize()
                if recorder is not None:
                    tape._State.active = None
                    recorder.close()
                if not isinstance(out, torch.Tensor):
                    raise SystemExit(f"forward_modular returned {type(out).__name__}")
                outs.append(out.detach().cpu())
            diff = (outs[0].float() - outs[1].float()).abs().max().item()
            ref = outs[0].float().abs().max().item()
            meta["cases"][str(m)] = {"max_abs_diff_run2": diff, "max_abs": ref,
                                     "bitwise_equal": bool(torch.equal(outs[0], outs[1]))}
            print(f"m={m} max|out|={ref:.4g} run2 diff={diff:.4g}", flush=True)
            tensors[f"x.{m}"] = x
            tensors[f"ids.{m}"] = ids
            tensors[f"weights.{m}"] = weights
            tensors[f"out.{m}"] = outs[0]
        save_file({k: v.contiguous() for k, v in tensors.items()}, str(args.out / "golden.safetensors"))
        (args.out / "golden.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(f"done: {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("VLLM_SM75_PREFER_HUMMING", "1")
    sys.exit(main())
