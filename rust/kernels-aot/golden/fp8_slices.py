# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Golden data of the FP8 expert slices per tensor-parallel rank (Phase 4,
building block 2).

There is no FP8 checkpoint on the test host, so this script makes a
synthetic one: per-expert block-FP8 tensors in the checkpoint's names and
full shapes (`{prefix}{e}.{gate,up,down}_proj.weight`, float8_e4m3fn, and
`.weight_scale_inv`, float32 block scales; fp8_moe.synthetic_fp8). Then, for
each WORLD of --worlds and each rank r, in one process on one GPU:
- the TP group stands for rank r of WORLD (tp_weights.fake_group; every
  collective raises);
- `FusedMoEFactory` with `Fp8Config` as the FP8 checkpoint's
  `quantization_config` reads (as in fp8_moe.py), `tp_size` WORLD;
- `RoutedExperts.load_weights` on the checkpoint's tensors, as the model's
  `AutoWeightsLoader` calls it;
- the four parameters as loaded, before `process_weights_after_loading`
  (which fp8_moe.py and building block 11 of Phase 3 cover).

Writes to OUT:
  ckpt/model.safetensors  the synthetic checkpoint
  slices.safetensors      per WORLD w and rank r: w13.<w>.<r> (uint8
                          [E, 2I/w, H]), w13_scale.<w>.<r> (fp32
                          [E, 2I/(128 w), H/128]), w2.<w>.<r> (uint8
                          [E, H, I/w]), w2_scale.<w>.<r> (fp32
                          [E, H/128, I/(128 w)])
  slices.json             dimensions, prefix, seed, worlds

Test-time only; the Rust runtime does not use Python.
"""
import argparse
import json
from pathlib import Path

import torch

from fp8_moe import BLOCK, synthetic_fp8
from tp_weights import fake_group

PREFIX = "language_model.model.layers.0.mlp.experts"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--experts", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=2048)
    ap.add_argument("--intermediate", type=int, default=512)
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--worlds", type=int, nargs="+", default=[2, 4])
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--port", type=int, default=29527)
    args = ap.parse_args()
    E, H, I = args.experts, args.hidden, args.intermediate
    (args.out / "ckpt").mkdir(parents=True, exist_ok=True)

    from safetensors.torch import save_file
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import init_distributed_environment, initialize_model_parallel
    from vllm.distributed import parallel_state
    from vllm.model_executor.layers.fused_moe.layer import FusedMoEFactory
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config
    from vllm.v1.worker.workspace import init_workspace_manager

    gen = torch.Generator().manual_seed(args.seed)
    ckpt = {}
    for e in range(E):
        gate, gate_s = synthetic_fp8(gen, 1, I, H)
        up, up_s = synthetic_fp8(gen, 1, I, H)
        down, down_s = synthetic_fp8(gen, 1, H, I)
        for proj, w, s in (("gate_proj", gate, gate_s), ("up_proj", up, up_s), ("down_proj", down, down_s)):
            ckpt[f"{PREFIX}.{e}.{proj}.weight"] = w[0].contiguous()
            ckpt[f"{PREFIX}.{e}.{proj}.weight_scale_inv"] = s[0].contiguous()
    save_file(ckpt, str(args.out / "ckpt" / "model.safetensors"))

    torch.cuda.set_device(0)
    device = torch.device("cuda", 0)
    vllm_config = VllmConfig()
    slices = {}
    with set_current_vllm_config(vllm_config):
        init_distributed_environment(
            world_size=1, rank=0, local_rank=0,
            distributed_init_method=f"tcp://127.0.0.1:{args.port}", backend="nccl",
        )
        initialize_model_parallel(1, 1)
        init_workspace_manager(device)
        tp_group = parallel_state.get_tp_group()
        for world in args.worlds:
            for rank in range(world):
                fake_group(tp_group, range(world), rank, "tp")
                vllm_config.parallel_config.tensor_parallel_size = world
                quant = Fp8Config.from_config({
                    "quant_method": "fp8",
                    "activation_scheme": "dynamic",
                    "weight_block_size": [BLOCK, BLOCK],
                })
                with torch.device(device):
                    runner = FusedMoEFactory(
                        num_experts=E, top_k=args.top_k, hidden_size=H, intermediate_size=I,
                        params_dtype=torch.float16, renormalize=True, quant_config=quant,
                        tp_size=world, dp_size=1, pcp_size=1, prefix=PREFIX,
                    )
                experts = runner.routed_experts
                mc = experts.moe_config
                assert (mc.tp_size, mc.tp_rank) == (world, rank), (mc.tp_size, mc.tp_rank)
                assert experts.layer_name == PREFIX, experts.layer_name
                with torch.no_grad():
                    loaded = list(experts.load_weights(
                        (name.removeprefix(PREFIX + "."), t) for name, t in ckpt.items()))
                torch.cuda.synchronize()
                if len(loaded) != len(ckpt):
                    raise SystemExit(f"world {world} rank {rank}: {len(loaded)} of {len(ckpt)} loaded")
                for key, param in (("w13", "w13_weight"), ("w13_scale", "w13_weight_scale_inv"),
                                   ("w2", "w2_weight"), ("w2_scale", "w2_weight_scale_inv")):
                    t = getattr(experts, param).detach().contiguous().cpu()
                    if t.dtype == torch.float8_e4m3fn:
                        t = t.view(torch.uint8)
                    slices[f"{key}.{world}.{rank}"] = t
                print(f"world {world} rank {rank}: "
                      + ", ".join(f"{k.split('.')[0]} {list(v.shape)}" for k, v in slices.items()
                                  if k.endswith(f".{world}.{rank}")), flush=True)
                del runner, experts
                # The next rank builds the layer again under the same name
                # (register_layer_for_moe_forward_op refuses duplicates).
                cc = vllm_config.compilation_config
                cc.static_forward_context.pop(PREFIX, None)
                if PREFIX in cc.static_all_moe_layers:
                    cc.static_all_moe_layers.remove(PREFIX)
    save_file(slices, str(args.out / "slices.safetensors"))
    meta = {"experts": E, "hidden": H, "intermediate": I, "prefix": PREFIX + ".",
            "seed": args.seed, "worlds": args.worlds}
    (args.out / "slices.json").write_text(json.dumps(meta, indent=1) + "\n")
    print("written", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
