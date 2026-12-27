# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""KV-cache plan and slot mappings of one tensor-parallel rank with decode
context parallelism, without a server (Phase 4, building block 6).

The reference plans the KV cache from the layers' specs after the workers
have built the model. With DCP the planner changes the block size the
scheduler allocates (2B for DCP-sharded specs), the width of the block
tables, which specs share a group, and the slot mapping of the main K/V. No
host here runs four reference workers, so this script builds the reference
model in one process on one GPU as rank RANK of WORLD ranks with DCP would
(the faked groups of tp_weights.py, with dummy weights: the specs do not
depend on them), and then runs what the worker and the engine core run:

- `Platform.update_block_size_for_backend` (the worker, after loading);
- `get_kv_cache_spec` of the GPU model runner;
- `resolve_kv_cache_layout`, `get_global_kv_cache_groups` and
  `get_kv_cache_configs` of the engine core, for AVAILABLE bytes;
- per group what `GPUModelRunner.initialize_kv_cache` derives: block size,
  DCP sharding, slot mapping, block-table width
  (`max_num_blocks_per_req`, `get_block_table_width`), and the block size
  the scheduler's managers allocate (`resolve_dcp_kv_block_size`);
- `BlockTables.compute_slot_mappings` (`_compute_slot_mappings_kernel`) of
  every DCP rank of the group for a few steps of one request.

Writes OUT/plan.json. With WORLD 2 and DCP 1 the plan must equal the layout
of the TP2 tape run (the method check).

Test-time only; the Rust runtime does not use Python.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tp_weights import fake_group  # noqa: E402

# Block ids of the request in the slot-mapping steps: one per state group,
# these in order for the paged groups.
PAGED_BLOCK_IDS = [7, 3, 12, 5]
# (name, computed tokens, scheduled tokens).
STEPS = [
    ("prefill_first", 0, 300),
    ("chunk_across_blocks", 2100, 200),
    ("decode_last_of_block", 2175, 1),
    ("decode_first_of_block", 2176, 1),
    ("decode_4351", 4351, 1),
    ("decode_4352", 4352, 1),
    ("chunk_late", 6000, 1000),
]


def attribute(spec, key):
    """`spec.key`, or None where the spec does not define it (some of the
    base class's properties raise NotImplementedError)."""
    try:
        return getattr(spec, key, None)
    except NotImplementedError:
        return None


def spec_record(spec):
    rec = {"cls": type(spec).__name__, "block_size": spec.block_size,
           "page_size_bytes": spec.page_size_bytes}
    for key in ("dcp_sharded", "uses_slot_mapping", "has_independent_slot_mapping",
                "block_table_token_alignment", "num_kv_heads", "head_size", "num_states"):
        value = attribute(spec, key)
        if isinstance(value, (bool, int)) or value is None:
            rec[key] = value
    tokens = attribute(spec, "tokens_per_state")
    if tokens is not None:
        rec["tokens_per_state"] = str(tokens)
    return rec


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
    ap.add_argument("--available-memory", type=int, required=True)
    ap.add_argument("--port", type=int, default=29517)
    args = ap.parse_args()
    if not 0 <= args.rank < args.world or args.world % args.dcp:
        ap.error("need 0 <= rank < world and dcp dividing world")
    args.out.mkdir(parents=True, exist_ok=True)

    from vllm.config import set_current_vllm_config
    from vllm.distributed import init_distributed_environment, initialize_model_parallel
    from vllm.distributed import parallel_state
    from vllm.distributed.kv_transfer.kv_connector.utils import get_current_attn_backends
    from vllm.engine.arg_utils import EngineArgs
    from vllm.model_executor.model_loader import get_model
    from vllm.platforms import current_platform
    from vllm.v1.attention.backends.utils import (
        get_supported_kv_cache_layouts,
        resolve_kv_cache_layout,
    )
    from vllm.v1.core.kv_cache_planning import get_global_kv_cache_groups, get_kv_cache_configs
    from vllm.v1.core.kv_cache_utils import resolve_dcp_kv_block_size
    from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
    from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs, get_block_table_width
    from vllm.v1.worker.gpu.attn_utils import get_kv_cache_spec
    from vllm.v1.worker.gpu.block_table import BlockTables
    from vllm.v1.worker.workspace import init_workspace_manager

    # The parity reference's arguments (tp_weights.py), with dummy weights.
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
        load_format="dummy",
        engram_config={"disk_offload": True},
        kernel_config={"enable_jit_warmup": False},
        additional_config={"gdn_prefill_backend": "flashqla_legacy"},
    )
    vllm_config = engine_args.create_engine_config()
    vllm_config.parallel_config.rank = args.rank
    block_size_before = vllm_config.cache_config.block_size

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
        dcp_world, dcp_rank = parallel_state.get_dcp_world_size_and_rank()
        print(f"rank {args.rank}/{args.world}: dcp rank {dcp_rank}/{dcp_world}", flush=True)
        get_model(vllm_config=vllm_config)
        torch.cuda.synchronize()

        # The worker after loading, then its spec collection.
        current_platform.update_block_size_for_backend(vllm_config)
        cache = vllm_config.cache_config
        specs = get_kv_cache_spec(vllm_config)

        # The engine core.
        register_all_kvcache_specs(vllm_config)
        layouts = [layout.name for layout in
                   get_supported_kv_cache_layouts(get_current_attn_backends(vllm_config))]
        layout = resolve_kv_cache_layout(vllm_config, [layouts], specs.values())
        groups = get_global_kv_cache_groups(vllm_config, [specs])
        (config,) = get_kv_cache_configs(vllm_config, [specs], [args.available_memory], groups)

        # The worker's block tables (GPUModelRunner.initialize_kv_cache).
        interleave = parallel.cp_kv_cache_interleave_size
        group_records = []
        block_sizes, widths, enabled, sharded = [], [], [], []
        for group in config.kv_cache_groups:
            spec = group.kv_cache_spec
            max_blocks = spec.max_num_blocks_per_req(vllm_config, args.max_model_len)
            width = get_block_table_width(
                max_blocks, spec.block_size, token_alignment=spec.block_table_token_alignment)
            rec = spec_record(spec)
            rec.update({
                "layers": list(group.layer_names),
                "uniform_type": isinstance(spec, UniformTypeKVCacheSpecs),
                "scheduler_block_size": resolve_dcp_kv_block_size(spec, args.dcp),
                "max_num_blocks_per_req": max_blocks,
                "table_width": width,
            })
            group_records.append(rec)
            block_sizes.append(spec.block_size)
            widths.append(width)
            enabled.append(spec.uses_slot_mapping)
            sharded.append(spec.dcp_sharded)

        # Slot mappings of every DCP rank for the steps of one request.
        paged = [r["max_num_blocks_per_req"] > 1 for r in group_records]
        block_ids = []
        state_id = 20
        for is_paged in paged:
            if is_paged:
                block_ids.append(list(PAGED_BLOCK_IDS))
            else:
                block_ids.append([state_id])
                state_id += 1
        steps = []
        for cp_rank in range(args.dcp):
            tables = BlockTables(
                block_sizes=block_sizes,
                max_num_reqs=1,
                max_num_batched_tokens=args.max_batched_tokens,
                max_num_blocks_per_group=widths,
                device=device,
                cp_size=args.dcp,
                cp_rank=cp_rank,
                cp_interleave=interleave,
                slot_mapping_enabled=enabled,
                dcp_sharded=sharded,
            )
            tables.append_block_ids(0, tuple(block_ids), overwrite=True)
            tables.apply_staged_writes()
            for name, computed, scheduled in STEPS:
                idx_mapping = torch.zeros(1, dtype=torch.int32, device=device)
                query_start_loc = torch.tensor([0, scheduled], dtype=torch.int32, device=device)
                positions = torch.arange(computed, computed + scheduled, dtype=torch.int64,
                                         device=device)
                slots = tables.compute_slot_mappings(
                    idx_mapping, query_start_loc, positions, scheduled)
                torch.cuda.synchronize()
                steps.append({
                    "name": name, "dcp_rank": cp_rank, "num_computed_tokens": computed,
                    "query_len": scheduled, "slots": slots.cpu().tolist(),
                })

        plan = {
            "world": args.world, "dcp": args.dcp, "rank": args.rank,
            "dcp_rank": dcp_rank, "max_model_len": args.max_model_len,
            "max_num_batched_tokens": args.max_batched_tokens,
            "block_size_before": block_size_before,
            "block_size": cache.block_size,
            "mamba_block_size": getattr(cache, "mamba_block_size", None),
            "mamba_page_size_padded": getattr(cache, "mamba_page_size_padded", None),
            "kv_cache_layout": layout.name,
            "cp_kv_cache_interleave_size": interleave,
            "specs": {name: spec_record(spec) for name, spec in specs.items()},
            "available_memory": args.available_memory,
            "num_blocks": config.num_blocks,
            "groups": group_records,
            "tensors": [
                {"size": t.size, "layers": list(t.layers), "layer_stride": t.layer_stride,
                 "block_stride": t.block_stride, "offset": t.offset,
                 "host_resident": t.host_resident, "cpu_mapped": t.cpu_mapped}
                for t in config.kv_cache_tensors
            ],
            "block_ids": block_ids,
            "steps": steps,
        }
    (args.out / "plan.json").write_text(json.dumps(plan, indent=1) + "\n")
    print(f"rank {args.rank}: block_size {plan['block_size']}, {len(group_records)} groups, "
          f"num_blocks {plan['num_blocks']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
