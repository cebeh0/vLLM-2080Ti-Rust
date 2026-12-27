# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Golden run of the QSA attention with DCP2 in mode safe (Phase 4, building block 4).

Runs the reference's DCP path of one DCP pair on two GPUs, one worker
process per GPU, on synthetic data in the shapes of a TP4/DCP2 rank of
Qwen4-35B-A3B (4 query heads of 256 per rank, 1 KV head, FP8 KV cache):

- init_distributed_environment and initialize_model_parallel(
  tensor_model_parallel_size=2, decode_context_model_parallel_size=2) as in
  vllm-sys/tests/golden/dcp_comm_reference.py: one DCP group {0, 1}, the
  pair {0, 1} or {2, 3} of TP4/DCP2.
- Per case and rank, Qwen4ExpQSAImpl.do_kv_cache_update writes the K/V of
  every token of the requests with the DCP slot mapping of
  v1/worker/gpu/block_table.py (rank r keeps the positions p with p % 2 == r
  at block_table[p // 2B] * B + (p % 2B) // 2, the others get slot -1), and
  Qwen4ExpQSAImpl._forward_qsa_dcp runs the selection given in global token
  indices: qsa_localize_dcp_indices, the all-gather of the query over the
  DCP group, qsa_sparse_paged_attention with return_lse, cp_lse_ag_out_rs
  and the gate.
- Wrappers record the intermediates: the local indices, the attention's
  fp32 output and log2 LSE, the gathered LSE, the corrected output and LSE
  (correct_attn_out), the merged output after the reduce-scatter.

Each case gets a fresh impl, as each layer has its own CPTritonContext. A
last check reruns case decode_t1 with the impl of case prefill_t2100, whose
context compiled CorrectAttnCPOutKernel for an LSE rank stride divisible by
16, and records whether the output is bitwise the same (manifest
"ctx_reuse_identical"): the reference reuses a layer's first variant for
every later call, the port picks the variant per call.

The capture hook of golden/run.sh records every Triton specialization, the
input of golden/triton.sh. Writes raw little-endian files and manifest.json
to --out.

Usage (on ki-rig): RUSTPORT_GOLDEN_GPUS=0,1 golden/run.sh qsa-dcp qsa_dcp.py
"""
import argparse
import json
import socket
from pathlib import Path

import torch
import torch.multiprocessing as mp

WORLD_SIZE = 2
DCP = 2
HEADS = 4  # query heads of a TP4 rank: 16 / 4
HEAD_DIM = 256
KV_HEADS = 1
ROW = 2 * HEAD_DIM  # K and V bytes of one token row (fp8, one KV head)
# Tokens per block of the main KV cache: _align_hybrid_block_size with the
# GDN state of a TP4 rank (conv 3 x 2048 fp16, SSM 8 x 128 x 128 fp32) and
# the fp8 QSA row, 64 * cdiv(536576, 64 * 512). Block 6 checks it against
# the reference planner.
PAGE_SIZE = 1088
TOKEN_TOPK = 2048
COMPRESS_RATIO = 4
SELECTION_WIDTH = TOKEN_TOPK + COMPRESS_RATIO - 1
# fp32 values, as layer._k_scale_float / _v_scale_float are.
K_SCALE = float(torch.tensor(0.0731, dtype=torch.float32))
V_SCALE = float(torch.tensor(0.0457, dtype=torch.float32))

# name: requests (num_computed_tokens, query_len, even_only), prefill config.
# even_only restricts the selection to even positions: rank 1 holds none.
CASES = [
    ("decode_t1", [(4999, 1, False)], False),
    ("decode_batch", [(699, 1, False), (2999, 1, False), (0, 1, False), (3999, 1, True)], False),
    ("prefill_t37", [(100, 20, False), (0, 17, False)], True),
    ("prefill_t2100", [(0, 2100, False)], True),
]


def cdiv(a: int, b: int) -> int:
    return -(-a // b)


def save(out: Path, name: str, t: torch.Tensor) -> dict:
    t = t.detach().contiguous().cpu()
    (out / name).write_bytes(t.view(torch.uint8).numpy().tobytes())
    return {"file": name, "dtype": str(t.dtype).removeprefix("torch."), "shape": list(t.shape)}


def case_data(index: int, requests, rank: int) -> dict:
    """The case's inputs on `rank`; everything but the query and the gate is
    the same on both ranks."""
    g = torch.Generator().manual_seed(3000 + index)
    lens = [c + q for c, q, _ in requests]
    keys = torch.randn((sum(lens), KV_HEADS, HEAD_DIM), generator=g) * 2.0
    values = torch.randn((sum(lens), KV_HEADS, HEAD_DIM), generator=g) * 2.0
    # The shared block table of virtual blocks of 2B tokens.
    width = max(cdiv(L, DCP * PAGE_SIZE) for L in lens)
    blocks_needed = sum(cdiv(L, DCP * PAGE_SIZE) for L in lens)
    num_blocks = blocks_needed + 2
    pages = torch.randperm(num_blocks, generator=g)
    table = torch.zeros((len(requests), width), dtype=torch.int32)
    used = 0
    for i, L in enumerate(lens):
        n = cdiv(L, DCP * PAGE_SIZE)
        table[i, :n] = pages[used:used + n].to(torch.int32)
        used += n
    # Selections in global token indices, packed with the count column.
    rows, token_to_req = [], []
    for i, (computed, qlen, even_only) in enumerate(requests):
        for j in range(qlen):
            context = computed + j + 1
            step = 2 if even_only else 1
            candidates = torch.arange(0, context, step, dtype=torch.int32)
            if candidates.numel() > SELECTION_WIDTH:
                pick = torch.randperm(candidates.numel(), generator=g)[:SELECTION_WIDTH]
                candidates = candidates[pick]
            row = torch.full((SELECTION_WIDTH + 1,), -1, dtype=torch.int32)
            row[:candidates.numel()] = candidates
            row[SELECTION_WIDTH] = candidates.numel()
            rows.append(row)
            token_to_req.append(i)
    num_tokens = len(rows)
    # The DCP slot mapping of rank `rank` for all positions of all requests.
    slots = []
    for i, L in enumerate(lens):
        p = torch.arange(L)
        local = (p % (DCP * PAGE_SIZE)) // DCP
        slot = table[i, (p // (DCP * PAGE_SIZE))].long() * PAGE_SIZE + local
        slots.append(torch.where(p % DCP == rank, slot, torch.full_like(slot, -1)))
    gr = torch.Generator().manual_seed(4000 + 10 * index + rank)
    return {
        "key": keys.half(),
        "value": values.half(),
        "slot_mapping": torch.cat(slots),
        "block_table": table,
        "num_blocks": num_blocks,
        "logical_indices": torch.stack(rows),
        "token_to_req": torch.tensor(token_to_req, dtype=torch.int32),
        "query": torch.randn((num_tokens, HEADS, HEAD_DIM), generator=gr).half(),
        "output_gate": torch.randn((num_tokens, HEADS * HEAD_DIM), generator=gr).half(),
        "max_seq_len": max(lens),
    }


def kv_cache_views(num_blocks: int, device):
    """The layer's kv_cache in BLNHC with one head, as the port views the
    pages: [blocks, H, N, C] with token and head stride one row."""
    pages = torch.zeros((num_blocks, PAGE_SIZE * ROW), dtype=torch.uint8, device=device)
    kv_cache = pages.as_strided((num_blocks, KV_HEADS, PAGE_SIZE, ROW),
                                (PAGE_SIZE * ROW, ROW, ROW, 1))
    return pages, kv_cache


class Recorder:
    """Wraps the reference functions _forward_qsa_dcp calls and keeps
    copies of their results."""

    def __init__(self):
        from vllm.models.qwen4_exp.nvidia import qsa as qsa_module
        from vllm.models.qwen4_exp.nvidia.ops import qsa as ops_qsa
        from vllm.models.qwen4_exp.nvidia.ops import qsa_dcp as ops_dcp
        from vllm.v1.attention.ops import dcp as dcp_ops

        self.seen = {}
        localize = ops_dcp.qsa_localize_dcp_indices
        attention = ops_qsa.qsa_sparse_paged_attention
        correct = dcp_ops.correct_attn_out
        merge = qsa_module.cp_lse_ag_out_rs

        def localize_(*args, **kwargs):
            out = localize(*args, **kwargs)
            self.seen["local_indices"] = out.clone()
            return out

        def attention_(*args, **kwargs):
            out, lse = attention(*args, **kwargs)
            self.seen["attn_out"] = out.clone()
            self.seen["attn_lse"] = lse.clone()
            return out, lse

        def correct_(out, lses, *args, **kwargs):
            self.seen["lses"] = lses.clone()
            out, lse = correct(out, lses, *args, **kwargs)
            self.seen["corrected_out"] = out.clone()
            self.seen["corrected_lse"] = lse.clone()
            return out, lse

        def merge_(*args, **kwargs):
            merged = merge(*args, **kwargs)
            self.seen["merged"] = merged.clone()
            return merged

        ops_dcp.qsa_localize_dcp_indices = localize_
        ops_qsa.qsa_sparse_paged_attention = attention_
        dcp_ops.correct_attn_out = correct_
        qsa_module.cp_lse_ag_out_rs = merge_


def worker(rank: int, out: Path, port: int) -> None:
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state as ps

    config = VllmConfig()
    with set_current_vllm_config(config):
        ps.init_distributed_environment(
            world_size=WORLD_SIZE,
            rank=rank,
            distributed_init_method=f"tcp://127.0.0.1:{port}",
            local_rank=rank,
            backend="nccl",
        )
        ps.initialize_model_parallel(
            tensor_model_parallel_size=WORLD_SIZE,
            decode_context_model_parallel_size=DCP,
        )
        dcp = ps.get_dcp_group()
        assert list(dcp.ranks) == [0, 1] and dcp.rank_in_group == rank
        # What the engine's config says for this route.
        config.parallel_config.decode_context_parallel_size = DCP
        config.cache_config.block_size = PAGE_SIZE

        # nvidia/qsa.py imports nvidia/model.py, which imports it back: load
        # the model module first, as the model registry does.
        import vllm.models.qwen4_exp.nvidia.model  # noqa: F401
        from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSAImpl

        recorder = Recorder()
        layer = torch.nn.Module()
        layer._k_scale = torch.tensor(K_SCALE, dtype=torch.float32, device=device)
        layer._v_scale = torch.tensor(V_SCALE, dtype=torch.float32, device=device)

        def new_impl():
            impl = Qwen4ExpQSAImpl(HEADS, HEAD_DIM, HEAD_DIM**-0.5, KV_HEADS, "fp8")
            # Set by Qwen4ExpQSAAttention; None in mode safe.
            impl.direct_sm75_dcp_workspace = None
            assert (impl.dcp_world_size, impl.dcp_rank) == (DCP, rank)
            assert impl.cp_kv_cache_interleave_size == 1
            return impl

        def run(impl, data, use_prefill_config):
            pages, kv_cache = kv_cache_views(data["num_blocks"], device)
            impl.do_kv_cache_update(
                layer, data["key"].to(device), data["value"].to(device), kv_cache,
                data["slot_mapping"].to(device),
            )
            key_cache, value_cache = kv_cache.transpose(1, 2).chunk(2, dim=-1)
            num_tokens = data["query"].shape[0]
            output = torch.zeros((num_tokens, HEADS, HEAD_DIM), dtype=torch.float16, device=device)
            recorder.seen.clear()
            impl._forward_qsa_dcp(
                data["query"].to(device),
                key_cache,
                value_cache,
                data["logical_indices"].to(device),
                data["block_table"].to(device),
                data["token_to_req"].to(device),
                use_prefill_config,
                output,
                data["output_gate"].to(device),
                K_SCALE,
                V_SCALE,
                data["max_seq_len"],
            )
            torch.cuda.synchronize()
            return pages, output, dict(recorder.seen)

        cases, impls, outputs = [], {}, {}
        for index, (name, requests, use_prefill_config) in enumerate(CASES):
            data = case_data(index, requests, rank)
            impl = new_impl()
            pages, output, seen = run(impl, data, use_prefill_config)
            impls[name], outputs[name] = impl, output
            files = {}
            for key in ("key", "value", "slot_mapping", "block_table", "logical_indices",
                        "token_to_req", "query", "output_gate"):
                files[key] = save(out, f"r{rank}_{name}_{key}.bin", data[key])
            files["pages"] = save(out, f"r{rank}_{name}_pages.bin", pages)
            files["output"] = save(out, f"r{rank}_{name}_output.bin", output)
            for key, t in seen.items():
                files[key] = save(out, f"r{rank}_{name}_{key}.bin", t)
            cases.append({
                "name": name,
                "requests": [list(r) for r in requests],
                "use_prefill_config": use_prefill_config,
                "num_blocks": data["num_blocks"],
                "max_seq_len": data["max_seq_len"],
                "tensors": files,
            })

        # The reference's CPTritonContext keeps a layer's first variant.
        index = [c[0] for c in CASES].index("decode_t1")
        data = case_data(index, CASES[index][1], rank)
        _, again, _ = run(impls["prefill_t2100"], data, CASES[index][2])
        ctx_reuse_identical = bool(torch.equal(again.view(torch.int16),
                                               outputs["decode_t1"].view(torch.int16)))

        report = {
            "rank": rank,
            "dcp_ranks": list(dcp.ranks),
            "ctx_reuse_identical": ctx_reuse_identical,
            "cases": cases,
        }
        (out / f"rank{rank}.json").write_text(json.dumps(report, indent=1))
        ps.destroy_model_parallel()
        ps.destroy_distributed_environment()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(worker, args=(out, port), nprocs=WORLD_SIZE, join=True)

    reports = [json.loads((out / f"rank{r}.json").read_text()) for r in range(WORLD_SIZE)]
    manifest = {
        "world_size": WORLD_SIZE,
        "dcp_size": DCP,
        "heads": HEADS,
        "head_dim": HEAD_DIM,
        "page_size": PAGE_SIZE,
        "selection_width": SELECTION_WIDTH,
        "k_scale": K_SCALE,
        "v_scale": V_SCALE,
        "ctx_reuse_identical": [r["ctx_reuse_identical"] for r in reports],
        "cases": [],
    }
    for n, first in enumerate(reports[0]["cases"]):
        per_rank = [r["cases"][n] for r in reports]
        case = {k: v for k, v in first.items() if k != "tensors"}
        case["tensors"] = [c["tensors"] for c in per_rank]
        manifest["cases"].append(case)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print("ctx_reuse_identical", manifest["ctx_reuse_identical"])


if __name__ == "__main__":
    main()
