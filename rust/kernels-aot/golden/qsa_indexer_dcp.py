# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Golden run of the QSA indexer with DCP2 in mode safe (Phase 4, building block 5).

With DCP the indexer is the same on every rank: QSACompressedKeyCache
(common/qsa_indexer.py) gives its spec the block size B * dcp_size and
splits it over the DCP ranks only without DCP, so a block of the compressed
cache holds the compressed keys of all 2B tokens it spans, and each rank
selects for itself. This script runs, on GPU 0 and synthetic data in the
shapes of a TP4/DCP2 rank of Qwen4-35B-A3B (indexer 4 x 128, budget 2048,
compress ratio 4):

- the spec of QSACompressedKeyCache.get_kv_cache_spec with DCP 1 and 2
  (block size, dcp_sharded, num_states, page bytes);
- per case, build_qsa_metadata_triton with storage_block_size = the spec's
  num_states, as QSAIndexerMetadataBuilder passes it: token_to_req, logical
  positions, visible blocks and the compressed slots;
- qsa_store_cache_rows of the step's compressed keys into pages filled with
  random keys before;
- qsa_select_paged_decode or qsa_select_paged_prefill with tune_sm75 (the
  layer's flag on SM75 with fp16) and expand_qsa_block_indices. A wrapper
  around _topk records each call's logits and rows. The case prefill_long
  (1 024 rows at a context of 16 384) is the one TP4 splits over its ranks;
  here the TP group has one rank, so the reference scores all rows, which
  is what the four TP4 ranks together must give.
- The selection runs twice; the manifest records whether the reference gave
  the same blocks (as sets and in order), since persistent_topk orders its
  output differently from call to call (FINDINGS-PHASE2).

VLLM_SPARSE_INDEXER_MAX_LOGITS_MB stays unset, as docker_runtime.sh leaves
it for TP4 in mode safe: the default of 512 MB. The capture hook of
golden/run.sh records every Triton specialization, the input of
golden/triton.sh. Writes raw little-endian files and manifest.json to --out.

Usage (on ki-rig): golden/run.sh qsa-indexer-dcp qsa_indexer_dcp.py
"""
import argparse
import json
import os
import socket
from pathlib import Path
from types import SimpleNamespace

import torch

DCP = 2
# Tokens per block of the main KV cache on a rank, as in golden/qsa_dcp.py:
# _align_hybrid_block_size with the GDN state of a TP4 rank and the fp8 QSA
# row. Block 6 checks it against the reference planner.
BLOCK_SIZE = 1088
INDEX_HEADS = 4
INDEX_HEAD_DIM = 128
TOKEN_TOPK = 2048
COMPRESS_RATIO = 4
BLOCK_TOPK = TOKEN_TOPK // COMPRESS_RATIO
SELECTION_WIDTH = TOKEN_TOPK + COMPRESS_RATIO - 1

# name: requests (num_computed_tokens, query_len). Decode cases have one
# query token per request.
CASES = [
    ("decode_batch", [(4999, 1), (699, 1), (0, 1), (2175, 1), (8703, 1)]),
    ("prefill_short", [(100, 20), (0, 17)]),
    ("prefill_over_budget", [(2100, 300)]),
    ("prefill_long", [(15360, 1024)]),
]


def cdiv(a: int, b: int) -> int:
    return -(-a // b)


def save(out: Path, name: str, t: torch.Tensor) -> dict:
    t = t.detach().contiguous().cpu()
    (out / name).write_bytes(t.view(torch.uint8).numpy().tobytes())
    return {"file": name, "dtype": str(t.dtype).removeprefix("torch."), "shape": list(t.shape)}


def spec_record(spec) -> dict:
    return {
        "type": type(spec).__name__,
        "block_size": spec.block_size,
        "dcp_sharded": spec.dcp_sharded,
        "num_states": spec.num_states,
        "tokens_per_state": int(spec.tokens_per_state),
        "page_size_bytes": spec.page_size_bytes,
        "has_independent_slot_mapping": spec.has_independent_slot_mapping,
    }


def compressed_specs(config) -> dict:
    """QSACompressedKeyCache.get_kv_cache_spec with DCP 1 and 2."""
    from vllm.models.qwen4_exp.common.qsa_indexer import QSACompressedKeyCache

    specs = {}
    for dcp in (1, DCP):
        config.parallel_config.decode_context_parallel_size = dcp
        cache = QSACompressedKeyCache(
            head_size=INDEX_HEAD_DIM,
            dtype=torch.float16,
            cache_config=config.cache_config,
            prefix=f"golden.dcp{dcp}.compressed_key_cache",
            vllm_config=config,
            compress_ratio=COMPRESS_RATIO,
        )
        specs[str(dcp)] = spec_record(cache.get_kv_cache_spec(config))
    return specs


def case_data(index: int, requests, storage_rows: int, device) -> dict:
    g = torch.Generator().manual_seed(5000 + index)
    lens = [c + q for c, q in requests]
    span = BLOCK_SIZE * DCP
    needed = [cdiv(L, span) for L in lens]
    # One column more than the longest request needs: the table is wider
    # than a request in the runner too. Unused columns hold the null block.
    width = max(needed) + 1
    num_blocks = sum(needed) + 2
    # Block 0 is the null block; the allocator never hands it out.
    pages = 1 + torch.randperm(num_blocks - 1, generator=g)
    table = torch.zeros((len(requests), width), dtype=torch.int32)
    used = 0
    for i, n in enumerate(needed):
        table[i, :n] = pages[used:used + n].to(torch.int32)
        used += n
    query_lens = [q for _, q in requests]
    num_tokens = sum(query_lens)
    query_start_loc = torch.tensor([0] + list(torch.tensor(query_lens).cumsum(0)),
                                   dtype=torch.int32)
    k_cache = torch.randn((num_blocks, storage_rows, 1, INDEX_HEAD_DIM), generator=g).half()
    return {
        "lens": lens,
        "query_lens": query_lens,
        "num_blocks": num_blocks,
        "block_table": table.to(device),
        "query_start_loc": query_start_loc.to(device),
        "query_start_loc_cpu": query_start_loc,
        "seq_lens": torch.tensor(lens, dtype=torch.int32).to(device),
        "pages_before": k_cache.to(device),
        "compressed_rows": torch.randn((num_tokens, 1, INDEX_HEAD_DIM), generator=g).half().to(device),
        "q": torch.randn((num_tokens, INDEX_HEADS, INDEX_HEAD_DIM), generator=g).half().to(device),
    }


class TopkRecorder:
    """Wraps _topk of nvidia/ops/qsa_indexer.py and keeps each call's
    logits, first row and selection."""

    def __init__(self):
        from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as ops_indexer

        self.calls = []
        topk = ops_indexer._topk

        def topk_(logits, visible_blocks, token_topk, compress_ratio, block_indices, workspace):
            topk(logits, visible_blocks, token_topk, compress_ratio, block_indices, workspace)
            start = block_indices.storage_offset() // block_indices.stride(0)
            self.calls.append({
                "start": start,
                "logits": logits.clone(),
                "block_indices": block_indices.clone(),
            })

        ops_indexer._topk = topk_


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    assert "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB" not in os.environ
    assert "VLLM_SM75_QSA_INDEXER_CUBLAS" not in os.environ

    torch.cuda.set_device(0)
    device = torch.device("cuda", 0)
    from vllm import envs
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state as ps

    config = VllmConfig()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with set_current_vllm_config(config):
        # A TP group of one: qsa_select_paged_prefill asks for it on long
        # contexts and scores all rows when it has one rank.
        ps.init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method=f"tcp://127.0.0.1:{port}",
            local_rank=0,
            backend="nccl",
        )
        ps.initialize_model_parallel(tensor_model_parallel_size=1)
        config.cache_config.block_size = BLOCK_SIZE

        import vllm.models.qwen4_exp.nvidia.model  # noqa: F401
        from vllm.models.qwen4_exp.common.qsa_indexer import build_qsa_metadata_triton
        from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_store_cache_rows
        from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import (
            expand_qsa_block_indices,
            qsa_select_paged_decode,
            qsa_select_paged_prefill,
        )

        specs = compressed_specs(config)
        config.parallel_config.decode_context_parallel_size = DCP
        storage_rows = specs[str(DCP)]["num_states"]
        recorder = TopkRecorder()

        def select(data, q, k_cache, visible, decode):
            n = q.shape[0]
            block_indices = torch.empty((n, BLOCK_TOPK), dtype=torch.int32, device=device)
            recorder.calls.clear()
            if decode:
                qsa_select_paged_decode(
                    q, k_cache, data["block_table"], visible, TOKEN_TOPK, COMPRESS_RATIO,
                    1, block_indices, tune_sm75=True,
                )
            else:
                qsa_select_paged_prefill(
                    q, k_cache, data["block_table"], data["query_start_loc"], visible,
                    TOKEN_TOPK, COMPRESS_RATIO, max(data["query_lens"]), block_indices,
                    max(data["lens"]), tune_sm75=True,
                )
            torch.cuda.synchronize()
            return block_indices, list(recorder.calls)

        cases = []
        for index, (name, requests) in enumerate(CASES):
            decode = all(q == 1 for _, q in requests)
            data = case_data(index, requests, storage_rows, device)
            n = data["q"].shape[0]
            common = SimpleNamespace(
                num_actual_tokens=n,
                num_reqs=len(requests),
                query_start_loc=data["query_start_loc"],
                query_start_loc_cpu=data["query_start_loc_cpu"],
                seq_lens=data["seq_lens"],
                block_table_tensor=data["block_table"],
            )
            buffers = (
                torch.empty(n, dtype=torch.int32, device=device),
                torch.empty(n, dtype=torch.int64, device=device),
                torch.empty(n, dtype=torch.int32, device=device),
                torch.empty(n, dtype=torch.int64, device=device),
            )
            token_to_req, positions, visible, slots = build_qsa_metadata_triton(
                common, *buffers, storage_block_size=storage_rows,
                compress_ratio=COMPRESS_RATIO, circular_buffer_size=0,
            )
            k_cache = data["pages_before"].clone()
            qsa_store_cache_rows(k_cache, slots, data["compressed_rows"])
            block_indices, calls = select(data, data["q"], k_cache, visible, decode)
            again, _ = select(data, data["q"], k_cache, visible, decode)
            expanded = torch.empty((n, SELECTION_WIDTH + 1), dtype=torch.int32, device=device)
            expand_qsa_block_indices(block_indices, positions, visible, COMPRESS_RATIO,
                                     TOKEN_TOPK, expanded)
            torch.cuda.synchronize()

            files = {}
            for key in ("block_table", "query_start_loc", "seq_lens", "pages_before",
                        "compressed_rows", "q"):
                files[key] = save(out, f"{name}_{key}.bin", data[key])
            for key, t in (("token_to_req", token_to_req), ("logical_positions", positions),
                           ("visible_blocks", visible), ("slot_mapping", slots),
                           ("pages_after", k_cache), ("block_indices", block_indices),
                           ("expanded", expanded)):
                files[key] = save(out, f"{name}_{key}.bin", t)
            topk_calls = []
            for c, call in enumerate(calls):
                topk_calls.append({
                    "start": call["start"],
                    "logits": save(out, f"{name}_logits{c}.bin", call["logits"]),
                    "block_indices": save(out, f"{name}_topk{c}.bin", call["block_indices"]),
                })
            same_order = bool(torch.equal(again, block_indices))
            same_sets = bool(torch.equal(again.sort(dim=1).values,
                                         block_indices.sort(dim=1).values))
            cases.append({
                "name": name,
                "requests": [list(r) for r in requests],
                "decode": decode,
                "num_blocks": data["num_blocks"],
                "max_query_len": max(data["query_lens"]),
                "max_seq_len": max(data["lens"]),
                "repeat_same_order": same_order,
                "repeat_same_sets": same_sets,
                "topk_calls": topk_calls,
                "tensors": files,
            })
            print(name, "rows", n, "topk calls", len(calls),
                  "repeat order", same_order, "sets", same_sets)

        manifest = {
            "dcp_size": DCP,
            "block_size": BLOCK_SIZE,
            "storage_rows": storage_rows,
            "index_heads": INDEX_HEADS,
            "index_head_dim": INDEX_HEAD_DIM,
            "token_topk": TOKEN_TOPK,
            "compress_ratio": COMPRESS_RATIO,
            "max_logits_mb": envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB,
            "compressed_specs": specs,
            "cases": cases,
        }
        (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
        print("specs", json.dumps(specs))
        ps.destroy_model_parallel()
        ps.destroy_distributed_environment()


if __name__ == "__main__":
    main()
