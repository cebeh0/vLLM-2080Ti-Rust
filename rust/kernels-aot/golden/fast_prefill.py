# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Golden run of the QSA prefill ways of mode fast (Phase 6, building block 12).

Calls the reference's functions on one GPU with synthetic data in the shapes
of a TP2 rank of Qwen4-35B-A3B (8 query heads of 256, 1 KV head):

- qsa_short_prefill (nvidia/qsa_sm75_prefill.py) for one request with a
  context of up to 4,096 tokens, as Qwen4ExpQSAImpl.forward calls it, for
  both KV formats. Case "hole" has a page outside the pool, whose tokens the
  selections name; case "bound" a context two tiles longer than the request,
  as the scheduler's bound is with drafts under way.
- qsa_sparse_paged_attention (nvidia/ops/qsa.py) with
  VLLM_SM75_QSA_ATTN_CUDA=1 for the other prefills: the fork's CUDA kernel
  with 1 to 64 splits, for both KV formats. A wrapper makes sure that the
  launch took place.
- _prefill_logits_cublas (nvidia/ops/qsa_indexer.py) for the rows of two
  requests, whole and in the shares and chunks of a rank. The logits hold
  FILL before, which shows what is not written.

Writes raw little-endian files and manifest.json to --out.

The fork's CUDA kernel is built without --use_fast_math since v0.3.9, which
changes last bits of its results, so the run needs that image or a later one.

Usage (on ki-rig):
  RUSTPORT_IMAGE=vllm-2080ti:0.3.10-vllm0.34.0 golden/run.sh p11-fast-prefill fast_prefill.py
"""
import argparse
import json
import os
from pathlib import Path

os.environ["VLLM_QWEN4_SM75_TUNING"] = "1"
os.environ["VLLM_SM75_QSA_ATTN_CUDA"] = "1"

import torch  # noqa: E402

HEADS = 8
HEAD_DIM = 256
PAGE_SIZE = 2304
COMPRESS_RATIO = 4
SELECTION_WIDTH = 2048 + COMPRESS_RATIO - 1
INDEX_HEADS = 4
INDEX_HEAD_DIM = 128
# fp32 values, as layer._k_scale_float / _v_scale_float are.
K_SCALE = float(torch.tensor(0.0731, dtype=torch.float32))
V_SCALE = float(torch.tensor(0.0457, dtype=torch.float32))
FILL = -7.0

# name, nvfp4, requests (num_computed_tokens, query_len), the scheduler's
# bound of the longest context, invalid pages.
SHORT = [
    ("fp8_short_33", False, [(0, 33)], 33, []),
    ("fp8_short_2100", False, [(0, 2100)], 2100, []),
    ("fp8_short_bound", False, [(3000, 700)], 3714, []),
    ("fp8_short_hole", False, [(3900, 196)], 4096, [0]),
    ("nvfp4_short_33", True, [(0, 33)], 33, []),
    ("nvfp4_short_1900", True, [(200, 1700)], 1907, []),
    ("nvfp4_short_4096", True, [(3900, 196)], 4096, []),
]
WMMA = [
    ("fp8_wmma_19", False, [(100, 10), (4000, 9)]),
    ("fp8_wmma_37", False, [(100, 20), (0, 17)]),
    ("fp8_wmma_300", False, [(5000, 300)]),
    ("fp8_wmma_2100", False, [(5000, 2100)]),
    ("nvfp4_wmma_19", True, [(100, 10), (4000, 9)]),
    ("nvfp4_wmma_300", True, [(5000, 300)]),
    ("nvfp4_wmma_2100", True, [(5000, 2100)]),
]
# The indexer's requests: (num_computed_tokens, query_len); the offsets start
# at INDEX_BASE, as behind decodes. Rows of the calls: start and end.
INDEX_REQUESTS = [(17000, 700), (2000, 400)]
INDEX_BASE = 8
INDEX_CALLS = [(0, 1100), (0, 550), (550, 1100), (300, 900)]


def cdiv(a: int, b: int) -> int:
    return -(-a // b)


def save(out: Path, name: str, t: torch.Tensor) -> dict:
    t = t.detach().contiguous().cpu()
    (out / name).write_bytes(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return {"file": name, "dtype": str(t.dtype).removeprefix("torch."), "shape": list(t.shape)}


def cache_half(blocks: int, nvfp4: bool, g: torch.Generator) -> torch.Tensor:
    """The K or V rows of the pool: uint8 [blocks, page, 1, bytes]."""
    if not nvfp4:
        values = torch.randn((blocks, PAGE_SIZE, 1, HEAD_DIM), generator=g) * 2.0
        return values.to(torch.float8_e4m3fn).view(torch.uint8)
    codes = torch.randint(0, 256, (blocks, PAGE_SIZE, 1, HEAD_DIM // 2), generator=g)
    # E4M3 scales around 1, some of them subnormal.
    scales = torch.randint(0x28, 0x48, (blocks, PAGE_SIZE, 1, HEAD_DIM // 16), generator=g)
    small = torch.rand(scales.shape, generator=g) < 0.05
    scales = torch.where(small, scales % 8, scales)
    return torch.cat([codes, scales], dim=-1).to(torch.uint8)


def case_data(seed: int, nvfp4: bool, requests, bound: int, invalid) -> dict:
    g = torch.Generator().manual_seed(seed)
    lens = [c + q for c, q in requests]
    lens[0] = max(lens[0], bound)
    needed = [cdiv(L, PAGE_SIZE) for L in lens]
    num_blocks = sum(needed) + 2
    pages = torch.randperm(num_blocks, generator=g)
    table = torch.zeros((len(requests), max(needed) + 1), dtype=torch.int32)
    used = 0
    for i, n in enumerate(needed):
        table[i, :n] = pages[used:used + n].to(torch.int32)
        used += n
    for page in invalid:
        table[0, page] = num_blocks + 3
    rows, token_to_req = [], []
    for i, (computed, qlen) in enumerate(requests):
        for j in range(qlen):
            context = computed + j + 1
            count = min(context, SELECTION_WIDTH)
            row = torch.full((SELECTION_WIDTH + 1,), -1, dtype=torch.int32)
            row[:count] = torch.randperm(context, generator=g)[:count].to(torch.int32)
            row[SELECTION_WIDTH] = count
            rows.append(row)
            token_to_req.append(i)
    n = len(rows)
    return {
        # As in the pool: a token's K row, then its V row.
        "pages": torch.cat([cache_half(num_blocks, nvfp4, g) for _ in range(2)], dim=-1),
        "block_table": table,
        "logical_indices": torch.stack(rows),
        "token_to_req": torch.tensor(token_to_req, dtype=torch.int32),
        "query": torch.randn((n, HEADS, HEAD_DIM), generator=g).half(),
        "output_gate": torch.randn((n, HEADS * HEAD_DIM), generator=g).half(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(0)
    device = torch.device("cuda", 0)
    # nvidia/qsa.py imports nvidia/model.py, which imports it back.
    import vllm.models.qwen4_exp.nvidia.model  # noqa: F401
    from vllm.models.qwen4_exp.nvidia.ops import qsa as ops_qsa
    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer, qsa_sm75_paged
    from vllm.models.qwen4_exp.nvidia.qsa_sm75_prefill import qsa_short_prefill

    launched = []
    launch = qsa_sm75_paged.launch_paged_wmma

    def launch_(*args):
        done = launch(*args)
        launched.append((done, args[12]))
        return done

    qsa_sm75_paged.launch_paged_wmma = launch_
    cases = []
    runs = [(n, f, r, b, i, True) for n, f, r, b, i in SHORT]
    runs += [(n, f, r, 0, [], False) for n, f, r in WMMA]
    for index, (name, nvfp4, requests, bound, invalid, short) in enumerate(runs):
        data = case_data(7000 + index, nvfp4, requests, bound, invalid)
        on = {k: v.to(device) for k, v in data.items()}
        rows = data["query"].shape[0]
        k_cache, v_cache = on["pages"].chunk(2, dim=-1)
        output = torch.zeros((rows, HEADS, HEAD_DIM), dtype=torch.float16, device=device)
        scales = (None, None) if nvfp4 else (K_SCALE, V_SCALE)
        launched.clear()
        if short:
            qsa_short_prefill(
                on["query"], k_cache, v_cache, on["logical_indices"],
                on["block_table"], bound, *scales,
                output=output, output_gate=on["output_gate"], nvfp4=nvfp4,
            )
            assert not launched
        else:
            ops_qsa.qsa_sparse_paged_attention(
                on["query"], k_cache, v_cache, on["logical_indices"],
                on["block_table"], on["token_to_req"], True, output,
                k_scale=scales[0], v_scale=scales[1],
                output_gate=on["output_gate"], nvfp4=nvfp4,
            )
            assert [done for done, _ in launched] == [True], (name, launched)
        torch.cuda.synchronize()
        assert torch.isfinite(output).all(), name
        files = {k: save(out, f"{name}_{k}.bin", v) for k, v in data.items()}
        files["output"] = save(out, f"{name}_output.bin", output)
        cases.append({
            "name": name, "nvfp4": nvfp4, "short": short, "context_length": bound,
            "requests": [list(r) for r in requests],
            "num_splits": None if short else launched[0][1],
            "tensors": files,
        })
        print(name, rows, launched, float(output.abs().mean()))

    # The indexer.
    g = torch.Generator().manual_seed(7100)
    ends = [c + q for c, q in INDEX_REQUESTS]
    page_rows = PAGE_SIZE // COMPRESS_RATIO
    needed = [cdiv(L, PAGE_SIZE) for L in ends]
    num_pages = sum(needed) + 1
    pages = torch.randperm(num_pages, generator=g)
    table = torch.zeros((len(ends), max(needed) + 1), dtype=torch.int32)
    table[0, :needed[0]] = pages[:needed[0]].to(torch.int32)
    table[1, :needed[1]] = pages[needed[0]:needed[0] + needed[1]].to(torch.int32)
    visible, offsets = [], [INDEX_BASE]
    for computed, qlen in INDEX_REQUESTS:
        visible += [(computed + i + 1) // COMPRESS_RATIO for i in range(qlen)]
        offsets.append(offsets[-1] + qlen)
    rows = len(visible)
    data = {
        "q": torch.randn((rows, INDEX_HEADS, INDEX_HEAD_DIM), generator=g).half(),
        "k_cache": torch.randn((num_pages, page_rows, 1, INDEX_HEAD_DIM), generator=g).half(),
        "page_table": table,
    }
    width = cdiv(cdiv(max(ends), COMPRESS_RATIO), 64) * 64
    calls = []
    for start, end in INDEX_CALLS:
        logits = torch.full((end - start, width), FILL, dtype=torch.float32, device=device)
        qsa_indexer._prefill_logits_cublas(
            *(data[k].to(device) for k in ("q", "k_cache", "page_table")),
            offsets, visible, logits, start, end,
        )
        torch.cuda.synchronize()
        calls.append({"start": start, "end": end,
                      "logits": save(out, f"index_{start}_{end}.bin", logits)})
    manifest = {
        "heads": HEADS, "head_dim": HEAD_DIM, "page_size": PAGE_SIZE,
        "k_scale": K_SCALE, "v_scale": V_SCALE, "cases": cases,
        "index": {
            "fill": FILL, "width": width, "max_seq_len": max(ends),
            "query_starts": offsets, "visible": visible, "calls": calls,
            "tensors": {k: save(out, f"index_{k}.bin", v) for k, v in data.items()},
        },
        "luts": {
            kind: save(out, f"lut_{kind}.bin", qsa_sm75_paged._fp8_lut(device, kind == "nvfp4"))
            for kind in ("fp8", "nvfp4")
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print("done", len(cases), "cases", len(calls), "index calls")


if __name__ == "__main__":
    main()
