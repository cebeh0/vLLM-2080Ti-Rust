# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Golden data for vllm-sys/tests/dcp_comm.rs (Phase 4, building block 3).

Runs the DCP group of the reference image in its own process model: one
worker process per GPU, init_distributed_environment and
initialize_model_parallel(tensor_model_parallel_size=2,
decode_context_model_parallel_size=2) as the engine does. Two GPUs hold one
DCP group, {0, 1}; with TP4 and DCP2 the groups are {0, 1} and {2, 3}, two
copies of this one. Each worker then calls get_dcp_group().all_gather and
.reduce_scatter on seeded inputs in the shapes of the QSA DCP path
(qsa.py, v1/attention/ops/dcp.py: cp_lse_ag_out_rs): the query gathered along
the head axis, the LSE along dimension 0, the attention output scattered
along the head axis.

For every case and rank, writes the input and the result as raw
little-endian files. manifest.json records them together with the DCP group's
ranks, whether its device communicator has a custom all-reduce (the reference
gives groups other than tp PyNccl only) and the NCCL version.

Test-time only; the Rust runtime does not use Python.
Usage: python3 dcp_comm_reference.py <output-dir>
"""
import json
import sys
from pathlib import Path

import torch
import torch.multiprocessing as mp

WORLD_SIZE = 2
DCP_SIZE = 2
HEADS = 8  # query heads of one KV head: 16 heads / 2 KV heads
HEAD_DIM = 256

# (name, kind, shape, dtype, dim)
CASES = [
    ("ag_query_t1", "all_gather", (1, HEADS // DCP_SIZE, HEAD_DIM), torch.float16, 1),
    ("ag_query_t37", "all_gather", (37, HEADS // DCP_SIZE, HEAD_DIM), torch.float16, 1),
    ("ag_query_t4096", "all_gather", (4096, HEADS // DCP_SIZE, HEAD_DIM), torch.float16, 1),
    ("ag_lse_t1", "all_gather", (1, HEADS), torch.float32, 0),
    ("ag_lse_t37", "all_gather", (37, HEADS), torch.float32, 0),
    ("ag_neg_dim", "all_gather", (5, 3, 16), torch.float16, -1),
    ("rs_out_t1", "reduce_scatter", (1, HEADS, HEAD_DIM), torch.float32, 1),
    ("rs_out_t37", "reduce_scatter", (37, HEADS, HEAD_DIM), torch.float32, 1),
    ("rs_out_t4096", "reduce_scatter", (4096, HEADS, HEAD_DIM), torch.float32, 1),
    ("rs_f16_dim1", "reduce_scatter", (9, HEADS, 64), torch.float16, 1),
    ("rs_dim0", "reduce_scatter", (6, 32), torch.float32, 0),
    ("rs_neg_dim", "reduce_scatter", (3, HEADS, 16), torch.float32, -2),
]


def seeded(case: int, rank: int, shape, dtype) -> torch.Tensor:
    g = torch.Generator().manual_seed(2000 * case + rank)
    return torch.randn(shape, generator=g, dtype=torch.float32).to(dtype)


def save(out: Path, name: str, t: torch.Tensor) -> dict:
    t = t.detach().contiguous().cpu()
    (out / name).write_bytes(t.view(torch.uint8).numpy().tobytes())
    return {"file": name, "dtype": str(t.dtype).removeprefix("torch."), "shape": list(t.shape)}


def worker(rank: int, out: Path, init_method: str) -> None:
    torch.cuda.set_device(rank)
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state as ps

    with set_current_vllm_config(VllmConfig()):
        ps.init_distributed_environment(
            world_size=WORLD_SIZE,
            rank=rank,
            distributed_init_method=init_method,
            local_rank=rank,
            backend="nccl",
        )
        ps.initialize_model_parallel(
            tensor_model_parallel_size=WORLD_SIZE,
            decode_context_model_parallel_size=DCP_SIZE,
        )
        dcp = ps.get_dcp_group()
        comm = dcp.device_communicator
        cases = []
        for i, (name, kind, shape, dtype, dim) in enumerate(CASES):
            x = seeded(i, rank, shape, dtype).cuda()
            y = dcp.all_gather(x, dim) if kind == "all_gather" else dcp.reduce_scatter(x, dim)
            torch.cuda.synchronize()
            cases.append({
                "name": name,
                "kind": kind,
                "dim": dim,
                "input": save(out, f"r{rank}_{name}_in.bin", x),
                "output": save(out, f"r{rank}_{name}_out.bin", y),
            })
        report = {
            "rank": rank,
            "dcp_ranks": list(dcp.ranks),
            "rank_in_group": dcp.rank_in_group,
            "custom_all_reduce": comm.ca_comm is not None,
            "pynccl": comm.pynccl_comm is not None,
            "nccl_version": int(comm.pynccl_comm.nccl_version),
            "cases": cases,
        }
        (out / f"rank{rank}.json").write_text(json.dumps(report, indent=1))
        ps.destroy_model_parallel()
        ps.destroy_distributed_environment()


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    # The ranks meet through a file store, not a TCP store: a port chosen
    # here can be taken in the seconds before rank 0's store binds it
    # (EADDRINUSE, seen once in Phase 5, building block 3).
    store = out.resolve() / "rendezvous"
    store.unlink(missing_ok=True)
    mp.spawn(worker, args=(out, f"file://{store}"), nprocs=WORLD_SIZE, join=True)

    reports = [json.loads((out / f"rank{r}.json").read_text()) for r in range(WORLD_SIZE)]
    for r, report in enumerate(reports):
        assert report["dcp_ranks"] == [0, 1], report["dcp_ranks"]
        assert report["rank_in_group"] == r
    for key in ("custom_all_reduce", "pynccl", "nccl_version"):
        assert all(r[key] == reports[0][key] for r in reports), key
    cases = []
    for n, first in enumerate(reports[0]["cases"]):
        per_rank = [r["cases"][n] for r in reports]
        assert all(c["name"] == first["name"] for c in per_rank)
        case = {k: v for k, v in first.items() if k not in ("input", "output")}
        case["inputs"] = [c["input"] for c in per_rank]
        case["outputs"] = [c["output"] for c in per_rank]
        cases.append(case)
    manifest = {
        "world_size": WORLD_SIZE,
        "dcp_size": DCP_SIZE,
        "dcp_ranks": reports[0]["dcp_ranks"],
        "custom_all_reduce": reports[0]["custom_all_reduce"],
        "pynccl": reports[0]["pynccl"],
        "nccl_version": reports[0]["nccl_version"],
        "cases": cases,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
