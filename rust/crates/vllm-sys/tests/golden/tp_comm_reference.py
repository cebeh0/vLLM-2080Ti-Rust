# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Golden data for vllm-sys/tests/tp_comm.rs.

Runs the TP communication of the reference image in its own process model:
one worker process per GPU, init_distributed_environment and
initialize_model_parallel(2) as the engine does. The all-reduce environment
is that of the parity server. Each worker then calls
tensor_model_parallel_all_reduce, tensor_model_parallel_all_gather and the
sp_all_gather and sp_reduce_scatter of a long prefill (mode fast,
models/common/ops/sequence_parallel.py) on seeded inputs.

For every case and rank, writes the input and the result as raw little-endian
files. manifest.json records them together with the all-reduce backends that
the TP group logs ("Using [...] all-reduce backends"), the custom all-reduce's
fully_connected and max_size, the NCCL version, and for each all-reduce,
sp_all_gather and sp_reduce_scatter whether the custom kernels took the input.

With "pcie" as a second argument, for vllm-sys/tests/pcie_ipc.rs instead: the
group has FlashInfer's all-reduce over PCIe IPC as in mode fast, set up for the
CUDA graphs of up to PCIE_ROWS[-1] rows. The cases are all-reduces, with whether
that backend took the input and, if so, what each of its two kernels gives.

Test-time only; the Rust runtime does not use Python.
Usage: python3 tp_comm_reference.py <output-dir> [pcie]
"""
import ast
import json
import logging
import os
import re
import sys
from pathlib import Path

import torch
import torch.multiprocessing as mp

WORLD_SIZE = 2
HIDDEN = 2048  # all-reduce input of the model: [tokens, hidden] fp16
VOCAB_SHARD = 124160  # logits per rank: vocab 248320 / TP 2

# (name, shape, dtype). The custom all-reduce takes inputs below 8 MiB whose
# size is a multiple of 16 bytes, in fp16 or fp32; everything else goes to NCCL.
ALL_REDUCE = [
    ("ar_f16_t1", (1, HIDDEN), torch.float16),
    ("ar_f16_t3", (3, HIDDEN), torch.float16),
    ("ar_f16_t17", (17, HIDDEN), torch.float16),
    ("ar_f16_t512", (512, HIDDEN), torch.float16),
    ("ar_f16_t2047", (2047, HIDDEN), torch.float16),
    ("ar_f16_t2048", (2048, HIDDEN), torch.float16),
    ("ar_f16_t4096", (4096, HIDDEN), torch.float16),
    ("ar_f32_t1", (1, HIDDEN), torch.float32),
    ("ar_bf16_t4", (4, HIDDEN), torch.bfloat16),
    ("ar_f16_odd", (3, 5), torch.float16),
    ("ar_f16_t1_again", (1, HIDDEN), torch.float16),
]
# (name, shape, dtype, dim)
ALL_GATHER = [
    ("ag_logits_t1", (1, VOCAB_SHARD), torch.float16, -1),
    ("ag_logits_t4", (4, VOCAB_SHARD), torch.float16, -1),
    ("ag_f32_dim1", (2, 3, 8), torch.float32, 1),
    ("ag_f16_dim0", (3, 16), torch.float16, 0),
]
# (name, shape, dtype). The custom all-gather takes at most 2 MiB per rank, the
# custom reduce-scatter 16 MiB; the shares must be multiples of 16 bytes, in
# fp16 or fp32. The rest goes to NCCL.
SP_ALL_GATHER = [
    ("spg_f16_t65", (65, HIDDEN), torch.float16),
    ("spg_f16_t512", (512, HIDDEN), torch.float16),
    ("spg_f16_t513", (513, HIDDEN), torch.float16),
    ("spg_f16_t2048", (2048, HIDDEN), torch.float16),
    ("spg_f16_hc", (100, 4 * HIDDEN), torch.float16),
    ("spg_f16_odd", (3, 5), torch.float16),
    ("spg_f32_t7", (7, 64), torch.float32),
]
# Rows that do not divide over the ranks get zero rows. Not in bfloat16, which
# the models do not use: the image has no such reduce-scatter kernel for SM75,
# and launching it fails.
SP_REDUCE_SCATTER = [
    ("sprs_f16_t129", (129, HIDDEN), torch.float16),
    ("sprs_f16_t1000", (1000, HIDDEN), torch.float16),
    ("sprs_f16_t4096", (4096, HIDDEN), torch.float16),
    ("sprs_f16_t4098", (4098, HIDDEN), torch.float16),
    ("sprs_f16_odd", (6, 5), torch.float16),
    ("sprs_f32_t12", (12, 64), torch.float32),
]

# The rows of the graphs of a route with four requests of eight tokens.
PCIE_ROWS = (8, 16, 24, 32)
# (name, shape, dtype, special values among the input)
PCIE_ALL_REDUCE = [
    ("pcie_t1", (1, HIDDEN), torch.float16, False),
    ("pcie_t5", (5, HIDDEN), torch.float16, False),
    ("pcie_t8", (8, HIDDEN), torch.float16, False),
    ("pcie_t8_special", (8, HIDDEN), torch.float16, True),
    ("pcie_t24", (24, HIDDEN), torch.float16, False),
    ("pcie_t32", (32, HIDDEN), torch.float16, False),
    ("pcie_t32_special", (32, HIDDEN), torch.float16, True),
    ("pcie_t33", (33, HIDDEN), torch.float16, False),
    ("pcie_t4096", (4096, HIDDEN), torch.float16, False),
    ("pcie_narrow", (8, HIDDEN // 2), torch.float16, False),
    ("pcie_3d", (2, 4, HIDDEN), torch.float16, False),
    ("pcie_f32", (8, HIDDEN), torch.float32, False),
    ("pcie_bf16", (8, HIDDEN), torch.bfloat16, False),
    ("pcie_t8_again", (8, HIDDEN), torch.float16, False),
]
# (variant, blocks, threads)
PCIE_CONFIGS = [(0, 16, 128), (0, 1, 1024), (1, 32, 128), (1, 96, 64)]
SPECIAL = [0.0, -0.0, float("inf"), float("-inf"), float("nan"), 65504.0, 6e-8, -6e-8]

# tools/docker_runtime.sh sets VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1 only
# for the flash-next routes and some TP4 profiles; the parity server of this
# route runs without it and logs ['CUSTOM', 'PYNCCL'].
UNSET_FOR_PARITY = ("VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC",)


def seeded(case: int, rank: int, shape, dtype) -> torch.Tensor:
    g = torch.Generator().manual_seed(1000 * case + rank)
    return torch.randn(shape, generator=g, dtype=torch.float32).to(dtype)


def with_special(x: torch.Tensor, case: int, rank: int) -> torch.Tensor:
    """Every third value replaced by a random one of SPECIAL."""
    g = torch.Generator().manual_seed(7000 + 10 * case + rank)
    values = torch.tensor(SPECIAL, dtype=x.dtype)
    chosen = values[torch.randint(0, len(SPECIAL), x.shape, generator=g)]
    return torch.where(torch.randint(0, 3, x.shape, generator=g) == 0, chosen, x)


def save(out: Path, name: str, t: torch.Tensor) -> dict:
    t = t.detach().contiguous().cpu()
    (out / name).write_bytes(t.view(torch.uint8).numpy().tobytes())
    return {"file": name, "dtype": str(t.dtype).removeprefix("torch."), "shape": list(t.shape)}


class BackendLog(logging.Handler):
    """Catches the TP group's "Using [...] all-reduce backends" line."""

    pattern = re.compile(r"Using (\[.*?\]) all-reduce backends .* for group 'tp:0'")

    def __init__(self):
        super().__init__()
        self.backends = None

    def emit(self, record):
        match = self.pattern.search(record.getMessage())
        if match:
            self.backends = ast.literal_eval(match.group(1))


def pcie_cases(rank: int, out: Path, comm, all_reduce) -> list:
    from flashinfer.comm.pcie_ipc_policy import IpcLaunchConfig, IpcVariant

    pcie = comm.fi_pcie_ipc_ar_comm
    pcie.setup(
        hidden_dim=HIDDEN,
        dtype=torch.float16,
        capture_sizes=PCIE_ROWS,
        tune_cache=out / "tune" / "pcie_ipc_allreduce_tp_0-1.json",
    )
    assert pcie.initialized
    cases = []
    for i, (name, shape, dtype, special) in enumerate(PCIE_ALL_REDUCE):
        x = seeded(200 + i, rank, shape, dtype)
        x = (with_special(x, i, rank) if special else x).cuda()
        takes = pcie.should_use(x)
        y = all_reduce(x)
        kernels = [
            pcie.workspace.all_reduce(x, config=IpcLaunchConfig(b, t, IpcVariant(v)))
            for v, b, t in PCIE_CONFIGS if takes
        ]
        torch.cuda.synchronize()
        cases.append({
            "name": name,
            "kind": "all_reduce",
            "takes": takes,
            "input": save(out, f"r{rank}_{name}_in.bin", x),
            "output": save(out, f"r{rank}_{name}_out.bin", y),
            "kernels": [
                save(out, f"r{rank}_{name}_k{k}.bin", y) for k, y in enumerate(kernels)
            ],
        })
    return cases


def worker(rank: int, out: Path, init_method: str, use_pcie: bool) -> None:
    for name in UNSET_FOR_PARITY:
        os.environ.pop(name, None)
    if use_pcie:
        os.environ["VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC"] = "1"
    torch.cuda.set_device(rank)
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state as ps
    from vllm.distributed.communication_op import (
        tensor_model_parallel_all_gather,
        tensor_model_parallel_all_reduce,
    )
    from vllm.models.common.ops.sequence_parallel import sp_all_gather, sp_reduce_scatter

    log = BackendLog()
    # Outside vLLM's entrypoints its loggers stay at Python's default level
    # (WARNING), which would drop the INFO line before any handler sees it.
    communicator_log = logging.getLogger("vllm.distributed.device_communicators.cuda_communicator")
    communicator_log.setLevel(logging.INFO)
    communicator_log.addHandler(log)

    with set_current_vllm_config(VllmConfig()):
        ps.init_distributed_environment(
            world_size=WORLD_SIZE,
            rank=rank,
            distributed_init_method=init_method,
            local_rank=rank,
            backend="nccl",
        )
        ps.initialize_model_parallel(tensor_model_parallel_size=WORLD_SIZE)
        comm = ps.get_tp_group().device_communicator
        ca = comm.ca_comm
        assert ca is not None and not ca.disabled, "the reference has a custom all-reduce"

        cases = pcie_cases(rank, out, comm, tensor_model_parallel_all_reduce) if use_pcie else []
        for i, (name, shape, dtype) in enumerate(() if use_pcie else ALL_REDUCE):
            x = seeded(i, rank, shape, dtype).cuda()
            custom = bool(ca.should_custom_ar(x))
            y = tensor_model_parallel_all_reduce(x)
            torch.cuda.synchronize()
            cases.append({
                "name": name,
                "kind": "all_reduce",
                "custom": custom,
                "input": save(out, f"r{rank}_{name}_in.bin", x),
                "output": save(out, f"r{rank}_{name}_out.bin", y),
            })
        for j, (name, shape, dtype, dim) in enumerate(() if use_pcie else ALL_GATHER):
            x = seeded(len(ALL_REDUCE) + j, rank, shape, dtype).cuda()
            y = tensor_model_parallel_all_gather(x, dim)
            torch.cuda.synchronize()
            cases.append({
                "name": name,
                "kind": "all_gather",
                "dim": dim,
                "input": save(out, f"r{rank}_{name}_in.bin", x),
                "output": save(out, f"r{rank}_{name}_out.bin", y),
            })
        sp_cases = [("sp_all_gather", *c) for c in SP_ALL_GATHER]
        sp_cases += [("sp_reduce_scatter", *c) for c in SP_REDUCE_SCATTER]
        for j, (kind, name, shape, dtype) in enumerate(() if use_pcie else sp_cases):
            x = seeded(100 + j, rank, shape, dtype).cuda()
            if kind == "sp_all_gather":
                y, custom = sp_all_gather(x), ca.custom_all_gather(x)
            else:
                y = sp_reduce_scatter(x)
                pad = (0, 0, 0, -shape[0] % WORLD_SIZE)
                custom = ca.custom_reduce_scatter(torch.nn.functional.pad(x, pad))
            torch.cuda.synchronize()
            cases.append({
                "name": name,
                "kind": kind,
                "custom": custom is not None,
                "input": save(out, f"r{rank}_{name}_in.bin", x),
                "output": save(out, f"r{rank}_{name}_out.bin", y),
            })

        report = {
            "rank": rank,
            "backends": log.backends,
            "fully_connected": bool(ca.fully_connected),
            "max_size": int(ca.max_size),
            "nccl_version": int(comm.pynccl_comm.nccl_version),
            "cases": cases,
        }
        (out / f"rank{rank}.json").write_text(json.dumps(report, indent=1))
        ps.destroy_model_parallel()
        ps.destroy_distributed_environment()


def main() -> None:
    out = Path(sys.argv[1])
    use_pcie = sys.argv[2:] == ["pcie"]
    assert use_pcie or not sys.argv[2:], sys.argv[2:]
    out.mkdir(parents=True, exist_ok=True)
    # The ranks meet through a file store, not a TCP store: a port chosen
    # here can be taken in the seconds before rank 0's store binds it
    # (EADDRINUSE, seen once in Phase 5, building block 3).
    store = out.resolve() / "rendezvous"
    store.unlink(missing_ok=True)
    mp.spawn(worker, args=(out, f"file://{store}", use_pcie), nprocs=WORLD_SIZE, join=True)

    reports = [json.loads((out / f"rank{r}.json").read_text()) for r in range(WORLD_SIZE)]
    # info_once(scope="global") logs on the first rank only.
    backends = reports[0]["backends"]
    assert backends is not None, "the TP group logged no all-reduce backends"
    for key in ("fully_connected", "max_size", "nccl_version"):
        assert all(r[key] == reports[0][key] for r in reports), key
    cases = []
    for n, first in enumerate(reports[0]["cases"]):
        per_rank = [r["cases"][n] for r in reports]
        assert all(c["name"] == first["name"] for c in per_rank)
        for choice in ("custom", "takes"):
            assert all(c.get(choice) == first.get(choice) for c in per_rank), first["name"]
        case = {k: v for k, v in first.items() if k not in ("input", "output", "kernels")}
        case["inputs"] = [c["input"] for c in per_rank]
        case["outputs"] = [c["output"] for c in per_rank]
        if "kernels" in first:
            case["kernels"] = [c["kernels"] for c in per_rank]
        cases.append(case)
    manifest = {
        "world_size": WORLD_SIZE,
        "backends": backends,
        "fully_connected": reports[0]["fully_connected"],
        "max_size": reports[0]["max_size"],
        "nccl_version": reports[0]["nccl_version"],
        "pcie_rows": PCIE_ROWS,
        "pcie_configs": PCIE_CONFIGS,
        "cases": cases,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
