# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Golden data for vllm-sys/tests/tp_comm.rs.

Runs the TP communication of the reference image in its own process model:
one worker process per GPU, init_distributed_environment and
initialize_model_parallel(2) as the engine does. The all-reduce environment
is that of the parity server. Each worker then calls
tensor_model_parallel_all_reduce and tensor_model_parallel_all_gather on
seeded inputs.

For every case and rank, writes the input and the result as raw little-endian
files. manifest.json records them together with the all-reduce backends that
the TP group logs ("Using [...] all-reduce backends"), the custom all-reduce's
fully_connected and max_size, the NCCL version, and for each all-reduce whether
the custom all-reduce took the input.

Test-time only; the Rust runtime does not use Python.
Usage: python3 tp_comm_reference.py <output-dir>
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

# tools/docker_runtime.sh sets VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1 only
# for the flash-next routes and some TP4 profiles; the parity server of this
# route runs without it and logs ['CUSTOM', 'PYNCCL'].
UNSET_FOR_PARITY = ("VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC",)


def seeded(case: int, rank: int, shape, dtype) -> torch.Tensor:
    g = torch.Generator().manual_seed(1000 * case + rank)
    return torch.randn(shape, generator=g, dtype=torch.float32).to(dtype)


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


def worker(rank: int, out: Path, init_method: str) -> None:
    for name in UNSET_FOR_PARITY:
        os.environ.pop(name, None)
    torch.cuda.set_device(rank)
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state as ps
    from vllm.distributed.communication_op import (
        tensor_model_parallel_all_gather,
        tensor_model_parallel_all_reduce,
    )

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

        cases = []
        for i, (name, shape, dtype) in enumerate(ALL_REDUCE):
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
        for j, (name, shape, dtype, dim) in enumerate(ALL_GATHER):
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
    out.mkdir(parents=True, exist_ok=True)
    # The ranks meet through a file store, not a TCP store: a port chosen
    # here can be taken in the seconds before rank 0's store binds it
    # (EADDRINUSE, seen once in Phase 5, Baustein 3).
    store = out.resolve() / "rendezvous"
    store.unlink(missing_ok=True)
    mp.spawn(worker, args=(out, f"file://{store}"), nprocs=WORLD_SIZE, join=True)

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
        if first["kind"] == "all_reduce":
            assert all(c["custom"] == first["custom"] for c in per_rank), first["name"]
        case = {k: v for k, v in first.items() if k not in ("input", "output")}
        case["inputs"] = [c["input"] for c in per_rank]
        case["outputs"] = [c["output"] for c in per_rank]
        cases.append(case)
    manifest = {
        "world_size": WORLD_SIZE,
        "backends": backends,
        "fully_connected": reports[0]["fully_connected"],
        "max_size": reports[0]["max_size"],
        "nccl_version": reports[0]["nccl_version"],
        "cases": cases,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
