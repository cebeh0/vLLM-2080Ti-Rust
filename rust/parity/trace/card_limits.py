# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""What one card reaches at best (Phase 9, building block 1): matrix instructions
with the sums in FP32, FP16 and, for INT8 and INT4 inputs, INT32, measured with
Humming's own kernel for this, and reading memory, measured with a sum in torch.
Runs in the reference image on a free card and prints the clock beside it."""
import subprocess
import threading
import time

import torch
from humming import ops


def clocks(stop, seen):
    while not stop.is_set():
        line = subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu",
                               "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.splitlines()
        if line:
            seen.append([float(x) for x in line[0].split(",")])
        time.sleep(0.05)


def measured(what, unit, run):
    stop, seen = threading.Event(), []
    watcher = threading.Thread(target=clocks, args=(stop, seen))
    watcher.start()
    try:
        value = run()
    finally:
        stop.set()
        watcher.join()
    late = sorted(seen[len(seen) // 2:])
    sm, mem, watt, temp = late[len(late) // 2]
    print(f"{what:46} {value:8.1f} {unit:7} at {sm:.0f} MHz, memory {mem:.0f} MHz, {watt:.0f} W, {temp:.0f} C", flush=True)
    return value


def read_memory():
    x = torch.ones(1 << 29, dtype=torch.float32, device="cuda")  # 2 GiB
    for _ in range(3):
        x.sum()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(200):
        x.sum()
    torch.cuda.synchronize()
    return 200 * x.nbytes / (time.perf_counter() - t) / 1e9


for _ in range(2):
    measured("FP16 inputs, sums in FP32", "TFLOPS", lambda: ops.tops_bench("float16"))
    measured("FP16 inputs, sums in FP16", "TFLOPS", lambda: ops.tops_bench("float16", use_f16_accum=True))
    measured("INT8 inputs, sums in INT32", "TOPS", lambda: ops.tops_bench("int8"))
    measured("reading memory (sum of 2 GiB FP32)", "GB/s", read_memory)
