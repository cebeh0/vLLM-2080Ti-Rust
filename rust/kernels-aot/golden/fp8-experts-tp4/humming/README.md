<!-- SPDX-License-Identifier: Apache-2.0
     Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
     based on upstream vLLM (github.com/vllm-project/vllm). -->

# Humming kernels of the FP8 golden run

humming-kernels 0.1.20 (Humming contributors, github.com/vllm-project/humming,
Apache-2.0) generated the files `kernels/<hash>/kernel.cu` and `shims/*` in
the reference image `vllm-2080ti:0.3.5-post8-vllm0.34.0`. They come from the
golden run `fp8-experts-tp4` (`kernels-aot/golden/fp8_moe.py`, mode
`golden`), not from a route: there is no checkpoint for FP8 weights on the
test machine. Layout and meaning of the files are as in the routes
(`cmdline.json`, `patches.json`, `runtime.json`, `expected.jsonl`).

The run computes the routed experts of one TP4 rank of the FP8 route
(4 × T10): 256 experts, H = 2048, I = 128 per rank, top-8, on one RTX 2080 Ti.
The 25 kernels:
- 20 GEMM kernels with float8e4m3 weights, FP16 activations and FP16 group
  scales over 128 inputs (W8A16), 10 of them with Stream-K;
- 4 `process_input` kernels (SiLU and multiplication);
- `weight_repack_nk<8, 16, 1, 0, 0, 0, 0, 0, 0>`, the repacking of the FP8
  weights.

`kernels-aot/humming/moe_tables.py` read `moe-tables.json` from the op tapes
of the run: 13 cases from 1 to 4 096 tokens, 39 calls; w13 with 10 rows, w2
with 12, process_input with 4. The column `num_sms` is 68, the SM count of the
RTX 2080 Ti. Humming's tuner reads the SM count and L2 size of the device it
runs on (`humming/tune/base.py`, `tune/process_input.py`). These tables
therefore apply only to the golden test on ki-rig, not to the route. The
tables of the T10 are only produced on the hardware (Phase 4, building
block 9).
