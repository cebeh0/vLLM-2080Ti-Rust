<!-- SPDX-License-Identifier: Apache-2.0
     Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
     based on upstream vLLM (github.com/vllm-project/vllm). -->

# Humming kernels of the NVFP4 golden run in TP4 form

humming-kernels 0.1.20 (Humming contributors, github.com/vllm-project/humming,
Apache-2.0) generated the files `kernels/<hash>/kernel.cu` and `shims/*` in
the reference image `vllm-2080ti:0.3.5-post8-vllm0.34.0`. They come from the
golden run `nvfp4-moe-tp4` (`kernels-aot/golden/nvfp4_moe.py`, mode
`golden`), not from a route. A server with four ranks does not run on the test
machine. Layout and meaning of the files are as in the routes
(`cmdline.json`, `patches.json`, `runtime.json`, `expected.jsonl`).

For the run the reference builds the model from the NVFP4 checkpoint as rank 0
of TP4 with DCP2 (faked groups as in `tp_weights.py`). Then it computes the
routed experts of layer 0 with 256 experts, H = 2048, I = 128 per rank and
top-8, on one RTX 2080 Ti. The 25 kernels:
- 20 GEMM kernels with float4e2m1 weights and FP16 activations, all without
  Stream-K (the NVFP4 oracle turns it off);
- 4 `process_input` kernels (SiLU and multiplication);
- `weight_repack_nk<4, 16, 1, 0, 0, 0, 0, 0, 0>`, the repacking of the NVFP4
  weights.

`kernels-aot/humming/moe_tables.py` read `moe-tables.json` from the op tapes
of the run. The basis is 13 cases from 1 to 4 096 tokens with 39 calls. w13
has 10 rows, w2 has 12, process_input has 4. Compared with TP2 the kernel
choice of the w13 GEMM shifts for small batches: the limits are at 16, 32, 64
and 1 840 instead of at 8, 16, 32 and 1 840.

The method is checked against the route. As rank 0 of TP2 the same script
yields exactly the tables and the 25 kernels of the route
`2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-1x1M-text-image`, which come from
4 080 calls of the parity run.

The column `num_sms` is 68, the SM count of the RTX 2080 Ti. Humming's tuner
reads the SM count and L2 size of the device it runs on
(`humming/tune/base.py`, `tune/process_input.py`). These tables therefore
apply only to the golden test and the simulated TP4 on ki-rig, not to the
routes on 4 × T10. Their tables are only produced on the hardware (Phase 4,
building block 9).
