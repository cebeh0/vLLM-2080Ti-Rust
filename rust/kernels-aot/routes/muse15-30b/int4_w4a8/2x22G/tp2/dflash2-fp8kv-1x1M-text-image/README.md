<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

# Kernel recipe: muse15-30b / int4_w4a8 / 2x22G / tp2 / dflash2-fp8kv-1x1M-text-image

Route: profile
`rust/profiles/muse15-30b/int4_w4a8/2x22G/tp2/dflash2-fp8kv-1x1M-text-image.env`,
a profile of the port (`docs/rust-port/PLAN-MUSE-INT4.md`).

| Property | Value |
|---|---|
| Parallelism | TP2 |
| Speculative decoding | DFlash2 with n = 7 |
| KV cache | FP8 |
| max. context | 1 048 576 |
| max. sequences | 1 |

The reference is the unchanged v0.3.8 (fork commit 501f8c90a1). With INT4
weights it repeats itself, so no image with ordered sums is needed:

```bash
RUSTPORT_IMAGE=vllm-2080ti:0.3.8-vllm0.34.0 kernels-aot/build.sh \
  kernels-aot/routes/muse15-30b/int4_w4a8/2x22G/tp2/dflash2-fp8kv-1x1M-text-image OUT
```

## Origin

Captured on ki-rig on 2026-12-31 with `kernels-aot/capture/capture.sh` from the
image `vllm-2080ti:0.3.8-vllm0.34.0`.

| Run | Mode | Drafts | Requests |
|---|---|---|---|
| c60 | `fast` | DFlash2 | 138 |
| c61 | `safe` (listed as `parity`) | none | 111, one of them with 1 048 512 tokens |
| c62 | `safe` | DFlash2 | 138 |

## Contents

- `triton/specs.jsonl`: 97 specializations of 42 kernels, the same as those of
  the route with NVFP4 weights, with the same cubins. Every one carries under
  `expected` the cache key and SHA-256 of the reference cubin. All 97 were in
  the reference cache and byte-identical when rebuilt. c60 uses 96 of them; one
  occurs in c61 only, and c62 uses no others.
- `triton/rules.json` and `triton/own.jsonl`: those of the NVFP4 route. The
  sampler, the draft model and the vision tower's Triton kernels do not depend
  on the weights' format.
- No `humming/`: the INT4 weights are multiplied by the fork's own CUDA library
  (`w4a8.cu`), which the port calls as it is (`docs/rust-port/FINDINGS-MUSE-INT4.md`).
  `kernels-aot/build.sh` writes an empty list of Humming kernels.

`kernels-aot/build.sh` builds from it 135 Triton variants (2026-12-31, 15 MB of
cubins, 21 seconds with 6 processes): the 97 captured ones, 36 added by the
rules and the two of `own.jsonl`.
