<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

# Kernel recipe: muse15-30b / nvfp4_w4a16 / 2x22G / tp2 / dflash2-fp8kv-1x1M-text-image

Route: profile
`rust/profiles/muse15-30b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-1x1M-text-image.env`,
a profile of the port (`docs/rust-port/PLAN-MUSE.md`).

| Property | Value |
|---|---|
| Parallelism | TP2 |
| Speculative decoding | DFlash2 with n = 7 |
| KV cache | FP8 |
| max. context | 1 048 576 |
| max. sequences | 1 |

The reference is v0.3.8 (fork commit 501f8c90a1). `kernels-aot/build.sh` needs
its image with ordered sums (below), not the one of the Qwen4 routes:

```bash
RUSTPORT_IMAGE=vllm-2080ti-ordered:0.3.8-vllm0.34.0 kernels-aot/build.sh \
  kernels-aot/routes/muse15-30b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-1x1M-text-image OUT
```

## Origin

Captured on ki-rig on 2026-12-28 and 2026-12-29 with `kernels-aot/capture/capture.sh` from the
image `vllm-2080ti-ordered:0.3.8-vllm0.34.0`: v0.3.8 with the fork's own patch
`humming-stream-k-order.patch` (`rust/parity/ordered/`), so that the reference
repeats itself (`docs/rust-port/FINDINGS-MUSE.md`, section 3).

| Run | Mode | Drafts | Requests |
|---|---|---|---|
| c50 | `fast` | DFlash2 | 138 |
| c51 | `safe` (listed as `parity`) | none | 110 |
| c52 | `safe` | DFlash2 | 138 |
| c53 | `fast`, from the unchanged image | DFlash2 | 91 |
| c54 | `fast`, with `VLLM_HUMMING_USE_F16_ACCUM=1`, from the unchanged image | DFlash2 | 91 |
| c55 | as c54, from the ordered image | DFlash2 | 91 |

The launcher gives the server the same command line in `fast`, `normal` and
`aggressive`, so c50 stands for all three.

## Contents

- `triton/specs.jsonl`: 97 specializations of 42 kernels. Every one carries
  under `expected` the cache key and SHA-256 of the reference cubin. All 97 were
  in the reference cache and byte-identical when rebuilt. c50 uses 96 of them,
  c51 39; one occurs in c51 only. c52 and c53 use no others.
- `triton/rules.json`: values for three kernels, with source location.
- `humming/`: 78 Humming kernels, without `patch_cubin`, and the tables of the
  dense layers. The patch changes Humming's headers and not the generated
  sources. The same recipe therefore gives other cubins in the unchanged image:
  77 of 78 differ, all but that of the weight repacking. `expected.jsonl` has
  those of the ordered image. With `RUSTPORT_IMAGE=vllm-2080ti:0.3.8-vllm0.34.0`
  `build.sh` therefore reports 77 differing kernels; what it builds then are byte
  by byte the 78 kernels of c53. Humming names their directories by another hash
  there, which the port does not use.
- `humming-fp16-sums/`: the 78 Humming kernels of c55 with their tables, for
  `--fp16-sums`. The recipe of c54, built in the ordered image, gives the same 78
  cubins under other names.

`kernels-aot/build.sh` builds from it 133 Triton variants (2026-12-28, 15 MB of
cubins, 22 seconds with 5 processes): the 97 captured ones and 36 added ones. The
two of `triton/own.jsonl` came later: the draft model's attention computed in
16 parts and the kernel that adds these up, for the port's own `draft-attention`
(`docs/rust-port/FINDINGS-KERNELS.md`).
The Humming kernels take as long and have 30 MB. All captured ones are
byte-identical to those of the reference.
