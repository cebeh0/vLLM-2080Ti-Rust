<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

# Kernel recipe: qwen4-35b-a3b / int4_w4a16 / 2x16G / tp2 / dflash2-fp8kv-1x420K-text-image

Route: profile `profiles/qwen4-35b-a3b/int4_w4a16/2x16G/tp2/dflash2-fp8kv-1x420K-text-image.env`,
in v0.3.5-post8, where the kernels were captured, `profiles/2xT10/qwen4-35b-a3b/int4/dflash2-fp8kv-1x420K-text-image.env`

| Property | Value |
|---|---|
| Weights | INT4 W4A16 (AutoRound, `compressed-tensors`, groups of 128) |
| Parallelism | TP2 |
| Speculative decoding | DFlash2 with n = 7 |
| KV cache | FP8 |
| max. context | 420 000 |
| max. batch tokens | 4096 |
| max. sequences | 1 |

The reference is v0.3.5-post8 (fork commit e2682f08c7a4), image
`vllm-2080ti:0.3.5-post8-vllm0.34.0`. The profile is written for
2 × Tesla T10; the capture was done on 2 × RTX 2080 Ti (ki-rig). Status:
"Parity measured on 2 × 2080 Ti, not validated on 2 × T10".

## Origin

Captured are the four modes of the launcher with DFlash2 (Phase 6, building
block 1) and the mode `parity`: `safe` without speculative decoding (deviation
A2 in `docs/rust-port/PHASE-PLAN.md`), in run c6 also without prefix caching,
in run c11 with that of the launcher (`MAMBA_CACHE_MODE=align`, route
`int4align` in `rust/parity/routes.sh`). The runs with DFlash2 have the
launcher's prefix caching. The reference runs in all runs with `GPU_UTIL=0.95`
instead of the profile's 0.9685 (`rust/parity/routes.sh`): with 0.9685 the
first prefill of ordinary text aborted from about 3 000 tokens on with CUDA
OOM (`docs/rust-port/FINDINGS-PHASE3.md`, building block 10). The value
changes only the size of the KV cache; all profiles of this model for
2 × 2080 Ti use 0.95.

The reference's model folder contains hard links to weights and configuration
of the INT4 download, plus the four `.py` files of the NVFP4 checkpoint
(checked byte-equal). Code from the download does not run.

| Run | Mode | Requests (of which errors) |
|---|---|---|
| c6 (2026-12-21) | `parity`, all phases | 111 (0) |
| c11 (2026-12-22) | `parity` with prefix caching, all phases | 111 (0) |
| c16 (2026-12-24) | `fast` with DFlash2, all phases | 139 (3) |
| c21 (2026-12-24) | `normal` with DFlash2, all phases | 139 (3) |
| c26 (2026-12-24) | `aggressive` with DFlash2, all phases | 139 (3) |
| c31 (2026-12-24) | `safe` with DFlash2, all phases | 139 (3) |

The three errors per run are HTTP 400: the reference rejects `min_p` (without
and with seed) and `logit_bias` with speculative decoding.

The longest prompt has 419 936 tokens in c6 and c11, with DFlash2 419 960.

## Contents

- `triton/specs.jsonl`: 306 specializations of 85 kernels, the same kernels
  as in the route `dflash2-fp8kv-1x1M-text-image`. Every one carries under
  `expected` the cache key and SHA-256 of the reference cubin. All 306 were
  in the reference cache and were byte-identical when rebuilt
  (`triton/build.py --require-reference`).
  - One of them came with Phase 7:
    `_lookup_ple_embedding_from_pinned_kernel` reads the rows of the N-gram
    table from RAM (`PLE_PLACEMENT=ram`, run c34 (`fast`), 2026-12-27). All
    other runs had `ssd`. The numbers below are without it; every build has
    one variant more.
  - `parity` uses 123 of them (65 kernels), 40 occur only there.
  - `safe` uses 155, `normal` and `aggressive` 171 each, `fast` 248. Of these
    `fast` alone has 92: 46 context lengths of the SM75 short prefill in two
    kernels.
  - Nine of the 123 were added with c11: the five kernels that manage the
    states of the groups with `align`, and one variant each of the four
    kernels that read state indices. The indices of the groups are then 4
    bytes apart, no longer aligned to 16 bytes.
  - The remaining 114 in `parity` equal the FP8 KV route in kernels and number
    (mode `parity` without prefix caching). Ten specializations have different
    constants:
    - `moe_fused_mul_sum_kernel` with `already_weighted=False`: the INT4
      experts weight only in the sum;
    - three QSA kernels (`_build_qsa_metadata_kernel`, 7 variants of the
      split-K kernel, `_qsa_mqa_paged_uniform_kernel`) with 200 instead of 498 history
      blocks, from the smaller `max_model_len`.
- `triton/rules.json`: values for five kernels, as in the route
  `dflash2-fp8kv-1x1M-text-image`, with source location. The rejection sampler
  on unfiltered logits is already in the recording here, so the rule for it is
  dropped.
- `humming/`: 59 Humming kernels (`humming/README.md`), the same in all modes,
  plus the dispatch tables from the tape run `p3-tape-int4`:
  - `moe-tables.json` (w13, w2, process_input);
  - `dense-tables.json`: one table per layer shape of the INT4 linear layers.

`kernels-aot/build.sh` builds from it 8 458 Triton variants (2026-12-25, 244
MB of cubins, 3 minutes with 10 processes): the 305 captured ones and 8 153
added ones in 19 kernels. 8 036 of them are context lengths of the short
prefill (`_masked_softmax`, `_fill_selection_mask`, `fast` only). The 59
Humming cubins are byte-identical with `expected.jsonl`. The test
`triton_cache` (vllm-sys) selects every reachable variant via its own
arguments.

Not included are the variants of the QSA kernels for a KV block count that is
a multiple of 16: no recording had one. The port avoids such a count
(`aot_block_count` in `vllm-runner/src/rank.rs`).
