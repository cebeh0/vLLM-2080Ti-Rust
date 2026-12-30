<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

# Kernel recipe: qwen4-35b-a3b / nvfp4_w4a16 / 2x22G / tp2 / dflash2-nvfp4kv-2x524K-text-image

Route: profile `profiles/qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-nvfp4kv-2x524K-text-image.env`,
which came with v0.3.8

| Property | Value |
|---|---|
| Parallelism | TP2 |
| Speculative decoding | DFlash2 with n = 7 |
| KV cache | NVFP4 (QSA main cache), rest as FP8 route |
| max. context | 524 288 |
| max. batch tokens | 4096 |
| max. sequences | 2 |

## Origin

The kernels were captured with v0.3.5-post8 (fork commit e2682f08c7a4), image
`vllm-2080ti:0.3.5-post8-vllm0.34.0`, like those of every other Qwen4 route.
That release does not have the profile yet; it got a copy of it, and
`ENABLE_PREFIX_CACHING=1`, which v0.3.8 sets itself. The kernels of this model
are the same in both releases (`docs/rust-port/FINDINGS-NVFP4KV.md`).

| Run | Mode | Requests (of which errors) |
|---|---|---|
| c61 (2026-12-30) | `fast` with DFlash2, all phases including `multi`, N-gram table in RAM | 177 (4) |
| c62 (2026-12-30) | the same, phase `mixed` at the pace of v0.3.8 | 106 (0) |

`fast` is the only mode that the reference's launcher allows for NVFP4 KV. The
four errors are HTTP 400: the reference rejects `min_p` and `logit_bias` with
speculative decoding.

The longest prompt has 524 248 tokens. v0.3.5-post8 gives long prompts another pace
than v0.3.8 while another request runs, 2 560 tokens a step instead of 128. The
kernels are the same, but not the variants of them: c61 alone missed some that a
second request needs at the pace of v0.3.8, and the port stopped at the first of
them. c62 therefore ran with `--long-prefill-token-threshold 128
--prefill-schedule-interval 4`, as v0.3.8 starts the server
(`docs/rust-port/FINDINGS-NVFP4KV.md`, section 5).

## Contents

- `triton/specs.jsonl`: 332 specializations of 86 kernels, the same kernels as
  in the route `dflash2-nvfp4kv-1x1M-text-image`; 11 of them only c62 had. Every
  one carries under `expected` the cache key and SHA-256 of the reference cubin.
  All 332 were in the reference cache and were byte-identical when rebuilt
  (`triton/build.py --require-reference`).
  - 273 of them also belong to the route `dflash2-nvfp4kv-1x1M-text-image`, 238
    to `dflash2-fp8kv-2x524K-text-image` in `fast`. The latter does not have two
    kernels: `qsa_nvfp4._store_nvfp4` and `qsa_nvfp4._unpack_rows`.
  - The block table has 228 columns.
- `triton/rules.json`: values for eight kernels, with source location: those of
  the route `dflash2-fp8kv-2x524K-text-image`, and `_unpack_rows` with `ROWS`
  33 to 4 096.
- `humming/`: the same 25 Humming kernels as in the FP8 KV route (same hashes
  and cubins), and the same MoE tables.

`kernels-aot/build.sh` builds from it 12 600 Triton variants: the 332 captured
ones and 12 268 added ones in 18 kernels. Of these, 12 039 are context lengths
of the short prefill (`_masked_softmax`, `_fill_selection_mask`,
`_unpack_rows`). All of them could be built (2026-12-30, 395 MB of cubins,
5 minutes with 6 processes). The 25 Humming cubins are byte-identical with
`expected.jsonl`.
