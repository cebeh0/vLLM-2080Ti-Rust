<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

# Kernel recipe: qwen4-35b-a3b / nvfp4_w4a16 / 2x22G / tp2 / dflash2-nvfp4kv-1x1M-text-image

Route: profile `profiles/qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-nvfp4kv-1x1M-text-image.env`,
which came with v0.3.8

| Property | Value |
|---|---|
| Parallelism | TP2 |
| Speculative decoding | DFlash2 with n = 7 |
| KV cache | NVFP4 (QSA main cache), rest as FP8 route |
| max. context | 1 048 576 |
| max. batch tokens | 4096 |
| max. sequences | 1 |

## Origin

The kernels were captured with v0.3.5-post8 (fork commit e2682f08c7a4), image
`vllm-2080ti:0.3.5-post8-vllm0.34.0`, like those of every other Qwen4 route.
That release does not have the profile yet; it got a copy of it, and
`ENABLE_PREFIX_CACHING=1`, which v0.3.8 sets itself. The kernels of this model
are the same in both releases (`docs/rust-port/FINDINGS-NVFP4KV.md`).

| Run | Mode | Requests (of which errors) |
|---|---|---|
| c60 (2026-12-30) | `fast` with DFlash2, all phases, N-gram table in RAM | 139 (3) |

`fast` is the only mode that the reference's launcher allows for NVFP4 KV. The
three errors are HTTP 400: `min_p` (without and with seed) and `logit_bias`.
The reference rejects both with speculative decoding.

The longest prompt has 1 048 536 tokens.

## Contents

- `triton/specs.jsonl`: 295 specializations of 86 kernels. Every one carries
  under `expected` the cache key and SHA-256 of the reference cubin. All 295
  were in the reference cache and were byte-identical when rebuilt
  (`triton/build.py --require-reference`).
  - 222 of them also belong to the route `dflash2-fp8kv-1x1M-text-image` in
    `fast`. That one does not have two kernels: `qsa_nvfp4._store_nvfp4` and
    `qsa_nvfp4._unpack_rows`, which unpacks the NVFP4 rows in the SM75 short
    prefill.
  - 271 also belong to the route `dflash2-nvfp4kv-1x208K-text-image` in `fast`.
    Different are the width of the block table, 456 instead of 91 columns, and
    five kernels that only prefix caching needs: they align, copy and store the
    states of the recurrent layers (`v1/worker/mamba_utils.py`,
    `_mamba_align_block_table_kernel`). The other route has it turned off.
  - With the N-gram table on disk (`PLE_PLACEMENT=ssd`) the server needs one
    kernel less, `_lookup_ple_embedding_from_pinned_kernel`, and none more.
- `triton/rules.json`: values for seven kernels, with source location: those of
  the route `dflash2-nvfp4kv-1x208K-text-image` without the one for `safe`.
- `humming/`: the same 25 Humming kernels as in the FP8 KV route (same hashes
  and cubins), and the same MoE tables.

`kernels-aot/build.sh` builds from it 12 444 Triton variants: the 295 captured
ones and 12 149 added ones in 16 kernels. Of these, 12 054 are context lengths
of the short prefill (`_masked_softmax`, `_fill_selection_mask`,
`_unpack_rows`). All of them could be built (2026-12-30, 394 MB of cubins,
6 minutes with 6 processes). The 25 Humming cubins are byte-identical with
`expected.jsonl`.
