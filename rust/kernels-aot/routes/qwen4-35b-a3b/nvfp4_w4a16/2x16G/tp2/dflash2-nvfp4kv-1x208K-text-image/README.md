<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

# Kernel recipe: qwen4-35b-a3b / nvfp4_w4a16 / 2x16G / tp2 / dflash2-nvfp4kv-1x208K-text-image

Route: profile `profiles/qwen4-35b-a3b/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x208K-text-image.env`,
in v0.3.5-post8, where the kernels were captured, `profiles/2xT10/qwen4-35b-a3b/nvfp4/dflash2-nvfp4kv-1x208K-text-image.env`

| Property | Value |
|---|---|
| Parallelism | TP2 |
| Speculative decoding | DFlash2 with n = 7 |
| KV cache | NVFP4 (QSA main cache), rest as FP8 route |
| max. context | 208 896 |
| max. batch tokens | 2048 |
| max. sequences | 1 |

The reference is v0.3.5-post8 (fork commit e2682f08c7a4), image
`vllm-2080ti:0.3.5-post8-vllm0.34.0`. The profile is written for
2 × Tesla T10; the capture was done on 2 × RTX 2080 Ti (ki-rig). Status:
"Parity measured on 2 × 2080 Ti, not validated on 2 × T10".

## Origin

Two modes are captured. `fast` is the only one that the reference's launcher
allows for NVFP4 KV (Phase 6, with DFlash2). `parity` is `safe` without
speculative decoding and without prefix caching (deviation A2 in
`docs/rust-port/PHASE-PLAN.md`). The parity copy of the reference skips this
check (`rust/parity/allow_nvfp4kv_safe.sh`, `RUSTPORT_ROUTE=nvfp4kv`),
otherwise it is unchanged. The reference's launcher thus does not allow
`parity` (`docs/rust-port/FINDINGS-PHASE3.md`, building block 9).

| Run | Mode | Requests (of which errors) |
|---|---|---|
| c5 (2026-12-20) | `parity`, all phases | 110 (0) |
| c12 (2026-12-23) | `fast` with DFlash2, all phases | 139 (3) |

The three errors in c12 are HTTP 400: `min_p` (without and with seed) and
`logit_bias`. The reference rejects both with speculative decoding.

The long-context phase leaves out prompts above `MAX_MODEL_LEN`
(`capture/workload.py --max-model-len`); the longest prompt has 208 832
tokens.

## Contents

- `triton/specs.jsonl`: 316 specializations of 82 kernels, 34 only in
  `parity`, 201 only in `fast`, 80 in both. Every one carries under `expected`
  the cache key and SHA-256 of the reference cubin. All 316 were in the
  reference cache and were byte-identical when rebuilt
  (`triton/build.py --require-reference`).
  - One of them came with Phase 7:
    `_lookup_ple_embedding_from_pinned_kernel` reads the rows of the N-gram
    table from RAM (`PLE_PLACEMENT=ram`, run c35 (`fast`), 2026-12-27). All
    other runs had `ssd`. The numbers below are without it; every build has
    one variant more.
  - The FP8 KV route 1×1M does not have two kernels: `qsa_nvfp4._store_nvfp4`
    and, only in `fast`, `qsa_nvfp4._unpack_rows`, which unpacks the NVFP4
    rows in the SM75 short prefill.
  - 20 of the 81 kernels are only added with `fast`: draft model and path
    selection, rejection sampler, short prefill.
  - With DFlash2 a block has 2 304 tokens instead of 2 112. Kernels with the
    page size as constexpr therefore have their own variants per mode.
- `triton/rules.json`: values for eight kernels, with source location: the six
  rules of the FP8 KV route, `_unpack_rows` with `ROWS` 33 to 4 096 and the
  sparse QSA kernel with the blocks of DFlash2. The last rule is needed only
  by the parity comparison in `safe`; the launcher allows the route only in
  `fast` (docs/rust-port/FINDINGS-PHASE6.md §11.3).
- `humming/`: the same 25 Humming kernels as in the FP8 KV route (same hashes
  and cubins); `runtime.json` names the modes that load them. The MoE tables
  (`humming/moe-tables.json`) apply to `parity` and `fast`: in c12 every layer
  starts the same kernels with the same parameters as in the tape run
  `p3-tape-nvfp4kv`.

`kernels-aot/build.sh` builds from it 12 572 Triton variants: the 315 captured
ones and 12 257 added ones in 19 kernels. Of these, 12 060 are context lengths
of the short prefill (`_masked_softmax`, `_fill_selection_mask`,
`_unpack_rows`). All of them could be built (2026-12-25, 433 MB of cubins, 6
minutes). The 25 Humming cubins are byte-identical with `expected.jsonl`.
