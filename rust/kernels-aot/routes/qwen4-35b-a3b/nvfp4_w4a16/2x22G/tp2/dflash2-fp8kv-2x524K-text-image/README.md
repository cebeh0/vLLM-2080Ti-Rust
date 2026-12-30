<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

# Kernel recipe: qwen4-35b-a3b / nvfp4_w4a16 / 2x22G / tp2 / dflash2-fp8kv-2x524K-text-image

Route: profile `profiles/qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-2x524K-text-image.env`,
in v0.3.5-post8, where the kernels were captured, `profiles/2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-2x524K-text-image.env`

| Property | Value |
|---|---|
| Parallelism | TP2 |
| Speculative decoding | DFlash2 with n = 7 |
| KV cache | FP8 |
| max. context | 524 288 |
| max. batch tokens | 4096 |
| max. sequences | 2 |

The reference is v0.3.5-post8 (fork commit e2682f08c7a4), image
`vllm-2080ti:0.3.5-post8-vllm0.34.0`.

## Origin

Captured are the four modes of the launcher with DFlash2 (Phase 6, building
block 1) and the mode `parity` (Phase 5, building block 1). `parity` means:
- mode `safe` without speculative decoding (deviation A2 in
  `docs/rust-port/PHASE-PLAN.md`);
- prefix caching on as in the launcher, with `--mamba-cache-mode align`
  (decision 4 in `docs/rust-port/PLAN-PHASE5.md`);
- `rust/parity/routes.sh`, route `fp8kv2x`.

With `align` the reference sets the block size to 2 112 tokens, with DFlash2
to 2 304. Prefill chunks then end on a block boundary and are mostly one block
long instead of 4 096 tokens.

| Run | Mode | Requests (of which errors) |
|---|---|---|
| c9 (2026-12-21) | `parity`, all phases including `multi` | 143 (0) |
| c9b (2026-12-21) | likewise, with the whole sampling mix in `multi` | 147 (0) |
| c15 (2026-12-24) | `fast` with DFlash2, all phases | 177 (4) |
| c20 (2026-12-24) | `normal` with DFlash2, all phases | 177 (4) |
| c25 (2026-12-24) | `aggressive` with DFlash2, all phases | 177 (4) |
| c30 (2026-12-24) | `safe` with DFlash2, all phases | 177 (4) |

**The reference's launcher rejects the route with DFlash2 on ki-rig**, in all
four modes: the KV cache holds 967 321 to 1 042 772 tokens, 2 × 524 288 are
demanded. c15, c20, c25 and c30 therefore ran with the startup check turned
off (`rust/parity/allow_tight_kv.sh`, only in the parity copy;
`docs/rust-port/FINDINGS-PHASE6.md`, §4). This is not a shipped configuration.

The four errors per run are HTTP 400: the reference rejects `min_p` and
`logit_bias` with speculative decoding.

For `parity` the recipe comes from c9b. In `multi`, c9 sent only the first two
entries of the sampling mix together, both with `top_k` 20. It therefore
lacked the four variants of the top-p kernels with `HAS_K=true`, which only a
top-k request next to a pure top-p request triggers. Otherwise c9 is contained
in c9b.

The schedule tape of c9b (`rust/parity/probes/`) shows:
- steps with 1 and 2 requests;
- 55 steps with prefill and decode together;
- up to two prefills in one step;
- six prefix hits of 2 112 and 4 224 tokens.

The runs with DFlash2 have 4 376 to 4 576 steps each, of which 288 to 380 with
two requests and 31 to 50 with prefill and decode together.

The longest prompt has 524 224 tokens, with DFlash2 524 248.

## Contents

- `triton/specs.jsonl`: 324 specializations of 85 kernels, the same kernels
  as in the route `dflash2-fp8kv-1x1M-text-image`. Every one carries under
  `expected` the cache key and SHA-256 of the reference cubin. All 324 were
  in the reference cache and were byte-identical when rebuilt
  (`triton/build.py --require-reference`).
  - One of them came with Phase 7:
    `_lookup_ple_embedding_from_pinned_kernel` reads the rows of the N-gram
    table from RAM (`PLE_PLACEMENT=ram`, run c40 (`fast`), 2026-12-27). All
    other runs had `ssd`. The numbers below are without it; every build has
    one variant more.
  - `parity` uses 136 of them (65 kernels), 52 occur only there.
  - `safe` and `normal` with DFlash2 use the same 165. `aggressive` uses 163
    of them and two that it shares with `fast`: in the full graph of the
    target model the state indices of the PLE convolution have the spacing 1.
  - `fast` uses 263, of which 104 alone: 52 context lengths of the SM75 short
    prefill in two kernels.
  - In mode `parity`, compared with the route
    `dflash2-fp8kv-4x262K-text-image`, 16 are added, 11 are dropped.
  - Differences from `max_model_len`: the block table has 250 instead of 126
    columns in `parity`, with DFlash2 228.
  - Differences from `max_num_seqs` = 2: `REQUEST_SCAN_SIZE` is 2 instead of
    4; the stride of the state indices in
    `get_aligned_state_indices_multi_group_kernel` is 2.
  - Unlike on the route 4x262K: pointers to state indices that are not aligned
    to 16 bytes, already at startup. Affected are the conv kernels (prefill
    and decode) and both kernels of the delta rule. `aligned_state_indices`
    has the shape [groups, `max_num_seqs`, 1]
    (`v1/worker/mamba_utils.py:1086-1117`); the row of group g begins at
    g · 2 · 4 bytes.
- `triton/rules.json`: values for six kernels, as in the route
  `dflash2-fp8kv-1x1M-text-image`, with source location. The rule for
  `logprob_token_ids` here also covers requests next to which another one asks
  for `top_logprobs`. In addition one rule for the PLE convolution, which is
  only needed with several requests and DFlash2
  (docs/rust-port/FINDINGS-PHASE6.md §11.3 and §13.3).
- `humming/`: 25 Humming kernels (`humming/README.md`), byte-identical with
  the route 4x262K. In addition `moe-tables.json`.

## Full build

`kernels-aot/build.sh` built on ki-rig without a GPU (2026-12-25, 10
processes, 3 minutes):
- 8 690 Triton variants, 239 MB of cubins: the 323 captured ones and 8 367 added by
  `enumerate.py`, in 21 kernels. 8 024 of them are context lengths of the short
  prefill (`_masked_softmax`, `_fill_selection_mask`, `fast` only);
- the 25 Humming kernels, all identical to the recording.

The test `triton_cache` (vllm-sys) checks the build: `TritonCache` selects
every reachable variant via its own arguments.

Not included are the variants of the QSA kernels for a KV block count that is
a multiple of 16: no recording had one. The port avoids such a count
(`aot_block_count` in `vllm-runner/src/rank.rs`).
