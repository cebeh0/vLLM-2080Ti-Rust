<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

# Kernel recipe: qwen4-35b-a3b / nvfp4_w4a16 / 2x22G / tp2 / dflash2-fp8kv-3x300K-text-image

Route: profile `profiles/qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-3x300K-text-image.env`,
in v0.3.5-post8, where the kernels were captured, `profiles/2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-3x300K-text-image.env`

| Property | Value |
|---|---|
| Parallelism | TP2 |
| Speculative decoding | DFlash2 with n = 7 |
| KV cache | FP8 |
| max. context | 300 000 |
| max. batch tokens | 4096 |
| max. sequences | 3 |

The reference is v0.3.5-post8 (fork commit e2682f08c7a4), image
`vllm-2080ti:0.3.5-post8-vllm0.34.0`.

## Origin

Captured are the four modes of the launcher with DFlash2 (Phase 6, building
block 1) and the mode `parity` (Phase 5, building blocks 1 and 2). `parity` means:
- mode `safe` without speculative decoding (deviation A2 in
  `docs/rust-port/PHASE-PLAN.md`);
- prefix caching on as in the launcher, with `--mamba-cache-mode align`
  (decision 4 in `docs/rust-port/PLAN-PHASE5.md`);
- `rust/parity/routes.sh`, route `fp8kv3x`.

With `align` the reference sets the block size to 2 112 tokens, with DFlash2
to 2 304. Prefill chunks then end on a block boundary and are mostly one block
long instead of 4 096 tokens.

| Run | Mode | Requests (of which errors) |
|---|---|---|
| c8 (2026-12-21) | `parity`, all phases including `multi` | 166 (0) |
| c8b (2026-12-21) | likewise, with the whole sampling mix in `multi` | 169 (0) |
| c14 (2026-12-24) | `fast` with DFlash2, all phases | 202 (4) |
| c19 (2026-12-24) | `normal` with DFlash2, all phases | 202 (4) |
| c24 (2026-12-24) | `aggressive` with DFlash2, all phases | 202 (4) |
| c29 (2026-12-24) | `safe` with DFlash2, all phases | 202 (4) |

**The reference's launcher rejects the route with DFlash2 on ki-rig in
`normal` and `aggressive`**: the KV cache holds 870 689 and 855 172 tokens
there, 3 × 300 000 are demanded. In `fast` (924 137) and `safe` (929 310) it
accepts it. All four runs had the startup check turned off
(`rust/parity/allow_tight_kv.sh`, only in the parity copy;
`docs/rust-port/FINDINGS-PHASE6.md`, §4).

The four errors per run are HTTP 400: the reference rejects `min_p` and
`logit_bias` with speculative decoding.

In `multi`, c8 sent only the first entries of the sampling mix together, as
many as `max_num_seqs`. c8b ran with the whole mix in groups of `max_num_seqs`
(Phase 5, building block 2). It yielded the same 136 specializations as c8,
all byte-identical with the reference cache, and the same 25 Humming kernels.

The phase `multi` of `capture/workload.py` sends up to three requests at the
same time. The schedule tape of c8 (`rust/parity/probes/`) shows:
- steps with 1 to 3 requests;
- 61 steps with prefill and decode together;
- up to three prefills in one step;
- eight prefix hits of 2 112 and 4 224 tokens.

The runs with DFlash2 have 4 630 to 4 845 steps each, of which 237 to 263 with
three requests and 53 to 57 with prefill and decode together.

The longest prompt has 299 936 tokens, with DFlash2 299 960.

## Contents

- `triton/specs.jsonl`: 340 specializations of 85 kernels, the same kernels
  as in the route `dflash2-fp8kv-1x1M-text-image`. Every one carries under
  `expected` the cache key and SHA-256 of the reference cubin. All 340 were
  in the reference cache and were byte-identical when rebuilt
  (`triton/build.py --require-reference`).
  - One of them came with Phase 7:
    `_lookup_ple_embedding_from_pinned_kernel` reads the rows of the N-gram
    table from RAM (`PLE_PLACEMENT=ram`, run c38 (`fast`), 2026-12-27). All
    other runs had `ssd`. The numbers below are without it; every build has
    one variant more.
  - `parity` uses 136 of them (65 kernels), 48 occur only there.
  - `fast` uses 261, of which 98 alone: 49 context lengths of the SM75 short
    prefill in two kernels.
  - `safe` uses 169, `normal` 170, `aggressive` 185.
  - 21 variants of the QSA kernels occur only in `aggressive`. There the KV
    cache had 496 blocks, a multiple of 16, in the other runs not. Triton also
    specializes the block count on divisibility by 16.
  - In mode `parity`, compared with the route
    `dflash2-fp8kv-4x262K-text-image`, 18 are added, 13 are dropped.
  - Differences from `max_model_len`: the block table has 144 instead of 126
    columns in `parity`, with DFlash2 131. 144 is divisible by 16, therefore
    the strides of the QSA kernels carry the divisibility attribute here.
  - Differences from `max_num_seqs` = 3: the stride of the state indices in
    `get_aligned_state_indices_multi_group_kernel`.
  - Unlike on the route 4x262K: pointers to state indices that are not aligned
    to 16 bytes, already at startup. Affected are the conv kernels (prefill
    and decode) and both kernels of the delta rule.
    - This fits the storage of the indices: `aligned_state_indices` has the
      shape [groups, `max_num_seqs`, 1]
      (`v1/worker/mamba_utils.py:1086-1117`). The row of group g begins at
      g · 3 · 4 bytes.
    - With four sequences (route 4x262K) the offset is always divisible by 16,
      with three it is not.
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
- 8 740 Triton variants, 245 MB of cubins: the 339 captured ones and 8 401 added by
  `enumerate.py`, in 23 kernels. 8 030 of them are context lengths of the short
  prefill (`_masked_softmax`, `_fill_selection_mask`, `fast` only);
- the 25 Humming kernels, all identical to the recording.

The test `triton_cache` (vllm-sys) checks the build: `TritonCache` selects
every reachable variant via its own arguments.
