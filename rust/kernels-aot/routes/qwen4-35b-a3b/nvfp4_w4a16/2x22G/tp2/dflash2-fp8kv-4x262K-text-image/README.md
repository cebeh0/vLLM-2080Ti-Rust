<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

# Kernel recipe: qwen4-35b-a3b / nvfp4_w4a16 / 2x22G / tp2 / dflash2-fp8kv-4x262K-text-image

Route: profile `profiles/qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-4x262K-text-image.env`,
in v0.3.5-post8, where the kernels were captured, `profiles/2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-4x262K-text-image.env`

| Property | Value |
|---|---|
| Parallelism | TP2 |
| Speculative decoding | DFlash2 with n = 7 |
| KV cache | FP8 |
| max. context | 262 144 |
| max. batch tokens | 4096 |
| max. sequences | 4 |

The reference is v0.3.5-post8 (fork commit e2682f08c7a4), image
`vllm-2080ti:0.3.5-post8-vllm0.34.0`.

## Origin

Captured are the four modes of the launcher with DFlash2 (Phase 6, building
block 1) and the mode `parity` (Phase 5, building blocks 1 and 2). `parity` means:
- mode `safe` without speculative decoding (deviation A2 in
  `docs/rust-port/PHASE-PLAN.md`);
- prefix caching on as in the launcher, with `--mamba-cache-mode align`
  (decision 4 in `docs/rust-port/PLAN-PHASE5.md`);
- `rust/parity/routes.sh`, route `fp8kv4x`.

With `align` the reference sets the block size to 2 112 tokens, with DFlash2
to 2 304. Prefill chunks then end on a block boundary and are mostly one block
long instead of 4 096 tokens.

| Run | Mode | Requests (of which errors) |
|---|---|---|
| c7 (2026-12-21) | `parity`, all phases including `multi` | 189 (0) |
| c7b (2026-12-21) | likewise, with the whole sampling mix in `multi` | 191 (0) |
| c13 (2026-12-23) | `fast` with DFlash2, all phases | 229 (4) |
| c18 (2026-12-23) | `normal` with DFlash2, all phases | 229 (4) |
| c23 (2026-12-23) | `aggressive` with DFlash2, all phases | 229 (4) |
| c28 (2026-12-24) | `safe` with DFlash2, all phases | 229 (4) |

**The reference's launcher rejects the route with DFlash2 on ki-rig**, in all
four modes: the KV cache holds 821 495 to 898 302 tokens, 4 × 262 144 are
demanded. c13, c18, c23 and c28 therefore ran with the startup check turned
off (`rust/parity/allow_tight_kv.sh`, only in the parity copy;
`docs/rust-port/FINDINGS-PHASE6.md`, §4). This is not a shipped configuration.

The four errors per run are HTTP 400: the reference rejects `min_p` and
`logit_bias` with speculative decoding.

In `multi`, c7 sent only the first entries of the sampling mix together, as
many as `max_num_seqs`. c7b ran with the whole mix in groups of `max_num_seqs`
(Phase 5, building block 2). It yielded the same 131 specializations as c7,
all byte-identical with the reference cache, and the same 25 Humming kernels.

The phase `multi` of `capture/workload.py` sends up to four requests at the
same time. The schedule tape of c7 (`rust/parity/probes/`) shows:
- steps with 1 to 4 requests;
- 71 steps with prefill and decode together;
- up to four prefills in one step;
- seven prefix hits of 2 112 and 4 224 tokens.

The runs with DFlash2 have 4 603 to 4 732 steps each, of which 111 to 183 with
four requests and 49 to 62 with prefill and decode together.

The longest prompt has 262 080 tokens, with DFlash2 262 104.

## Contents

- `triton/specs.jsonl`: 310 specializations of 85 kernels, the same kernels
  as in the route `dflash2-fp8kv-1x1M-text-image`. Every one carries under
  `expected` the cache key and SHA-256 of the reference cubin. All 310 were
  in the reference cache and were byte-identical when rebuilt
  (`triton/build.py --require-reference`).
  - One of them came with Phase 7:
    `_lookup_ple_embedding_from_pinned_kernel` reads the rows of the N-gram
    table from RAM (`PLE_PLACEMENT=ram`, run c41 (`fast`), 2026-12-27). All
    other runs had `ssd`. The numbers below are without it; every build has
    one variant more.
  - `parity` uses 131 of them (65 kernels), 43 occur only there.
  - `safe` and `normal` with DFlash2 use the same 170. `aggressive` uses 168
    of them and two that it shares with `fast`: in the full graph of the
    target model the state indices of the PLE convolution have the spacing 1.
  - `fast` uses 259, of which 94 alone: 47 context lengths of the SM75 short
    prefill in two kernels.
  - In mode `parity`, compared with the route
    `dflash2-fp8kv-1x1M-text-image`, 27 are added, 12 are dropped.
  - Differences from `max_model_len`:
    - the QSA kernels compute with 126 instead of 498 columns of the block
      table (`parity`; with DFlash2 it is 114);
    - the split-K kernel additionally uses different tile counts.
  - Differences from `max_num_seqs` = 4:
    - integers that have the value 1 with one sequence (`max_num_reqs`,
      strides) Triton specializes as constants there, not here;
    - `REQUEST_SCAN_SIZE` is 4 instead of 1.
  - New in mode `parity` are the kernels for `align`:
    - block table;
    - state indices;
    - preparation and postprocessing of the Mamba states.

    In addition there are variants of the conv, PLE, QSA and top-p kernels
    with several requests.
- `triton/rules.json`: values for six kernels, as in the route
  `dflash2-fp8kv-1x1M-text-image`, with source location. The rule for
  `logprob_token_ids` here also covers requests next to which another one asks
  for `top_logprobs`. In addition one rule for the PLE convolution, which is
  only needed with several requests and DFlash2
  (docs/rust-port/FINDINGS-PHASE6.md §11.3 and §13.3).
- `humming/`: 25 Humming kernels (`humming/README.md`). In addition
  `moe-tables.json`.

## Full build

`kernels-aot/build.sh` built on ki-rig without a GPU (2026-12-25, 10
processes, 3 minutes):
- 8 679 Triton variants, 238 MB of cubins: the 309 captured ones and 8 370 added by
  `enumerate.py`, in 18 kernels. 8 034 of them are context lengths of the short
  prefill (`_masked_softmax`, `_fill_selection_mask`, `fast` only);
- the 25 Humming kernels, all identical to the recording.

The test `triton_cache` (vllm-sys) checks the build: `TritonCache` selects
every reachable variant via its own arguments.

Not included are the variants of the QSA kernels for a KV block count that is
a multiple of 16: no recording had one. The port avoids such a count
(`aot_block_count` in `vllm-runner/src/rank.rs`).
