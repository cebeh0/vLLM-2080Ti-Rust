<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

# Kernel recipe: qwen4-35b-a3b / nvfp4_w4a16 / 2x22G / tp2 / dflash2-fp8kv-1x1M-text-image

Route: profile `profiles/qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-1x1M-text-image.env`,
in v0.3.5-post8, where the kernels were captured, `profiles/2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-1x1M-text-image.env`

| Property | Value |
|---|---|
| Parallelism | TP2 |
| Speculative decoding | DFlash2 with n = 7 |
| KV cache | FP8 |
| max. context | 1 048 576 |
| max. sequences | 1 |

The reference is v0.3.5-post8 (fork commit e2682f08c7a4), image
`vllm-2080ti:0.3.5-post8-vllm0.34.0`.

## Origin

Captured are the four modes of the launcher with DFlash2 and the mode
`parity`, all on ki-rig with `kernels-aot/capture/capture.sh`:

| Run | Mode | Requests (of which HTTP 400) |
|---|---|---|
| c1 | `safe` | 86 (2) |
| c2 | `fast` | 99 (2) |
| c2 | `normal` | 99 (2) |
| c2 | `aggressive` | 99 (2) |
| c3 | `parity` | 99 (0) |
| c4 | `parity`, only phases `sampling` and `chat` | 34 (0) |
| c10 | `parity` with prefix caching, all phases | 111 (0) |
| c17 (2026-12-24) | `fast`, shorter set | 73 (3) |
| c22 (2026-12-24) | `normal`, shorter set | 73 (3) |
| c27 (2026-12-24) | `aggressive`, shorter set | 73 (3) |
| c32 (2026-12-24) | `safe`, shorter set | 73 (3) |

c1 and c2 are from 2026-12-19.

The two HTTP 400 responses are the same in the runs c1 and c2: `min_p` and
`logit_bias`. The reference rejects both together with speculative decoding.
Run c1 still had the hook without Humming events. Its Humming cache has the
same 25 hashes and cubins as the other runs.

Run c3 (2026-12-20) is the parity reference of Phases 2 to 5: mode `safe`
without speculative decoding and without prefix caching (deviation A2 in
`docs/rust-port/PHASE-PLAN.md`). Its decode computes one token per step
instead of eight. This yields 32 variants that no other run reaches, in 14
kernels, among them the GDN decode
`fused_recurrent_gated_delta_rule_packed_decode_kernel`. No Humming kernels
are added.

Run c4 (2026-12-20) adds for Phase 3 the sampling paths that c1 to c3 did not
reach (`docs/rust-port/FINDINGS-PHASE3.md`, section 7):
- top-p without top-k, top-k without top-p and `min_p`, each with seed;
- `bad_words`, `allowed_token_ids`, `thinking_token_budget` and
  `logprob_token_ids`.

The route sets `--generation-config auto`. A request without `top_k` or
`top_p` therefore gets `top_k` 20 and `top_p` 0.95 from the checkpoint. Top-p
alone needs `top_k=0`, otherwise the combined filter always runs. This yields
8 new variants in 7 kernels, 6 of them not in the recipe so far:
- `_topp_sb_stats_kernel`, `_topp_sb_step_kernel` (2), `_topp_sb_mask_kernel`
  and another one of `_topk_topp_kernel`;
- `_thinking_budget_kernel`, `_update_committed_marker_cache_kernel`;
- `_fill_logprob_token_ids_kernel`.

No Humming kernels are added.

Run c10 (2026-12-22) is the reference as the port serves it from Phase 5 on:
mode `safe` without speculative decoding, but with the launcher's prefix
caching (`MAMBA_CACHE_MODE=align`, route `fp8kv1x` in
`rust/parity/routes.sh`). The longest prompt has 1 048 512 tokens. This yields
8 new variants in 8 kernels, all of which were already in the recipe. They
have two reasons:
- A block of the state groups has 2 112 tokens without DFlash2 instead of
  2 304, and per group there is one state slot instead of eight:
  `preprocess_mamba_align_fused_kernel`, `postprocess_mamba_fused_kernel`,
  `get_aligned_state_indices_multi_group_kernel` and
  `_mamba_align_block_table_kernel`.
- With one slot per group the state indices of the groups are 4 bytes apart.
  Triton compiles a separate variant for pointers that are not aligned to 16
  bytes: `_gather_initial_states_kernel`, `_causal_conv1d_fwd_kernel`,
  `_causal_conv1d_update_kernel` and
  `fused_recurrent_gated_delta_rule_packed_decode_kernel`.

No Humming kernels are added.

The runs c17, c22, c27 and c32 (Phase 6, building block 1) provide the MoE
dispatch tables of the four modes with DFlash2: c1 and c2 did not record them
yet. The shorter set has the phases `decode`, `prefix`, `sampling`, `chat`,
`spec` and `end`; the longest prompt has 1 048 536 tokens. In addition to
`min_p` and `logit_bias` there is `min_p` with seed as a third request that
the reference rejects with HTTP 400. This yields 7 new variants, all of which
`enumerate.py` had already added:
- three context lengths of the short prefill in two kernels (`fast`);
- one of `_topk_topp_kernel`, in all four modes.

## Contents

- `triton/specs.jsonl`: 305 specializations of 85 kernels. Every one carries
  under `expected` the cache key and SHA-256 of the reference cubin. All 305
  were in the reference cache and were byte-identical when rebuilt. `modes`
  and `phases` say in which mode and in which phase of the capture the variant
  occurred.
  - One of them came with Phase 7:
    `_lookup_ple_embedding_from_pinned_kernel` reads the rows of the N-gram
    table from RAM (`PLE_PLACEMENT=ram`, the runs c33 (`fast`) and c36
    (`normal`), 2026-12-27). All other runs had `ssd`. The numbers below are
    without it; every build has one variant more.
  - `parity` uses 123 of them (65 kernels), 40 occur only there.
  - `safe` uses 151, `normal` and `aggressive` 170 each, `fast` 247. Of these
    `fast` alone has 92: 46 context lengths of the SM75 short prefill in two
    kernels.
- `triton/rules.json`: values for six kernels, with source location. Two rules
  were added in Phase 6 (docs/rust-port/FINDINGS-PHASE6.md §13.3): the columns
  of `logprob_token_ids` and the rejection sampler on unfiltered logits.
- `humming/`: 25 Humming kernels, without `patch_cubin` (the route uses none
  of the patch modes).

`kernels-aot/build.sh` builds from it 8 458 Triton variants (2026-12-25, 244
MB of cubins, 3 minutes with 10 processes): the 304 captured ones and 8 154
added ones in 20 kernels. 8 036 of them are context lengths of the short
prefill (`_masked_softmax`, `_fill_selection_mask`, `fast` only). The test
`triton_cache` (vllm-sys) selects every reachable variant via its own
arguments.
