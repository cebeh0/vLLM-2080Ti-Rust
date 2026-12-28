# Findings Phase 2 – greedy with TP2, eager

Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
based on upstream vLLM. License: Apache-2.0.

As of: 2026-12-20. **Phase 2 is complete** (section 8). Parity over 50 prompts is reached (section 6). TP2 runs with one process per rank, as in the reference; this fixes the deadlock of the rank threads (section 7). By the user's decision, the replay test per module above the indexer budget is not made up later.

Reference:
- v0.3.5-post8, image `vllm-2080ti:0.3.5-post8-vllm0.34.0` (`sha256:094fb2f9366d…`)
- Host ki-rig, 2 × RTX 2080 Ti at 260 W, driver 580.196.07

**Parity reference** (PHASE-PLAN, deviation A2):
- Route `2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-1x1M-text-image`
- Mode `safe`, without spec decode and without prefix caching (section 2)
- This reference is not a validated route.
- Start via `rust/parity/server.sh`, arguments according to the server log:
  - `--dtype half --tensor-parallel-size 2 --enforce-eager`
  - `--kv-cache-dtype fp8 --quantization modelopt_mixed`
  - `--max-num-seqs 1 --max-num-batched-tokens 4096 --enable-chunked-prefill`
  - `--no-enable-prefix-caching`, `engram_config` with `disk_offload`
  - `gdn_prefill_backend: flashqla_legacy`
  - `sparse_indexer_topk_backend: auto`

## 1. Determinism of the reference: the reference differs from itself

PHASE-PLAN, Phase 2: "First: check reference against reference (determinism). If the reference differs from itself, I stop and document it." This case has occurred.

### Measurement

- Run `p2-ref-a`: one server process, two passes over all 50 prompts from `rust/parity/prompts.py`, one after the other.
- Each prompt runs as token IDs via `/v1/completions` with `temperature 0` and the top-20 logprobs of every output position.
- The comparison is made with `rust/parity/compare.py` at tolerance 0.

Result: 9 926 of 11 227 tokens equal, max. |Δlogprob| 3.28.

The dividing line is the context length:

| Context (prompt + output) | Prompts | Result |
|---|---|---|
| 68 … 1 838 tokens | 32 (22 short/raw, 10 medium) | **bitwise equal**: all token IDs and all top-20 logprobs |
| 2 525 … 256 100 tokens (prompt ≥ 2 269) | 18 | **different** in all 18 cases |

For the 18 differing prompts:

- The logprobs already differ at **output position 0**, that is, in the prefill. The top-1 token there is still the same in all 18 cases.
- At position 0, |Δlogprob| for the top-1 token is 0 to 0.018. Over the shared top-20 tokens it is up to 1.48 (long-32k). Up to 6 tokens change the top-20 set.
- The greedy sequence parts in 14 of the 18 prompts, after 2 to 202 tokens. Examples:
  - very-long-128k after 2 tokens
  - long-20k after 20
  - medium-09 after 202
- In 4 prompts the tokens stay equal, the logprobs do not: long-8k, long-12k, raw-repeat-4k, raw-repeat-9k.

| Prompt | Prompt tokens | first differing output position | max. \|Δlogprob\| position 0 (top-20) |
|---|---|---|---|
| medium-05 | 2 269 | 135 | 1.07 |
| medium-09 | 2 366 | 202 | 0.46 |
| medium-04 | 2 689 | 31 | 0.34 |
| long-4k | 4 035 | 52 | 0.77 |
| raw-repeat-4k | 4 160 | – | 0.48 |
| long-6k | 6 024 | 46 | 0.63 |
| long-8k | 8 026 | – | 1.36 |
| raw-repeat-9k | 9 280 | – | 0.27 |
| long-12k | 12 021 | – | 0.49 |
| long-16k | 16 032 | 31 | 0.79 |
| long-20k | 20 020 | 20 | 0.82 |
| long-24k | 24 027 | 47 | 0.69 |
| long-32k | 32 027 | 43 | 1.48 |
| long-40k | 40 032 | 31 | 0.23 |
| long-48k | 48 035 | 23 | 0.52 |
| very-long-64k | 64 029 | 16 | 0.91 |
| very-long-128k | 128 034 | 2 | 0.96 |
| very-long-256k | 256 036 | 4 | 0.69 |

### Cause

The limit lies between 1 838 and 2 269 tokens of context. In between lies the budget of the QSA indexer: `indexer_budget` = 2 048 tokens, `compress_ratio` 4, so 512 compressed blocks.

**Up to 2 048 tokens of context** all blocks are visible. The selection then has nothing to decide.

**Above that** `torch.ops._C.persistent_topk` selects 512 blocks.
- Call site: `vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py`, function `_topk`.
- `cooperative_topk` requires SM90, so on SM75 `persistent_topk` always runs.
- The Qwen4 QSA implementation does not read `sparse_indexer_topk_backend`. So there is no switch that selects another path.

The logit kernel before it (`_qsa_mqa_paged_prefill_kernel`, Triton) contains no atomics. It forms the scores as the sum of `max(q·k, 0)` over the heads. Where all heads are negative, the score is exactly 0. This produces many ties.

Standalone test of the op: `rust/parity/topk_determinism.py`, GPU 0, reference image, 50 calls each on the same input, k = 512.

| Rows × width | Scores | Order equal | Selection (set) equal |
|---|---|---|---|
| 64 × 1 024 | distinct | no | yes |
| 64 × 1 024 | ReLU (≈50 % zeros) | no | **no** |
| 64 × 1 024 | ReLU (≈70 % zeros) | no | **no** |
| 1 024 × 1 024 | distinct | no | yes |
| 1 024 × 1 024 | ReLU (≈50 % / 70 % zeros) | no | **no** |
| 64 × 4 096 | distinct | no | yes |
| 64 × 4 096 | ReLU (≈50 % / 70 % zeros) | no | **no** |
| 16 × 65 536 | distinct | no | yes |
| 16 × 65 536 | ReLU ≈50 % / ≈70 % zeros | no | yes / **no** |

So `persistent_topk` is non-deterministic on SM75 in two ways:

1. **Order.** The order of the selected blocks changes from call to call, even with unique scores. Attention over the selected tokens then accumulates in a different order.
2. **Selection.** With ties at the threshold, the selected set itself changes. Ties arise from the ReLU zeros.

It has not been isolated which of the two effects causes the measured differences in the model. At least the selection is a real difference in the computation and not only rounding.

### Consequence for the acceptance criterion

The criterion "token IDs exact under greedy, logits within the FP16 tolerance over 50 prompts" cannot be reached against this reference. The reference meets it against itself only for the 32 prompts up to 2 048 tokens of context.

A Rust forward with the same kernels calls the same `persistent_topk` from the prebuilt `_C` and inherits the same spread. Above 2 048 tokens it would be bitwise equal only with a deterministic selection. That would be a change to a kernel of the reference and needs an approval (Phase 0 decision: rewrite only with approval per kernel). Option A (below) has been decided.

### Options for the decision

**A – split the criterion by context (chosen on 2026-12-19)**
- Up to 2 048 tokens of context (32 prompts) the criterion stays unchanged: token IDs exact, logits within the FP16 tolerance. There the reference is bitwise equal against itself.
- Above that (18 prompts) a replay test per module checks. The Rust forward gets the block selection that the reference recorded in the tape, and with it has to hit the module outputs of the reference. This way the computation above the budget is compared deterministically without changing the reference.
- In addition there is an end-to-end comparison against the measured spread of the reference. Rust against reference must not differ more than reference against reference: first differing position and |Δlogprob| at position 0.

**B – deterministic selection for reference and port (parity patch)**
- `persistent_topk` gets a fixed tie-break and a sorted output, in a parity variant of the reference and in the port.
- After that the criterion applies over all 50 prompts.
- Drawback: the reference then computes differently from the shipped route. This is a repair that happens only with approval for this kernel.

**C – restrict the criterion to ≤ 2 048 tokens of context**
- Simple, but leaves the whole sparse path of QSA without proof of parity.

### Diagnostic run with fixed block selection

Option A presupposes that the reference is otherwise deterministic with a fixed block selection. The diagnostic run `p2-diag-fixed-topk` checks this. It is not a parity reference.

**Setup**
- Same server, same arguments and same prompts as run A, two passes one after the other.
- Only difference: `rust/parity/fixed_topk/sitecustomize.py` replaces `qsa_indexer._topk` with a selection that is fixed by its construction.
  - The 512 highest scores among the visible blocks are selected.
  - Every key is unique: with equal scores the smaller block index wins.
  - The output is sorted in ascending order.
- `rust/parity/fixed_topk/check.py` had checked the selection against `persistent_topk` on GPU 0 beforehand; all 30 checks passed.
  - Up to 512 visible blocks: the same entries as `persistent_topk`, ascending, the rest `-1`.
  - Above that with unique scores: the same set.
  - With ties: the same output 50 times, and it is a valid top-k selection.
- The hook ran in both TP processes: 237 568 calls and 9 125 308 rows each. 7 981 400 of them had more than 512 visible blocks.

**Result**

| Comparison | Prompts | Result |
|---|---|---|
| Pass 1 against pass 2 | 50 | **bitwise equal**: 11 227 of 11 227 tokens, max. \|Δlogprob\| 0, also very-long-256k |
| Pass 1 against run A, context ≤ 2 048 | 32 | **bitwise equal** |
| Pass 1 against run A, context > 2 048 | 18 | different, as expected, because run A had the scattering selection; in 5 of them equal tokens |

The runtime is practically the same: 1 154 and 1 156 s per pass against 1 174 s in run A. Only very-long-256k takes 129.5 instead of 120.5 s.

**Conclusions**
- The block selection of `persistent_topk` is the **only** source of the spread within one server run. With a fixed selection the reference computes bitwise equal above the budget as well.
- The replay test of option A therefore holds. If the Rust forward gets the recorded selection of the reference, the rest of the sparse path can be compared exactly against the reference.
- The tape records what is needed for this: the event `topk` and, with `dump`, `block_indices` and `visible_blocks` per call. The tape run `p2-tape` recorded them for medium-04, raw-repeat-9k and, from step 15, for very-long-64k. The replay test with them has passed (section 3, `vllm-runner`).

### Decision

Option A, chosen on 2026-12-19, entered in the PHASE-PLAN as deviation A6.
- Up to 2 048 tokens of context the criterion applies unchanged.
- Above that the replay test per module with the recorded block selection and the end-to-end comparison against the spread of the reference apply.
- The reference stays unchanged. `persistent_topk` is replaced neither in the reference nor in the port.

### Determinism across a restart (run B)

Run `p2-ref-b` started a fresh server with the same arguments on 2026-12-20. One pass over the 50 prompts ran without the hook, total runtime 1 143 s.

| Comparison | Prompts | Result |
|---|---|---|
| Run B against run A (both passes), context ≤ 2 048 | 32 | **bitwise equal** |
| Run B against run A, context > 2 048 | 18 | different, as within run A |

So up to 2 048 tokens of context the reference is bitwise equal across a restart as well. The criterion for this range therefore applies unchanged.

### Spread of the reference above 2 048 tokens

The end-to-end comparison of option A is based on three samples: run A, pass 1 and 2, and run B. For each prompt the table states:
- the first output position at which the token sequences part, for the pairs A1/A2, A1/B and A2/B (`–` means equal over the whole output);
- the largest difference at output position 0, over the shared top-20 tokens and for the top-1 token.

| Prompt | Prompt tokens | first parting A1A2 / A1B / A2B | max. \|Δlogprob\| pos. 0, top-20 | max. \|Δlogprob\| pos. 0, top-1 |
|---|---|---|---|---|
| medium-04 | 2 689 | 31 / 19 / 19 | 0.453 | 0.0004 |
| medium-05 | 2 269 | 135 / 135 / 185 | 1.624 | 0.0012 |
| medium-09 | 2 366 | 202 / 70 / 70 | 0.631 | 0.0094 |
| long-4k | 4 035 | 52 / 32 / 32 | 0.773 | 0.0000 |
| long-6k | 6 024 | 46 / 46 / 64 | 2.007 | 0.0006 |
| long-8k | 8 026 | – / – / – | 1.366 | 0.0183 |
| long-12k | 12 021 | – / 76 / 76 | 1.039 | 0.0002 |
| long-16k | 16 032 | 31 / 31 / 63 | 1.390 | 0.0002 |
| long-20k | 20 020 | 20 / 5 / 5 | 0.824 | 0.0091 |
| long-24k | 24 027 | 47 / 48 / 47 | 1.171 | 0.0012 |
| long-32k | 32 027 | 43 / 42 / 42 | 1.484 | 0.0011 |
| long-40k | 40 032 | 31 / 31 / 46 | 0.498 | 0.0023 |
| long-48k | 48 035 | 23 / 20 / 20 | 0.633 | 0.0006 |
| very-long-64k | 64 029 | 16 / 16 / – | 0.906 | 0.0009 |
| very-long-128k | 128 034 | 2 / 2 / – | 0.964 | 0.0035 |
| very-long-256k | 256 036 | 4 / – / 4 | 1.437 | 0.0004 |
| raw-repeat-4k | 4 160 | – / – / – | 0.484 | 0.0004 |
| raw-repeat-9k | 9 280 | – / – / – | 0.406 | 0.0001 |

Three samples give only a rough bound. The top-1 token at position 0 is the same in all 54 pairs, with |Δlogprob| ≤ 0.019. The first parting of the sequences varies strongly per prompt: for long-20k between 5 and 20, for very-long-128k after 2 tokens or not at all.

The end-to-end comparison therefore remains an additional check. The proof for this range is the replay test.

### Open

- Which of the two effects (order or selection) causes the differences without the hook. The diagnostic run fixes both at once. For option A the distinction is not needed.

## 2. A further deviation of the parity reference: prefix caching off

The parity reference runs with `DISABLE_PREFIX_CACHING=1`. With prefix caching, the mamba align mode cuts the chunks of the prefill at other places. The GDN states then arise in other steps, depending on what is in the cache. So the result of a prompt can depend on which prompts ran before it. This follows from the code and has not been measured.

This deviation comes in addition to A2 and applies to Phases 2 to 5. Prefix caching belongs to Phase 5 (scheduler) and is to be checked there against the reference with prefix caching.

## 3. Building blocks so far (branch `rust-port/phase2-greedy`)

- **`vllm-loader`**: reads safetensors files and the checkpoint index of the route (124 267 tensors), also row-wise slices. Checks header, offsets, gaps and overlaps.
  - Test against `safetensors`/torch in the image via SHA-256 of about 40 samples of the route checkpoint.
- **`vllm-sys`**: operator arguments for tensor lists, `Tensor?[]`, `Device`, `ScalarType`, number and bool lists. Undefined tensors come back as `None`.
- **`TritonCache`**: selects the AOT variant of a Triton kernel from the launch arguments, by the rules of Triton's binder 3.8 (specialization, annotations, `do_not_specialize`).
  - A missing variant is a hard error.
  - Over the full route build, 8 344 of 8 345 variants are selected by their own arguments. Triton cannot reach the one remaining variant: `enumerate.py` combines the divisibility for a parameter with `do_not_specialize_on_alignment`.
- **Parity tools** (`rust/parity`):
  - 50 prompts, reference client, comparison
  - Op tape of the reference forward: aten and custom ops, Triton launches, calls of the fork extensions, block selection of the QSA indexer, module outputs, weight hashes
  - Diagnostic hook with fixed block selection (`fixed_topk/`), loaded via `RUSTPORT_SITE_HOOK` by `run_reference.sh`
  - `tape_summary.py` for evaluation
  - The recording does not change the computation (section 4).
- **Capture mode `parity`** (`kernels-aot/capture/capture.sh`): captures the Triton and Humming kernels of the parity reference, whose decode path without spec decode no DFlash2 mode reaches.
- **`vllm-model`** (Qwen4-Exp text model of the route):
  - `TextConfig` with the defaults of transformers `Qwen4ExpTextConfig` and the checks of `validate_architecture`.
  - Weights of one TP rank (`WeightLoader`, `ModelWeights`) like the loader of the reference: the same shards and fusions, bf16 → fp16 via `param.copy_` from the host, NVFP4 experts with the Humming kernel `weight_repack_nk` from the kernels-aot output and the permutation of the group scales, rotary cache on the GPU with the same libtorch ops.
  - Test `weights_match_reference`: both ranks load 12.4 GiB each in about 24 s. All 966 tensors per rank match the weight manifest of `p2-tape` in shape, strides, dtype and SHA-256. Not compared: aliases, `visual.*` and the disabled input scales of the experts, which the forward does not read.
  - An observer of the runtime hands out module outputs under the module names of the reference. Bitwise equal with the dumps of short-sky-blue (prefill): the embedding on both ranks including the all-reduce, the HC mix of layer 0 (`input_mix_weight_down_block_inject`, `input_mix_weight_up`) and the GDN projections `in_proj_qkvz` and `in_proj_ba`.
  - GDN linear attention (`gdn.rs`) with prefill (conv, post-conv, legacy FlashQLA, fetching and writing back the state) and decode (conv update, packed recurrent decode). The state lies in the KV pages (`GdnState::in_pages`); the test takes the layout of the tape run: 668 blocks of 12 165 120 bytes, conv state of layer 0 at the start of the page, SSM state directly behind it, request in block 1. Building block 9 settles how this layout arises for all layers.
  - Text model (`TextModel` in `model.rs`): `Qwen4ExpModel.forward` of one rank from `ModelWeights`. It comprises the embedding with all-reduce, the n-gram embedding of the PLE layers, all 40 decoder layers with the delayed HC combine, the end mixer and `lm_head`. A step gets the inputs of the model runner (`ModelStep`) and the KV views of each layer (`LayerCache`).
  - Test `text_model_matches_reference_on_both_ranks` (`tests/model.rs`, replaces `tests/layers.rs`): the whole model from the token ids to the greedy token over all four steps of the tape. These are the prefill (28 tokens) and three decode steps, each on the states and caches of the steps before.
    - The KV pages have the layout of the tape run. The offsets of the later layers match the tape arguments (GDN 36 to 38, QSA 35 and 39).
    - On both ranks all dumped modules are bitwise equal: 748 in the prefill, 718 per decode step. These include the embedding, all layers, the end mixer and the logits.
    - The greedy tokens `[760, 1156, 16561, 264]` are the served ones.
    - Runtime about 29 s, most of it loading the weights. The weights (12.4 GiB) and the 668 KV pages (7.6 GiB) fit on either GPU.
    - The test still derives the layout from the tape. Deriving it from the configuration belongs to building block 9.
  - PLE layer (`ple.rs`, layer 1): `kv_proj`, `_ple_gate_kernel`, `_ple_conv_kernel`, in the prefill `_ple_conv_writeback_kernel`. The conv state lies in the PLE page. Layer 1 carries the PLE with id 2, because `ple_layer_ids` counts from 1.
  - N-gram embedding (`ngram.rs`, Engram disk offload as in the reference): `_ple_ngram_ids_kernel` hashes on the GPU. The distinct row ids go to the host and are read by `pread` from the 128 FP8 shards of the checkpoint. The n-gram context is the two tokens of the request before the step, EOS for negative positions.
  - Correction in `vllm-sys`: a Triton bool that is not a constexpr (`i1`/`u1`) is a kernel parameter of one byte. `driver.c` stores it as int32, but `cuLaunchKernel` copies only one byte. The port now passes one byte; before, the launcher rejected `_ple_conv_kernel`.
  - QSA attention (`qsa.rs`, layers 3, 7, …, 39) on the path of the reference with fp16 and FP8 KV on SM75. The steps:
    - `qkv_proj` with fused indexer projection, then `_fused_qk_rmsnorm_rope_gate_kernel`.
    - The unfused indexer: FlashInfer `gemma_rmsnorm` and `triton_mrope` on queries and compressed keys, the compression by 4 over the raw key ring, three cache stores, block scores (prefill in row chunks with TP row splitting from 16 384 tokens of context, decode over all columns), `_C::persistent_topk` and the expansion to token indices.
    - `reshape_and_cache_flash`, split-k sparse attention with merge and sigmoid gate, `o_proj`, all-reduce.
    - The three caches are views of the KV pages. The metadata of a request follows `_build_qsa_metadata_kernel`. The positions are the view `[3, n]` of the buffer `[3, 4097]`; the row stride 4097 enters the specialization of the kernels.
    - The SM75 tables of `_select_config`, `_decode_kernel_launch` and of the logits width have unit tests with the values from the tapes.
    - Not ported, because off on the route: the fused prepare (bf16 only), DCP and the switches of mode `fast`.
  - End of the model (`model.rs`): end mixer (`hyper_connection_mixer`, GatedResidual without combine weight), `hidden[logits_indices]`, `lm_head`, all-gather of the logits. Test `model_tail_matches_reference_on_both_ranks` (`tests/tail.rs`): starting from the dump of layer 39, end mixer, `language_model.model` and the logits (248 320) in steps 1 and 2 are bitwise equal on both ranks.
  - Greedy selection and logprobs (`sampler.rs`): `gumbel_sample` without applying temperature (at temperature 0 the first maximum) and `compute_topk_scores` in mode `raw_logprobs`, with the four Triton kernels of the reference and `aten::topk`. Test `greedy_tokens_and_logprobs_match_the_served_ones` (`tests/sample.rs`): from the dumped logits of all four steps, the token and the 20 top logprobs match the server response of the reference exactly on both ranks.
  - Gap in the model test: no decode step of short-sky-blue completes a group of 4 (positions 28 to 30). Closed by the replay test (`vllm-runner`): medium-04 completes the group 2 688 … 2 691 in the third decode step with keys of earlier steps from the ring, bitwise equal.
  - Pitfall: every reference worker sets the device of its process with `torch.cuda.set_device`. In the port every rank has to set it itself (`cuda::set_device`); at that time the ranks ran as threads of one process. The FlashQLA operator has no device guard; without a set device, rank 1 ran on cuda:0, and the all-reduce after it waited forever. `TpCommunicator::new` and `Runtime::new` now check the device.
  - MoE block (`moe.rs`): shared expert with sigmoid gate, router, `topk_softmax`, `moe_align_block_size`, the w13 and w2 GEMM and `process_input` via the Humming launcher of the reference, `moe_fused_mul_sum`, sum with the shared expert and one all-reduce. The w2 GEMM applies the router weights (routed output scale, forced on SM75), so the sum is unweighted.
  - Humming builds the dispatch tables (kernel and SM count per range of `valid_shape_m`) at startup with its SM75 heuristic. The port takes them over as route data (`kernels-aot/…/humming/moe-tables.json`), read from the op tapes with `kernels-aot/humming/moe_tables.py`: 4080 launches, the same tables everywhere. Only mode `parity` is captured; the heuristic itself is not ported. Other modes need their own tables (Phase 6).
  - MoE above 230 tokens: from `valid_shape_m` > 1840, that is, more than 230 tokens per step, the tables take other kernels with block sizes 16 to 64. The model test covers only 28 and 1 tokens; the replay test (`vllm-runner`) covers steps of 2 689, 4 096 and 1 088 tokens bitwise equal. The shared expert runs on the main stream in the port, in the reference on a side stream up to 256 tokens; same kernels, same bits.
- **`vllm-runner`** (model runner of the parity route, one request after the other):
  - KV layout from the configuration (`kv_cache.rs`) like the planner of the reference:
    - Block size 2 112 after `_align_hybrid_block_size`; the mamba pages are padded to the attention page (1 081 344 bytes).
    - Six groups after `_get_packed_kv_cache_groups`: GDN in three groups (layer `L` in group `L % 4`), PLE, QSA rings, QSA compressed and main KV.
    - Placement after `_place_cache_groups`: block width 12 165 120 bytes, table width 498.
    - Test `layout_matches_the_tape_run`: groups, all 40 layer offsets and the 29 zero segments match the tape.
    - The reference measures `num_blocks` from the free memory after profiling. The layout does not depend on it; tests and parity program take the 668 of the tape run.
  - Block allocation (`blocks.rs`) like the KV cache manager without prefix caching: one pool, block 0 as null block, `popleft_n` per group in group order, release per group backwards to the front of the queue. The test reproduces the block lists of all four tape prompts, including the handovers between the requests.
  - New attention blocks are zeroed by the kernel of the reference, `_zero_kv_blocks_kernel` (AOT), with the segments of the `KVBlockZeroer`, before the forward of the step. It does not zero the GDN, PLE and ring blocks, as in the reference.
  - Greedy loop (`runner.rs`):
    - Chunks of `min(rest, 4096)` tokens, then one token per step. `is_prefilling` is cleared for a last one-token chunk (`prefill_runs_as_decode`).
    - Selection only after the last prompt chunk. The reference computes the logits of earlier chunks and discards them.
    - Stop criteria after `check_stop`: `<|im_end|>` (248046) from `tokenizer_config.json`, the further EOS ids from `generation_config.json` (248044), then `max_tokens` and `max_model_len`.
    - Logprobs as served: the selected token first, then the top 20 without repetition, limited to −9999.
  - Correction in `ple.rs`: a step of one token is a decode for the short conv builder only if tokens have already been computed. A whole one-token prompt (raw-single) runs as prefill.
  - On the host instead of on the GPU, the port computes the integer inputs and the bookkeeping that eleven Triton kernels of model runner v2 write in the reference:
    - for the inputs `_prepare_pos_seq_lens_kernel`, `_combine_sampled_and_draft_tokens_kernel`, `_gather_block_tables_kernel`, `_compute_slot_mappings_kernel`, `_build_qsa_metadata_kernel`, `_prepare_rope_positions_kernel`, `_prepare_prefill_inputs_kernel` and `_apply_write_kernel`;
    - for the bookkeeping after the selection `_get_num_sampled_and_rejected_kernel`, `_post_update_kernel` and `_scatter_num_accepted_kernel`.
    - These are the same values (token ids, positions, slots, block tables, counters), without floating-point computation. Shown by the bitwise equal results below.
    - The rest of the forward launches the same kernels as the reference: compared with the Triton launches of the tapes, only these eleven are missing in the port.
  - Test `runner_reproduces_the_tape_run` (both ranks, the four prompts of the tape run in its order on a fresh pool):
    - All tokens equal the server response: 28, 2 689, 9 280 tokens in three chunks and 64 029 tokens in sixteen chunks.
    - short-sky-blue (context up to 2 048) also delivers the top-20 logprobs bitwise equal.
    - Above that, `persistent_topk` scatters as in the reference. At position 0 the difference to the tape run was 0.27 to 0.97 in two runs, within the range of the reference against the tape run (0.29 to 0.94).
    - About 50 s.
  - Replay test `runner_reproduces_the_tape_run_with_its_block_selections` (`tests/replay.rs`, option A from section 1):
    - `Runtime::set_topk_replay` puts the recorded block selections in the place of `persistent_topk`, per rank in call order, after the visible blocks of each call are checked.
    - The three prompts recorded from the first step run. On both ranks, tokens and top-20 logprobs of short-sky-blue, medium-04 and raw-repeat-9k are bitwise equal to the server response; all 40, 40 and 50 selections were consumed.
    - With this the sparse path above the indexer budget is checked, as are chunked prefill across block boundaries and the reuse of blocks of an earlier request.
    - very-long-64k is recorded only from step 15 and cannot be replayed from the start.

## 4. Active paths of the parity reference (tape run `p2-tape`)

Run with `rust/parity/run_tape.sh` and the standard plan:
- short-sky-blue (28 tokens) with module outputs and weight hashes;
- medium-04 (2 689), raw-repeat-9k (9 280) and very-long-64k (64 029) with the block selection of the QSA indexer, without module outputs.

This gives 68 recordings: forward and sampling per step and rank.

### The recording is computationally neutral

| Prompt | Tokens as in run A | Logprobs |
|---|---|---|
| short-sky-blue | yes | bitwise equal |
| medium-04 | yes | up to 0.89 difference |
| raw-repeat-9k | yes | up to 0.45 difference |
| very-long-64k | yes | up to 0.38 difference |

The three long prompts are above 2 048 tokens. Their differences stay within the spread of the reference (section 1, up to 1.48).

Two errors of the hook had to be fixed beforehand (commit ff3fdf8856):
- **Recursion:** the dispatch mode called custom ops with the mode active again and intercepted them itself without end.
- **Fake kernels:** the registry of the Python kernels took the fake implementations, which `_register_fake` also enters via `Library.impl`. As a result `vllm::moe_forward_shared` and `vllm::all_reduce` ran only as `empty_like`.

### Sequence of one step (rank 0, rank 1 the same)

| Section | Calls |
|---|---|
| Inputs (model runner v2) | Triton: `_prepare_pos_seq_lens_kernel`, `_combine_sampled_and_draft_tokens_kernel`, `_gather_block_tables_kernel`, `_compute_slot_mappings_kernel`, `_build_qsa_metadata_kernel` (2×), `_prepare_rope_positions_kernel`. Only in the prefill additionally `_prepare_prefill_inputs_kernel`, `_apply_write_kernel`, `_zero_kv_blocks_kernel`. |
| Embedding | `_C::vocab_parallel_embedding`, all-reduce, `_ple_ngram_ids_kernel` |
| HC (2× per layer and at the end) | Linear, `_hc_silu_kernel`, Linear, `_hc_gate_mix_kernel`. Norm: `_grouped_gemma_rmsnorm_kernel` (layer 0), `_hc_combine_norm_kernel`, `_hc_combine_kernel` (layer 1). |
| PLE (layer 1) | N-gram embedding, `kv_proj`, `_ple_gate_kernel`, `_ple_conv_kernel`, in the prefill `_ple_conv_writeback_kernel` |
| GDN (30 layers) | `in_proj_qkvz`, `in_proj_ba`, then `vllm::qwen_gdn_attention_core`:<br>– Prefill: `_causal_conv1d_fwd_kernel`, `_fused_post_conv_kernel`, `_gather_initial_states_kernel`, `flash_qla_legacy_gdn.gdn_forward` (via `vllm_sm75_flashqla.chunk_gated_delta_rule_fwd_legacy`), `_scatter_states_kernel`<br>– Decode: `_causal_conv1d_update_kernel`, `fused_recurrent_gated_delta_rule_packed_decode_kernel`<br>Then `vllm::fla_rms_norm_gated` (`layer_norm_fwd_kernel`), `out_proj`, all-reduce. |
| QSA (layers 3, 7, …, 39) | `qkv_proj`, `_fused_qk_rmsnorm_rope_gate_kernel`.<br>Indexer: FlashInfer `gemma_rmsnorm` (2×), `_triton_mrope_forward` (2×), `_compress_qsa_groups_kernel`, `_store_qsa_rows_kernel` (3×), then `_qsa_mqa_paged_prefill_kernel` (prefill) or `_qsa_mqa_paged_uniform_kernel` (decode), `_C::persistent_topk`, `_expand_qsa_indices_kernel`.<br>Then `_C_cache_ops::reshape_and_cache_flash` (FP8 KV), `_qsa_sparse_paged_gqa_splitk_kernel`, `_qsa_merge_splitk_kernel` (not in every step), `o_proj`, all-reduce. |
| MoE (40 layers) | `vllm::moe_forward_shared`:<br>– Shared expert: `gate_up_proj`, `_C::silu_and_mul`, `down_proj`, `shared_expert_gate`<br>– Router gate, `_moe_C::topk_softmax`, `_moe_C::moe_align_block_size`<br>– Humming `launch_process_input` and 2× `launch_kernel` (NVFP4 experts)<br>– `moe_fused_mul_sum_kernel`, all-reduce |
| Logits and selection | `lm_head` (`aten::linear`), `vllm::all_gather` (NCCL AllGather, ring).<br>Triton: `_gumbel_sample_kernel`, `_gumbel_combine_kernel`, `_topk_log_softmax_kernel`, `_ranks_kernel`, `_get_num_sampled_and_rejected_kernel`, `_post_update_kernel`, `_scatter_num_accepted_kernel`.<br>`aten::topk` for the logprobs. |

Linear layers run as `aten::linear`, that is, via cuBLAS and cuBLASLt. In the prefill of short-sky-blue these are 433 calls with 1 956 CUDA kernel launches.

### What the all-reduce selects

Every all-reduce concerns `[tokens, 2048]` in FP16. `vllm::all_reduce` selects by size (`custom_all_reduce.py`, `should_custom_ar`):
- **Below 8 MiB, that is, up to 2 047 tokens:** `_C_custom_ar::all_reduce` with the kernel `cross_device_reduce_1stage<__half, 2>`. This applies to decode and short prefills.
- **From 8 MiB:** NCCL 2.31.2 with `ncclDevKernel_AllReduce_f16_RING`. This applies to the prefill chunks of medium-04, raw-repeat-9k and very-long-64k.

The TP group of the reference reports `Using ['CUSTOM', 'PYNCCL'] all-reduce backends`. Further facts:
- **PCIe IPC backend.** `tools/docker_runtime.sh` sets `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1` only for the flash-next routes and some TP4 profiles. If the variable is set, `FLASHINFER_PCIE_IPC` is added as the first backend. The first run of the golden test, which set it wrongly, showed this. The parity reference runs without it.
- **NVLink.** The two GPUs are connected via NVLink (`nvidia-smi topo -m`: NV2). That is why `fully_connected` is true.
- **Sizes.** The custom AR has `max_size` = 8 MiB, a pre-registered buffer of 16 MiB and 8 MiB `rank_data`.

### Gap in the AOT recipe

The recordings contain 41 Triton kernels. One of them is missing in the recipe of the route: `fused_recurrent_gated_delta_rule_packed_decode_kernel`, the GDN decode without spec decode.

The reason: all capture runs ran with DFlash2, and there the decode takes `fused_sigmoid_gating_delta_rule_update_kernel`. The kernel is in the Triton cache of the reference. The new capture mode `parity` captures the parity reference with the same load.

Result of run `c3-parity` (2026-12-20):
- 99 requests, none rejected.
- 32 Triton variants that no DFlash2 mode reaches, in 14 kernels. The decode computes one token per step instead of eight. That is why kernels that were already in the recipe also need new specializations, for example `_qsa_sparse_paged_gqa_splitk_kernel` (7) and `_store_qsa_rows_kernel` (9).
- Without this run, `TritonCache` would have aborted the decode of the parity reference with an error, because missing variants are a hard error.
- No new Humming kernels. The parity reference uses the same 25.

The recipe now has 281 captured specializations in 78 kernels. All 281, rebuilt, are byte-identical to the reference cache, the 249 previous ones are unchanged. The full route build has 8 422 variants. Of these, 8 421 select themselves, the one remaining is unreachable as before (section 3).

## 5. Port plan per building block

| # | Building block | Way in the port | State | Check |
|---|---|---|---|---|
| 1 | aten ops: linear via cuBLAS/cuBLASLt, elementwise ops, indexing, `topk` | libtorch dispatcher (`vllm_sys::Operator`). Same libtorch 2.14.0+cu130, hence the same cuBLAS heuristic. | present (Phase 1) | module outputs |
| 2 | vLLM custom ops `_C`, `_C_cache_ops`, `_C_custom_ar`, `_moe_C` | prebuilt from the image | present, schemas checked (Phase 1) | module outputs |
| 3 | Humming, NVFP4 experts | launcher from the image, AOT cubins | present (Phase 1). `c3-parity` brings no new kernels. | module outputs |
| 4 | Triton, 41 kernels | `TritonCache` | present, recipe extended by `c3-parity` | golden test of the variant selection against Python |
| 5 | FlashInfer `gemma_rmsnorm` | AOT module `norm` (`vllm_sys::flashinfer`) | present (Phase 1), machine code checked | module outputs |
| 6 | GDN prefill `flash_qla_legacy_gdn` | `tools/flashqla_sm75_patches/gdn_forward.cu` (MIT) without the pybind11 block as its own `libvllm_sm75_flashqla.so`, operators `sm75_flashqla::`. A separate library is needed because `gdn_checkpoints.cu` defines the same host functions. The Python wrapper `sm_legacy.py` only checks inputs and sets the default value of `scale`; it comes with the GDN module (building block 8). | kernel present. Machine code equal to the image; three golden cases with the shapes of the route bitwise equal (`tests/fork_ops.rs`). | machine code, results bitwise equal with the pybind11 module, module outputs |
| 7 | TP2 communication | One process per rank as in the reference (`vllm_sys::dist::run_ranks`, since section 7; before that one thread per rank). The custom AR runs via the `_C_custom_ar` operators of the image, with the same buffer sizes, `init_custom_ar` and `register_buffer`, the buffers via CUDA IPC handles as in the reference. NCCL 2.31.2 comes from the image (sha256 checked) and is called as in pynccl: all-reduce from 8 MiB, all-gather of the logits. The choice of the backend follows `cuda_communicator.py`. Brought forward because of A1 from Phase 4. | present. Golden test against the TP group of the reference with two worker processes (`tests/tp_comm.rs`): same backends, same choice per input, all 15 cases bitwise equal on both ranks (all-reduce below and from 8 MiB, FP32, BF16, odd size, all-gather of the logits). The deadlock of the thread variant is fixed with one process per rank (section 7). | module outputs of both ranks |
| 8 | Model forward | Port from `vllm/models/qwen4_exp/…`: HC, PLE, GDN with state management (gather and scatter), QSA with indexer and metadata, MoE sequence. Plus loading and preparing the weights (TP split, NVFP4 layout). | present: weights of both ranks bitwise equal to the manifest. The whole text model (`TextModel`) is bitwise equal to the dumps in the prefill and three decode steps, from the embedding to the logits; the greedy tokens are the served ones (`tests/model.rs`). The ring compression across a step boundary and the MoE table rows above 230 tokens are checked by the replay test (section 3). | module outputs per module (tape flag `d`) |
| 9 | Inputs of model runner v2 | Port (`vllm-runner`): KV layout from the configuration, block allocation, zeroing of new blocks with the AOT kernel of the reference, chunked prefill, positions, slots and metadata on the host instead of with eleven Triton kernels (section 3) | present: layout equal to the tape; the four tape prompts deliver the served tokens, up to 2 048 tokens of context also the logprobs bitwise equal (`tests/runner.rs`) | layout against the tape arguments, tokens and logprobs |
| 10 | Greedy selection and logprobs | Port: Gumbel kernels at temperature 0, `topk_log_softmax`, ranks | present: tokens and top-20 logprobs from the dumped logits exactly equal to the server response (`tests/sample.rs`). The bookkeeping after the selection (`_post_update_kernel` and others) is computed by the runner on the host (building block 9). | tokens and logprobs |
| 11 | QSA block selection above 2 048 tokens (A6) | `persistent_topk` as in the reference. Replay test: feed in the recorded block selection (tape flag `k`) via `Runtime::set_topk_replay`; only in tests. | present: with the selection of the tape run, tokens and top-20 logprobs of medium-04 (2 689 tokens) and raw-repeat-9k (9 280 tokens) are bitwise equal on both ranks (`tests/replay.rs`). | replay test |

### Order

1. ~~Close the kernel gaps: building block 6 and the recipe with `c3-parity`.~~ Done on 2026-12-20.
2. ~~TP2 communication (building block 7), because every layer needs it.~~ Done on 2026-12-20.
3. ~~Load weights and check the forward module by module against the outputs of short-sky-blue, in the prefill and in the decode.~~ Done on 2026-12-20: all kinds of modules, then the whole text model over all 40 layers to the greedy token.
4. ~~Runner inputs and greedy loop, then the parity over 50 prompts and the replay test.~~ Done on 2026-12-20 (section 6).
5. ~~Fix the deadlock of the rank threads (section 7).~~ Done on 2026-12-20 with one process per rank.

## 6. Parity over 50 prompts (run `p2-rust-a`)

The run took place on 2026-12-20 on ki-rig, with both GPUs at 260 W. It used the program `rustport-parity` (`vllm-runner`, release build) with the settings of the parity server:
- TP2 with one thread per rank,
- one request after the other, chunks of 4 096 tokens,
- `max_model_len` 1 048 576, 20 logprobs,
- 668 KV blocks as in the tape run.

The requests (prompt token ids, `max_tokens`, `ignore_eos`) come from `p2-ref-a/pass-1.jsonl`. It was evaluated with `rust/parity/spread.py` against the three reference samples A1, A2 (run A, pass 1 and 2) and B (run B after restart).

**Up to 2 048 tokens of context: 32 of 32 prompts bitwise equal.** Output tokens and top-20 logprobs of all positions are equal to A1, A2 and B. Among them are the one-token prompt raw-single, raw-story without chat template, multi-turn dialog, system prompt and all prompts with a stop by EOS. The criterion (tokens exact, logits within the FP16 tolerance) is thus more than met.

**Above 2 048 tokens of context: 18 prompts, compared with the spread of the reference.** The port counts as a fourth sample. For each prompt, the distances of the three reference pairs stand against the distances of the port to A1, A2 and B:

| Prompt | Context | max \|Δlogprob\| pos. 0, reference pairs | same, port against references | first parting, reference pairs | same, port against references |
|---|---|---|---|---|---|
| medium-04 | 2 945 | 0.336–0.453 | 0.382–0.616 | 19–31 | 13 |
| medium-05 | 2 525 | 1.071–1.624 | 1.043–1.870 | 135–185 | 80 |
| medium-09 | 2 622 | 0.463–0.631 | 1.114–1.566 | 70–202 | 70–183 |
| long-4k | 4 163 | 0.508–0.773 | 0.617–1.000 | 32–52 | 32–50 |
| long-6k | 6 152 | 0.625–2.007 | 0.570–1.468 | 46–64 | 46–100 |
| long-8k | 8 154 | 0.764–1.366 | 0.572–1.168 | – | 64 |
| long-12k | 12 149 | 0.492–1.039 | 0.648–0.703 | 76 to – | 48 |
| long-16k | 16 160 | 0.789–1.390 | 0.547–1.102 | 31–63 | 31–64 |
| long-20k | 20 148 | 0.448–0.824 | 0.563–0.609 | 5–20 | 5–121 |
| long-24k | 24 155 | 0.687–1.171 | 0.453–1.241 | 47–48 | 47–52 |
| long-32k | 32 155 | 0.828–1.484 | 0.437–1.265 | 42–43 | 42 |
| long-40k | 40 160 | 0.225–0.498 | 0.227–0.428 | 31–46 | 31–46 |
| long-48k | 48 163 | 0.515–0.633 | 0.571–0.703 | 20–23 | 20–54 |
| very-long-64k | 64 093 | 0.429–0.906 | 0.390–0.672 | 16 to – | 16–50 |
| very-long-128k | 128 098 | 0.352–0.964 | 0.507–0.910 | 2 to – | 2 to – |
| very-long-256k | 256 100 | 0.687–1.437 | 0.407–1.094 | 4 to – | 4–55 |
| raw-repeat-4k | 4 416 | 0.390–0.484 | 0.297–0.508 | – | – |
| raw-repeat-9k | 9 408 | 0.273–0.406 | 0.281–0.484 | – | – |

`–` means: equal over the whole output. "76 to –" means: one pair parts at 76, another never. The context is that of A1.

Evaluation:
- **Top-1 token at position 0:** equal to all three references in 18 of 18 prompts.
- **Largest distance in Δlogprob at position 0:** if the port is only a further sample, each of the six pairs among four samples holds the largest distance with equal probability. Three of them contain the port, so one expects it in front in half of the prompts, here 9.0. Measured: 8 of 18 (P(≥ 8) = 0.76).
- **Earliest parting:** the port parts earlier than every reference pair in 4 of 18 prompts (a tie does not count; P(≥ 4) = 0.996).
- So the port does not differ more from the reference than the reference differs from itself. This is the criterion after A6.
- The proof above the budget is provided by the replay test (section 3, `vllm-runner`). With the recorded block selection, tokens and top-20 logprobs are bitwise equal there.

**Deviation from the phase plan in the replay test.** The plan provides for a comparison per module against the module outputs of the reference. However, the tape run recorded module outputs only for short-sky-blue (flag `d`), and this prompt is below the budget. For medium-04 and raw-repeat-9k there is only the block selection (flag `k`). The replay test therefore compares the end result: the tokens and the 20 top logprobs of every position, bitwise equal. If a module differs, the logits and with them the logprobs change as a rule. A comparison per module above the budget becomes possible only with a tape run with the flags `dk` for one of these prompts.

**Runtime, not a benchmark statement.** The 50 requests took 476 s, including loading the weights. One pass of run A took 1 174 s. The values are not comparable: the reference ran via the HTTP server with client and Python overhead per step, the port in-process without a server. The measurement method and power window of the repository were not applied.

## 7. Deadlock of the rank threads when loading kernels for the first time (fixed)

### Observation

On 2026-12-20 the workspace check ran on ki-rig in the debug build. In it, `tests/runner.rs` hung for 77 minutes. The same binary had passed in 52.6 s at 15:48. Before that, all TP2 runs had gone through without a hang:
- the GPU tests model, tail, embedding and replay,
- runner twice,
- the 50 prompts of `p2-rust-a`.

State during the hang:

| | Thread | GPU |
|---|---|---|
| Rank 0 | sleeps on a futex, 26 s of CPU time in total | GPU 0: 0 %, 21 W |
| Rank 1 | 100 % CPU, about half of it in the kernel (`sched_yield`), 77 min of CPU time | GPU 1: 100 %, 123 W |

### Stack trace

Taken with gdb (`thread apply all bt`). Both ranks were in the first 4 096-token chunk of raw-repeat-9k (prompt of 9 280 tokens, `Runner::forward`):
- **Rank 0** was stuck in `GdnLayer::fused_post_conv_prep` → `TritonCache::launch` → `TritonKernel::load` (first load of the variant, `cubin.rs:81`) → `cuModuleGetFunction` → `pthread_mutex_lock` in `libcuda`.
- **Rank 1** was stuck in a Humming operator (`vs_op_call`) → `get_or_load_kernel` in the Humming launcher of the image → `cuModuleLoadData` → `sched_yield` in `libcuda`.

### Sequence of events

Derived from this:
1. Rank 1 is one layer ahead of rank 0. Its all-reduce runs on GPU 1 and waits for the contribution of GPU 0.
2. Then rank 1 loads a Humming kernel for the first time. While doing so, `cuModuleLoadData` holds a lock of the driver and waits in a loop for GPU 1.
3. Rank 0 needs the same lock to load a Triton variant for the first time. So it does not get to its all-reduce.

Neither of the two can continue.

The reference does not have this problem, because every rank is a process of its own with its own driver state. A load operation in one rank does not block the other there.

### When the cycle can arise

The cycle needs a first-time load on both ranks while one of the two runs ahead with a running collective. Kernels are loaded per process on first use, in three cases:
- Triton variants via `TritonCache`,
- Humming kernels via the launcher,
- the kernels of the libraries. `CUDA_MODULE_LOADING` is not set, so loading on demand applies.

Once all kernels are loaded, this cycle no longer arises. Whether other driver calls that wait for the GPU (such as `cudaFree` when the caching allocator releases under memory pressure) can form the same cycle has not been checked.

This has no influence on the computed results. A hang changes no values, the results of section 6 still hold.

### Ways

**A. One process per rank, as in the reference.**
- The ranks exchange host values via a pipe or shared memory.
- The custom AR buffers are shared via CUDA IPC handles, as in `custom_all_reduce.py`.
- This removes the whole class of errors.
- Effort: rebuild `vllm_sys::dist`, start the ranks in the runner, adapt the tests. Phase 5 then needs a message path from the scheduler to the ranks, as vLLM has it.
- This reverses the decision "one process, threads".

**B. Keep threads and load everything before the first forward.**
- To be loaded are the Triton variants of the recipe (281 specializations instead of all 8 422 variants) and the 25 Humming kernels. The launcher offers no interface for this; the only options would be a call of every kernel or loading the cubins ourselves.
- For the libraries, `CUDA_MODULE_LOADING=EAGER` would be added. That costs device memory of unknown amount (to be measured), and the reference loads on demand.
- B does not cover other driver calls that wait for the GPU. This residual risk cannot be tested away.

### Decision and implementation

On 2026-12-20 the user chose way A: one process per rank. Implemented in commit 8250154f09:
- **Start of the ranks.** `vllm_sys::dist::run_ranks` (`vllm-sys/src/group.rs`) makes the calling process rank 0. It starts the other ranks as copies of its own program: a program with the same arguments, a test only with this test (`test_args`).
- **Host exchange.** The ranks meet over a Unix socket in the temporary directory. `ProcessGroup` exchanges host bytes blockingly via rank 0 and replaces `ThreadGroup`. It stands in the place of the Gloo group of the reference.
- **Failure cases.**
  - If the process of rank 0 ends, the others end: rank 0 holds the write end of their standard input.
  - If another rank fails, rank 0 has 30 s to end by itself. After that the process aborts, because a collective that waits on the GPU for the failed rank never returns.
  - If rank 0 fails, it terminates the others.
- **Custom AR.** It shares its buffers like `custom_all_reduce.py` via CUDA IPC handles (`allocate_shared_buffer_and_handle`, exchange of the handles, `open_mem_handle`). Enabling peer access ourselves is dropped.
- **Switched over:** `RankSetup`, `rustport-parity` and all TP2 tests (`tp_comm`, embedding, tail, model, runner, replay). Every rank checks its own results, rank 0 collects the findings. `tests/weights.rs` still loads both ranks in threads; there are no collectives there.

Check on ki-rig:
- fmt, clippy `-D warnings` and `cargo test --workspace` are green. `tp_comm` is still bitwise equal to the TP group of the reference, all 15 cases on both ranks. model, tail, embedding, runner and replay deliver the same results as with threads.
- `tests/runner.rs` then ran five times in a row, 54–55 s each, without a hang. This alone does not show that the hang is gone; it was rare. According to the stack trace, however, the cycle can no longer arise: the driver lock applies per process, and each process now has only one rank.
- Run `p2-rust-b` over the 50 prompts, like `p2-rust-a` (section 6), but with one process per rank. Result of `spread.py` against A1, A2 and B:
  - up to 2 048 tokens of context, 32 of 32 prompts bitwise equal;
  - above that, top-1 token at position 0 equal to all references in 18 of 18 prompts;
  - the port has the largest distance in 8 of 18 prompts (P(≥ 8) = 0.76) and parts first in 4 of 18 (P(≥ 4) = 0.996).

  The criterion after A6 is thus still met. The compute time without building was 474 s (with threads 476 s). This is not a benchmark statement.

## 8. Closing Phase 2

The user closed Phase 2 on 2026-12-20. The basis is the state of commit 8250154f09.

### Criteria from the phase plan

| Criterion | Result | Evidence |
|---|---|---|
| Loader for the weights of the route, same reshaping as the reference | met: weights of both ranks bitwise equal to the manifest | `vllm-model/tests/weights.rs` |
| Qwen4 forward: GDN, QSA, HC, MoE/Humming, PLE/Engram with `disk_offload` | met: whole text model bitwise equal to the module dumps in prefill and decode | `vllm-model/tests/model.rs`, section 3 |
| Without draft for now | not ported, as planned | Phase 6 |
| TP2 via custom AR, FlashInfer PCIe IPC and NCCL as in the reference | custom AR and NCCL met: same backends, same choice per input, bitwise equal. PCIe IPC is not active on the parity route (section 4) and therefore not connected here; since Phase 6 it is ([FINDINGS-PHASE6](FINDINGS-PHASE6.md) §19) | `vllm-sys/tests/tp_comm.rs` |
| Up to 2 048 tokens: tokens exact, logits within the FP16 tolerance | met, even bitwise equal: 32 of 32 prompts, with threads (`p2-rust-a`) and with processes (`p2-rust-b`) | sections 6 and 7 |
| Above that: replay test per module with the recorded block selection | **Deviation:** the replay test compares the end result instead of each module; tokens and top-20 logprobs of medium-04 and raw-repeat-9k are bitwise equal on both ranks. There is no tape run with module dumps above the budget. The user decided not to make it up later | `vllm-runner/tests/replay.rs`, section 6 |
| Above that: end to end not differing more than reference against reference | met: 18 of 18 prompts within the spread, in both runs | `rust/parity/spread.py`, sections 6 and 7 |
| `cargo fmt --check`, `cargo clippy -- -D warnings`, `cargo test` | green over the whole workspace, on ki-rig in the reference container | section 7 |
| No `todo!`, `unimplemented!` or stub | met: no hits in `rust/` | search on 2026-12-20 |
| Proof with the same scripts as the reference | The requests come from the reference run `p2-ref-a` (same token ids), evaluated with the same `spread.py` for port and reference. The port runs in-process, without an HTTP server; the server comes with Phase 5 | section 6 |

### Carried over into later phases

- **FlashInfer PCIe IPC as all-reduce backend.** The AOT module `pcie_ipc_comm` has loaded since Phase 1 but is not connected to `TpCommunicator`. **Done since Phase 6, building block 13** ([FINDINGS-PHASE6](FINDINGS-PHASE6.md) §19). It comes with the first route that sets `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC` (flash-next routes, some TP4 profiles).
- **Humming dispatch tables** exist only for mode `parity`. The other modes need their own tables (Phase 6).
- **Off on the route, therefore not ported:** the fused prepare (bf16 only), DCP (Phase 4) and the switches of mode `fast` (Phase 6).
- **DFlash2 draft:** Phase 6.
- **Replaying very-long-64k** from the start is not possible, because the tape run records only from step 15. A new tape run with the flags `dk` would make up for this and for the comparison per module above the budget, in case a later phase needs it.
- **Open question from section 1:** whether order or selection causes the spread of the reference. For the criterion after A6 this is not needed.
- The branch `rust-port/phase2-greedy` is not pushed.
