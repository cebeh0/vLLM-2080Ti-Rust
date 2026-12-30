# Findings Phase 5 – scheduler and HTTP server

Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
based on upstream vLLM. License: Apache-2.0.

As of: 2026-12-23. **Phase 5 is closed** (§24). The reservation for INT4 has been lifted since 2026-12-23 ([PLAN-PHASE6](PLAN-PHASE6.md) §9, question 6). Building block 1 (inventory) is done: §1 to §7. Building block 2 (several requests per step) is in §8, building block 3 (KV block manager) in §9, building block 4 (scheduler) in §10, building block 5 (engine loop and ranks) in §11, building block 6 (parity of the engine) in §12, building block 7 (tokenizer and chat encoding) in §13, building block 8 (detokenizer and output) in §14, building block 9 in §15, building block 10 (HTTP server) in §16, building block 11 (parity over HTTP) in §17, building block 12 (loading and preprocessing images) in §18, building block 13 (vision tower) in §19, building block 14 (parity with images over HTTP) in §20, building block 15 (benchmarks) in §21, building block 16 (status and acceptance) in §22, the addendum on the server's memory margin in §23, the conclusion in §24. Plan and decisions are in [PLAN-PHASE5.md](PLAN-PHASE5.md).

## 1. Line references of the plan (building block 1)

- **Procedure:**
  - A helper agent opened every line reference of the plan against the sources. The sources were the Python sources of vLLM from the image `vllm-2080ti:0.3.5-post8-vllm0.34.0` as well as `launcher.sh` and `tools/profile_request.py` at the tag `v0.3.5-post8`.
  - I reread the findings that change the plan myself.
- **Result:**
  - Of 59 references, 51 are correct, none is missing. Eight deviate:
    - five times lines or file (§2.3 twice, §2.5, §2.7, §2.8);
    - three times the content: the ordering of the tool results and `error` as `finish_reason` (§2.7), the block count on TP2 (§2.4, point 1 below).
  - The five explicitly checked statements hold:
    - `scheduler_reserve_full_isl` is on when not specified;
    - the threshold for long prefills applies only with more than one request;
    - the slow detokenizer works with the window of 7 tokens and offset 5;
    - the lower limit of the logprobs is −9999;
    - the multiproc executor supports asynchronous scheduling.
  - The corrections are in the plan. The `Qwen4Renderer` orders tool results by the position of their call, not by `tool_call_id`. `error` does not reach the client as `finish_reason`; the reference then answers with HTTP 500 or an error in the stream.
- **Three findings change the content of the plan:**
  1. **Block count on TP2 (§2.4):** The draft named the extensible KV cache. The agent had confirmed it as correct. But the launcher switches it off for Qwen4 with TP2 (`launcher.sh:5365-5369`, already in [FINDINGS-PHASE4.md](FINDINGS-PHASE4.md), §1.2). On all profiles for 2 × 2080 Ti the block count comes from the classic memory profile (`v1/worker/gpu_worker.py:678-801`). This changes nothing for decision 5: for parity the number is fixed, otherwise the port measures it itself.
  2. **Threshold for long prefills (§2.1):**
     - The launcher sets `--long-prefill-token-threshold` 2 560 (from TP4: 512) only with DFlash and `MAX_NUM_SEQS` > 1 (`launcher.sh:5212-5217`). When not specified, the value is 0 (`config/scheduler.py:90`).
     - The parity reference runs without spec decode and therefore without a threshold. The shipped profiles with several requests run with a threshold.
     - The scheduler goldens in building block 4 therefore cover both settings. The kernel specializations for chunks of 2 560 tokens belong to the DFlash2 modes (Phase 6).
  3. **Routes (§2.7, building block 10):**
     - The parity program `rust/parity/reference.py` needs `POST /tokenize`. Building block 11 runs it unchanged against the port.
     - In addition it needs in `/v1/completions` the logprobs in the completions format with `return_tokens_as_token_ids` as well as `prompt_token_ids` in the response.
     - Both have been added to the plan.
- **Decision 7 made more precise:**
  - With `ENABLE_AUTO_TOOL_CHOICE=1` the launcher sets `VLLM_ENFORCE_STRICT_TOOL_CALLING=1` (`launcher.sh:6662-6676`).
  - A request still gets a grammar in only three cases:
    - with `tool_choice` `required`;
    - with a named function;
    - with a tool with `strict: true`.
  - For `tool_choice` `auto` without `strict` there is no grammar: the stage `AUTO` of the Qwen4 parser then builds no structural tag (`parser/beam.py:156-172`; `tool_parsers/structural_tag_registry.py:175-197`).
  - Only the three cases with grammar get an error in the port. This is recorded as an addendum at decision 7.

## 2. Probes in the reference

Two modules under `rust/parity/probes/` record in the processes of the reference and change nothing ([README](../../rust/parity/probes/README.md)):

- **`rp_schedule.py`, schedule tape:**
  - In the engine core the hook wraps four methods of the scheduler: `add_request`, `schedule`, `update_from_output` and `finish_requests`.
  - Per step it records:
    - the requests with token count;
    - the computed tokens, that is, prefix hits for new requests;
    - the block IDs per KV cache group;
    - preemptions, completions, blocks to be zeroed and block copies;
    - the length of both queues.
  - Per output it records the new tokens and the finish reason.
  - It also runs for `AsyncScheduler`, because the class inherits these methods.
- **`rp_image.py`, image probe:** It wraps the scaling of both image backends of transformers (`TorchvisionBackend.resize`, `PilBackend.resize`). Per call it writes:
  - the backend and the processor class;
  - the input (shape, type, device);
  - target size and filter;
  - the output.
- **Loading:** `kernels-aot/capture/capture.sh` copies both modules next to its `sitecustomize.py`, which loads them. Each attaches itself only once the reference itself has executed the target module. A record that cannot be built is written as an error line and does not reach the reference.
- **Checks:**
  - In the image on the CPU, without GPU and without code from the checkpoint, all six methods are replaced.
  - There the processor from transformers scales a test image of 300 × 300 to 288 × 288.
  - In the recording c7 (§4) both probes wrote without an error line.
- **Evaluation:** `rust/parity/probes/schedule_summary.py` summarizes a tape per load phase:
  - batch sizes and mixed steps;
  - prefills per step and chunk sizes;
  - prefix hits and preemptions.

## 3. Image backend of the preprocessing

Measured with the image probe in the recording c7 (§4). All records of the load phases come from the API server process; at startup the two workers also write one each.

- **Class:** `transformers.models.qwen2_vl.image_processing_qwen2_vl.Qwen2VLImageProcessor` from transformers 5.22.2. It inherits from `TorchvisionBackend`. Code from the checkpoint is not involved at this point, PIL does not scale.
- **Scaling:**
  - The input is a uint8 tensor `[1, 3, H, W]` on the CPU.
  - Scaling goes through `tvF.resize` of torchvision 0.29.0, bicubic, with `antialias=True`; this is the default of `TorchvisionBackend.resize` (`transformers/image_processing_backends.py:230-283` in the image).
  - transformers takes the path `_compile_friendly_resize` with the detour via float only under `torch.compile` on ROCm.
- **Target sizes:** `smart_resize` with factor 32 and the limits 65 536 to 1 048 576 pixels from `--mm-processor-kwargs`:

  | Image (W × H) | after scaling (W × H) |
  |---|---|
  | 300 × 300 | 288 × 288 |
  | 2000 × 500 | 1984 × 512 |
  | 800 × 600 | 800 × 608 |
  | 256 × 256, 512 × 384, 1024 × 1024, 640 × 1600, 256 × 320 | unchanged; `resize` is called nevertheless |

- **Consequence for building block 12:**
  - The port must reproduce the bicubic uint8 scaling of torchvision with antialiasing on the CPU bitwise equal, also for the case of equal size.
  - Whether torchvision returns the input unchanged for equal size has not been read. Building block 12 settles this with pixel goldens from the image.
  - The normalization afterwards runs on the GPU (plan §2.8).

## 4. Recording c7: profile 4×262K with several requests

- **Run:** `c7-multi4` on 2026-12-21 on ki-rig, route `fp8kv4x` from `rust/parity/routes.sh`, mode `parity`:
  - mode `safe` without spec decode;
  - prefix caching as in the launcher. The reference starts with `--enable-prefix-caching`, `--mamba-cache-mode align`, `--max-num-seqs 4`, `--max-num-batched-tokens 4096`, `--no-enable-extensible-kv-cache` and `--enforce-eager`.
  - Load: all phases of `kernels-aot/capture/workload.py` with the new phase `multi`.
  - 189 requests, none with an error; the tape counts 190, because a request with `n` = 2 has two children. The longest prompt has 262 080 tokens.
- **Block size 2 112 tokens:**
  - The reference sets the attention blocks to 2 112 tokens so that a page is at least as large as the page of a Mamba state; the Mamba page is padded by 0.76 %.
  - This already applied in c3. There, however, the least common multiple of the block sizes was 34 603 008. Only with `align` is it 2 112.
  - **Consequences:**
    - A prefill chunk ends on a block boundary. With the budget of 4 096 tokens, a chunk that does not complete the prompt is therefore 2 112 tokens long, not 4 096 as in the parity runs of Phases 2 to 4.
    - Prefix hits have multiples of 2 112 tokens.
  - The KV cache holds 1 302 894 tokens, 7.56 GiB on rank 0.
- **Schedule tape (`schedule_summary.py`):**

  | Phase | Requests | Steps (empty) | Requests per step | mixed | Prefills per step | Prefix hits |
  |---|---:|---:|---|---:|---|---|
  | `lengths` | 59 | 665 (118) | 1 | 0 | 0–1 | – |
  | `decode` | 2 | 1 805 (4) | 1 | 0 | 0–1 | – |
  | `prefix` | 6 | 64 (12) | 1 | 0 | 0–1 | 3 × 4 224 |
  | `sampling` | 30 | 1 914 (58) | 1–2 | 0 | 0–2 | – |
  | `chat` | 5 | 402 (7) | 1 | 0 | 0–1 | – |
  | `image` | 7 | 227 (12) | 1 | 0 | 0–1 | – |
  | `multi` | 79 | 4 375 (25) | 1: 945, 2: 159, 3: 2 807, 4: 439 | 71 | up to 4 | 3 × 2 112, 4 × 4 224 |
  | `long` | 2 | 238 (4) | 1 | 0 | 0–1 | – |

  - Alongside running decodes there were 44 different chunk sizes, from 1 to 2 112 tokens.
  - No request was preempted; the KV cache is too large for that.
  - With asynchronous scheduling the reference plans up to two empty steps per finished request.
  - `kv_cache_block_copies` stayed empty. In `align` the worker itself copies the state between blocks (`precopy_mamba_align_fused_kernel`).
  - **Blocks to be zeroed** (`new_block_ids_to_zero`):
    - The reference reports them in every step that allocates new blocks, and only then: 464 steps in the whole run.
    - Only blocks of the KV cache group with index 5 are reported. According to `v1/core/single_type_kv_cache_manager.py:115-121` only groups with `AttentionSpec` record new blocks to be zeroed, Mamba groups do not.
    - In 457 steps these are all new blocks of this group, in 7 steps only a part. Why, building block 4 settles with the scheduler goldens.
- **Coverage:** The phase `multi` reaches:
  - decode batches from 2 to 4;
  - prefills of all lengths of the phase `lengths` alongside a running decode;
  - chunks alongside three decodes;
  - prefix hits in the batch, also on blocks that a request which had arrived shortly before has computed;
  - different sampling parameters in one batch;
  - prompt logprobs alongside decodes;
  - requests that end on EOS at different times;
  - an image alongside text decodes;
  - a prefill of 65 537 tokens alongside three decodes.

  Which steps ran together is determined by the timing over HTTP. The tape records what actually ran.

## 5. Kernel recipe 4×262K

The recipe is under `rust/kernels-aot/routes/qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-4x262K-text-image/` ([README](../../rust/kernels-aot/routes/qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-4x262K-text-image/README.md)).

- **Triton:**
  - c7 yields 131 specializations in 65 kernels. All 131 were in the reference cache and were byte-identical when rebuilt.
  - Compared with the mode `parity` of the route 1×1M, 27 specializations are added, 12 are dropped. There are no new kernels.
  - **Causes of the differences:**
    - `max_model_len`: The QSA kernels compute with 126 instead of 498 columns of the block table. The split-K kernel uses 129 instead of 65 tiles with `BLOCK_N` 16 instead of 32.
    - `max_num_seqs` = 4: Integers that are 1 with one sequence (`max_num_reqs`, `num_blocks_stride`, `next_prefill_tokens_stride`) are made a constant by Triton in 1×1M, not here. `REQUEST_SCAN_SIZE` is 4 instead of 1.
    - `align`: The kernels for block table, state indices as well as preparation and postprocessing of the Mamba states have so far only run in the DFlash2 modes.
  - **Constants that depend on the batch composition** (`kernels-aot/triton/analyze.py`):
    - `ROWS_PER_BLOCK` of `layer_norm_fwd_kernel`: 1, 2 or 4;
    - `NUM_SPLITS` of `_qsa_sparse_paged_gqa_splitk_kernel`: 1, 4, 8, 16 or 64;
    - `BATCH_SIZE` of `_topk_topp_kernel`: 1 or runtime value.

    Whether c7 covers all compositions the port can produce, only building block 2 will show: `TritonCache` reports a missing variant as an error and does not fall back.
- **Humming:** the same 25 kernels as in 1×1M, byte-identical. Only the mode list in `runtime.json` differs. `moe-tables.json` is still missing. The tables follow from the tapes of building block 2.
- **Full build** with `kernels-aot/build.sh` on ki-rig without GPU:
  - 173 Triton variants: 131 captured, 42 added in 11 kernels;
  - 25 Humming kernels, all identical to the recording.
- **Bug found in the port:**
  - `TritonCache` refused to open the full build: two variants of `_causal_conv1d_update_kernel` would have had the same key.
  - Cause: Triton 3.8 keeps the 1 in the key for a type-annotated integer with the value 1 (`("i32", 1)`), but compiles the argument as a runtime value. The specialization data contains no attribute for it. Both variants have the same cubin but different cache entries.
  - In 1×1M `batch` is always 1. There, therefore, only one of the two variants existed.
  - Fixed in 015072d996. After that, `TritonCache` selects 169 of the 173 variants via their own arguments (test `triton_cache`). Triton cannot reach the remaining 4. On the route 1×1M the test still passes: 8 430 variants, 3 not reachable.
- **Consequence:** Every profile with its own `max_model_len` and its own `max_num_seqs` needs its own recording. That is why c8 (3×300K) and c9 (2×524K) were run, §6.

## 6. Recordings c8 and c9: profiles 3×300K and 2×524K

Both runs like c7 (§4), routes `fp8kv3x` and `fp8kv2x` from `rust/parity/routes.sh`.

| Run | Profile | Requests (errors) | KV cache (rank 0) | `multi`: requests per step | mixed | Prefix hits | longest prompt |
|---|---|---:|---|---|---:|---|---:|
| c7 | 4 × 262 144 | 189 (0) | 1 302 894 tokens, 7.56 GiB | 1: 945, 2: 159, 3: 2 807, 4: 439 | 71 | 10 | 262 080 |
| c8 | 3 × 300 000 | 166 (0) | 1 318 421 tokens, 7.58 GiB | 1: 930, 2: 2 806, 3: 451 | 61 | 8 | 299 936 |
| c9 | 2 × 524 288 | 143 (0) | 1 357 458 tokens, 7.58 GiB | 1: 3 604, 2: 462 | 55 | 6 | 524 224 |
| c9b | 2 × 524 288 | 147 (0) | 1 357 458 tokens, 7.58 GiB | 1: 3 700, 2: 654 | 55 | 6 | 524 224 |

In no run was a request preempted. Blocks to be zeroed and empty steps behave as in c7.

- **c9 and c9b:**
  - In `multi`, c9 sent only the first two entries of the sampling mix together, both with `top_k` 20.
  - The recipe therefore lacked the four variants of the top-p kernels (`_topp_sb_*`) with `HAS_K=true`. They only arise when a top-k request runs alongside a pure top-p request.
  - Since 6b8003fab1 the whole mix runs in groups of `max_num_seqs`. c9b found the four variants and otherwise the same ones as c9.
- **Recipes:** All specializations were in the reference cache and were byte-identical when rebuilt. The Humming kernels are the same 25 on all three routes.

  | Route | Specializations | compared with 4×262K | Columns of the block table | `REQUEST_SCAN_SIZE` | Pointers to state indices | Full build | of which selectable |
  |---|---:|---|---:|---:|---|---:|---:|
  | 4×262K (c7) | 131 | – | 126 | 4 | aligned | 173 | 169 |
  | 3×300K (c8) | 136 | +18 / −13 | 144 | 4 | also unaligned | 174 | 170 |
  | 2×524K (c9b) | 136 | +16 / −11 | 250 | 2 | also unaligned | 178 | 174 |

  - In all three runs the column count matches cdiv(`max_model_len`, 2 112) + 1. `REQUEST_SCAN_SIZE` matches the next power of two of `max_num_seqs`. Both are read off the runs, not from the code.
  - 144 is divisible by 16. On 3×300K the strides of the QSA kernels therefore carry the divisibility attribute.
  - **Unaligned pointers:** `aligned_state_indices` has the shape [groups, `max_num_seqs`, 1] (`v1/worker/mamba_utils.py:1086-1117`). The row of group g begins at g · `max_num_seqs` · 4 bytes.
    - With four sequences this is always divisible by 16, with three or two not for every group.
    - Already at startup this affects the conv kernels and both kernels of the delta rule.
    - The port must lay out the indices the same way, otherwise `TritonCache` selects different variants.
  - Selected means: `TritonCache` selects the variant via its own arguments (test `triton_cache`). Per route, 4 variants from `enumerate.py` remain that Triton cannot reach.

## 7. Open points from building block 1

| Point | Where to |
|---|---|
| `moe-tables.json` for the three routes with several requests. The Humming tables come from op tapes with several requests per step. | Building block 2, done (§8.3) |
| Completeness of the Triton variants for all batch compositions that the port produces (§5). `TritonCache` reports a missing variant as an error. | Building block 2, done for the compositions of the runner (§8.4); longer contexts, chunks and prefix hits with building block 3 |
| c7 and c8 still ran with the first part of the sampling mix (§6). Their recipes get the remaining groups with the runs of building block 2. | Building block 2, done: c7b and c8b do not change the recipes (§8.5) |
| Reproduce asynchronous scheduling: placeholders and up to two empty steps per finished request (§4) (decision 3). | Building blocks 3 and 4, done (§10.2) |
| Scheduler goldens with and without the threshold for long prefills (§1, point 2). | Building block 4, done (§10.1) |
| In 7 steps of c7 the reference reports only a part of the new blocks to be zeroed (§4). | Building block 4, done (§10.4) |
| Whether torchvision returns the input unchanged for equal size (§3). | Building block 12, done: yes (§18.2) |
| `STATUS.md` still lists the profiles with several requests as "not yet built". The recipes alone change nothing about that; it is updated at the conclusion of the phase. | Conclusion of Phase 5 |

## 8. Several requests per step (building block 2)

### 8.1 Tape with several requests

- **Hook** (`rust/parity/tape/sitecustomize.py`, 3563024f8c): Two events are added per step.
  - `plan`, the scheduler's plan: new requests with prompt, blocks per group and sampling parameters; running requests with computed tokens and new blocks; scheduled tokens in the order of the plan; finished requests; blocks to be zeroed.
  - `slots`: the slots of the scheduled requests.
  - `dump_only` restricts the module dumps to named modules.
- **Client** `rust/parity/tape_multi.py`; `run_tape.sh` selects it with `RUSTPORT_TAPE_CLIENT`. Two scenarios:
  - `multi-short`: five short prompts (28 to 49 tokens) with greedy, seed, top-k/top-p, min-p and penalties. All modules of every step are dumped.
  - `multi-medium`: one short prompt, then three prompts of 1 500 tokens at its first token. Only the output of the text model and the logits are dumped.
  - All requests ask for 5 logprobs with token IDs.
- **Run** `p5-b2-tape4x` on 2026-12-21 on ki-rig, route `fp8kv4x` as shipped:
  - mode `safe` without spec decode, prefix caching with `align`, `max_num_seqs` 4, budget 4 096 tokens, `enforce_eager`, KV cache FP8, `GPU_UTIL` 0.95;
  - 667 blocks ("GPU KV cache size: 1,304,851 tokens", 667 / 134 blocks per request × 262 144). c7 had 666.
- **What the tape shows:**

  | Scenario | Requests | Steps (empty) | Compositions |
  |---|---:|---:|---|
  | `multi-short` | 5 | 18 (1) | 1 prefill; 1 decode + 2 prefills; 1 to 4 decodes; 3 decodes + 1 prefill; 1 decode + 1 prefill on a slot that has become free |
  | `multi-medium` | 4 | 25 (1) | 1 prefill; 1 to 4 decodes; 1 decode + 2 prefills of 1 500; 3 decodes + 1 prefill of 1 500 |

  - The third request of 1 500 tokens waits one step: with `align` a chunk ends on a block boundary (2 112 tokens), and 1 + 2 × 1 500 + 1 500 does not fit into the budget.
  - Slots: the first request gets slot 3, free slots come back in LIFO order, finished requests in sorted order.
  - The `computed` values of running requests are always the count of the runner.
  - The client switches the hook off as soon as all requests of a scenario are done. The scheduler reports the completion of the last request of `multi-short` only in the next plan, and the tape no longer records that one. The test finishes it between the scenarios; after that the slots of `multi-medium` agree with the tape again.
- **Limits of the tape, chosen deliberately:** Every request stays below 2 112 tokens. This way `align` moves no state, there are no prefix hits, and every request stays below the indexer budget of 2 048 tokens, below which the block selection is deterministic (A6). State moving, prefix hits and chunks in steps with several requests belong to building block 3.

### 8.2 Model

`vllm-model` takes the requests of a step with the decodes at the front, the way the reference splits them (204a3af3f1):

- **GDN, mixed path:**
  - `causal_conv1d` over all tokens, `fused_post_conv` only on the prefill part;
  - the decodes via `rearrange_mixed_qkv` and `fused_sigmoid_gating_delta_rule_update`;
  - FlashQLA dense with one prefill, varlen with several; then `cat` of decode and prefill output.
  - Which requests are decodes follows `split_decodes_and_prefills`: the requests before the first prefill, none if the first request has more than one token. A whole prompt of one token is a prefill.
- **PLE:** decode and prefill rows in separate calls, each with its view of the state indices.
- **QSA:**
  - metadata for several requests;
  - the indexer splits into decodes with uniform query length and prefills; `query_start_loc` of the prefill part is not rebased, as in the reference.
- **N-gram:**
  - `query_start_loc` has `max_num_seqs + 1` entries, padded after the requests of the step with the token count.
  - The context has `max_num_seqs` rows: per request the two tokens before `num_computed_tokens`, otherwise EOS.
  - Both are read off the tape and verified by reading `model_state.py`.

### 8.3 Runner

`Runner::step` executes a plan of the scheduler (73bc9f8a98), like `execute_model` and `sample_tokens` of the model runner v2:

1. Remove finished requests in sorted order, free their slots.
2. New requests take the last free slot (`free_indices.pop()`).
3. Running requests get their new blocks.
4. Order the batch like `sort_batch_req_ids`: decodes at the front, then by token count, stable.
5. Zero the new pages of the attention group.
6. Forward, logits of the last tokens, sampling of all rows.

- **`align`:** The state indices of all state groups are in one buffer `[Gruppen, max_num_seqs]`. The GDN groups read views from g · `max_num_seqs`; with this the pointers are aligned as in the reference (§6). The state of a request is in the first block of its group. The runner rejects a request beyond its first block and a new request with computed tokens; both come with building block 3.
- **Sampling of every row:** Prompt chunks that do not complete the prompt are also sampled and discarded, as in the reference (`get_num_sampled_and_rejected`; in the tape `p2-tape`, `raw-repeat-9k`, step 1, the chunk has a full sample trace). Up to Phase 4 the runner skipped these rows. With several requests this no longer works: the rows of a batch determine the path of the sampler (one greedy or seed row leads to Gumbel) and the width of the logprobs.
- **`generate()`** for a single request now goes through `step()`.
- **Routes** (`vllm-runner/src/route.rs`), all with `align`:

  | Route | Profile | `max_num_seqs` | Blocks of the reference | Source |
  |---|---|---:|---:|---|
  | `fp8kv4x` | 4 × 262 144 | 4 | 667 | tape run `p5-b2-tape4x`, 134 blocks per request |
  | `fp8kv3x` | 3 × 300 000 | 3 | 668 | recording c8, 152 blocks per request |
  | `fp8kv2x` | 2 × 524 288 | 2 | 668 | recording c9b, 258 blocks per request |

  The block count follows from the server log: the reference reports int(blocks / blocks per request × `max_model_len`) tokens (`get_max_concurrency_for_kv_cache_config` and `get_kv_cache_capacity`, `v1/core/kv_cache_utils.py:1082-1163`). Building block 2 did not need decision 5 (fixed KV size): the block IDs come from the plan of the tape.
- **MoE tables** (c68eef0cb5): `moe-tables.json` from the op tapes `p5-b2-tape4x`, `p5-b2-moe-fp8kv3x` and `p5-b2-moe-fp8kv2x`. The tables (`w13`, `w2`, `process_input`) are the same on all three routes as on the route 1×1M.

### 8.4 Tests

- **Replay** `vllm-runner/tests/multi.rs`:
  - The test runs `multi-short` and `multi-medium` one after the other on one runner, every step with the plan from the tape. The block IDs come from the plan, the runner does not hand them out itself.
  - Checked per step and rank:
    - the slot of every scheduled request against the event `slots`;
    - every module output bitwise equal to its dump, compared while writing (in `multi-short` 748 modules per step with prefill, 718 for pure decodes; in `multi-medium` text model and logits);
    - that every dump was compared;
    - the sampling parameters that the route makes from the body, against those of the scheduler.
  - Per request: the runner takes over the served tokens (teacher forcing). Its own samples must equal them, the top-5 logprobs must equal the client records bitwise.
  - The test removes API fields of the bodies (`stream`, `return_token_ids`, `return_tokens_as_token_ids`); only the server reads them (building block 10).
  - **Result on ki-rig: green.** 17 steps with tokens in `multi-short`, 24 in `multi-medium`, all nine requests with equal tokens and logprobs. No Triton variant was missing.
- **Variant coverage** `vllm-runner/tests/compositions.rs` (open point from §5):
  - On every route the test splits 1 to `max_num_seqs` requests in every way into decodes and prompts. Three steps per split: the later decodes start; they decode alongside the new prompts; then all decode.
  - Three patterns vary:
    - the prompt lengths, from 1 to 2 047 tokens. They determine `ROWS_PER_BLOCK` of the layer norm, the QSA configuration and the alignment of views at a token offset.
    - the sampling parameters in the batch: the mix of the phase `multi` from `workload.py`; only unseeded random requests (FlashInfer path); greedy alongside seeded filters and logprobs.
  - Nothing is compared with the reference. `TritonCache` reports a missing variant as an error; every row must give a token of the vocabulary and finite logprobs.
  - **Result on ki-rig: green** with the kernel builds from c7, c8 and c9b:

    | Route | Compositions | Steps | Rows |
    |---|---:|---:|---:|
    | `fp8kv4x` | 42 | 114 | 300 |
    | `fp8kv3x` | 27 | 72 | 150 |
    | `fp8kv2x` | 15 | 39 | 60 |

  - Not covered, because the runner does not yet produce it: contexts beyond one block (the split number of the QSA depends on the context length), chunks and prefix hits. The sweep with building block 3 checks this afterwards.
- **Regression of the single-request tests** after the rework of the runner, all green on ki-rig:
  - `kv_dcp` (4), `modules` (2: NVFP4 and INT4 bitwise equal per module), `replay` (2), `runner` (5);
  - `vllm-model`, `text_model_matches_reference_on_both_ranks`: 748 and 718 modules bitwise equal, the greedy tokens as in the tape.

### 8.5 Recordings c7b and c8b

In building block 1, c7 and c8 still ran with the first `max_num_seqs` entries of the sampling mix (§6). c7b and c8b repeat both runs with the whole mix in groups of `max_num_seqs`, otherwise unchanged (routes `fp8kv4x` and `fp8kv3x`, mode `parity`).

| Run | Requests (errors) | KV cache (rank 0) | `multi`: requests per step | mixed | Specializations | compared with c7 / c8 |
|---|---:|---|---|---:|---:|---|
| c7b | 191 (0) | 1 302 894 tokens | 1: 943, 2: 161, 3: 2 901, 4: 440 | 70 | 131 | same |
| c8b | 169 (0) | 1 318 421 tokens | 1: 1 024, 2: 2 810, 3: 545 | 62 | 136 | same |

- All specializations were in the reference cache and were byte-identical when rebuilt. The 25 Humming kernels are the same.
- The recipes and full builds therefore stay unchanged. The READMEs of the two recipes name c7b and c8b as confirmation.
- This was expected: already the first group contains a top-k request alongside a pure top-p request, which triggers the variants with `HAS_K=true` (c9 lacked them because its first group had only two entries).

### 8.6 Open points from building block 2

| Point | Where to |
|---|---|
| `align` beyond the first block: move state into the next block (`precopy_mamba_align_fused_kernel`), prefix hits, chunks in steps with several requests, new requests with computed tokens. The runner so far rejects all of this explicitly. | Building block 3 |
| The sweep over the batch compositions (§8.4) with long contexts, chunks and prefix hits, as soon as the runner forms them. | Building block 3 |
| The block count varies by one block between runs of the same route (c7: 666, `p5-b2-tape4x`: 667). For parity runs, therefore, decision 5 applies, fixed KV size on both sides. | Building block 5, done: fixed and measured number (§11.3); parity runs with fixed number in building block 6 |
| Completions that are only reported in the next plan (§8.1) are produced by the scheduler with asynchronous scheduling itself. | Building block 4, done (§10.2) |
| API fields of the request (`stream`, `return_token_ids`, `return_tokens_as_token_ids`) are read by the server, not by the sampling parameters. | Building block 10 |

## 9. KV block manager (building block 3)

### 9.1 Goldens of the reference

- **Generator** `rust/kernels-aot/golden/kv_manager.py` with `kv_manager.sh` (769965dba1):
  - builds the reference model as rank 0 of two on one GPU, with dummy weights and the server arguments of the launcher (prefix caching, `mamba_cache_mode`);
  - plans the KV cache like `EngineCore._initialize_kv_caches`, the block count fixed via `num_gpu_blocks_override` (decision 5);
  - then drives, per scenario, a fresh `AsyncScheduler` with batch queue two against a dummy worker, on the CPU only. A row samples one token, unless it is a prefill chunk.
  - Every call of the scheduler on the `KVCacheManager` is logged: state of the request before, arguments, result (block IDs per group), free blocks after. In addition every output token and, at the start of every step, the pool (order of the free list, reference counts, hashed blocks) and the state of every manager per request.
- **Run** `p5-kv-manager` on 2026-12-21 on ki-rig: routes 4×262K (667 blocks), 3×300K (668), 2×524K (668), 1×1M (668), each with prefix caching, and 4×262K without prefix caching (667). The block counts are those of the tape and recording runs (§8.3).
- **Eight scenarios:**

  | Scenario | Content |
  |---|---|
  | `chunks_and_decode` | chunks 2 112 / 2 112 / 776, state cached at the replay boundary, a decode across a block boundary |
  | `repeat_and_salt` | the same prompt once more (hit), with cache salt (no hit, then hit), a prompt that extends it |
  | `twins_same_step` | equal prompts in the same step: the second waits for the state that the first caches in the step (deferred hit) |
  | `junction` | common prefix that the state groups have not cached: the parting is recorded, the next request hits it |
  | `edges` | prompt lengths around block boundaries (2 111 to 6 336), each twice |
  | `concurrent` | more requests than slots, over time, with common prefixes, early stops and prefills that share the budget |
  | `lru` | pool of 30 blocks: cached blocks fall off the head of the free list, unhashed ones first |
  | `preempt` | pool of 46 blocks that the running requests burst in decode across a block boundary: preemption, resumption with hits |

- **Configuration of the FP8 routes** from `config.json` of the run:
  - `HybridKVCacheCoordinator` with six groups: 0 to 2 GDN (`MambaSpec`, `align`, block 2 112), 3 PLE (`MambaSpec`), 4 raw-key ring of the QSA (ring buffer, block 4, not cacheable), 5 QSA (`FullAttention`, block 2 112, reports new blocks to be zeroed);
  - block of the scheduler, hash block and alignment 2 112; retention 0; no partial hits, no Eagle; watermark 0.
- **Without prefix caching:** `KVCacheCoordinatorNoPrefixCache`, scheduler and hash block 8 650 752; the Mamba groups have blocks of `max_model_len` (mode `none`).

### 9.2 Crate `vllm-core`

New crate (ba59fe5ad3), without GPU and without FFI. It depends only on `sha2`, which the workspace has used since Phase 1; no new crate:

- **`kv/block_pool.rs`:** free list as a doubly linked list like `FreeKVCacheBlockQueue` (`popleft_n`, `prepend_n`, `append_n`, removal from the middle), hash-to-block table with duplicates in insertion order, reference counts, freeing at the front or back (`evict_first`), `gpu_block_limit`.
- **`kv/hash.rs`:** its own hash chain, SHA-256 over parent hash, block size, tokens and, for the first block, the salt. The values are those of the port (PLAN §2.3); what is compared are hit lengths and block lists.
- **`kv/single_type.rs`:** the managers per group: full attention, ring buffer and Mamba with `align`. This includes null gaps, the last state column, retired blocks, deferred hits, states at the replay boundary and at the parting as well as `take_boundary_state_offloads`.
- **`kv/coordinator.rs`:** hybrid coordinator with the hit loop of the reference (truncation of full attention to the Mamba length), without prefix cache the simple variant.
- **`kv/manager.rs`:** `KvCacheManager` with the API that the scheduler calls: `get_computed_blocks`, `allocate_slots`, `free`, `remove_skipped_blocks`, `cache_blocks`, `take_new_block_ids`, `new_step_starts` and others, plus snapshots for the tests.
- **`request.rs`:** the request as the manager sees it: tokens, computed and running tokens, placeholders, parting, hashes.
- **Rejected with an error instead of silently reproduced:** partial hits within a block and copy-on-write (hash block not equal to Mamba block), the unitary coordinator and Mamba caching without `align`. No route uses them.

### 9.3 Runner: states across block boundaries

`vllm-runner/src/align.rs` (5eb5f52145) reproduces `MambaHybridModelState` and `MambaSpecDecodeGPUContext` (`v1/worker/gpu/model_states/mamba_hybrid.py`, `v1/worker/mamba_utils.py`):

- **Buffers per slot on the device:** the column of the state (`_mamba_state_idx_gpu`), source column and token offset for the copy, accepted tokens (always 1), computed tokens. In addition per state group a block table `[max_num_seqs, cdiv(max_model_len, 2112)]`. The widths 125, 143 and 249 are not divisible by 16, as the AOT variant requires.
- **Copy metadata** like `_populate_metadata`: the groups in order, per group the layers, per layer the states. GDN has convolution and SSM state (`gated_delta_net_state_copy_func`), PLE only the convolution state (`short_conv_state_copy_func`). The convolution states are in the layout SD.
- **Per step before the forward:**
  - `preprocess_mamba_align_fused_kernel` (grid `cdiv(n, 256)`, `MAMBA_BLOCK_SIZE` 2 112) moves the column of every request of the batch to that of its last token after the step and remembers the old one as source;
  - `precopy_mamba_align_fused_kernel` (grid `(n, states, 16)`) copies the state of every GDN and PLE layer from the source block into the target block when the column changes.
  - Both kernels come from the AOT builds of the routes (c7, c8, c9b).
  - The state index of the forward, `block_table[g][(seq_len − 1) // 2112]`, the port computes on the CPU as in Phase 4.
- **New requests with prefix hit:** only whole blocks and only in `align`. The column starts at `(num_computed_tokens − 1) // 2112`. The attention blocks of the hit are not zeroed, only the new ones (like `take_new_block_ids`).
- **Not started:** `_fill_num_accepted_kernel` and `postprocess_mamba_fused_kernel` after sampling. Without spec decode the accepted tokens stay 1. The postprocessing only copies if the running state ends before the aligned position; this requires accepted draft tokens (`mamba_state_copy_boundary`, `v1/worker/replayssm_utils.py`). With spec decode both would return.
- **`Runner::generate`** plans without prefix caching and gives every state group one block. In `align` it therefore only runs within the first block and reports an error otherwise. The engine (building block 5) plans via scheduler and `KvCacheManager`.

### 9.4 Tests

- **Replay of the manager goldens** `vllm-core/tests/kv_manager.rs` (1e4e96bd2c):
  - Per route and scenario the test rebuilds the prompts from the segments. Before every call it takes over the logged state of the request, then it calls the port and compares result and free blocks.
  - At the start of every step it compares the pool (order of the free list, blocks, state of the managers, blocks cached in the step).
  - At the end it compares hits, hit tokens and rejections with the statistics of the reference.
  - **Result: green.** Everything equal to the reference:

    | Route | Calls | Step snapshots | Hits (tokens) | rejected allocations | Preemptions |
    |---|---:|---:|---:|---:|---:|
    | 4×262K | 3 477 | 418 | 18 (61 248) | 2 | 1 |
    | 3×300K | 3 306 | 410 | 16 (57 024) | 2 | 1 |
    | 2×524K | 3 214 | 418 | 15 (54 912) | 1 | 0 |
    | 1×1M | 3 551 | 509 | 14 (52 800) | 0 | 0 |
    | 4×262K without prefix caching | 3 220 | 380 | 0 | 0 | 0 |
    | **total** | **16 768** | **2 135** | **63** | | |

- **Unit tests** in `vllm-core` (5), among them two for the parting: a state that is reached exactly at the parting is cached; one that lies in the middle of a block is not. The goldens do not reach the second case (§9.5).
- **Mutations of the manager**, one each on ki-rig against the tests:

  | Mutation | detected |
  |---|---|
  | LRU: blocks with `evict_last` at the front instead of the back of the free list | yes |
  | last state column `<` instead of `<=` | yes |
  | deferred hit removed | yes |
  | hit length of the hybrid search stays 0 | yes |
  | freeing not in reverse order | yes |
  | reachability mask always true | yes |
  | hybrid hit loop with one pass | yes |
  | own block at the end not skipped | yes |
  | mask for states in the middle of a block | only by the unit test |
  | partial block at the end not cached | no |
  | retired blocks: `break` instead of `continue` | no |

  The last two mutations have no effect on our routes. The reachability mask caches the partial block at the end with the same token count anyway. With `break` instead of `continue` a separate path frees the last state.
- **Tape `p5-b3-tape-align`** (route `fp8kv4x` as in §8.1, 2026-12-21; what is recorded are logits, output of the text model and the block selections of the QSA):

  | Scenario | Steps with tokens | Content |
  |---|---:|---|
  | `align-chunks` | 8 | a prompt of 6 334 tokens without EOS, 6 output tokens. Chunks 2 112 / 2 112 / 2 110: the state changes block before the second and third chunk, in decode once more at token 6 337 |
  | `align-prefix` | 9 | a prompt of 4 500 tokens. Then together a prompt with the same first 4 300 tokens (hit 4 224 tokens: column 1 of the state groups and two QSA blocks of the first request) and a fresh prompt of 2 200 tokens, which `align` splits into 2 112 and 88 tokens |

  - The chunk boundaries show the rule of `_mamba_block_aligned_split`: a chunk that does not complete the prompt ends on a block boundary. It also ends at the last whole block boundary before the last prompt token, even if the rest would fit into the budget (2 200 → 2 112 + 88).
  - The contexts are above the indexer budget. There the reference selects the blocks nondeterministically (A6). A first run of the same scenario gave different outputs (`align-chunks` ended with EOS after 4 tokens). The second run with `ignore_eos` is the test run.
- **Replay** `vllm-runner/tests/multi.rs` (163e03e936), now for both tapes:
  - With `p5-b3-tape-align` the runner gets the recorded block selections per step and must consume all of them.
  - **Result on ki-rig: green.** In all 17 steps with tokens, logits and output of the text model are bitwise equal on both ranks. The slots are as in the tape. All four requests have the served tokens and top-5 logprobs bitwise equal.
  - `p5-b2-tape4x` stays green (748 and 718 modules per step in `multi-short`), although the two align kernels now run in every step.
- **Mutations of the runner** against this test, all detected (comparison error, no runtime error):

  | Mutation | detected |
  |---|---|
  | preprocessing and precopy never started | yes |
  | state always from the first block | yes |
  | blocks of the hit zeroed | yes |
  | column of a hit request starts at −1 | yes |

- **Long sweep** `vllm-runner/tests/compositions.rs` (open point from §8.6):
  - On every route two patterns run with one to `max_num_seqs` requests: prompts of 2 113 to 9 000 tokens alongside the decodes of the requests whose prompt is done.
  - The test cuts the chunks itself by the rule from the tape: block boundaries, tail boundary, budget 4 096.
  - Every request decodes three tokens; per pattern one request crosses a block boundary in doing so.
  - Then just as many requests start with prefix hits on the blocks of the first ones: state block of the last whole block boundary before the prompt end, attention blocks before it, own suffixes of 1 to 2 111 tokens.
  - The check is as in §8.4: every variant is found in the AOT build of the route, and every row delivers a valid token. A chunk that does not complete the prompt delivers none.
  - **Result on ki-rig: green**, together with the three sweeps from §8.4 in 259 s:

    | Route | Compositions | Steps | Rows |
    |---|---:|---:|---:|
    | 2x524K | 4 | 43 | 58 |
    | 3x300K | 6 | 71 | 116 |
    | 4x262K | 8 | 105 | 195 |

  - The step sequences are those of the test, not those of the reference's scheduler. Building block 4 checks those.
- **Workspace** on ki-rig, state a856cf5f8b:
  - `cargo test --release --workspace`: 34 test programs in 932 s, 164 of 165 tests green.
  - The one failure was `tp_collectives_match_the_reference_bitwise` (`vllm-sys/tests/tp_comm.rs`). There the reference script found its TCP port occupied (`EADDRINUSE`); building block 3 does not touch the test. Repeated on its own, it was green three times in a row.
  - **Fixed** (§9.7): The reference scripts of the tests `tp_comm` and `dcp_comm` now meet via a `FileStore` instead of via a TCP port.
  - `cargo clippy --workspace --all-targets -- -D warnings` and `cargo fmt --all -- --check` are clean.

### 9.5 Findings on the plan

PLAN §5 names checkpoint blocks and state copies for building block 3, risk 2 in addition deferred hits. On the routes it looks like this:

- **No checkpoint blocks.** All four Mamba groups have `num_prefill_checkpoint_blocks` 0 (`config.json` of the goldens). The GDN layer exports checkpoints only with the prefill backend `flashinfer` (`qwen_gdn_linear_attn.py:1039-1042`); the routes use `flashqla_legacy`. So a common alignment (`get_mamba_prefill_checkpoint_alignment`) is missing, and the PLE group gets no checkpoint block either. The state only arises at the end of a chunk; that is why the scheduler cuts the chunks at block boundaries.
- **No partial hits and no copy-on-write:** Hash block and Mamba block are both 2 112.
- **Retention 0:** States are cached only at the replay boundary (`num_prompt − 1`, rounded down to the block) and at the parting of a common prefix. The manager frees older state blocks.
- **States in the middle of a block** the scheduler does not reach with `align`. `_cache_partial_tail_block` of the reference passes over them. On our routes this plays no role; the port reproduces it.
- **Preemption** does not occur with these loads at the real block counts (667, 668). The scenario `preempt` forces it with a pool of 46 blocks: on 4×262K and 3×300K one preemption each, on 2×524K and 1×1M fewer requests run at the same time, and the pool suffices.
- **The postprocessing after sampling** has no effect without spec decode (§9.3).
- **Hashes** are those of the port; hit lengths and block lists must be equal.

### 9.6 Open points from building block 3

The two points from §8.6 for building block 3 are done: `align` beyond the first block (§9.3) and the sweep with long contexts, chunks and prefix hits (§9.4).

| Point | Where to |
|---|---|
| The scheduler that cuts the chunks (`_mamba_block_aligned_split`), detects partings (`shared_prefix_boundary`), waits for deferred hits and plans asynchronously. Until then a test plans the steps itself (sweep) or reads them from the tape. | Building block 4, done (§10.2) |
| `KvCacheManager` and runner in the engine loop, the block count from its own memory (decision 5); `Runner::generate` for long prompts in `align`. | Building block 5, done (§11.2, §11.3). Long prompts in `align` run through the engine, whose scheduler cuts at block boundaries (`preempt_resume`, 4 000 tokens, §11.4); `Runner::generate` remains the single path of the tapes |
| `_fill_num_accepted_kernel` and `postprocess_mamba_fused_kernel` with spec decode. | with spec decode |
| The block count varies by one block between runs of the same route (§8.6). | Building block 5, done (§11.3) |

### 9.7 Addendum: port collision in the test `tp_comm`

- **Failure pattern:** `tp_comm_reference.py` and `dcp_comm_reference.py` (Phases 1 and 4) chose the port of the rendezvous store with `bind(("127.0.0.1", 0))` and closed the socket again. The port was only bound about 5 s later, when rank 0 created its `TCPStore` after importing vLLM. In this window the port was occupied once in the workspace run.
- **Cause:** Who occupied the port has not been clarified. The test container has its own network, port 59517 was in the ephemeral range (32768–60999). A self-connection of a waiting client over this port could not be reproduced on ki-rig in 2 million attempts: Linux prefers even source ports for `connect()`, the port was odd.
- **Change:** Both scripts pass `file://<output directory>/rendezvous` as `distributed_init_method`. vLLM creates a `FileStore` for it (`parallel_state.py:1957-1960`); with the standard `VllmConfig` (one node, DP 1) no branch applies that rewrites the method. There is no time window anymore, and the result does not depend on who has occupied the port. The checked collectives, the custom AR and NCCL paths and the goldens stay the same.
- **Checked on ki-rig:** `tp_comm` and `dcp_comm` green ten times in a row each, run time as before (13.5–13.8 s and 14.3–14.8 s).
- **Not changed:** The golden generators `kernels-aot/golden/qsa_dcp.py` and `qsa_indexer_dcp.py` choose their port the same way. They only run by hand and not in `cargo test`; a failure there shows up immediately and can be repeated. The other generators use fixed ports from 29500, below the ephemeral range.

## 10. Scheduler (building block 4)

### 10.1 Goldens of the reference

- **Generator** `rust/kernels-aot/golden/scheduler.py` with `scheduler.sh` (2165842ce3):
  - It builds the reference like the KV generator (§9.1). Both now share the setup via a context manager (641cffc95e). The output of the KV generator stays the same: a new run for 4×262K gave all eight scenarios byte-identical.
  - Per scenario it drives a fresh `AsyncScheduler` with batch queue two like `EngineCore.step_with_batch_queue`: plan N+1 arises before the output of N is back.
  - The dummy worker samples one token per row from seed and output index, except for a prefill chunk. Stop token, EOS and repetition pattern are at fixed output indices.
  - Requests arrive at fixed loop iterations or after the end of another one. Aborts go through `finish_requests` at fixed iterations.
- **Logged are:**
  - every plan: scheduled tokens in order; new requests with blocks per group, computed tokens and prompt length; running requests with new blocks and output count including placeholders; finished and preempted requests; blocks to be zeroed;
  - the sampled tokens and every output with `finish_reason` and `stop_reason`;
  - after every plan and every output the state: queues, free blocks and per request status, tokens, computed and running tokens, placeholders, stale output, preemptions and whether it is in a prefill chunk.
- **Scenarios:** the eight of the KV generator (§9.1) and seven new ones:

  | Scenario | Content |
  |---|---|
  | `stops` | every criterion of `check_stop` in its order: stop token, EOS, EOS with `ignore_eos`, `max_tokens` 1 and 2, repetition, repetition behind `min_tokens`, EOS before `min_tokens` |
  | `aborts` | aborts while waiting, in prefill, in decode and after the end; a request that starts after an aborted one |
  | `logprobs` | the same prompt with prompt logprobs (no reading from the prefix cache), with first scored row 2 500 and without prompt logprobs |
  | `full_length` | a prompt three tokens below `max_model_len`, then one whose limit is `max_tokens`, after a hit on the first |
  | `preempt_queue` | pool of 46 blocks: preemption while requests wait behind it and its output is still in flight |
  | `continuation` | conversation continuation: the next prompt contains the answer. Its last tokens fill a block in the last step of the request, ended by `max_tokens` or by a stop token |
  | `preempt_resume` | pool of 20 blocks: a request with prompt logprobs (without hit) is preempted after its output has crossed a block boundary. Its prefill then runs over the output |

- **Prefill thresholds:** Seven scenarios additionally run with the thresholds 2 560, 1 024 and 512 (§1, point 2). Together there are 36 scenarios per route.
  - The launcher derives 2 560 with DFlash and more than one sequence, with TP4 512 (`launcher.sh:5301-5306`).
  - 1 024 is set by the 4×T10 profile `qwen4-35b-a3b/nvfp4/dflash2-fp8kv-4x262K-text-image`. The other Qwen4 profiles with a threshold set 0.
- **Run** `p5-scheduler` on 2026-12-21 on ki-rig with the same five routes and block counts as `p5-kv-manager` (§9.1).
  - Two preliminary runs without `continuation` and `preempt_resume` or without the threshold 1 024, respectively, gave the same content for all common files.
- **Configuration** from `config.json`, section `scheduler`:
  - `AsyncScheduler`, FCFS;
  - 4 096 tokens per step (`max_num_batched_tokens` equal to `max_num_scheduled_tokens`), as many active slots as `max_num_seqs`;
  - chunked prefill on, `scheduler_reserve_full_isl` on, one sampled token per step, no spec decode, no lookahead tokens;
  - `align` cuts with Mamba block 2 112 on the routes with prefix caching, none without prefix caching;
  - zeroing of new blocks on.

### 10.2 Port

`vllm-core/src/sched/` (87696ac1f7), plus fields and types in `request.rs` (6aed9c304c):

- **`Scheduler::schedule`** like `Scheduler.schedule` with `AsyncScheduler._update_after_schedule`:
  - **Running requests** in order, with budget, prefill threshold (only with more than one running or waiting request), capping at `max_model_len − 1` and `align` cut (`_mamba_block_aligned_split`). If the cache does not suffice, preemption proceeds from the end of the running requests until the request fits or is itself preempted.
  - **Waiting requests** only if nobody was preempted in the step: from the head, as long as slots, budget and blocks suffice.
    - Prefix hit and parting come from `get_computed_blocks`.
    - A request is only admitted if the whole sequence fits into the cache (`scheduler_reserve_full_isl`).
    - A request whose output from the time before preemption is still in flight waits at its place.
  - After the plan the scheduled tokens count as computed and in flight. A request behind its last chunk gets a placeholder for the token that is just being sampled; the next plan already decodes it.
  - **Extra step** (decision 3): After a stop token the scheduler plans the request once more, because it learns of the stop only with the output. Not at `max_tokens`: that the token in flight reaches the limit, the plan foresees.
  - Finished requests are reported by the next plan (`finished_req_ids`), preempted ones by the plan of the preemption.
- **`update_from_output`:**
  - The tokens are appended one by one, `check_stop` checks after each; after that the placeholders are resolved.
  - A stopped request is freed immediately, in plan order.
  - Stale output of a preempted request is appended but resolves no placeholders.
  - Before freeing, the completed states are published: `cache_blocks` with computed minus running tokens.
- **`check_stop`** (`sched/stop.rs`) in the order of the reference:
  1. EOS;
  2. stop token;
  3. length (`max_model_len` or `max_tokens`);
  4. `min_tokens`, which only holds back the repetition check;
  5. repetition (`check_sequence_repetition`).
- **`finish_requests`** for aborts: The reference iterates over a set of the IDs. With several IDs the Python set determines the order and thereby that of the freed blocks; the port takes the given order.
- **Prompt logprobs:** The scheduler only takes care of the hit limit (`prefix_cache_hit_limit`). With prompt logprobs the request does not read from the prefix cache. If it turns `skip_reading_prefix_cache` off, it reads up to the first scored row. The logprobs themselves are computed by the runner (Phase 3).
- **Configuration** like `verify_max_model_len`. Errors are:
  - a budget below `max_model_len` without chunked prefill;
  - a budget below `max_num_seqs`;
  - more active slots than exist;
  - a threshold above `max_model_len`.

  The port rejects Mamba groups in different cache modes.
- **Without a switch**, because no route uses them:
  - spec decode and lookahead tokens;
  - KV and encoder connectors, LoRA, encoder inputs (images come with part C);
  - structured output, streaming inputs, pauses;
  - DP throttling, prefill interval (ported on 2026-12-30, [FINDINGS-NVFP4KV](FINDINGS-NVFP4KV.md) §2), cache-aware admission, adaptive threshold;
  - priorities and synchronous scheduling.

### 10.3 Tests

- **Replay** `vllm-core/tests/scheduler.rs` (b8bdf36334):
  - Per route and scenario the test runs the same loop as the generator: arrivals, aborts, plan, dummy tokens, two steps in flight, output. Only the loads come from the golden; the port computes every plan itself.
  - After every plan and every output, plan, outputs and state are compared. In addition, per request, hit limit, end and preemptions.
  - The test also checks that in the configuration of the generator all switches not ported are off.
  - **Result on ki-rig: green.** Everything equal to the reference:

    | Route | Scenarios | Steps | Events | Preemptions | Ends: length / stop / repetition / abort |
    |---|---:|---:|---:|---:|---|
    | 4×262K | 36 | 4 542 | 9 462 | 58 | 152 / 21 / 8 / 5 |
    | 3×300K | 36 | 4 575 | 9 520 | 44 | 148 / 21 / 8 / 5 |
    | 2×524K | 36 | 4 971 | 10 304 | 34 | 144 / 21 / 8 / 5 |
    | 1×1M | 36 | 6 654 | 13 662 | 0 | 140 / 21 / 8 / 5 |
    | 4×262K without prefix caching | 36 | 4 142 | 8 662 | 3 | 152 / 21 / 8 / 5 |
    | **total** | **180** | **24 884** | **51 610** | **139** | |

- The helpers of both replays (goldens, prompts, KV configuration) are in `tests/common`. The replay of the KV manager (§9.4) stays green.
- **Unit tests** in `vllm-core`: 7, two of them new for `check_stop` (order of the criteria, repetition).
- **Mutations of the scheduler**, one each on ki-rig against the replay. It detected 23 of 30:
  - **Plan:**
    - extra step at `max_tokens` not omitted or shifted by one;
    - preemption from the head instead of from the end;
    - waiting requests admitted despite preemption;
    - whole sequence need not fit into the cache;
    - hit only for requests without preemption;
    - capping shifted by one.
  - **Threshold and `align` cut:**
    - threshold also with a single request;
    - no cut at the last cache position;
    - no cut in the middle of a block;
    - threshold not honored in the cut;
    - prefill end without the output of a resumed request.
  - **Output, completions and preemption:**
    - no placeholder;
    - completions not reported;
    - empty new blocks reported as a list instead of `None`;
    - stale output set to 0 after a preemption;
    - no publishing of the completed states after the output;
    - abort leaves the request in the queue.
  - **Stop criteria and hit limit:**
    - length checked before stop token;
    - length limit `>` instead of `>=`;
    - `min_tokens` holds back EOS;
    - `min_tokens` without effect;
    - hit limit with prompt logprobs missing.

  Two mutations the replay only detected with the scenarios `continuation` and `preempt_resume`, which were added for this: the prefill end without the output of a resumed request and the missing publishing of the states. Seven mutations have no effect on our routes:

  | Mutation | why without effect |
  |---|---|
  | request with stale output does not wait; skipped requests come back in reverse order | With two steps in flight a preemption in plan N only hits tokens from plan N−1, because a request already scheduled in the same plan is never preempted. Its output comes back before plan N+1. So at the next plan the stale output is always processed. The test compares the counter, it is correct |
  | stale output resolves placeholders | The preemption sets the placeholders to 0 |
  | states published even without placeholders | With asynchronous scheduling every row that samples has a placeholder |
  | no cut at the parting | The cut would be at least 2 112 tokens behind the start of the chunk. With 4 096 < 2 × 2 112 tokens per step every chunk ends before that at a block boundary or at the last cache position. No Qwen4 profile schedules more than 4 096 tokens per step |
  | `skip_reading_prefix_cache` not derived from the prompt logprobs | Equivalent: without a first scored row the other branch also gives the limit 0. The mutation "limit missing" is detected |
  | watermark flag always set | Watermark 0 on all routes |

- **Workspace** on ki-rig, state b8bdf36334:
  - `cargo test --release --workspace`: 37 test programs, all 174 tests green.
  - `cargo clippy --workspace --all-targets -- -D warnings` and `cargo fmt --all -- --check` are clean.

### 10.4 Findings

- **Blocks to be zeroed** (open point from §4):
  - Reported are exactly the newly allocated blocks of group 5. The block list of a new request in `NewRequestData`, in contrast, contains all its blocks, including those of a prefix hit. These are already computed and are not zeroed.
  - Checked on the schedule tape of c7 and c7b: in both runs these are 7 steps, each with a new request with a hit (2 112 or 4 224 tokens). The missing blocks are exactly its hit blocks. The other 457 steps report all new blocks.
  - The same holds in the goldens: 4 826 steps report all new blocks, 133 only a part, and there exactly the hit blocks are missing.
  - In the port `take_new_block_ids` (building block 3) delivers the blocks, the runner zeroes only these (§9.3).
- **Blocks filled by the output** (`continuation`):
  - The follow-up request hits only the block from the prompt (2 112 tokens), not the one that the answer has filled (4 224). The manager keeps a Mamba state only at the replay boundary of the prompt and at a parting (retention 0, §9.5).
  - Publishing the completed states in `update_from_output` is nevertheless visible: it hashes the block, and a hashed block comes out of the free list later than an unhashed one. Without publishing, the follow-up request on 4×262K would get block 7 instead of 28 in group 5.
  - Measured with a probe in the port: publishing changes the state of the manager in the goldens exactly once per route with prefix caching, at the end of t0 at `max_tokens`. After a stop token the extra step has already cached the block.
- **Resumption under memory pressure** (`preempt_resume`):
  - On the routes with several slots and prefix caching, u1 is preempted 34 times.
  - The reference admits u1 again as soon as its whole sequence fits into the pool. In prefill, however, u1 occupies more state blocks than in decode, and at the next step across a block boundary u0 lacks a block. This repeats every three steps until u0 ends.
  - This is behavior of the reference; the port reproduces it and changes nothing about it. On 1×1M (one slot) and without prefix caching it does not come to this.
  - The prefill of the resumed request runs over its output. The chunks are 2 112, 2 112 and 74 tokens, because the prefill end is `max(num_prompt, num_tokens − 1)`. With the end of the prompt alone the first chunk would be 4 096 tokens long.
- **Prefill thresholds**, steps per scenario against the threshold 0:
  - On the routes with `align` the threshold 2 560 is equal to the threshold 0 in every event. The chunks end there after 2 112 tokens at the latest anyway.
  - 1 024 and 512 cut smaller chunks and change the step sequences. In the small pools they also change the preemptions: `preempt_queue` on 4×262K has 3 preemptions, with 1 024 there are 8 and with 512 5.
  - Without prefix caching 2 560 also has an effect, because the chunks there reach up to 4 096 tokens.
- **Prompt logprobs with first scored row 2 500** (`logprobs`, g2): no hit. The manager does not keep the state at 2 112, only the one at the replay boundary 4 224; the limit 2 500 does not permit the latter. g3 without prompt logprobs hits 4 224 tokens.

### 10.5 Open points from building block 4

The points for building block 4 from §7, §8.6 and §9.6 are done: threshold goldens (§10.1), blocks to be zeroed (§10.4), completions in the next plan and the scheduler itself (§10.2).

| Point | Where to |
|---|---|
| Scheduler in rank 0 of the engine loop, `ModelRunnerOutput` from the runner, plans to the ranks. The stop check of the runner (`vllm-runner/src/stop.rs`, since Phase 2) is then dropped in favor of `check_stop` in `vllm-core`. | Building block 5, done (§11.1, §11.2) |
| Pass the runner's prompt logprobs through in `EngineCoreOutput`. The reference delivers them only together with an output token, never for a chunk before it (invariant in `update_from_output`). | Building block 5, done (§11.1, §11.4) |
| Stop strings: the frontend aborts the request via `finish_requests` (PLAN §2.8). | Building block 8 |
| The goldens cover the block layouts of the routes on TP2, as in §9. For the TP4 routes on 4 × T10 the layout has not been checked; the scheduler takes Mamba block and groups from the KV configuration. | Run on 4 × T10 |

## 11. Engine loop and ranks (building block 5)

### 11.1 Runner

- **Plans to the ranks** (2689dd5b39): `ProcessGroup::broadcast` from rank 0 writes the plan directly into the connections. Rank 0 waits for no other rank; the others block in the read until the plan arrives. There is no active waiting. For this vllm-sys gets `cuda::mem_get_info` and `cuda::empty_cache`.
- **Runner** (b22b2e881a):
  - A new request carries `prefill_token_ids` and `prompt_len`. This way a preempted request comes back with its previous outputs. The plan carries the preempted requests and the zeroing list of the scheduler.
  - The runner computes prompt logprobs like `PromptLogprobsWorker`: rows across all chunks, returned with the first output token. A resumed request does not deliver a second set.
  - The stop check goes through `check_stop` from `vllm-core`. `stop.rs` only derives the `StopParams` from the sampling parameters.
  - The runner checks block IDs from plans against its pool (b7a0dd98ad). An ID outside the pool is an error and not a write access behind the KV buffer.

### 11.2 Engine core and input loop

`vllm-runner/src/engine.rs` and `plan.rs` (96a07a7580):

- `EngineCore::step` corresponds to `step_with_batch_queue` (`v1/engine/core.py:758-870`) with the queue of two steps. Early aborts take effect before `update_from_output`.
- The port computes a step in the loop itself, not alongside it. The queue therefore changes when the engine waits, not what it plans. Requests that arrive during this time it has treated like the reference since building block 11 (§17.5).
- `kv_cache_config` and `scheduler_config` derive the settings of the scheduler from the KV layout of the runner and the route.
- `RankExecutor` sends every plan to the other ranks, which execute it in `serve_plans`. The plans are binary encoded (`plan.rs`).
- `run_engine` is the loop of `run_busy_loop` over channels: without work it waits for requests, before every step it takes up the new ones, after every step it sends the outputs on.
- The engine only drives routes with a shared block pool. It rejected the NVFP4 KV route with one pool per group (`KvPlan::Compact`) (§11.6), until building block 11 (§17.2).

### 11.3 Block count from its own memory

`vllm-runner/src/rank.rs` (b7a0dd98ad). The pool of a rank has one of three sizes:

- the number of the route, as before;
- a fixed number, the same on all ranks. This is the way for parity runs; there the reference fixes its number via `--kv-cache-memory-bytes`;
- a measured number. It follows the calculation of the reference:
  - `determine_available_memory` (`v1/worker/gpu_worker.py:678-801`), `memory_profiling` (`utils/mem_utils.py:245-345`) and `request_memory` (`v1/worker/utils.py:843`);
  - the starting point is the free memory after the communicators, with emptied cache;
  - after that weights and kernels load, and a trial run computes one step;
  - consumed is what is less free afterwards; in addition comes the peak of the trial run above what stays occupied;
  - available is `ceil(total × gpu_memory_utilization)` minus both. The blocks are available ÷ page size, the minimum over the ranks;
  - a CUDA graph estimate is dropped, because the routes run eager.

**Deviations of the trial run from the reference:**

| Point | Reference | Port |
|---|---|---|
| Requests | `_dummy_run(max_num_tokens, is_profile=True)`: 4 096 tokens over `max_num_seqs` requests, the rest one token each onto the last (`gpu/input_batch.py:135-162`) | same. In `align` at most one Mamba block per request, as the scheduler cuts; not effective on any current route |
| Attention | `skip_attn=True` | a real step with attention on a small pool. The port subtracts its bytes from the peak |
| Sampler | two passes, the second with `SamplingParams.for_sampler_warmup()` (`sampling_params.py:1480-1496`, `gpu/model_runner.py:1041-1064`) | one step with default parameters. With at most four rows this is a matter of a few MiB (inferred) |
| Prompt logprobs | not in the trial run | in the trial run, 20 per request. Without them the number does not suffice (below) |
| Allocator | `_scoped_allocator_max_split(max_split_size_mb=20)` in the trial run | not reproduced; the calculation uses the allocated peak, not the reserved one |
| Multiples of 16 | – | a measured number that is a multiple of 16 is made smaller by one. The AOT kernels are specialized to the block count like Triton by JIT (`_compress_qsa_groups_kernel`, ring pages), and the recipes contain only the variant of the route numbers. A fixed number stays as it is; with 256 blocks the kernel reports the missing variant |
| extensible KV cache | on for TP4 without `--kv-cache-memory-bytes` (§1) | not ported; the TP2 routes run with `--no-enable-extensible-kv-cache` |

**Measured** on ki-rig, both ranks, `GPU_UTIL` 0.95 as in the FP8 profiles for 2×2080 Ti:

| Route | Reference | Port without prompt logprobs in the trial run | Port with prompt logprobs |
|---|---:|---:|---:|
| fp8kv (1×1M) | 668 | 725 | 659 |
| fp8kv2x (2×524K) | 668 | 726 | 660 |
| fp8kv3x (3×300K) | 668 | 726 | 660 |
| fp8kv4x (4×262K) | 667 | 726 | 660 |

Breakdown for fp8kv4x on rank 0:

- total 21.48 GiB; free after the communicators 21.03 GiB; requested 20.41 GiB;
- consumed 11.71 GiB;
- peak 0.46 GiB, with prompt logprobs 1.22 GiB;
- available 8.22 GiB and 7.48 GiB, respectively;
- one block has 11.60 MiB.

Without prompt logprobs the port needs 0.66 GiB less than the reference outside the KV cache (reference: 7.56 GiB available, §4). With them it is 7 to 9 blocks below it. On the three profiles with several requests every measured number still holds as many requests of full length as the profile promises. According to the server logs of the reference such a request needs 134 blocks on 4×262K, 152 on 3×300K and 258 on 2×524K (§8.3); that is 536, 456 and 516 blocks.

### 11.4 Tests

- **Without GPU** (`vllm-runner/tests/engine.rs`):
  - All 180 scenarios of the five routes run through the engine core, event-equal to the reference. A stand-in of the runner mirrors the state from the plans, with encoding and return path of the plans.
  - Also checked are the derived settings against `config.json`, early aborts, the channel loop and the requests of the trial run on the four FP8 routes and an `align` variant of 1×1M.
  - Unit tests for the encoding of the plans, the range check of the block IDs and the rounding around multiples of 16.
- **On the GPUs:**
  - `ranks_measure_their_kv_blocks` measures the four FP8 routes (§11.3). After that the test computes the step of the trial run next to the measured pool.
  - `ranks_run_the_engine_on_the_route` and `ranks_run_the_engine_without_prefix_caching`: rank 0 drives the engine core over the real runners of both ranks. The pool has a fixed 300 blocks. The scenarios come from the goldens.
  - The events are compared as without GPU. For requests with prompt logprobs from the first row the test also checks the structure: once, with the first token, rows equal to prompt − 1, prompt token and rank ≥ 1 per row, logprob ≤ 0. The values themselves are a matter for building block 6.
  - **Result: green.**

    | Run | Scenarios | Steps | Events | Preemptions | Ends: length / stop / repetition / abort |
    |---|---:|---:|---:|---:|---|
    | 4×262K | 11 | 990 | 2 118 | 42 | 54 / 5 / 2 / 5 |
    | 4×262K without prefix caching | 4 | 498 | 1 038 | 1 | 15 / 4 / 2 / 0 |

    The 11 scenarios are `aborts`, `continuation`, `edges`, `junction`, `logprobs`, `lru`, `preempt_queue@1024`, `preempt_resume`, `repeat_and_salt`, `stops` and `twins_same_step@512`; without prefix caching `junction`, `preempt_queue@1024`, `preempt_resume` and `stops`. `logprobs` runs without the first scored row 2 500 of the goldens, because the API has no starting point.
- **Workspace** on ki-rig: see §11.7.

### 11.5 Findings on memory

The engine tests first ran with the number of the route and with measured numbers. Four runs on 4×262K, the first three without `PYTORCH_CUDA_ALLOC_CONF`, as the reference runs on 2×2080 Ti:

| Pool | Result |
|---|---|
| 667 (number of the route) | abort in `preempt_resume`: libtorch does not get the 486 MiB for a logits chunk of the prompt logprobs (1 024 rows × 248 832 × bf16). 21.08 GiB occupied, of which 19.90 GiB by libtorch and 0.59 GiB reserved but free |
| 726 (measured, without prompt logprobs in the trial run) | abort in `logprobs`, the same request |
| 659 (measured, with prompt logprobs) | abort in `preempt_queue@1024`: `cuLaunchKernelEx` for `_qsa_sparse_paged_gqa_splitk_kernel` reports `CUDA_ERROR_OUT_OF_MEMORY` |
| 659, `expandable_segments:True` | both tests green. At the end 0.38 GiB free, without prefix caching 0.21 GiB |

The memory values after every scenario with a fixed 300 blocks explain the third run:

- 15.01 GiB stay occupied, of which 3.40 GiB KV cache. The allocated peak is 1.21 GiB above that, exactly the peak of the trial run.
- Up to 17.04 GiB are reserved, that is, 0.82 GiB above the allocated peak. This is fragmentation of the caching allocator.
- Outside libtorch the memory grows by 0.26 GiB in `preempt_queue@1024`: free goes down, reserved stays the same. This is the driver at the first start of a kernel, presumably local memory or a module (inferred; clarified in §23.5: local memory).
- The calculation of the reference leaves over `requested` only 21.48 − 20.41 GiB, minus the context before the starting point (0.35 to 0.45 GiB), that is, about 0.65 GiB. Fragmentation and driver together needed 1.08 GiB.
- With expandable segments the fragmentation drops to 0.21 to 0.38 GiB, and the runs fit just barely.

Further findings:

- Whether the reference at 0.95 delivers prompt logprobs over 1 024 rows and more had not yet been measured here. Building block 6 has checked it: it does not (§12.3).
- If a process is still shutting down on a GPU, a rank measures too high: in the last run rank 1 had 0.3 GiB less free at the starting point and came to 665 blocks. The minimum over the ranks caught that. The reference calculates the same way.
- Rank 0 of the tests is the test process itself. In the first workspace regression its caching allocator kept the memory of the measuring test after that test. The following engine test hung with 21.6 GiB on GPU 0 without load while GPU 1 ran at full load; rank 1 was presumably waiting in a collective (inferred; why such an error led to a standstill is in §23.6). Since ec634399a8 `with_sized_runner` empties the cache after the run. With this `tests/engine.rs` runs through in one process: measurement, then both engine tests with 300 blocks.

### 11.6 Open points from building block 5

The points for building block 5 from §8.6, §9.6 and §10.5 are done: block count (§11.3), engine loop and ranks (§11.2), stop check via `vllm-core` and prompt logprobs in the outputs (§11.1).

| Point | Where to |
|---|---|
| Memory margin of the server: with the calculation of the reference the margin does not suffice for fragmentation and driver memory (§11.5). Possible are expandable segments (0.2 to 0.4 GiB margin measured), a fixed deduction or a smaller `GPU_UTIL`. This touches the host target "at least the capacity of the reference" | examined in §23; open is only whether the server switches on expandable segments itself |
| Parity runs with a fixed block count on both sides, in the reference via `--kv-cache-memory-bytes` | Building block 6 |
| Whether the reference at 0.95 delivers prompt logprobs over 1 024 rows | Building block 6 |
| NVFP4 KV route (pool per group, without prefix caching) in the engine | before building block 10 |
| The route `fp8kv` (1×1M) runs in the runner without `align`, the launcher switches on prefix caching with `align` for FP8 KV (decision 4). The goldens of 1×1M run with `align` | before building block 10 |
| Block count of the TP4 routes via the extensible KV cache | Run on 4 × T10 |

### 11.7 Regression

Workspace on ki-rig, state ec634399a8:

- `cargo test --release --workspace -- --test-threads=1`: 38 test programs and 5 doc test sections, all 187 tests green. Among them is `tests/engine.rs` with measurement and both engine runs in one process.
- `cargo clippy --workspace --all-targets -- -D warnings` and `cargo fmt --all -- --check` are clean.

## 12. Parity of the engine (building block 6)

### 12.1 Method

Over HTTP a request arrives when it arrives, and who computes with whom in one step determines the bits. The comparison therefore fixes the arrivals:

1. **Reference run A** (`rust/parity/run_engine.sh <run> main`): A client keeps `max_num_seqs` + 2 requests open, so someone is almost always waiting. The schedule tape (`rp_schedule.py`) records per request after how many plans (`schedule()`) and how many outputs (`update_from_output()`) it came into the scheduler. In addition `rp_topk.py` writes down every block selection of the QSA indexer per rank.
2. **Reference run B** (`run_engine.sh <run> repeat <A>`): the same requests to a new server. `rp_arrivals.py` holds each one back and releases it at the point at which it entered in A. This shows what the reference itself reproduces with the same schedule.
3. **Port free** (`run_engine_port.sh <run> <A>`): The program `rustport-engine` lets the same requests with the same IDs enter its engine at the same points.
4. **Port with replay** (`--topk`): like 3, but every rank takes over the block selection from A. Then nothing is left to chance (deviation A6), and every request must be bitwise equal at every length.

The points are reproducible because `step_with_batch_queue` in this fork does not look at the time: whether the engine plans or fetches an output depends solely on the length of the queue and on the requests. The requests carry fixed IDs (`X-Request-Id`), because the runner frees the slots of requests that finish at the same time in the order of the IDs.

`engine_compare.py` compares two runs: the schedule tape event by event (arrivals, tokens per request, prefix hits, block lists, zeroing lists, preemptions, completions, orders), then per request tokens, finish reason, top logprobs and prompt logprobs.

Both sides compute with the same fixed block count, in the reference via `--kv-cache-memory-bytes` (12 165 120 bytes per block).

### 12.2 Runs and results

The main set (`engine_set.py`, load `main`) has 84 requests in two phases: 58 mixed (short, medium and long prompts up to 256 000 tokens, sampling with and without seed, penalties, prompt logprobs) and 26 with common prefixes (same documents with other questions, a part of a document, continued answers, `cache_salt`, prompts with exactly two blocks and one token more). All runs compute on 2 × 2080 Ti with the NVFP4 checkpoint, FP8 KV, 550 blocks and prefix caching with align; spec decode is off.

43 requests stay up to 2 048 tokens of context, 39 are above that, 2 draw without seed. "Bitwise equal" means: same tokens, same finish reason, same top logprobs and prompt logprobs.

| Route | Comparison | Schedule | up to 2 048 | above | without seed |
|---|---|---|---|---|---|
| 4×262K | Port with replay against A | same, 3 783 steps | 43/43 | 39/39 | 2/2 ¹ |
| 4×262K | Port free against A | same | 43/43 | 0/39 | 2/2 ¹ |
| 4×262K | Reference B against A | same | 43/43 | 0/39 | 2/2 |
| 3×300K | Port with replay against A | same, 4 967 steps | 43/43 | 39/39 | 2/2 ¹ |
| 3×300K | Port free against A | same | 43/43 | 0/39 | 2/2 ¹ |
| 3×300K | Reference B against A | same | 43/43 | 0/39 | 2/2 |
| 2×524K | Port with replay against A | same, 7 343 steps | 43/43 | 39/39 | 2/2 ¹ |
| 2×524K | Port free against A | same | 43/43 | 0/39 | 2/2 ¹ |
| 2×524K | Reference B against A | same | 43/43 | 0/39 | 2/2 |

¹ Without a seed the port draws different tokens (decision from Phase 3). Up to the point at which the tokens part, the logprobs are equal.

In each of these runs 12 requests with together 111 936 tokens come from the prefix cache. Hit lengths and block lists are in the schedule tape and are equal.

**Spread above 2 048 tokens** (`spread.py`, port free against A and B): Counted is how often the port at the first output token is farther from one of the two reference runs than these are from each other. A third run of the reference would on average be so for two thirds of the requests.

| Route | Port farthest away | expected | P(at least that many) | Port parts first |
|---|---|---|---|---|
| 4×262K | 26/39 | 26.0 | 0.575 | 7/39 |
| 3×300K | 28/39 | 26.0 | 0.311 | 7/39 |
| 2×524K | 25/39 | 26.0 | 0.699 | 8/39 |

With only two reference runs this test is weak: only 32 of 39 would be conspicuous (P < 0.05). The exact statement above 2 048 tokens comes from the replay.

**Small KV cache** (4×262K with 140 blocks, not a shipped configuration):

| Load | Comparison | Schedule | up to 2 048 | above |
|---|---|---|---|---|
| `tight` | Port with replay against A | same, 516 steps, requests wait for blocks | 4/4 | 5/5 |
| `tight` | Port free against A | same | 4/4 | 0/5 |
| `tight` | Reference B against A | same | 4/4 | 0/5 |
| `preempt` | Port with replay against A | same, 1 118 steps, 12 preemptions | 5/5 | 6/6 |
| `preempt` | Port free against A | same | 5/5 | 0/6 |
| `preempt` | Reference B against A | same | 5/5 | 0/6 |

Spread: `tight` 3/5 (expected 3.3), `preempt` 6/6 (expected 4.0; P = 0.088). The six of `preempt` are not conspicuous by themselves, and the main set does not confirm them.

**Near the context limit** (load `long`): a prompt that fills `max_model_len` up to about 1 500 tokens, alongside two short requests and one with 30 000 tokens, then the same document with another question from the prefix cache.

| Route | Longest prompt | Prefix hit | Comparison | Schedule | up to 2 048 | above |
|---|---|---|---|---|---|---|
| 2×524K | 522 817 tokens | 521 664 tokens | Port with replay against A | same, 940 steps | 3/3 | 3/3 |
| 2×524K | | | Port free against A | same | 3/3 | 0/3 |
| 2×524K | | | Reference B against A | same | 3/3 | 0/3 |
| 3×300K | 298 526 tokens | 297 792 tokens | Port with replay against A | same, 575 steps | 3/3 | 3/3 |

On 4×262K the main set with 256 000 tokens already comes close to the limit.

### 12.3 Findings

- **Arrivals during a step:** The reference also takes up requests while it waits for the output of a step (`EngineCore._wait_for_output`, `v1/engine/core.py:1928`). The port computes the step to the end and takes them up afterwards. This changes nothing in the plan: in both cases the next one only arises after this output. `engine_compare.py` therefore puts such arrivals behind the output.
- **Bug in the port, fixed** (e59ebd004f): If a request asks for fewer top logprobs than another one in the same batch, its row is wider than `num_logprobs + 1`. The reference cuts the row to the columns of the request and then merges duplicate tokens (`append_logprobs_for_next_position`, `logprobs.py:178`). The port did it the other way round and delivered one entry too many. Tokens and values were correct. A request alone has exactly these columns, so none of the earlier runs showed it.
- **Prompt logprobs at the cache size of the profile:** The reference does not deliver them over 1 024 rows and more (run `p5-b6-plp`, 4×262K, 667 blocks, `GPU_UTIL` 0.95). A single request with 4 000 prompt tokens and `prompt_logprobs` 20 ends with `torch.OutOfMemoryError` in `compute_prompt_logprobs`: 486 MiB are requested, 248 MiB are free. The engine process ends with that, and every further request gets HTTP 500. The port counts prompt logprobs in the trial run and therefore comes to 7 blocks fewer (§11.3). Nothing has been changed in the reference.
- **Preemption on the profiles:** The launcher ends a server whose KV cache does not hold `MAX_NUM_SEQS` requests with `MAX_MODEL_LEN` tokens (`validate_configured_kv_concurrency`). On the profiles there is therefore practically no preemption. For the runs `tight` and `preempt` (140 blocks) the fork copy skips this check on explicit request (`allow_tight_kv.sh`, `RUSTPORT_ALLOW_TIGHT_KV=1`).
- **Preemption and resumption:** In the run `preempt` the reference preempts twelve times: two requests with 82 228 tokens three times each and two short ones three times each, one with seed and penalties, one with prompt logprobs. Long ones come back partly with 78 144 or 80 256 tokens from the prefix cache, partly from the start. The port preempts in the same steps and with the block selection of the reference delivers all 11 requests bitwise equal. In the run `tight` nothing is preempted; there requests wait until enough blocks are free.

### 12.4 What the runs do not cover

- **Spec decode:** All runs compute without DFlash2 and therefore without the threshold for long prefills (§1, point 2). With DFlash2 the comparison follows in Phase 6.
- **Block count of the profiles:** Both sides compute with 550 blocks instead of the 667 of the profile, so that prompt logprobs fit into the reference.
- **Aborts by the client:** The parity set aborts no request. The schedule with aborts is checked by the scenario `aborts` from §11.4, without GPU and on both ranks; the outputs of the other requests are not compared against the reference there. Aborts over dropped connections belong to the HTTP server (building blocks 10 and 11).
- **Text:** The requests come as token IDs. Tokenizer, chat encoding, stop strings and parsers follow in building blocks 7 to 9.

Still open from §11.6 are the memory margin of the server, the NVFP4 KV route in the engine, `align` on 1×1M and the block count of the TP4 routes. The two points for building block 6 are done.

### 12.5 Regression

Workspace on ki-rig, state of the crates e59ebd004f:

- `cargo test --release`: 39 test programs and 5 doc test sections, all 192 tests green. `vllm-core` and `vllm-loader` ran without GPU, `vllm-sys`, `vllm-model` and `vllm-runner` afterwards with `--test-threads=1` on both GPUs.
- `cargo clippy --workspace --all-targets -- -D warnings` and `cargo fmt --all -- --check` are clean.
- The first port run on 4×262K ran before the correction of the top logprobs (§12.3). It has been repeated with the corrected port; the tables in §12.2 name the repetition.

## 13. Tokenizer and chat encoding (building block 7)

### 13.1 Origin and license (decision 2)

The comparison with the upstream model `Qwen/Qwen4-35B-A3B` (revision c93e56b88723, license Apache-2.0) went through the checksums of the file list from Hugging Face. No file contents had to be loaded for this.

- **Same** as in the NVFP4 checkpoint: `encoding_qwen4.py`, `tokenization_qwen4.py`, `processing_qwen4.py`, `qwen4_detector.py`, `tokenizer_config.json`, `tiktoken.model`, the configurations of the image and video processors, `generation_config.json`, `configuration.json` and `README-tokenizer.md`. `LICENSE.upstream` in the checkpoint is the license file of the upstream model ("Copyright 2026 Alibaba Cloud").
- **Different**, as expected for a quantized checkpoint: `config.json`, README, `LICENSE`, `.gitattributes` and the weight index.

So the first branch of the decision applies: the port derives from these files under Apache-2.0 and names Alibaba Cloud and the Qwen Team in the derived files (`tokenizer.rs`, `chat/encoder.rs`).

### 13.2 Goldens of the reference

`kernels-aot/golden/text.sh` lets the classes of the reference compute on the CPU, in four parts side by side (about 23 s). The run is called `p5-text`.

| File | Cases | Content |
|---|---|---|
| `tokenizer.json` | 1 | vocabulary, special tokens, surface forms; every code point in six surroundings (hash per 1 024); `isspace` and `isprintable` |
| `decode.jsonl` | 6 000 | random IDs, also invalid UTF-8 and special tokens: text, token strings, text without special tokens |
| `encode.jsonl` | 20 026 | chosen and random texts, with and without recognition of the special tokens |
| `long.jsonl` | 23 | runs of the same characters and texts up to 1.1 million characters |
| `render.jsonl` | 1 054 | whole requests via the path of the chat route and of `/tokenize`: IDs of the prompt and order of the images, or the error |
| `encoder.jsonl` | 78 | `Qwen4ChatEncoder.encode` directly: segments or the error |
| `prompt.jsonl` | 2 400 | `TokenizeParams` on text and ID prompts |
| `json.jsonl` | 8 073 | `json.loads` and `json.dumps` |

- The path via Hugging Face (text prompts) and the direct path via tiktoken (chat segments) give the same IDs in all 20 026 texts. The port therefore has only one encoder.
- The requests cover thinking on and off, all values of `reasoning_effort`, several turns, kept and discarded thinking, tools, reordered tool results and image placeholders.

### 13.3 Crate `vllm-text`

Pure CPU work without `unsafe`:

- **`tokenizer`:** vocabulary from `tiktoken.model`, special tokens from `tokenizer_config.json`, its own BPE merging with a heap. No code from tiktoken has been taken over. The pre-tokenization uses `fancy-regex` 0.19.0, `regex-automata` 0.4.18 and `regex-syntax` 0.8.11, the versions from tiktoken 0.14.0 in the reference image. Unicode tables and backtracking limit are therefore the same.
- **`chat`:** `parse_chat_messages`, the Qwen4 encoder and the `Qwen4Renderer` with the merging of the `chat_template_kwargs`. The result is token IDs and the list of media in the order of their placeholders.
- **`params`:** `TokenizeParams` with length check, truncation and the messages of the reference.
- **`pyjson`:** JSON values with the semantics of Python. Tool schemas and arguments get into the prompt via `json.dumps`, so the token IDs depend on details such as `1.0`, `1e-07`, `Infinity`, arbitrarily long integers and the order of duplicate keys. Error messages show values with `repr`.

New packages: `fancy-regex` and `base64` (decision 1), plus as their dependencies `regex-automata`, `regex-syntax`, `aho-corasick`, `bit-set` and `bit-vec`.

### 13.4 Tests

`crates/vllm-text/tests/golden.rs` replays all goldens as far as they belong to the building block; in addition there are five unit tests.

| Comparison | Result |
|---|---|
| vocabulary, special tokens, surface forms | same |
| all code points without surrogates in six surroundings | same |
| decoding | 6 000/6 000 |
| encoding, with and without special tokens | 20 026/20 026 |
| long texts | 23/23, one of them with the same error message |
| whole requests | 935/935: 885 prompts, of which 64 with images in the same order; 50 errors with the same message and the same parameter |
| segments of the encoder | 78/78 |
| length check and truncation | 1 680/1 680 parameter sets without padding, each as text and as IDs |
| JSON | 8 073/8 073; for errors only that both sides reject is compared |

- **119 requests are missing** from the comparison: in the reference they already fail at the Pydantic check. That check belongs to the HTTP server (building block 10); the cases are ready for it in the golden.
- **Real text**, once and without a golden in the repo: 20 026 sections from the source tree of the reference (36.1 million characters, 9.56 million tokens) give the same IDs.
- **Injected faults:** 16 deliberate changes to the port, each violating one rule of the reference. 14 were noticed immediately. For the other two (`uuid` on a text part, order of the images with reordered tool results) cases were missing in the golden; since the addition all 16 are noticed.
- **Bug in the port, fixed:** If a floating-point number lies exactly in the middle between two equally short representations, Python chooses the even digit, Rust rounds up (`-2215599002060575.25`: `.2` versus `.3`). `json.jsonl` showed this.

### 13.5 Findings

- **Very long runs of whitespace:** 1.1 million spaces before a character the reference answers with HTTP 400 and "Regex error while tokenizing: … Max stack size exceeded for backtracking". 400 000 work. The port behaves the same.
- **`reasoning_content`:** The check of the request renames it to `reasoning` (`chat_completion/protocol.py:600`), the message processing reads only `reasoning`. The server in building block 10 must take this over, otherwise the thinking of earlier turns would be lost.

Deviations of the port:

- The port rejects `padding` (except `true`), `return_tensors`, `conversation` and `self` in `chat_template_kwargs` with an error. In the reference they fail or change the shape of the result.
- `TokenizeParams` has no padding, no lowercasing and no token offsets. No route of the port sets them.
- The port rejects JSON with more than 1 000 levels. Python aborts at its own recursion limit; this has not been compared.
- A lone surrogate (`"\ud800"`) becomes U+FFFD already on reading, in the reference only in tiktoken. The IDs are the same.
- Values that Pydantic does not let through, such as a number as the text of a part, give an error with its own wording.

### 13.6 Open points from building block 7

- **Building block 10:** check of the requests like Pydantic including renaming of `reasoning_content`, tools in the form of `model_dump()`, handing over the errors as HTTP 400.
- **Part C:** loading the images and filling in the placeholders. The golden records for 64 requests with images the length after filling; so far only the IDs before that have been checked. The limits per prompt (`--limit-mm-per-prompt`) are built and checked only with unit tests. Done in building block 12 (§18).
- Detokenizer, stop strings and parsers follow in building blocks 8 and 9.

### 13.7 Regression

Workspace on ki-rig, state of the crates 35453d8435:

- `cargo test --release`: all 207 tests green. `vllm-core`, `vllm-loader` and `vllm-text` ran without GPU (30 tests), `vllm-sys`, `vllm-model` and `vllm-runner` with `--test-threads=1` on the GPUs (177 tests).
- Test programs that need only one GPU ran in two lanes side by side, one GPU each. All others followed one by one on both GPUs.
- The two tests of the simulated TP (`vllm-sys/tests/sim_tp.rs`) need the feature `sim-tp`. It is missing when `vllm-sys` is built alone; they were therefore run afterwards.
- `cargo clippy --workspace --all-targets -- -D warnings` and `cargo fmt --all -- --check` are clean.

## 14. Detokenizer and output (building block 8)

### 14.1 Goldens of the reference

`kernels-aot/golden/output.sh` runs the `OutputProcessor` of the reference on the CPU, with its slow detokenizer, its logprobs processor and its queue per request. In addition come the functions of the routes that make responses from it. The outputs of the engine are made up, so that every token sequence can occur. The run is called `p5-output`.

| File | Cases | Content |
|---|---:|---|
| `text.jsonl` | 6 500 | text per token for 124 162 tokens: characters across several tokens, invalid UTF-8, special tokens, IDs outside the vocabulary; 500 prompts that end in the middle of a character |
| `stop.jsonl` | 4 000 | 7 004 requests, of which 2 779 with `n` > 1: stop strings, several tokens per step, `min_tokens`, `stream_interval`, aborts, slow readers; 4 600 ends by a stop string |
| `logprobs.jsonl` | 1 500 | logprobs of the output and of the prompt; 5 955 responses in the formats of the completions and the chat route, 798 of them with echo of the prompt |
| `words.jsonl` | 3 021 | `bad_words` as token sequences, 215 of them with error |
| `format.json` | 122 | `usage`, `finish_reason` of the chat route, check of `stop` |

`scheduler.sh` now also records the prefill statistics of the first output: prompt tokens, hits in the prefix cache, newly cached tokens. The new run `p5-scheduler-2` equals `p5-scheduler` in all 185 files except for these 889 entries.

### 14.2 Port

- **`vllm-text::output`:** `OutputProcessor` keeps text, logprobs and counters per request. It takes the outputs of a step and returns two lists: what the readers get, and which requests the engine must abort. It does not know channels and tasks; those belong to the server.
- **`detokenizer`, `logprobs`, `bad_words`:** the slow detokenizer with stop strings, the texts for the logprobs and the token sequences for `bad_words`.
- **`response`:** logprobs in both formats of the API, prompt logprobs, `usage`, `finish_reason`. `serde` writes the output; no new packages were added.
- **`vllm-core`:** `PrefillStats` per request, emitted with its first output.
- **`vllm-runner`:** `RouteSampling` loads the tokenizer and accepts `bad_words`, which it rejected until now. `RequestOutput::into_engine_output` connects engine and text side.

### 14.3 Tests

| Comparison | Result |
|---|---|
| text per token | 6 500/6 500 |
| stop strings, steps, aborts, readers | 4 000/4 000 cases, containing 3 881 aborts to the engine |
| logprobs and their formats | 1 500/1 500, the JSON identical character by character |
| `bad_words` | 3 021/3 021, errors with the same message and the same parameter |
| `usage`, `finish_reason`, check of `stop` | 122/122 |
| prefill statistics | 889/889, in the replays of the scheduler and of the engine core |

- **Through the engine:** `a_stop_string_ends_its_request_in_the_engine` drives the engine core with the stand-in of the runner. The stop string ends the request in the engine before its last output. A second request with `n` = 2 and the same prompt gets its whole text and reports hits in the prefix cache.
- **One relaxation:** If a client aborts a request with several running answers, the reference goes through these in the order of a Python set. Order and cache numbers of the last output are chance there. The test sorts in this case and only requires that the numbers belong to one of the answers.
- **Injected faults:** 78 deliberate changes, one at a time. 68 were noticed, two of them only after additions to the golden: prompts whose last character is split by special tokens, and ranks with equally large logits. The remaining ten:
  - Four hit code that has no effect. It has been removed: a double offset for the stop token, the subtraction of an always empty text for split characters, a flag for the first output, the comparison of the first tokens in `bad_words`.
  - Six are equivalent: window 4 instead of 5; `<` instead of `<=` for `min_tokens`; the jump back without new text; three instead of four tokens of surroundings for a character; hits with instead of without KV connectors, which the port does not have; the limitation of the newly cached tokens to the prompt. The latter takes effect in no scenario; it stays as in the reference.

### 14.4 Findings

- **Text and tokens diverge when streaming:** With stop strings the detokenizer holds back `max(len(stop)) - 1` characters, the token IDs go out immediately. So a chunk can have tokens without text and the other way round.
- **After a stop string** the engine keeps computing until the abort arrives. The text side discards these tokens; they do not count in `usage`.
- **Logprobs of split characters:** Every token before the last has empty text, the last one carries the whole. If there is still text in the same token before the started character, that too moves to the last token.
- **Prompt logprobs when streaming:** The first chunk of every answer carries them, the later ones an empty list, not `null`.
- **`bytes` in the chat logprobs:** With `return_tokens_as_token_ids` the entry itself shows the bytes of the text, but its `top_logprobs` show the bytes of `token_id:…`. The port takes this over.

Not taken over, because no route of the assignment emits or needs it: rank and sum of the logprobs of the output, inputs as a stream, pooling, LoRA, tracing, KV transfer, `detokenize=False`.

### 14.5 Open points from building block 8

- **Building block 10:** unique request IDs; queue per reader (`RequestOutput::merge` is there); construction of the responses and SSE chunks, echo; limit for the number of stop strings; errors of the engine (`error`) as HTTP 500; a common tokenizer for server and `RouteSampling`.
- **Building block 10, number format:** The reference writes non-streaming responses with `json.dumps`, chunks when streaming with Pydantic. Very small numbers look different (`1e-05` versus `0.00001`). The goldens so far check the Pydantic form.
- **Building block 9:** parsers for thinking and tool calls; `reasoning_tokens` in `usage` comes from it.

### 14.6 Regression

Workspace on ki-rig, state of the crates 49f097489d:

- `cargo test --release`: all 213 tests green. `vllm-core`, `vllm-loader` and `vllm-text` ran without GPU (36 tests), `vllm-sys`, `vllm-model` and `vllm-runner` with `--test-threads=1` on the GPUs (177 tests, including the two tests with the feature `sim-tp`).
- Test programs that need only one GPU ran in two lanes side by side, one GPU each. All others followed one by one on both GPUs.
- `cargo clippy --workspace --all-targets -- -D warnings` and `cargo fmt --all -- --check` are clean.

## 15. Parsers for thinking and tool calls (building block 9)

### 15.1 Goldens of the reference

`kernels-aot/golden/chat_parser.sh` runs the parser of the reference on the CPU: `DelegatingParser` with `Qwen4Parser`, plus `ChatStreamProcessor` and the functions with which the chat route assembles a message. Recorded answers of the model contain almost only well-formed calls. The answers are therefore made up: calls following the chat template, such with missing, duplicated and swapped markers, markers as ordinary text, characters across several tokens and random sequences of markers. The run is called `p5-parser` and takes about one minute.

| File | Cases | Content |
|---|---:|---|
| `full.jsonl` | 12 000 | whole answers, 2 903 of them with a call, 99 with an exception of the reference |
| `stream.jsonl` | 7 000 | the same when streaming, 376 631 steps; the chunks come from the detokenizer of the reference, also with stop strings and slow readers |
| `lag.jsonl` | 7 000 | 407 666 steps in which the text lags up to 60 characters behind its tokens; aborts without tokens |
| `args.jsonl` | 3 512 | 106 texts against 48 schemas, calls with whitespace in the tags or repeated keys, calls as JSON; every case whole and as a stream |
| `request-1.jsonl`, `request-0.jsonl` | 1 176 each | requests with tools and thinking settings, with and without `VLLM_ENFORCE_STRICT_TOOL_CALLING` |

All cases are distributed over four configurations of the server: thinking and tools, thinking only (the default of the launcher), tools only, neither.

### 15.2 Port

`vllm-text::parser`, about 2 500 lines without new packages:

- **`grammar`, `lexer`, `scanner`, `events`:** the state machine over the markers. It recognizes `<think>`, `</think>`, `<tool_call>`, `</tool_call>` and all other special tokens by the token ID, the inner markers (`<function=`, `<parameter=`) by the text.
- **`engine`:** turns the events into messages and chunks; holds back whitespace and text after a call, like the reference.
- **`arguments`, `schema`:** parameters to JSON, conversion into the types of the schema. Instead of the regular expressions of the reference, handwritten code checks the tags; an expression with backtracking could hit its limit with long arguments.
- **`ChatParsers`:** the interface for the server. `check_tools` checks the request, `adjust_output` configures the detokenizer, `parse` takes apart a whole answer, `stream` delivers the parser of a stream.

The parser engine of the reference can do more than Qwen4 needs: JSON arguments as a format of their own, several calls in one JSON field, message headers, check of the tool names. With the Qwen4 grammar this code is not reachable. It has not been ported.

### 15.3 Tests

| Comparison | Result |
|---|---|
| whole answers: message as JSON, `finish_reason`, thinking tokens | 12 000/12 000 |
| streaming from the detokenizer: every chunk as JSON, `finish_reason`, thinking tokens per step | 7 000/7 000 |
| streaming with text behind its tokens | 7 000/7 000 |
| arguments and their types, whole and as a stream | 3 512/3 512 |
| requests: rejection, detokenizer setting, thinking on or off | 1 864/1 864 |

- **Exceptions:** Where the reference fails, the port fails at the same place with the same reason. Type and text of the exception are compared; for a name that is not a text, only the type and the field.
- **IDs of the calls** are random. The test numbers them on both sides by their first appearance.
- **Not compared** are 488 requests that already fail at the check of the request or at the chat encoding. The chat encoding is checked by §13, the check of the request follows in building block 10.
- **Injected faults:** 155 deliberate changes, one at a time; 149 are noticed. A first pass let 34 of 154 through. 17 of these hit code without effect, which has been removed, above all the resetting of engines that run only once. For 12 more the goldens got new cases. These cases also found a bug in the port: the wrong message for an invalid schema, and a message without arguments where the reference has none. The six remaining changes are equivalent:
  - two signals of the grammar that nobody reads: the end of thinking by `<tool_call>` outside the thinking pass and the end of a call without a name;
  - the choice of the longest marker, because no marker begins with another;
  - a flag that only saves time;
  - a value of a single line break when continuing an open parameter, which never arrives there;
  - the sign of `-0.0`, which is dropped as an integer.

### 15.4 Findings

- **A fourth case needs grammar.** The plan named `required`, a named function and tools with `strict: true`. In addition there is `tool_choice` `auto` with `parallel_tool_calls: false`: the reference then limits the number of calls with a grammar. According to decision 7 the port rejects this too, with the parameter in the message. Without `VLLM_ENFORCE_STRICT_TOOL_CALLING` only `required` and the named function need a grammar; but the launcher sets the variable as soon as it switches on tools.
- **Default of the launcher:** Without `ENABLE_AUTO_TOOL_CHOICE=1` the server has no parser for tools. Every request with tools and `tool_choice` `auto`, which is also the default of the API, gets an error 400. The port reports the same.
- **Markers as text:** If the model writes `<tool_call>` with ordinary tokens, this is content when streaming, but in the whole answer the start of a call. The reference reads the whole answer without token IDs. The port takes over the difference.
- **Calls as JSON:** If the model writes a JSON object into the call instead of the parameters, the reference keeps the name and loses the arguments (`{}`). The path that would read them only takes effect if the key `name` is written with an escape. The port takes this over.
- **Arguments when streaming:** Only parameters whose schema permits solely `string` go out character by character. Others come in one piece, as soon as the next parameter or the end is there. If the model repeats a key with a different value, the sent JSON breaks off (`{"a": "eins", "b": "2`), because the earlier value has already gone out. In the whole answer the last value applies. The port takes over both.
- **Invalid schemas:** If `properties` of a tool is not an object, the reference accepts the request and only fails when reading the call. So does the port.
- **One deviation** (fixed since building block 10, §16.5)**:** If the prompt has already closed the thinking block, the reference counts the thinking tokens at the end when streaming by reading the whole answer once more. In 6 of the 14 000 streams it fails in doing so on a broken call as JSON, although all chunks have already been sent. There the port reports 0 thinking tokens and ends the stream normally.

### 15.5 Open points from building block 9

- **Building block 10:** check of the request before `check_tools` (`tools: []` counts as not set, a missing `tool_choice` becomes `auto`); errors of the parser as HTTP errors, in the stream as an error chunk; `usage` with `reasoning_tokens` only with a thinking parser; omit logprobs and token IDs if `hides_metadata` requires it; the counter `vllm:tool_call_parser_invocations_total`.
- **Building block 10, formats:** A response format with JSON schema also needs grammar and gets an error.

### 15.6 Regression

Workspace on ki-rig, state of the crates e1c72d7e11:

- `cargo test --release`: all 219 tests green. `vllm-core`, `vllm-loader` and `vllm-text` ran without a GPU (42 tests), `vllm-sys`, `vllm-model` and `vllm-runner` with `--test-threads=1` on the GPUs (177 tests, including the two tests with the feature `sim-tp`).
- Test programs that need only one GPU ran side by side in two lanes, one GPU each. All others followed one at a time on both GPUs.
- `cargo clippy --workspace --all-targets -- -D warnings` and `cargo fmt --all -- --check` are clean.

## 16. HTTP server (building block 10)

### 16.1 Goldens of the reference

`kernels-aot/golden/http_server.sh` starts the real application of the reference (`build_app` with all layers) on the CPU on top of an invented engine. The generator sends it requests, feeds in the engine's outputs in a fixed order and records what the engine receives and when which piece of the response goes out. The run is called `p5-http` and takes one to two minutes.

| File | Cases | Content |
|---|---:|---|
| `schema.json` | – | the Pydantic schemas of the four request types, as the reference has them at run time |
| `numbers.jsonl` | 57 633 | numbers written as text: every sequence of up to five characters of the characters that numbers consist of, and long ones at the limit for the digits |
| `check-*.jsonl` | 26 390 | requests to the four routes, most of them wrong: status and error text or the validated request |
| `serve-launcher`, `serve-tools`, `serve-plain` | 2 500 each | whole exchanges with and without streaming, also several prompts and answers per request, clients that leave, and errors in the middle of the stream, plus what `/metrics` counts of that; one server setting each |
| `long.jsonl` | 73 | prompts at the limit of the context |
| `misc.jsonl` | 461 | small routes, wrong paths and methods, CORS, API keys, rejected prompts, a dead engine |

The three settings: the launcher's default (reasoning parser, prompt token details), the same with tools, and neither of the two with `--default-chat-template-kwargs` and two model names.

### 16.2 Port

New crate `vllm-server` on axum and tokio (decision 1). This grows the workspace from 48 to 82 packages in the lockfile. Nothing is taken over from `vllm-frontend-rs`: the reference answers with the peculiarities of Pydantic, Starlette and its own error texts, and these were easier to derive from the reference itself.

- **`schema`, `validate`, `checks`, `body`:** validation of the requests. The schema comes from the reference and is stored as JSON in the crate. The validator knows the nodes that occur in it, including Pydantic's rules for conversions and for the choice between alternatives. `checks` contains the handwritten checks of the reference.
- **`completion`, `chat`, `tokenize`, `service`:** the routes and their responses, whole or as a stream.
- **`frontend`:** distributes the engine's outputs to the responses. If a client drops the connection, it aborts that client's requests.
- **`app`:** paths and methods, API key, CORS.
- **`metrics`:** `/metrics` with the values of the scheduler and of the tokens.
- **`args`, `run`, `rustport-server`:** the program. It is one process per rank; in rank 0 the engine runs on the main thread, with one thread for its outputs and the HTTP server with four workers. The switches are named as in `vllm serve`; route, kernel directories and devices come in addition.

| Route | Method |
|---|---|
| `/v1/completions`, `/v1/chat/completions`, `/tokenize`, `/detokenize` | `POST` |
| `/v1/models`, `/health`, `/version`, `/load`, `/metrics` | `GET` |
| `/ping` | `GET`, `POST` |

### 16.3 Tests

| Comparison | Result |
|---|---|
| Numbers written as text | 57 633/57 633 |
| Validation of the requests: status, error text or validated request | all comparable ones of the 26 390 |
| Exchanges: requests to the engine with all parameters, status, headers, every piece with the step in which it goes out, aborts, counters for tokens and ends in `/metrics` | 7 500/7 500 |
| The same with a second set of other random cases | 7 500/7 500 |
| Small routes, CORS, keys, rejected prompts, dead engine | 461/461 |
| Prompts at the limit of the context (262 142 to 262 145 tokens), a text with more characters than 262 144 tokens can have | 73/73 |

- **Left out** in the validation of the requests are at most six cases per file whose error text quotes lone surrogates or whose field names contain them (§16.5). If the port rejects a request because it needs a grammar, that counts as correct, no matter what the reference answers.
- **IDs and timestamps** are replaced by the test with fixed values on both sides.
- **The server as a whole** (`tests/run.rs`) runs over real sockets with a substitute for the runner: twelve clients at once, clients that leave, shutdown with open responses, an engine that fails, a client that never finishes sending its request, an occupied port.
- **Planted faults:** 1 293 deliberate changes, one at a time; 452 of them did not compile. Of the remaining 841, 705 showed up in the first pass. For the rest, the goldens got new cases, and code without effect is removed. The new cases found three faults in the port, all fixed: fields that its schema does not know were ignored, and two counters in `/metrics` were wrong (§16.5). 73 changes go unnoticed:
  - They concern only operation: messages on the console, the help text, the number of workers, wait times, socket settings, one query for the tests.
  - They change defaults and branches for values that no longer occur after the request has been validated.
  - They hit rules of Pydantic that do not matter in the schemas of the four request types: the precedence of exact values over converted ones, where no alternative has one, and the length of `cache_salt`, which a separate check rejects beforehand.
  - They remove one of several checks for a dead engine; the remaining ones report the same error.
  - One becomes visible only with images (part C): prompt IDs in `kv_transfer_params` do not apply to `/tokenize` if a message contains more than text. Since building block 12 the part `images` compares this (§18.1).
  - One would be visible but is not compared: `echo` with a truncated text of more than 33 million characters.

### 16.4 Run on the GPUs

`rustport-server` on 2 × 2080 Ti with route `fp8kv4x`. These are functional probes. The parity set over HTTP is run by building block 11, speed measurements by building block 15.

| Probe | Result |
|---|---|
| Start with `--gpu-memory-utilization 0.95` | `/health` answers after 22 s; 658 blocks |
| Start with `--kv-cache-memory-bytes 2G` | 175 blocks (176 would be a multiple of 16, §11) |
| Chat with and without reasoning, whole and as a stream | sensible answers, `usage` with reasoning tokens |
| six requests at once | four run, two wait, `vllm:kv_cache_usage_perc` rises and falls to 0 |
| `profile_request.py`, `completions` with `--repeat-text`, 4 096 + 128 tokens | `repeat_text_matches`; the second time 2 112 tokens from the prefix cache |
| `profile_request.py`, `chat-text` | `PROFILE_OK` |
| Tool call, whole and as a stream | `get_weather` with `{"city": "Kiel"}` |
| Client leaves | request ends, blocks free; `vllm:request_success_total` stays the same |
| SIGTERM with an open response | error chunk and `[DONE]` at the client, process ended after 0.9 s, GPU memory free |
| Rank 1 dies | server ends after 30 s (§16.5) |

### 16.5 Findings and deviations

**Correction to §15.4.** The parser now counts reasoning tokens during streaming like the reference and fails like it when the prompt has closed the reasoning block and the answer contains a broken call as JSON. The reference does not count only at the end: with `continuous_usage_stats` it reads the answer anew at every step, and the error aborts the stream.

The port takes over these peculiarities of the reference:

- If `messages` is empty and `add_generation_prompt` is off, the reference fails only at the first output, with HTTP 500.
- Integers may arrive as text, and Pydantic reads more than expected there: `"0__1"` is 1 and `"0-1"` is −1, `"1__1"` and `"-_1"` are errors.
- The reference also reads fields that its schema does not know: `mm_processor_kwargs` and `media_io_kwargs` for `/v1/completions` and `/tokenize` (rejected with HTTP 400), `kv_transfer_params` and `echo` for `/tokenize` with messages.
- `echo` in a chat fails during streaming as soon as the last message has text and its role is that of the answer: the text is present as a list of parts, and the chunk of the stream takes only a string. Without streaming it works.
- `vllm:prompt_tokens_total` also counts the tokens from the prefix cache. If a client aborts, `vllm:request_success_total` does not count its request, not under `abort` either.
- With `n` greater than 1, each answer gets the seed plus its number.
- `/load` is always 0. The reference counts only with `--enable-server-load-tracking`, and the launcher does not set this switch.
- A stop by SIGTERM aborts open requests instead of letting them drain (`--shutdown-timeout` 0).

Deliberate deviations:

| Point | Reference | Port |
|---|---|---|
| Beam search, grammars (`response_format` with schema, `structured_outputs`, forced calls) | executes them | HTTP 400 with the name of the field (decision 7) |
| Images in messages | executes them | HTTP 400, until part C brings them. Done: `/tokenize` counts them since building block 12 (§18), chats are answered by the server since building block 13 (§19) |
| Remaining routes (`/v1/responses`, `/v1/messages`, `/docs` and others) | present | 404 |
| Lone surrogates in JSON (`"\ud800"`) | keeps them and quotes them in errors | reads them as U+FFFD |
| CORS headers on HTTP 500 | missing, the error arises outside the layer | present |
| Errors of the parser in the stream | frees the request only when the memory is cleaned up | aborts it immediately |
| `/metrics` | 92 metrics, also OpenMetrics depending on `Accept` | gauges and counters of the scheduler and of the tokens in text format; no histograms, nothing about the process |
| `system_fingerprint` | hash over the whole vLLM configuration | same form, its own hash over `config.json`, route and KV setting |
| A rank dies | the engine is immediately considered dead | rank 0 has 30 s to report its own error, then the process ends; open connections break off |
| Log per request | uvicorn writes one line | none |

### 16.6 Open points from building block 10

- **Building block 11:** the parity set with `reference.py` and `profile_request.py` with all checks of the launcher, on all profiles. Done for the six routes on two cards (§17).
- **Route 1 × 1M:** it runs in the server without prefix caching, the launcher turns it on (decision 4, already open in §11.6). The comparison over HTTP needs `align` there too. Done (§17.1).
- **NVFP4-KV:** `rustport-server` rejects the route because the scheduler for its KV plan is still missing (§11.6). Done (§17.2).
- **The server's memory reserve:** still open, unchanged (§11.6). It is decided before the launcher.
- **Switches:** the launcher also sets switches for which the port needs no counterpart (`--dtype`, `--enforce-eager` and others). `rustport-server` rejects unknown ones. Phase 7 translates them.

### 16.7 Regression

Workspace on ki-rig, state of the crates 7bcda4ac29:

- `cargo test --release`: all 254 tests green. Without a GPU ran `vllm-core`, `vllm-loader` and `vllm-text` (43 tests) and `vllm-server` (34 tests), on the GPUs `vllm-sys`, `vllm-model` and `vllm-runner` with `--test-threads=1` (177 tests).
- `cargo clippy --workspace --all-targets -- -D warnings` and `cargo fmt --all -- --check` are clean.


## 17. Parity over HTTP (building block 11)

Up to building block 10, the engine was checked against recorded token prompts and the server on top of an invented engine. Building block 11 puts the two together: reference and port start on the same route and get the same requests over HTTP, in the same order and with the same client.

### 17.1 Prefix caching on 1×1M and INT4

- **Reason:** the launcher turns on prefix caching with `MAMBA_CACHE_MODE=align` for every Qwen route with FP8-KV, even with only one request (`launcher.sh:1862-1885, 1971-1989, 5390-5402`). The routes of phases 2 to 4 ran without it (deviation A2).
- **Routes:** `fp8kv1x` and `int4align` in `rust/parity/routes.sh` and `vllm-runner/src/route.rs` are the launcher's versions. `fp8kv` and `int4` remain, so that their goldens stay valid.
- **NVFP4-KV:** no prefix caching runs there, not in the launcher either.
- **Recording c10** (`fp8kv1x`, 2026-12-22): 111 requests without errors, the longest prompt with 1 048 512 tokens. Compared with the old recipe, 8 variants in 8 known kernels are added, no new kernel. All 297 are rebuilt byte-identically. The full build has 8 445 variants and changes none of the old ones.
- **Recording c11** (`int4align`, 2026-12-22): 111 requests without errors, the longest prompt with 419 936 tokens. Nine specializations are added, five of them in kernels that the INT4 recipe did not have yet (`preprocess_`, `precopy_` and `postprocess_mamba_…`, `get_aligned_state_indices_multi_group_kernel`, `_mamba_align_block_table_kernel`). All 123 are rebuilt byte-identically.

### 17.2 Block pool per group for NVFP4-KV

The compact KV plan of the reference (`VLLM_QWEN_AUDIT_COMPACT_KV=1`) gives each KV group its own pool: 2 blocks each for the seven state and auxiliary groups, 100 for the attention, together 810 489 728 bytes. `vllm-core` knew only the shared pool.

- **Manager** (`kv/coordinator.rs`, `kv/manager.rs`), following `kv_cache_coordinator.py`:
  - one `BlockPool` per group, each with its own null block;
  - a request gets blocks only if the demand of every group fits into its pool; free blocks in other pools do not help;
  - the number of free blocks is the sum, the utilization that of the fullest pool;
  - blocks to be zeroed are reported per group.
- **Rejected with an error:** prefix caching with pools per group. The launcher does not run this combination.
- **Goldens** (`kernels-aot/golden/scheduler.sh` with `GOLDEN_KV_DTYPE=nvfp4`): 26 loads with one request and 29 with two, together 16 036 events. Three of the loads deliberately shrink one pool: preemption at the limit of the attention pool, admission behind a request that is too large, and a state pool for only one request. The port matches all step sequences.
- **Memory:** the plan is fixed. The server still measures as usual and refuses to start if the plan does not fit into the budget ("Compact QSA KV requires …" in the reference). `--kv-cache-memory-bytes` checks in the same way.

### 17.3 Tools

| File in `rust/parity/` | Task |
|---|---|
| `run_http.sh` | starts reference or port on a route and runs four steps: parity set, its long prompts once more from the prefix cache, 56 single requests, start checks of the launcher |
| `reference.py` | the parity set, unchanged |
| `http_answers.py` | 56 requests that record status, headers and whole responses: text and chat, whole and as a stream, logprobs, stop strings, sampling with seed, `n` = 2, reasoning, tools, prefix hits, errors |
| `launcher_checks.sh` | cuts the check functions out of the launcher of the reference and runs them unchanged, `profile_request.py` likewise |
| `http_compare.py`, `http_report.sh` | comparison of two runs |

Both sides get the same number of blocks (550, decision 5) via `--kv-cache-memory-bytes`; for NVFP4-KV the plan sets it.

Not compared is what differs between any two runs (IDs, `created`, `date`), the value of `system_fingerprint` (§16.5) and the header `server`: the port does not pose as uvicorn.

### 17.4 Results

Measured on 2026-12-22 on 2 × 2080 Ti, mode `safe` without spec decode, greedy. These are comparisons of the outputs, not speed measurements. The parity set and the start checks of the port on the routes with NVFP4 weights ran before the correction in §17.5. It changes only when a request starts behind another one, and these steps send one after the other. The repeat on 4×262K and INT4 ran afterwards.

**Parity set** (50 prompts, 49 for NVFP4-KV), per route against the reference over HTTP. Above 2 048 tokens the reference does not repeat itself (deviation A6). There the distance of the port to each reference run is compared with the distance of the reference runs among one another. For NVFP4-KV these are the three runs from phase 3. For FP8-KV all four reference runs count, because a single request computes the same on each of these routes: up to 2 048 tokens they are bitwise equal among one another too, 32/32.

| Route | bitwise equal up to 2 048 tokens | above that: same first token | farthest out (expected) | long prompts from the prefix cache: same first token | farthest out (expected) |
|---|---|---|---|---|---|
| 1×1M | 32/32 | 18/18 | 6 of 18 (7.2) | 18/18 | 9 of 18 (7.2) |
| 2×524K | 32/32 | 18/18 | 7 of 18 (7.2) | 18/18 | 10 of 18 (7.2) |
| 3×300K | 32/32 | 18/18 | 4 of 18 (7.2) | 18/18 | 10 of 18 (7.2) |
| 4×262K | 32/32 | 18/18 | 7 of 18 (7.2) | 18/18 | 14 of 18 (7.2) |
| NVFP4-KV 1×208K | 32/32 | 17/17 | 5 of 17 (8.5) | no prefix caching | – |

"Farthest out" counts the prompts where the port is farther from a reference run than two reference runs are from each other (largest distance of the logprobs at the first position).

- **4×262K from the prefix cache:** in a further run from the same distribution, 14 of 18 occurs only with P = 0.001, so with eight such comparisons with just under 1 %. An independent repeat of this route, fixed in advance as a single comparison, is at the expected value with 7 of 18 (first pass: 32/32 bitwise equal, 9 of 18). This suggests that the first value was chance.
- **All runs together:** a permutation test over four port runs and four reference runs does not separate the two groups (rank 14 of 35 in the first pass, 12 of 35 from the prefix cache; mean distance port against reference 1.000 and 1.005 of the mean over all pairs). What is measured here is the root mean square of the logprob distances at the first position; with the largest distance it is rank 23 and 6 of 35.

**INT4 1×420K:** here the reference does not repeat itself at any length (FINDINGS-PHASE3, building block 10). Up to 2 048 tokens, two reference runs have only 3 to 4 of 32 answers with the same tokens, and the port has just as many with each of them. The port is therefore measured against the spread at every length (`spread.py --budget 0`):

| Comparison | same first token | farthest out (expected) | P |
|---|---|---|---|
| Port against both runs over HTTP | 48/50 | 37 of 50 (33.3) | 0.17 |
| Port against these and the two runs from phase 3 | 47/50 | 22 of 50 (20.0) | 0.33 |
| as a yardstick: one reference run against the three others | 47/50 | 30 of 50 (25.0) | 0.10 |
| Port from the prefix cache, long prompts only | 18/18 | 9 of 18 (12.0) | 0.96 |

This is the same finding as in phase 3, now with prefix caching and over HTTP. The criterion itself is not yet confirmed (§17.6).

**56 single requests:**

| Route | equal | same content, chunks split differently | different |
|---|---|---|---|
| 1×1M | 56 | – | – |
| 2×524K | 56 | – | – |
| 3×300K | 55 | 1 (`text-n2-stream`) | – |
| 4×262K | 56 | – | – |
| NVFP4-KV 1×208K | 56 | – | – |

INT4 1×420K, against three recordings of the reference: 45 are equal to one of them, for 10 the recordings do not agree with one another either. For `chat-quiet` all three answer the same and the port answers shorter; an earlier run of the port gives exactly the text of the reference there. Pairwise, port and reference agree in 38 to 43 of 56 answers (two runs of the port, three of the reference), the reference with itself in 38 to 45.

Equal means: status, headers and body match except for the values from §17.3. The runs on the FP8 routes are those after the correction in §17.5; the one on NVFP4-KV is from before it, but only one request at a time runs there anyway. A probe on 2×524K on this: two prompts behind a prefill start together in 40 of 40 attempts, with ten arrival times between 0.02 and 0.5 s and two prefill lengths.

**Counters in `/metrics`:** prefix cache queries and hits, preemptions, prompt and output tokens and finished requests by reason are equal after every step on the routes with FP8-KV and NVFP4 weights. On the FP8 routes, after the second pass 661 056 of 1 370 154 prompt tokens come from the prefix cache, on both sides. For NVFP4-KV the reference ran without the parity set; there the increases per step match. For INT4 the counters of prefix cache, preemptions and prompt tokens are equal; output tokens and completions by reason depend on the texts and differ along with them.

**Start checks of the launcher:** on every route port and reference pass all six: smoke test, fit, warm-up with 4 096 + 128 tokens, three times 4 096 + 128 and once 32 768 + 512 with `profile_request.py`, KV utilization from `/metrics`. `profile_request.py` runs unchanged.

### 17.5 Findings and deviations

- **Late requests (fixed, 98ac0c27b9):** the reference starts a step and immediately plans the next one, with the requests it then has. After that it waits for an output. The port computes a step in the loop itself and afterwards also took in what arrived during that time. On 2×524K this way only one of two sequences behind a prefill started immediately, because the finished request still occupied its slot; in the reference both start in the step after its output. The text was computed correctly, but with a different batch composition and therefore a different one. Building block 11 skipped new requests at this point. Since building block 15 (812b3e02ca) the engine plans a step before it computes it and no longer needs the special case; the test for it remains.
- **Two sequences from idle** (`n` = 2 or two prompts): on routes with several requests, the reference delivers different texts from run to run. The second sequence starts one or two steps after the first, depending on when it arrives, and the logits depend on the batch. The comparison therefore sends one request ahead, behind whose prefill both wait.
- **Merged chunks in the stream:** if the tokens of two steps arrive before the first chunk is on its way, both servers merge them. In the port this most likely hits the last two tokens of an answer, because then it fetches two finished steps directly one after the other. The text is the same.
- **Output one step later (fixed, 812b3e02ca):** the port computed the next step and only then reported the output of the previous one. Each token thus left the engine one step later than necessary, the first one too. This changed nothing in the content, but it did in the latency (§21.3).
- **`max_tokens` that is too large** is cut by the reference to the rest of the context, without an error. The port does the same.
- **`--kv-cache-dtype` with NVFP4-KV** stays `fp8` in the reference; `VLLM_QWEN4_NVFP4_KV=1` alone switches the content.
- **Header `server`:** missing in the port; the reference states `uvicorn`.

### 17.6 Open points from building block 11

- **The server's memory reserve:** still open, unchanged (§11.6), decision before the launcher. All runs here had a fixed number of blocks.
- **Still open, unchanged from phase 3:** `GPU_UTIL` 0.95 instead of 0.9685 for INT4, and the spread criterion for INT4 below 2 048 tokens.
- **Spec decode, modes `fast`, `normal`, `aggressive`:** phase 6. The start checks ran in `safe`.
- **Images:** building blocks 12 to 14.

### 17.7 Regression

Workspace on ki-rig, state of the crates 98ac0c27b9:

- `cargo test --release`: all 259 tests green. Without a GPU ran `vllm-core`, `vllm-loader`, `vllm-text` and `vllm-server` (81 tests), on the GPUs `vllm-sys`, `vllm-model` and `vllm-runner` with `--test-threads=1` (178 tests).
- `cargo clippy --workspace --all-targets -- -D warnings` and `cargo fmt --all -- --check` are clean.

## 18. Loading and preprocessing images (building block 12)

Building block 12 takes an image from the request up to the engine: load, decode, resize, split into patches, fill up placeholders in the prompt. Two decisions of the client of 2026-12-22 set the scope: the port reads PNG, JPEG, WebP, GIF and BMP with its own decoders, everything else gets HTTP 400. Images come as a `data:` URL or over `http` and `https` as in the reference; `rustls` with its packages is approved for this.

**State for operation:** with this building block, `/tokenize` counted images too, and a chat with images got HTTP 400 after all other checks. Such chats are answered since building block 13 (§19).

### 18.1 Goldens of the reference

`kernels-aot/golden/image.sh` (run `p5-image`) runs, on the CPU, the code of the reference that loads an image: `MediaConnector`, `ImageMediaIO` and the image processor of the checkpoint. The part `images` is recorded by `http_server.sh` (run `p5-http`, §16.1).

| File | Cases | Content |
|---|---:|---|
| `files.jsonl` | 1 300 | whole files in the five formats: from Pillow, from libwebp with settings that Pillow does not offer, and from own writers for rare things (interlaced and 16-bit PNG, unusual sampling in JPEG, frames off the origin, run lengths in BMP) |
| `broken.jsonl` | 14 561 | the small ones of these, randomly damaged or truncated; 19 are missing because their damaged header asks for a large image |
| `jpeg.jsonl` | 9 332 | JPEG with missing scans or data, large ones, ones with arithmetic coding |
| `webp.jsonl` | 17 300 | random WebP data streams that no encoder writes, whole and with the end cut off |
| `exif.jsonl` | 14 388 | a small image with EXIF data around the rotation: random fields and every named field with values of every kind |
| `edges.jsonl` | 2 351 | edge cases that the mutation run showed to be gaps (§18.3): lengths and order of chunks and blocks, tables, broken-off data streams |
| `strips.jsonl` | 20 069 | EXIF with the largest strip offset that Pillow can still just write back, and the next one; this fixes the size of the written block to the byte |
| `sizes.jsonl` | 42 | patches of the image processor, with the limits of the launcher and those of the checkpoint |
| `resize.jsonl` | 20 000 | target sizes for random sizes and limits, 2 066 of them with pixels |
| `fetch.jsonl` | 569 | responses of a web server: headers, lengths, chunks, compression, redirects, errors, time limits, TLS; plus what the reference asks it |
| `urls.jsonl` | 4 716 | spellings of URLs: whom the reference asks for what, or the error |
| `images.jsonl` | 1 601 | requests with images and unusual message parts to the whole server: prompt IDs, `max_tokens`, position, grid and SHA-256 of the patches per image, the count of `/tokenize`, the errors |

### 18.2 Port

New crate `vllm-media`, about 13 600 lines including tests. With `rustls` and `ring` the workspace grows by 19 third-party packages in the lockfile, ten of them only for Windows.

- **`image`:** the five decoders, Deflate decompression, color palettes, transparency on white and the rotation by EXIF. They follow Pillow 13.0.0, libjpeg-turbo 3.2.0, libwebp 1.6.0 and zlib step by step, also for broken files.
- **`processor`:** target size, scaling and patches of the `Qwen2VLImageProcessor`, with `--mm-processor-kwargs`. The scaling is computed by the same kernel in libtorch (`_upsample_bicubic2d_aa`). This answers the open question from §3: at the same size, the image stays unchanged.
- **`url`, `http`, `unpack`, `load`:** URLs as first urllib3 and then yarl read them; a `GET` with redirects, retries and time limits; gzip and deflate; the limits per download, per request and for the number of pixels from the `VLLM_*` variables of the reference.
- **`vllm-server::media`:** loads the images of a request side by side, up to 100 downloads at once. Decoding and scaling run on as many threads as `VLLM_MEDIA_LOADING_THREAD_COUNT` allows (default 8). After that each placeholder is repeated as often as the image has tokens, and the prompt is truncated a second time if the request asks for that.
- **`vllm-text`:** validates message parts with a URL like Pydantic in the reference, with the same texts.
- **Switches of `rustport-server`:** `--limit-mm-per-prompt`, `--mm-processor-kwargs` and `--allowed-media-domains`. The launcher sets the first two.

The license texts of the projects that the code follows are in `licenses/vllm-media-THIRD-PARTY-LICENSES`.

### 18.3 Tests

| Comparison | Result |
|---|---|
| Files: pixels, or kind and text of the error | 1 300/1 300 |
| Damaged files | 14 561/14 561 |
| JPEG with gaps | 9 332/9 332, two lossless JPEG among them rejected as agreed (§18.5) |
| Random WebP streams | 17 300/17 300 |
| EXIF | 14 388/14 388 |
| Edge cases of the files | 2 351/2 351 |
| EXIF at the limit of the offsets | 20 069/20 069 |
| Patches of the image processor | 42/42 |
| Target sizes and scaled pixels | 20 000/20 000 |
| Responses of a web server and what it is asked | 568/568, seven of them with own text; one case is left out (data behind a redirect, §18.4) |
| URLs | 4 716/4 716, of these 38 host names beyond ASCII with own text |
| Requests to the whole server | 1 599/1 601, 96 of them with own text; for the other two the port answers with 400 instead of 500 (§18.5) |

Pixels and patches are bitwise equal. "With own text" means: same status, different message; §18.5 names the groups.

- **Planted faults:** 975 deliberate changes in `vllm-media`, `vllm-server::media` and the validation of the message parts, one at a time; 206 of them did not compile. Of the remaining 769, 595 showed up in the first pass. For the rest, the goldens got the parts `edges` and `strips` and further URLs, responses and message parts. After that about 75 remained. Looked through one by one, they change nothing that a client sees: initial values that are overwritten right away, limits outside the reachable range, memory freed earlier, checks behind another one that already rejects the same input. Two are real differences without a test: 101 instead of 100 downloads at once, and the limit of 64 MiB for a text in PNG.
- **Time limits in the test of the downloads:** at first the test sometimes failed on the four cases with a time limit of one second. 568 connections at once fill the queue of the test server; the kernel dropped 118 of them and retried them after one second. These cases now run before the others.

**Probe on 2 × 2080 Ti** with the real `rustport-server` and route `fp8kv1x`: an image of 640 × 480 pixels counts the same number of tokens over `http` and as a `data:` URL (302), a missing file gives HTTP 422, and a text chat before and after answers normally.

### 18.4 Findings

- **Second attempt on broken files:** the reference loads an image in `exif_transpose`, ignores every error there and then loads it once more. But Pillow considers an image loaded before it reports the error. The reference therefore accepts many damaged files: with the part of the image that was readable, and without rotation. The port does the same.
- **Faults in the port that only the goldens showed, all fixed:** images without width or height in PNG and GIF, extensions behind the length of a chunk, redirects to a host with control characters, the wording of a message for transparency in GIF.
- **EXIF:** if any other EXIF field cannot be written back during rotation, the photo stays unrotated. The port takes this over too.
- **Truncation with images:** if `truncate_prompt_tokens` cuts off a placeholder, the reference searches on in the text of the prompt. If a message itself writes `<|image_pad|>` there, the image ends up at this position. Otherwise there is HTTP 500. The port takes over both.
- **Compressed responses in several pieces:** if a `deflate` body breaks off early, the reference waits until its time limit and then tries again. The port reports the error immediately.
- **Redirects to the same server** are sent by the reference over the same connection. Data that the server has sent in excess can count there as the response to the next request. The port opens one connection per request.

### 18.5 Deviations

| Point | Reference | Port |
|---|---|---|
| Other image formats (TIFF, JPEG 2000, AVIF, ICO, PSD, PNM and others) | reads them with Pillow | HTTP 400, the message names the format |
| Lossless JPEG (SOF3) | reads it | HTTP 400 |
| Videos | reads them | HTTP 400; the launcher allows none anyway with `video: 0` |
| Image with only a `uuid`, without data | looks for it in the cache of processed images | no cache; answers like the reference for an unknown `uuid` (HTTP 400) |
| Proxies, `.netrc`, cookies, media cache on disk | present | missing |
| Host names beyond ASCII | converts them | HTTP 400; the `xn--` form works |
| Certificates | `SSL_CERT_FILE` and `SSL_CERT_DIR` | only `SSL_CERT_FILE`, otherwise the list of the system |
| TLS | OpenSSL | rustls: TLS 1.2 with ECDHE and TLS 1.3 |
| Wrong number in a `VLLM_*` variable | error at the request | error at startup |
| Text for connection errors, for oblong images (over 200 : 1) and URLs that are not strings | details from Python | own words, same status |
| Audio part with `uuid` whose `input_audio` is a string instead of an object | HTTP 500 | HTTP 400 as for any audio |
| Client leaves during a download | aborts it | the download continues until its end or time limit |

### 18.6 Open points from building block 12

- The vision tower receives `PromptImage` (position, grid, patches) and normalizes the patches on the GPU (plan §2.8). This includes the check whether an image fits into the encoder cache, the images in the block keys of the prefix caching and `multimodal_tokens` in `prompt_tokens_details`: building block 13, done (§19).

### 18.7 Regression

The runs for building blocks 12 and 13 are the same and are in §19.8.

## 19. Vision tower (building block 13)

Building block 13 takes an image from the engine into the prompt: the vision tower, the positions in three directions, the embeddings at the position of the placeholders, and the images in the scheduler. Since then `rustport-server` answers chats with images.

### 19.1 What the checkpoints require

- **No Deepstack.** The plan names Deepstack injection. `deepstack_visual_indexes` is empty in the checkpoints of the routes, and the tower has no weights for it. The port rejects a configuration with such layers, because there would be nothing to check them against.
- **Tower:** 27 layers, 333 tensors in the checkpoint, 336 parameters at run time, distributed over the ranks. Every four patches become one token.
- **Kernels:** pixel normalization, position embedding and rotary embedding are Triton kernels. All three were already in the recipes of the six routes; there was nothing to precompile. The attention runs via `scaled_dot_product_attention` from libtorch, as vLLM chooses it on SM75.
- **DFlash2** gets to see no images in the reference. Nothing further follows from this for phase 6.

### 19.2 Recording and goldens

| Source | Content |
|---|---|
| Tape run `p5-tape-image` (`parity/tape_image.py`, 1×1M) | 17 chats with images: one image with all module outputs, two images in one run of the tower, the same image twice, five images and thus more than one step computes, an image across a chunk boundary, twelve formats from 40 × 40 to 6 000 × 40 pixels. Prompts from 93 to 8 944 tokens |
| `positions.jsonl` (`image.sh`, part `positions`) | 2 882 prompts with 7 335 images: positions of the whole prompt and of the tokens after it |
| Run `p5-scheduler-images` (`GOLDEN_IMAGES=1 scheduler.sh`) | 170 load scenarios with 1 643 images on five routes, 20 314 steps, 43 050 events |

### 19.3 Port

- **`vllm-model::vision`:** the tower on one rank, from the 8-bit patches to the embeddings.
- **`vllm-model::rope`:** the positions in time, height and width. The reference computes them for the whole prompt and copies one slice per step with a kernel. The port only remembers where text and images begin, and fills the buffer from the host.
- **`vllm-core`:** budget and cache of the encoder, images in the hashes of the KV blocks, deferral, preemption and freeing. A step computes at most as many image tokens as `max_num_batched_tokens`, but at least one image of the largest kind.
- **`vllm-runner::images`:** the plan of a step now also names the images of new requests, the images to be computed with their patches and the entries that the cache loses. Each rank computes the images of a step in one run of the tower and keeps the embeddings until the scheduler frees them.
- **`vllm-server`:** chats with images go to the engine. An image that does not fit into the encoder cache gets HTTP 400. With `--enable-prompt-tokens-details`, `usage` states the number of image tokens. New is the switch `--skip-mm-profiling`, which the launcher sets for NVFP4-KV.

### 19.4 Tests

| Comparison | Result |
|---|---|
| Weights of the tower on every rank | 336 tensors bitwise equal, for TP2 and TP4 |
| Tower on its own, from the image file to the embeddings | all 305 module outputs of the first chat and the stages of the other 16 bitwise equal, on both ranks |
| Positions | 2 882/2 882 prompts |
| Scheduler with images | 170/170 scenarios event-equal; unchanged without images (180 and 55 scenarios) |
| Engine and runner on both ranks, all 17 chats | 32 steps per rank: plans, module outputs, tokens and top logprobs equal |

The last comparison runs the whole chain: image file, patches, scheduler, tower, text model, sampler. In the first chat it compares every module output of the tower and of the text model (1 053 in the first step, 718 in each of the three following ones), in the others the stages of the tower, the output of the text model and the logits. The block selection of QSA comes from the recording, because above the indexer budget the reference selects nondeterministically (A6).

- **Planted faults:** 204 deliberate changes to the code for scheduler, positions, runner and tower, one at a time; 43 of them did not compile. Of the remaining 161, 118 showed up in the first pass. Six more are noticed by the comparison with the recording on the GPUs, which the first pass left out for the positions. Tests were added for the gaps: images in the hashes of the KV blocks, entries of finished requests in the encoder cache, plans with zero and one token, server without images, limits of the positions, rejected configurations.
- About 25 remain. Looked through one by one, they change no result on the checkpoints of the routes. Among them, the check whether a tensor of the tower in the checkpoint has the expected shape is without a test.

**Probe on 2 × 2080 Ti** with the real `rustport-server`, route `fp8kv1x` and the image limits of the launcher (614 blocks). The same 17 chats go to the port over HTTP and are compared with the answers in the recording:

| Chats | Result |
|---|---|
| 15 with prompts up to 2 048 tokens | prompt IDs, tokens, top logprobs and `multimodal_tokens` equal |
| `image-budget`, 5 160 tokens | prompt IDs and tokens equal, logprobs not |
| `image-cut`, 8 944 tokens | prompt IDs equal, tokens not |

- Above 2 048 tokens the reference selects the QSA blocks nondeterministically (A6). With its recorded selection these two chats are equal too (row above); building block 14 brings the comparison with its spread.
- `created_cache_tokens` differs for the two long chats because the recording ran without prefix caching and the server with it.

### 19.5 Findings

- **Memory:** with the tower and the trial run of the images, the port measures fewer blocks than in §11.3:

  | Route | Reference, with tower | Port without tower (§11.3) | Port with tower |
  |---|---:|---:|---:|
  | fp8kv (1×1M) | 668 | 659 | 613 |
  | fp8kv2x (2×524K) | 668 | 660 | 614 |
  | fp8kv3x (3×300K) | 668 | 660 | 614 |
  | fp8kv4x (4×262K) | 667 | 660 | 614 |

  - The tower occupies 0.50 GiB per rank. The peak of the trial run stays at 1.23 GiB; it comes from the prompt logprobs, not from the images.
  - The numbers of the reference have always included the tower, because the profiles run with images. The gap is therefore 53 to 55 blocks and not 7 to 9, as §11.3 suggests.
  - Every route still holds as many full-length requests as its profile promises (536 blocks are needed on 4×262K, 456 on 3×300K and 516 on 2×524K).
  - The port thus misses the host target "at least the capacity of the reference" more clearly. The reason is the same as in §11.5: the port includes the prompt logprobs in the trial run. The reference does not do that and in return aborts on long prompt logprobs (§12.3). Without them the port would arithmetically reach about 680 blocks (726 from §11.5, minus the 46 for the tower); this is not measured. This belongs to the open decision on the server's memory margin. Addendum: since §23 the port computes the prompt logprobs more sparingly and reaches 665 to 667 blocks with the tower.
- **Same `uuid`, different size:** if a request sends an image with a different token count under a known `uuid`, the scheduler of the reference ends it with an error, and the client gets HTTP 500. The port does the same; the server keeps running.
- **Encoder cache and image size:** the check whether an image fits into the cache cannot trigger with the limits of the server, because the cache is never smaller than the largest image. It takes effect only when a request brings its own limits, and the port rejects those. It is checked with an artificially small cache.
- **Launcher with NVFP4-KV:** it sets a fixed 224 × 224 pixels for text and image, that is 49 tokens per image, and skips the trial run of the tower (`launcher.sh:6829`).

### 19.6 Deviations

| Point | Reference | Port |
|---|---|---|
| Identifier of an image | blake3 over model, file or `uuid` and options | SHA-256 over file or `uuid`. Two images are equal in both under the same conditions; the client does not see the identifier itself |
| Order in which the images of a finished request are freed | that of a Python set | that in the prompt. It only decides which embedding the full cache evicts first, and showed up in none of the 170 scenarios. Since phase 6 as in the reference ([FINDINGS-PHASE6.md](FINDINGS-PHASE6.md) §10.3) |
| Deepstack | present | rejects such configurations at startup |

### 19.7 Open points from building block 13

- **Four ranks:** of the tower, only the weights are compared there. The remaining gaps of this building block (all routes for two cards, several requests at once, INT4, NVFP4-KV, encoder cache across several requests) are closed by building block 14 (§20).
- **Decision before the launcher:** the server's memory margin (§11.6), now with the numbers from §19.5.

### 19.8 Regression

Workspace on ki-rig, state of the crates 1e3a15f0c2:

- `cargo test --release`: all 355 tests green. Without a GPU ran `vllm-core`, `vllm-loader`, `vllm-text`, `vllm-media` and `vllm-server` (169 tests), on the GPUs `vllm-sys`, `vllm-model` and `vllm-runner` with `--test-threads=1` (186 tests).
- The run on the GPUs applies to 86efb170e5. Up to 1e3a15f0c2 tests were added, and the PNG decoder lost unused code; the goldens check it without a GPU. The two new unit tests in `vllm-model` and `vllm-runner` ran on their own and are green.
- `cargo clippy --workspace --all-targets -- -D warnings` and `cargo fmt --all -- --check` are clean.

## 20. Parity with images over HTTP (building block 14)

Building block 13 checked images on one route and one request after the other. Building block 14 runs chats with images over HTTP against reference and port, on all six routes for two cards and, as in §17, with the same requests in the same order.

### 20.1 Tools

| File in `rust/parity/` | Task |
|---|---|
| `image_set.py` | 57 chats with 176 images, greedy: 37 with at most 2 048 tokens, 20 longer ones up to 100 470 tokens. All five formats, 40 × 40 to 3 000 × 2 000 pixels, up to 64 images per chat, images before, after and in long texts and across a chunk boundary, several rounds, tools, reasoning, common beginnings with the same and with different images |
| `image_groups.py` | 37 chats in five groups that the scheduler serves at once: formats, the same image several times, large images, text and images mixed, long prompts |
| `http_image_answers.py` | 27 single requests whose whole response counts: stream, `usage`, reasoning, logprobs, prompt logprobs, seed, stop strings, `n` = 2, tools, `/tokenize`, images over `http` with redirect and 404, `uuid`, unreadable and rejected images |
| `run_http.sh`, `http_report.sh` | steps 5 to 8: image chats, the long ones once more from the prefix cache, groups, single requests. Image limits as in the launcher |
| `compare.py`, `spread.py` | now also compare the images of a prompt and what `usage` says about it: tokens from the prefix cache and tokens of images |

- **Same beginning for groups:** a long prefill gets only one KV block (2 112 tokens) per step. Chats that arrive in the meantime join in the middle of it, and when they do depends on milliseconds. `image_groups.py` therefore first occupies all slots and sends the group behind them into the queue. If a slot becomes free too early, the script aborts.
- **Fixed length:** the long chats run with `ignore_eos`, so that the counters of both sides stay comparable.
- **NVFP4-KV** takes at most four images per prompt (limit of the launcher). There it is 52 chats, 40 of them up to 2 048 tokens.

### 20.2 Results

Measured on 2026-12-23 on 2 × 2080 Ti, mode `safe` without spec decode, greedy, 550 blocks on both sides. These are comparisons of the outputs, not speed measurements.

| Route | chats up to 2 048 tokens bitwise equal | in groups up to 2 048 tokens bitwise equal | above that: farthest out (expected) | from the prefix cache: farthest out (expected) | single requests equal |
|---|---|---|---|---|---|
| 1×1M | 37/37 | one request at a time | 11 of 20 (8.0) | 7 of 19 (7.6) | 27/27, one of them in differently split chunks |
| 2×524K | 37/37 | 32/32 | 10 of 20 (8.0) | 9 of 19 (7.6) | 27/27 |
| 3×300K | 37/37 | 32/32 | 10 of 20 (8.0) | 10 of 19 (7.6) | 27/27 |
| 4×262K | 37/37 | 32/32 | 15 of 20 (8.0) | 6 of 19 (7.6) | 27/27 |
| NVFP4-KV 1×208K | 40/40 | one request at a time | 8 of 12 (8.0) | no prefix caching | 27/27 |

Equal at every length are the token IDs of the prompts, the tokens from the prefix cache and the tokens of the images. Likewise equal on these routes are all ten compared counters in `/metrics` after every step. "Farthest out" is counted as in §17.4; for FP8-KV the reference runs of all four routes count as repeats, for NVFP4-KV two runs of the same route.

**INT4 1×420K:** this reference does not repeat itself at any length (FINDINGS-PHASE3, building block 10; criterion not yet confirmed, §17.6). The port is therefore measured everywhere against the spread of three reference runs:

| Comparison | same first token in all four runs | farthest out (expected) | P |
|---|---|---|---|
| 57 chats | 52/57 | 32 of 57 (28.5) | 0.21 |
| 19 long chats from the prefix cache | 15/19 | 10 of 19 (9.5) | 0.50 |

Of the 27 single requests, 21 are equal; for five, the three recordings of the reference do not agree with one another either. For one (`after-errors`), all three answer "die Stadt **Köln**" and the port "die Stadt Köln" without the emphasis. The counters for output tokens and for completions by reason depend on such texts; the others are equal.

### 20.3 Long chats and spread

- **4×262K:** in a further run from the same distribution, 15 of 20 occurs only with P = 0.002, so with eight such comparisons on the FP8 routes with just under 2 %.
- **Distance between port and reference:** over all 39 long comparisons (20 chats and 19 from the prefix cache) and four runs of each of the two sides, the mean distance port against reference is 1.001 of the mean over all pairs. A permutation test does not separate the groups (rank 18 of 35). As in §17.4, what is measured is the root mean square of the logprob distances at the first position.
- **Width of the spread:** for the image chats, the runs of the port are farther apart from one another (1.039) than those of the reference (0.958). That is the largest difference among the 35 splits. For the texts from §17 it goes in the other direction in the first pass (0.956 against 1.044), and over all 75 comparisons together it is rank 4 of 35. With the recorded block selection of the reference, the port computes long image chats bitwise equal too (§19.4); the spread therefore comes from the selection itself (A6).
- **Repeat:** as a single comparison fixed in advance, 4×262K ran once more after the engine change from building block 15. Now the port is farthest out in 9 of 20 chats (expected 8.0; P = 0.40), from the prefix cache in 6 of 19. So the 15 of 20 do not repeat. Everything else is equal as before: 37/37 chats, 32/32 in groups, 27/27 and 56/56 single requests, the increases of the ten counters per step.
- **Long chats in groups:** of the five long chats of a group there is only one recording of the reference per route. What is compared there are prompts, prefix hits and counters, not the spread of the texts.

### 20.4 Findings and deviations

- **Unreadable images (fixed, dfbbce0dbc):** the reference reports `cannot identify image file <_io.BytesIO object>`. The port left out the addition and now takes it over.
- **Encoder cache across requests:** the tower does not compute the same image in a later request again. The group `same` and the chats with shared images check this through the outputs; the plans themselves are compared in §19.4.
- **Split chunks in the stream:** on 1×1M the response `stream` once came in 49 instead of 50 chunks, with the same content (§17.5).

### 20.5 Open points from building block 14

- **INT4:** the spread criterion below 2 048 tokens (§17.6).
- **Four ranks:** of the tower, still only the weights are compared there (§19.7).

## 21. Benchmarks over HTTP (building block 15)

The plan requires the launcher's benchmark for port and reference at 260 W. Phase 6 demonstrates the host targets; this section reports only the measurement.

### 21.1 Measurement setup

- **Hardware:** 2 × RTX 2080 Ti 22 GB, 260 W per card (checked before every run), 64 GB RAM, no other load on the machine. Under load 1 860 to 1 995 MHz and at most 73 °C.
- **Launcher's benchmark:** warm-up, 3 × 4 096/128 and 1 × 32 768/512 with the unchanged functions of the launcher and `profile_request.py` (§17.4), on all six routes.
- **Individual loads:** the client from phase 0 ([BASELINE.md](BASELINE.md)) on 1×1M, INT4 and NVFP4-KV: 3 × 4 096/128, 3 × 32 768/512, 5 × 128/16, 1 × 128/2 048 and 6 image requests (448 × 224), each with a slightly different image. The encoder cache therefore does not hit.
- **Same settings:** context and `GPU_UTIL` as in the profile, for INT4 0.95 instead of 0.9685 (§17.6). Both sides determine their number of blocks themselves. One request at a time always runs.
- **Three comparisons with the reference:**
  - `safe` without draft is the setting that the port reproduces. It computes eagerly from Python.
  - `fast` without draft replays the decode step as a CUDA graph. It shows what the port still leaves on the table.
  - `fast` with DFlash2 is the shipped profile, once on 1×1M. Only here does the launcher's SM75 tuning take effect, because it requires `fast` and DFlash2.
- **Runs:** on 1×1M two per side, alternating, the shipped profile once; otherwise one per side. In decode, the medians of the two runs are at most 1.1 % apart in the port, 0.2 % in `fast` and 4.6 % in `safe`.

`rust/parity/run_bench.sh` starts and measures one run, `bench_report.py` turns it into the tables.

### 21.2 Launcher's benchmark

Median in tokens/s, prefill / decode. KV is FP8 where nothing else is stated; no spec decode except in the last row.

| Route | Side | 4 096/128 | 32 768/512 |
|---|---|---|---|
| 1×1M | Port | 3 428 / 50.9 | 3 379 / 50.8 |
| | Reference `safe` | 3 433 / 13.3 | 3 374 / 13.3 |
| | Reference `fast` | 3 409 / 87.4 | 3 381 / 86.5 |
| 2×524K | Port | 3 418 / 50.7 | 3 385 / 51.0 |
| | Reference `safe` | 3 417 / 13.2 | 3 395 / 13.2 |
| | Reference `fast` | 3 382 / 88.1 | 3 385 / 87.1 |
| 3×300K | Port | 3 442 / 50.2 | 3 375 / 50.2 |
| | Reference `safe` | 3 389 / 13.4 | 3 395 / 13.5 |
| | Reference `fast` | 3 433 / 88.2 | 3 400 / 87.2 |
| 4×262K | Port | 3 446 / 51.0 | 3 384 / 51.0 |
| | Reference `safe` | 3 405 / 13.4 | 3 390 / 13.4 |
| | Reference `fast` | 3 404 / 88.3 | 3 393 / 87.3 |
| INT4 1×420K | Port | 3 385 / 49.7 | 3 334 / 50.0 |
| | Reference `safe` | 3 422 / 12.6 | 3 349 / 12.4 |
| | Reference `fast` | 3 376 / 100.4 | 3 353 / 99.1 |
| NVFP4-KV 1×208K | Port | 835 / 50.4 | 665 / 50.6 |
| | Reference `safe` | 832 / 13.5 | 665 / 13.7 |
| | Reference `fast` | 833 / 86.9 | 666 / 85.8 |
| 1×1M as shipped | Reference `fast` with DFlash2 | 6 144 / 412.7 | 5 625 / 397.9 |

The shipped profile is thus close to the baseline from phase 0 (decode 416.5 and 408.8 tokens/s with the client).

### 21.3 Time to first token

Median in ms, measured by the client:

| Load | Route | Port | Reference `safe` | Reference `fast` | as shipped |
|---|---|---:|---:|---:|---:|
| 128 tokens | 1×1M | 44 | 87 | 88 | 108 |
| | INT4 | 38 | 94 | 98 | – |
| | NVFP4-KV | 47 | 87 | 87 | – |
| 4 096 tokens | 1×1M | 1 142 | 1 192 | 1 148 | 631 |
| | INT4 | 1 150 | 1 203 | 1 157 | – |
| | NVFP4-KV | 4 888 | 4 879 | 4 882 | – |
| 32 768 tokens | 1×1M | 9 677 | 9 683 | 9 677 | 5 763 |
| | INT4 | 9 821 | 9 796 | 9 768 | – |
| | NVFP4-KV | 49 437 | 49 316 | 49 435 | – |
| Image 448 × 224 | 1×1M | 119 | 197 | 126 | 129 |
| | INT4 | 114 | 208 | 133 | – |
| | NVFP4-KV | 165 | 259 | 174 | – |

**Output one step earlier (812b3e02ca):** before this change, each token came out of the engine one step too late (§17.5). On 1×1M it gains about one decode step:

| Load | before | after |
|---|---:|---:|
| 128 tokens | 67 ms | 44 ms |
| 4 096 tokens | 1 167 ms | 1 142 ms |
| 32 768 tokens | 9 690 ms | 9 677 ms |
| Image | 128 ms | 119 ms |

Before is one run, after is two. The run before had the memory fraction 0.92 instead of 0.95; this changes the number of blocks, not the step. Decode stays at 51 tokens/s.

### 21.4 Decode

| 1×1M, 128/2 048 | Port | Reference `safe` | Reference `fast` | as shipped |
|---|---:|---:|---:|---:|
| Decode (tokens/s) | 50.8 | 13.3 | 88.3 | 440.6 |
| Time per token (ms) | 19.7 | 75.3 | 11.3 | 2.3 |
| GPU busy (%) | 60 and 70 | one about 90, the other about 18 | 98 and 98 | not evaluated |
| Server CPU per token (ms) | 39.4 | 227.9 | 34.8 | 7.1 |

- **The port is bound by the host.** The GPUs are only 60 to 70 % busy. The rest of the time they wait for the host to start the next kernel. In `fast` a CUDA graph replays the whole step, and the GPUs are busy throughout. The utilization comes from `nvidia-smi` and counts waiting in collectives too; the true gap is if anything larger.
- **One core per rank:** the two processes of the port each occupy one core permanently, also while waiting for the GPU. The CPU time per token therefore follows the step time.
- **Assessment:** against `safe`, decode is 3.8 times as fast; against `fast` without draft it reaches 58 %, for INT4 half. CUDA graphs and DFlash2 are phase 6. Until then the port is no substitute for the shipped profile.
- **Prefill:** on par with the reference without draft. There the kernels determine the time, and they are the same. This also holds on NVFP4-KV.

### 21.5 Startup and memory

| Route | Side | Start until `/health` (s) | KV cache per card (GiB) | VRAM peak (MiB) | RSS of all processes (MiB) |
|---|---|---:|---:|---:|---:|
| 1×1M | Port | 23 | 6.96 | 20 472 | 2 788 |
| | Reference `safe` | 77 | 7.58 | 21 554 | 8 575 |
| | Reference `fast` | 83 | 7.50 | 21 522 | 8 577 |
| | as shipped | 82 | 6.66 | 21 376 | 9 440 |
| INT4 | Port | 35 | 8.59 | 20 518 | 2 790 |
| | Reference `safe` | 78 | 9.28 | 21 556 | 8 576 |
| | Reference `fast` | 106 | 9.23 | 21 526 | 8 599 |
| NVFP4-KV | Port | 19 | 0.75 | 15 210 | 2 726 |
| | Reference `safe` | 72 | – | 14 452 | 7 832 |
| | Reference `fast` | 76 | – | 14 492 | 7 964 |

- **Startup:** on the three remaining routes it is 19 to 34 s against 75 to 80 s. The files were mostly already in the page cache; a cold start is not measured.
- **KV cache:** on 1×1M the port keeps 614 blocks, the reference 668, so 8 % fewer. This is the open point on the memory margin (§11.6, §19.5): the port leaves a good 1 GiB free that the reference uses. Addendum: with the change from §23 it is 666 blocks on 1×1M; the tables here show the state before it.
- **NVFP4-KV:** both sides allocate only what the route needs. The reference writes the free memory to the log, not the occupied memory, hence the dashes. The peak of the port is a good 700 MiB higher.
- **RSS** also counts mapped files and thus depends on the page cache.

### 21.6 Open points from building block 15

- **Decode:** CUDA graphs and DFlash2 (phase 6).
- **The server's memory margin:** decision before the launcher (§11.6, §19.5).
- **Throughput with several requests at once** is not measured. The launcher's benchmark sends one after the other.

### 21.7 Regression for building blocks 14 and 15

Workspace on ki-rig, state of the crates 812b3e02ca (last change to the crates; the sources are compared against the commit by Git hash):

- `cargo test --release`: all 358 tests green. Without a GPU ran `vllm-core`, `vllm-loader`, `vllm-text`, `vllm-media` and `vllm-server` (169 tests), on the GPUs `vllm-sys`, `vllm-model` and `vllm-runner` with `--test-threads=1` (189 tests).
- `cargo clippy --workspace --all-targets -- -D warnings` and `cargo fmt --all -- --check` are clean.
- The runs from building block 14 ran before the engine change 812b3e02ca. After it, 4×262K is repeated (§20.3), with the same result up to 2 048 tokens, in groups and for the single requests with text and images.

## 22. Docs, status and acceptance (building block 16)

[STATUS.md](STATUS.md) states per profile what is checked over HTTP with text and images, plus the speed of the six routes and what the server can do. `rust/README.md` describes the tools for parity and measurement.

### 22.1 Criteria from PLAN-PHASE5 §6

| Criterion | Result | Evidence |
|---|---|---|
| `cargo clippy -- -D warnings`, `cargo fmt --check`, `cargo test` | green: 358 tests on ki-rig, none failed; after the addendum 363 | §21.7, §23.8 |
| No `todo!`, `unimplemented!` or stub | met: no hits in `rust/crates` | search on 2026-12-23 |
| Scheduler and block manager: step sequences equal to the goldens, with preemption, prefix hits and `align` | met: 180 scenarios of the five routes event-equal, likewise 170 with images; block manager equal call by call | §9.4, §10, §11, §19.4 |
| Several requests on 2 × 2080 Ti: same schedule; up to 2 048 tokens same tokens and logprobs bitwise equal, above that replay and spread per A6 | met for 2×524K, 3×300K and 4×262K: 43/43 bitwise equal, above that 39/39 with the block selection of the reference | §12 |
| Prefix caching: same hit lengths and block lists, outputs as in the reference | met; over HTTP the counters in `/metrics` are equal too | §9.4, §12, §17, §20 |
| Frontend: prompt IDs, text and parser outputs equal to the goldens; responses over HTTP equal except for IDs and timestamps; `profile_request.py` passes unchanged | met. Over HTTP, 56 single requests with text and 27 with images are equal; for INT4 individual texts differ, the reference does not repeat itself there | §13 to §17, §20 |
| Images: pixels and image embeddings bitwise equal, image prompts up to 2 048 tokens token-equal | met on all routes with NVFP4 weights: 37/37 and 40/40 chats, in groups 32/32. For INT4 the spread of the reference applies | §18, §19.4, §20 |
| Status updated per profile | met | [STATUS.md](STATUS.md) |

INT4 is subject to reservation: the criterion "equal up to 2 048 tokens" cannot be reached there, because the reference does not repeat itself. The port lies within its spread. Whether this suffices as a criterion was not decided at completion. Decided on 2026-12-23: confirmed ([PLAN-PHASE6](PLAN-PHASE6.md) §9, question 6).

### 22.2 What remains open

**Decisions of the user:**

1. **The server's memory margin:** decided on 23.12.2026, the server turns on expandable segments on its own (§23.7). A fixed deduction or a smaller `GPU_UTIL` is not needed.
2. **INT4:** `GPU_UTIL` 0.95 instead of 0.9685 in the parity runs, and the spread criterion below 2 048 tokens ([FINDINGS-PHASE3](FINDINGS-PHASE3.md) §8). Decided on 2026-12-23: confirmed ([PLAN-PHASE6](PLAN-PHASE6.md) §9, question 6).

**Carried over into later phases:**

- **Phase 6:** DFlash2, CUDA graphs and the modes `fast`, `normal` and `aggressive`; in addition, in the KV cache, `_fill_num_accepted_kernel` and `postprocess_mamba_fused_kernel` with spec decode (§9.6); the demonstration of the host targets.
- **Phase 7:** the launcher, which also translates the switches that the port does not need (§16.6).
- **Run on 4 × T10:** several requests per step with TP4 and DCP2, prefix caching with DCP (the engine rejects it), the number of blocks via the expandable KV cache, the vision tower on four ranks and a route for it in `rustport-server`.

**Not measured:** throughput with several requests at once, and a cold start (§21). The values in §21 come from runs without expandable segments; the comparison with them is in §23.9.

The branch `rust-port/phase5-server` is not pushed.

## 23. Addendum: the server's memory margin

At the same `GPU_UTIL`, the port kept 53 to 55 KV blocks fewer than the reference (§19.5) and aborted with a larger pool (§11.5). This addendum clarifies the cause, fixes it and measures how much margin remains afterwards. In the process a second fault showed up: if a rank failed, the server hung without a message (§23.6).

### 23.1 Cause

- Both sides compute prompt logprobs in chunks of 1 024 rows. For one chunk, each rank holds at the same time its own part of the logits (243 MiB), the gathered tensor of both ranks (486 MiB) and its rearrangement after the all-gather (486 MiB): together 1.19 GiB.
- The port counts this peak in the trial run and deducts it from the KV cache. The reference leaves it out and aborts at the cache size of the profile as soon as a request needs it (§12.3).

### 23.2 Change

The matrix multiplication with `lm_head` still runs over 1 024 rows as in the reference, because its bits can depend on the number of rows. The all-gather and everything after it (top-k, log-softmax, ranks) runs in chunks of 128 rows (`PROMPT_GATHER_ROWS`, `sampler/logprob.rs`). These steps treat each row on its own.

**Deviation from the reference:** only the chunking, not the result. Evidence:

| Comparison | Result |
|---|---|
| Golden of the sampler, 1 100 rows with 20 prompt logprobs | bitwise equal |
| Chunks against whole blocks for logits with very many equal values, 1 to 1 100 rows (new test `prompt_logprobs_in_pieces_keep_the_order_of_ties`) | bitwise equal, also in the order of equal values |
| `torch.topk` in the reference image, 269 rows against chunks of 1 to 128 rows, k from 1 to the whole vocabulary | 80 of 80 comparisons equal |
| Main set on 4×262K against the reference run `p5-b6-4x-a`, block selection of the reference, expandable segments | 82 of 82 requests bitwise equal, plus 2 without seed equal up to the first deviation of the tokens |
| Load with preemption against `p5-b6-preempt-a`, block selection of the reference, without expandable segments | 11 of 11 bitwise equal, 12 preemptions, schedule equal |

Both loads contain prompt logprobs and run over the all-gather of two real ranks.

### 23.3 Number of blocks

`GPU_UTIL` 0.95, with vision tower and the trial run of the images:

| Route | Reference | Port so far (§19.5) | Port now | Port now, expandable segments |
|---|---:|---:|---:|---:|
| fp8kv (1×1M) | 668 | 613 | 666 | 681 |
| fp8kv2x (2×524K) | 668 | 614 | 667 | 684 |
| fp8kv3x (3×300K) | 668 | 614 | 666 | 684 |
| fp8kv4x (4×262K) | 667 | 614 | 667 | 684 |

- The peak of the trial run falls from 1.22 to 1.23 to 0.63 to 0.64 GiB, without images to 0.46 GiB. That is the value the port used to have without any prompt logprobs at all (§11.3).
- Between two starts the number varies by one to two blocks; in the reference it was one (§8.6). Without expandable segments the server reached 666, 665, 667 and 667 blocks, with them 679 (1×1M) and 681 (4×262K).
- Expandable segments yield more blocks because less memory stays reserved after the weights are loaded (inferred).

### 23.4 Margin under load

**Engine tests on the measured pool.** Since §11.5 the scenarios from §11.4 ran with a fixed 300 blocks. Now they take the measured pool, 725 blocks without the tower. In these runs both tests were green, also `preempt_resume`, `logprobs` and `preempt_queue@1024`, on which §11.5 failed. Without expandable segments this was luck: in a later run the same margin was not enough (§23.5). Lowest free memory, queried every 100 ms:

| Test | without | with expandable segments |
|---|---:|---:|
| 4×262K with prefix caching, 11 scenarios | 87 MiB | 427 MiB |
| 4×262K without prefix caching, 4 scenarios | 335 MiB | 659 MiB |

**Server under mixed load.** A client sends one after the other prompt logprobs over 2 100 tokens, long prompts, 8 images of 1024 × 1024 pixels per slot, and twice a mixture of sampling, penalties, logprobs, images and prompt logprobs. No request failed:

| Route | blocks, without | free, at least | blocks, with | free, at least |
|---|---:|---:|---:|---:|
| 1×1M | 666 | 483 MiB | 679 | 633 MiB |
| 2×524K | 665 | 525 MiB | – | – |
| 3×300K | 667 | 777 MiB | – | – |
| 4×262K | 667 | 475 MiB | 681 | 405 MiB |
| INT4, `GPU_UTIL` 0.9685 | 844 | 69 MiB | 857 | 151 MiB |

- On 4×262K the same load had run once before for longer, with prompts up to 24 000 tokens: 667 blocks, at least 465 MiB free.
- **INT4:** with the `GPU_UTIL` of the profile, the reference runs out of memory on 2 × 2080 Ti at the first longer prefill (`parity/routes.sh`). The port survives the load, but narrowly. The profile is sized for 2 × T10; nothing is measured there.
- Prompts up to the full context length did not run with the measured pool here. The peak depends on the size of a prefill chunk of 4 096 tokens, not on the length of the prompt (inferred).

### 23.5 Memory of the driver

The first full regression on this state hung in `ranks_run_the_engine_on_the_route` (4×262K). Two repeats, both without expandable segments:

| Run | Result |
|---|---|
| the test alone | green, at least 91 MiB free |
| as in the regression after `ranks_measure_their_kv_blocks` | abort at the beginning of `preempt_queue@1024`: `rank 1: kernel _qsa_sparse_paged_gqa_splitk_kernel: cuLaunchKernelEx failed: CUDA_ERROR_OUT_OF_MEMORY` |

This is the error from the third run in §11.5.

**Cause.** `_qsa_sparse_paged_gqa_splitk_kernel` puts 5 024 bytes per thread into local memory (`EIATTR_MIN_STACK_SIZE` in the cubin; on 4×262K three variants). The driver keeps local memory for all 69 632 threads of the card and enlarges it at the first launch of a kernel that needs more. Measured are 266 MiB. This corresponds to 5 024 bytes minus 1 KiB that the driver keeps from the start (265.6 MiB; the one KiB is inferred).

- The trial run does not launch this kernel, so its memory is missing from the calculation. The reference calculates in the same way.
- At this point the caching allocator kept about 0.9 GiB reserved that were not occupied. It returns free blocks only for its own requirements, not for the driver.
- All other kernels of the checked recipes need at most 2 304 bytes (TP4), the Humming kernels no local memory.

**Change.** If the driver reports `CUDA_ERROR_OUT_OF_MEMORY` at a kernel launch or when loading a module, the shim frees the allocator's unused blocks and tries again exactly once (`with_driver_memory`, `shim.cpp`). A launch that failed this way has enqueued nothing, the bits stay the same, and the number of blocks does not drop. This applies to all launches from Rust, that is, to every Triton kernel. `tests/launch_memory.rs` fills the card for this: if the memory is really occupied, the launch remains an error; if it is only reserved, the second attempt succeeds.

**Evidence in operation:** in the regression (§23.8) the test ran in the same order as at the hang. On rank 1 one kernel launch was repeated because of driver memory, after that all 11 scenarios ran through.

**Deviation from the reference:** it aborts in this situation (inferred from the code, not measured).

### 23.6 Errors in a rank

The abort in §23.5 was at first not visible because both ranks hung, for 49 minutes until the intervention. The call stacks (`gdb`) show why:

- Rank 1 had left `serve_plans` with an error in the middle of a step and was tearing down the rank. `ncclCommDestroy` waits for the other rank in the process (`commDestroySync`, `bootstrapIntraNodeBarrier`).
- Rank 0 was in `cuLaunchKernelEx`: its card was waiting in a collective for rank 1, and the queue was full.
- Rank 1 writes the message only after the teardown. The monitoring in `group.rs` reacts only when its process ends. Neither ever happened.

If rank 0 failed, the same hang was possible. The hang from §11.5, only inferred there, fits this picture.

**Change.**

- A rank from 1 on whose work fails reports the error and ends its process immediately, without freeing anything (`ProcessGroup::report_failure`). Rank 0 sees this and aborts after the already existing deadline of 30 seconds if it does not finish itself.
- Rank 0 gives up its communicators with `ncclCommAbort`, returns with the error and ends the other ranks.
- On a panic the same applies; an `NcclComm` that is torn down in the process aborts instead of waiting.

| Case | so far | now |
|---|---|---|
| Error or panic in rank 0, communicators only | hangs (ended after 60 s) | end after 4 s |
| Error or panic in rank 1, communicators only | hangs (ended after 60 s) | end after 34 s |
| Error in rank 0 with loaded model | not checked | end after 16 s |
| Error in rank 1 with loaded model | the hang above | end after 46 s |

In all cases the message is now on the error output. The tests are `vllm-sys/tests/rank_failure.rs` and `vllm-runner/tests/failures.rs`. For the column "so far", the first one ran with the change switched off.

### 23.7 Decision: expandable segments

Without further action, the port was one to three blocks below the reference. The question was whether the server turns on expandable segments itself:

| | without, like the reference on 2 × 2080 Ti | with |
|---|---|---|
| Capacity on the FP8 routes | 665 to 667 blocks | more than the reference (§23.3) |
| lowest free memory of the engine tests | 87 MiB, plus the allocator's reserve (§23.5) | 427 MiB |
| Bits | equal | equal |
| Speed | measured (§21) | not measured at the time of the decision, since then in §23.9 |

**Decision of the user of 23.12.2026: turn it on.** With this, the host target "at least the capacity of the reference" is reached on the FP8 routes. For stability it has not been necessary since §23.5.

**Implementation.**

- `rustport-server` calls `cuda::default_to_expandable_segments` in every rank before the first allocation. The function sets `expandable_segments:True` through the allocator's interface (`setAllocatorSettings`), which `torch.cuda.memory._set_allocator_settings` uses too.
- An own setting takes precedence: if there is something in `PYTORCH_ALLOC_CONF` or `PYTORCH_CUDA_ALLOC_CONF`, the server changes nothing, even if it is about other things. An empty variable does not count. By the same rule the launcher of the reference turns them on on 4 × T10 (`launcher.sh:5340`).
- Turning off: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False`. At startup the server reports `expandable segments on` or `off`.
- The engine tests with the measured pool run with the same default. The programs for parity (`rustport-parity`, `rustport-engine`) stay with the allocator of the reference runs.

**Deviation from the reference:** on 2 × 2080 Ti it runs without expandable segments.

**Evidence.**

- `vllm-sys/tests/expandable_segments.rs` checks seven settings of the two variables, each in its own process. The test also looks at the memory: two freed neighbors of 60 MiB each are enough for 120 MiB with expandable segments; without them the allocator reserves anew.
- `vllm-sys/tests/launch_memory.rs` (§23.5) now runs with and without expandable segments.
- In the regression (§23.8), 4×262K took 726 blocks, and the shim did not have to repeat any kernel launch. At the end of the scenarios at least 0.36 GiB were free, in the same order without expandable segments 0.13 GiB. The 427 MiB above come from a run of the test alone.
- The server without any setting, under the load from §23.4:

| Route | blocks (reference) | free, at least |
|---|---:|---:|
| 1×1M | 679 (668) | 637 MiB |
| 1×1M, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False` | 666 (668) | 487 MiB |
| 2×524K | 681 (668) | 453 MiB |
| 3×300K | 679 (668) | 741 MiB |
| 4×262K | 681 (667) | 409 MiB |
| INT4, `GPU_UTIL` 0.9685 | 857 | 155 MiB |
| NVFP4-KV 1×208K | fixed size | 7 845 MiB |

No request failed. On the NVFP4-KV route the load contained at most four images per request, the profile does not allow more; too many images are rejected by the server with HTTP 400.

**Run times.** The first load on a route takes two to six times as long in some sections as its repeat. This has nothing to do with the allocator. The same load four times in a row on 1×1M:

| Run | expandable segments | mixed | mixed, second time | prompt logprobs, second time |
|---|---|---:|---:|---:|
| 1 | on | 17.2 s | 32.6 s | 4.7 s |
| 2 | off | 7.4 s | 15.4 s | 1.8 s |
| 3 | on | 7.4 s | 15.5 s | 1.8 s |
| 4 | off | 7.5 s | 15.6 s | 1.8 s |

Presumably the rows of the N-gram tables come from disk the first time (`ngram.rs`) and afterwards from the page cache (inferred; confirmed in phase 6 with real texts, [FINDINGS-PHASE6](FINDINGS-PHASE6.md) §24.6). This is a functional load and no benchmark; the benchmark is in §23.9.

### 23.8 Regression

Two full runs on ki-rig, both without errors and without skipped tests:

| State | Engine tests with | GPU tests | Tests without GPU |
|---|---|---:|---:|
| after §23.2, §23.5 and §23.6 | the plain allocator | 193 | 169 |
| after §23.7 | expandable segments | 194 | 169 |

The GPU tests are `vllm-sys`, `vllm-model` and `vllm-runner`. `cargo clippy -- -D warnings` and `cargo fmt --check` are clean on both states. Together these are now 363 tests instead of 358 (§22.1). New are:

- `prompt_logprobs_in_pieces_keep_the_order_of_ties`
- `a_failed_rank_ends_the_group`
- `a_failed_runner_ends_the_group`
- `a_launch_gets_the_memory_the_allocator_does_not_use`
- `expandable_segments_are_the_default_not_a_must`

The parity runs from §23.2 and the server runs from §23.4 ran before the changes from §23.5 and §23.6. These take effect only if a launch or a rank fails.

### 23.9 Benchmark with expandable segments

Setup as in §21.1: `run_bench.sh` for the port, 2 × RTX 2080 Ti at 260 W, `safe` without spec decode, one request at a time, `GPU_UTIL` as in the profile (0.95, on NVFP4-KV 0.975), for INT4 0.95. "Without" means `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False`, "with" is the server's default. The runs alternated. Before 1×1M and INT4, one warm-up run each for the page cache ran, which does not count. Since §21 the machine has a new CPU cooler; therefore only these runs are compared with one another.

Launcher's benchmark, median in tokens/s, prefill / decode:

| Route | runs per side | 4 096/128 without | 4 096/128 with | 32 768/512 without | 32 768/512 with |
|---|---:|---|---|---|---|
| 1×1M | 2 | 3 446 / 50.4 | 3 452 / 50.5 | 3 371 / 50.7 | 3 372 / 50.5 |
| 2×524K | 3 | 3 429 / 50.5 | 3 413 / 50.5 | 3 372 / 50.6 | 3 368 / 50.7 |
| 3×300K | 1 | 3 430 / 50.5 | 3 421 / 50.9 | 3 377 / 50.8 | 3 366 / 51.0 |
| 4×262K | 1 | 3 429 / 50.4 | 3 465 / 50.1 | 3 372 / 50.4 | 3 373 / 50.2 |
| INT4 1×420K | 3 | 3 429 / 49.0 | 3 377 / 49.5 | 3 336 / 49.1 | 3 335 / 49.3 |
| NVFP4-KV 1×208K | 1 | 834 / 50.4 | 834 / 50.1 | 664 / 50.4 | 666 / 50.0 |

Individual loads on 1×1M, median time to first token (smallest to largest value), two runs each:

| Load | without | with |
|---|---:|---:|
| 128 tokens | 39 ms (38–45) | 44 ms (38–46) |
| 4 096 tokens | 1 143 ms (1 142–1 148) | 1 149 ms (1 146–1 152) |
| 32 768 tokens | 9 701 ms (9 682–9 741) | 9 684 ms (9 673–9 742) |
| Image 448 × 224 | 115 ms (114–123) | 120 ms (115–163) |

- **FP8 routes and NVFP4-KV:** no difference beyond the spread. Decode differs by at most 0.8 %, in both directions. 2×524K was 2.4 % behind in prefill in the first pair; two further runs per side did not confirm this (now 0.5 %).
- **INT4, prefill over 4 096 tokens: about 1.5 % slower.** The three runs with expandable segments have medians of 3 388, 3 374 and 3 377 tokens/s, the three without 3 453, 3 404 and 3 429, the warm-up run 3 397. No run with reaches a run without. This suggests a small real disadvantage. At 32 768 tokens it is not visible, and decode is 1 % faster there. The cause is not investigated.
- **Short prompts and images:** the time to first token jumps from run to run between two levels (38 and 44 ms, 115 and 120 ms). One run with expandable segments was on the upper one, the other on the lower one. In §21 two runs without them differed in just the same way.
- **KV cache per card:** 7.69 instead of 7.55 GiB on 1×1M (reference `safe` 7.58, §21.5) and 9.31 instead of 9.18 GiB on INT4 (reference `safe` 9.28).

## 24. Completion of phase 5

The user completed phase 5 on 2026-12-23.

- The basis for the code is commit 4c652da2dd; after it came only documents.
- The code tree on ki-rig on which the tests ran matches this state: 1 361 files under `rust/`, compared by Git hash.
- **Tests:** 194 on the GPUs (§23.8) and 169 without a GPU, together 363, none failed or skipped. The tests without a GPU, `clippy -D warnings` and `fmt --check` ran cleanly again at completion.
- **Criteria from PLAN-PHASE5 §6:** met, INT4 with reservation. Result and evidence per criterion are in §22.1.
- **Expandable segments:** remain the default on all routes. In doing so the user knew of the about 1.5 % slower prefill on INT4 at 4 096 tokens (§23.9).

### Open at completion

1. **INT4** ([FINDINGS-PHASE3](FINDINGS-PHASE3.md) §8): `GPU_UTIL` 0.95 instead of 0.9685 in the parity runs, and the spread of the reference as the criterion below 2 048 tokens too. Neither was decided at completion. Decided on 2026-12-23: confirmed ([PLAN-PHASE6](PLAN-PHASE6.md) §9, question 6).
2. **Prefill on INT4** with expandable segments: the cause of the small disadvantage is not investigated (§23.9).
3. **Not measured:** throughput with several requests at once, and a cold start (§21). Since phase 6 both are in [FINDINGS-PHASE6](FINDINGS-PHASE6.md) §24.
4. **Hardware:** nothing is validated on 2 × T10 and 4 × T10.

What passes on into phases 6 and 7 and to the run on 4 × T10 is in §22.2. The branch `rust-port/phase5-server` is not pushed.
