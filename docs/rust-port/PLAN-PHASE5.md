<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

# Phase 5 – Scheduler and HTTP server: plan

As of: 2026-12-21. The user approved the plan with all proposals on 2026-12-21 (section 8). Phase 5 was completed on 2026-12-23 ([FINDINGS-PHASE5.md](FINDINGS-PHASE5.md), section 24). The plan was written without GPU runs. It is based on:
- the code of the reference v0.3.5-post8 (Python sources from the image `vllm-2080ti:0.3.5-post8-vllm0.34.0`, paths below relative to the package `vllm/`);
- `launcher.sh` and `tools/` at tag `v0.3.5-post8`;
- the files of the NVFP4 checkpoint other than the weights, read on ki-rig;
- `vllm-frontend-rs` on branch `origin/0.2.x` (`rust/`).

The line numbers come from three reviews with helper agents. Building block 1 rechecked them on 2026-12-21 and corrected the deviations here ([FINDINGS-PHASE5.md](FINDINGS-PHASE5.md), section 1). What is only inferred is marked "inferred".

## 1. Scope

According to [PHASE-PLAN.md](PHASE-PLAN.md):
- continuous batching, KV block manager with prefix caching and GDN state cache (`align`), `max_num_seqs` and `max_num_batched_tokens` from the profiles;
- OpenAI server (tokio/axum) based on `vllm-frontend-rs`, Qwen4 parsers, image preprocessing pixel-identical to the reference;
- benchmarks with `tools/profile_request.py`, the launcher's method.

Carried over from earlier phases:
- **Phase 3:** stop strings with tokenizer and detokenizer; prompt logprobs in the runner; `bad_words` from text; the reference's extra step after a stop token.
- **Phase 4:** several requests per step; prefix caching on the TP4 route; the block count of the KV cache from the free memory.

Routes. According to A2 the parity reference remains the same route in `safe` mode without spec decode. All four profiles for 2 × 2080 Ti run on ki-rig:

| Profile | Requests × context | `MAX_BATCHED_TOKENS` | State before Phase 5 |
|---|---|---|---|
| `nvfp4/dflash2-fp8kv-1x1M-text-image` | 1 × 1 048 576 | 4 096 | parity measured (one request, without prefix caching) |
| `nvfp4/dflash2-fp8kv-2x524K-text-image` | 2 × 524 288 | 4 096 | not built yet |
| `nvfp4/dflash2-fp8kv-3x300K-text-image` | 3 × 300 000 | 4 096 | not built yet |
| `nvfp4/dflash2-fp8kv-4x262K-text-image` | 4 × 262 144 | 4 096 | not built yet |

The three profiles with several requests can thus be measured for the first time in Phase 5. The routes for 2 × T10 and 4 × T10 get the server too; their validation still depends on the hardware.

Not in Phase 5: DFlash2, the modes `fast`, `normal`, `aggressive` and CUDA graphs (Phase 6), the launcher (Phase 7).

## 2. What the reference does

### 2.1 Scheduler (`v1/core/sched/scheduler.py`)

- **Limits:** at most `max_num_seqs` running requests; token budget per step `max_num_batched_tokens` (:131-143, :755).
- **Step** (`schedule()`, :736) in two passes:
  - *Running requests* (:849-1095): new tokens = known plus placeholders minus computed (:898). Capped in turn by `long_prefill_token_threshold`, the budget and `max_model_len` (:903-916). In `align` mode a prefill chunk ends on a block boundary (:919-922). If block allocation fails, the scheduler preempts the last running request (FCFS, :997-1053).
  - *Waiting requests* (:1109-1736), only if nothing was preempted in the step: prefix hit at zero computed tokens (:1196-1213), the same cappings, then block allocation with `full_sequence_must_fit` (on by default, `config/scheduler.py:202`). If a request does not fit, the pass ends (`break`, :1563-1570).
- **`long_prefill_token_threshold`** applies only with chunked prefill and more than one request (:795-799). The splitting for `align`, however, reads the value without this condition (:650-653). If not specified it is 0 (`config/scheduler.py:90`). The launcher sets 2 560 (from TP4: 512) only with DFlash and `MAX_NUM_SEQS` > 1 (`launcher.sh:5212-5217`). The parity reference without spec decode therefore runs without a threshold, the shipped profiles with several requests run with one. The goldens of the scheduler (building block 4) cover both settings.
- **Preemption** only with recomputation: blocks freed, computed tokens to 0, the request to the front of the waiting queue (:1900-1944).
- **Stopping criteria** of the engine in `check_stop` (`v1/core/sched/utils.py:98-140`): EOS, `stop_token_ids`, length, `min_tokens`, repetition. Stop strings are checked by the frontend (§2.8).
- **Deterministic:** `schedule()` depends only on the waiting queue, token counts, block pool and configuration. There is no randomness. Only the time at which a request arrives, and aborts, come from outside.

### 2.2 Asynchronous scheduling

- On for the route: `async_scheduling` is true if not specified (`config/vllm.py:1626-1653`), also with one worker process per rank (`v1/executor/multiproc_executor.py:700-701`), the launcher sets `--no-async-scheduling` only with `NO_ASYNC_SCHEDULING=1` (`launcher.sh:5392`). This means that `AsyncScheduler` and `step_with_batch_queue` run with two steps in the queue (`v1/engine/core.py:222-256, 784-845`).
- Step N+1 is planned and started before the output of N has been processed. A placeholder stands for the still unknown token (`v1/core/sched/async_scheduler.py:36-38`).
- From this follows the extra step from Phase 3: if a request ends with a stop token, its next step has already been computed; its token is discarded (`scheduler.py:2420-2428`). With `max_tokens` it does not exist, because the scheduler knows the end (:859-873).

### 2.3 KV cache manager, prefix caching and `align`

- **Start rules of the launcher:** Prefix caching is on for Qwen with FP8 KV, together with `MAMBA_CACHE_MODE=align` (`launcher.sh:1862-1885, 1971-1989, 5390-5402`). For Qwen4 with NVFP4 KV it is on only on explicit request. The parity runs of Phases 2 to 4 ran with `DISABLE_PREFIX_CACHING=1` (`rust/parity/server.sh`).
- **`align`:** A prefill chunk ends on a block boundary, except the last chunk of the prompt (`scheduler.py:583-699`). A request holds only about one block plus one checkpoint block per step for GDN and PLE, skipped positions point to the null block (`single_type_kv_cache_manager.py:1758-1823, 1877-1951`). Before every forward a kernel copies the state across block boundaries (`v1/worker/gpu/model_states/mamba_hybrid.py:194-247`, the copy itself 241-247). A hit on a block that is created in the same step is deferred (`single_type_kv_cache_manager.py:1731-1739`).
- **Groups:** `HybridKVCacheCoordinator` reconciles the hits across the groups, full attention first (`kv_cache_coordinator.py:771-994`). The QSA ring is a `CircularBufferSpec` without prefix caching, the compressed keys have an MLA-like spec (`common/qsa_indexer.py:850-890`).
- **Hashes:** SHA-256 over a pickle of (parent hash, tokens, extra keys), only for full blocks; the hit ends at the latest at the second-to-last prompt token (`v1/core/kv_cache_utils.py:121-162, 633-733, 969-1032`; `v1/request.py:352-356`; SHA-256 over pickle: `utils/hashing.py:26-40`, default `config/cache.py:269`). Extra keys are, among others, image hashes and `cache_salt`.
- **Pool:** Block 0 is the null block. Allocation is from the head of the free list; released blocks without a hash go to the head, those with a hash to the end (LRU). A request releases its blocks from the back (`block_pool.py:163-167, 698, 815-842`; `kv_cache_manager.py:658-667`).
- **Only in the fork:** the extensible KV cache (§2.4); the compact QSA plan behind `VLLM_QWEN_AUDIT_COMPACT_KV=1` (Phase 3, building block 9).

### 2.4 Block count at startup

- **TP2 routes (all profiles for 2 × 2080 Ti):** For Qwen4 with TP2 the launcher sets `--no-enable-extensible-kv-cache` (`launcher.sh:5365-5369`; correction from building block 1, the draft named the extensible KV cache here). The block count then comes from the memory profile at startup: requested memory (`--gpu-memory-utilization` 0.95 of total memory) minus the measured memory outside the KV cache (`v1/worker/gpu_worker.py:678-801`). In recording c7 the reference reports 7.56 GiB for this on rank 0 ("Available KV cache memory").
- **TP4 with DCP2 in `safe`:** Without `--kv-cache-memory-bytes` the extensible KV cache is on (`config/vllm.py:3196-3299`; the only exception is `fast` with tuning, `launcher.sh:1487-1498`). It reserves address space, computes warmup and size steps and then measures the block count: the minimum of requested memory and headroom, minus the measured peak (`v1/worker/extensible_kv_cache.py:598-714`; `v1/worker/gpu_worker.py:1085-1243`).
- In both cases the number depends on the measured memory peak. It cannot usefully be replicated bitwise (inferred). With `--kv-cache-memory-bytes` it is fixed and the extensible KV cache is off.

### 2.5 Engine loop and processes

- `EngineCore` runs as a loop: read inputs, step, outputs into the queue (`v1/engine/core.py:1794-1873`). With TP > 1 the plans go to the workers via a shared-memory queue, the answer comes from one rank (`v1/executor/multiproc_executor.py:430-531`). The busy waiting in it occupies about three cores in the reference (ARCHITECTURE.md).
- The port has one process per rank and a blocking Unix socket between them (Phase 2). Scheduler and server go into the process of rank 0.

### 2.6 Runner and model with several requests

- **Slots:** `RequestState` assigns slots from the back (the first request gets `max_num_reqs - 1`) and takes back free slots in LIFO order (`v1/worker/gpu/states.py:30, 100, 133`).
- **Order in the batch:** decodes first, then by ascending token count, stable (`v1/worker/gpu/model_runner.py:2590-2602`).
- **Model code that computes differently with several requests:**
  - GDN: mixed decode and prefill go through `causal_conv1d_fn` and separate recurrence kernels; a pure decode batch goes through `causal_conv1d_update` (`layers/mamba/gdn/qwen_gdn_linear_attn.py:2080-2321`).
  - QSA indexer: decode rows must form a uniform block at the front (`nvidia/qsa_indexer.py:427-461`).
  - QSA attention: prefill configuration and `prefill_max_seq_len` apply per batch (`nvidia/qsa.py:861-862`).
  - PLE: state indices decode first (`nvidia/ple_layer.py:281-289`); the n-gram context per request (`nvidia/model_state.py:71-125`).
- **In the port:** `ModelStep` carries `query_start_loc` per request, but GDN and PLE reject more than one request (`vllm-model/src/gdn.rs`, `ple.rs`). Runner and parity program compute one request. The kernel recipe contains only the specializations of steps with one request.

### 2.7 Frontend: tokenizer, chat encoding, detokenizer, parsers

- **Tokenizer:** For `Qwen4MoeForConditionalGeneration`, `tokenizer_mode="qwen4"` applies (`config/model.py:776-777`). The checkpoint's tokenizer is loaded with `trust_remote_code` (`tokenizers/hf.py:171-186`). In the NVFP4 checkpoint this is `Qwen4Tokenizer` from `tokenization_qwen4.py` (351 lines): BPE via tiktoken with `tiktoken.model`, pre-tokenization by regex with lookahead.
- **Chat encoding:** without Jinja. `Qwen4Renderer` (`renderers/qwen4.py:25-166`) orders tool results by the position of their call in the preceding assistant message, only if all of them can be matched (55-60), translates `thinking` and `reasoning_effort` (`none` becomes `off`, 108-109), filters the arguments by the signature of the encoder and calls `apply_chat_template` of the tokenizer. This yields token IDs. The encoder is `encoding_qwen4.py` in the checkpoint (814 lines): it builds segments and tokenizes each with its own permission for control tokens. According to the checkpoint's README, the Jinja template under `tokenizer-compat/` is there only for compatibility and does not give the same IDs in all cases.
- **Detokenizer:** The tokenizer is not a `TokenizersBackend`, so the slow incremental detokenizer runs: window of the last 7 prompt tokens with offset 5, hold back text as long as it ends in "�" (`v1/engine/detokenizer.py:27-68, 264-322`; `tokenizers/detokenizer_utils.py`).
- **Stop strings:** in the frontend. Text stays `max(len(stop)) - 1` characters behind; the earliest hit truncates; after that the frontend aborts the request in the engine (`detokenizer.py:87-178, 325-377`; `v1/engine/output_processor.py:826-885`). Counting is in Unicode characters.
- **Parsers:** `--reasoning-parser qwen4` is the default for Qwen4 (`launcher.sh:1848, 5417-5419`). `--tool-call-parser qwen4` with `--enable-auto-tool-choice` only with `ENABLE_AUTO_TOOL_CHOICE=1`, default 0 (:6662-6676). The logic is in a general parser engine of the fork (about 3 400 lines, `parser/engine/*`), the Qwen3 grammar (`parser/qwen3.py`, 392 lines) and `parser/qwen4.py` (70 lines). It works on token IDs and text, knows markers such as `<think>`, `<tool_call>`, `<function=`, `<parameter=` and removes remaining special tokens.
- **Default values:** `--generation-config auto` takes over sampling values from the checkpoint's `generation_config.json` (`config/model.py:1857-1943`). In the NVFP4 checkpoint: temperature 1.0, top_k 20, top_p 0.95, EOS 248046 and 248044.
- **Output:** SSE with `data: <json>` and `[DONE]`; `usage` with `prompt_tokens_details` (`--enable-prompt-tokens-details`) and `reasoning_tokens`; `finish_reason` `stop`, `length`, `abort`, `repetition`, `tool_calls`; an internal `error` does not reach the client as `finish_reason` but as HTTP 500 or an error in the stream (`entrypoints/generate/base/serving.py:177-184`); logprobs with `token`, `logprob` (lower limit −9999), `bytes`, `top_logprobs` (`entrypoints/openai/chat_completion/serving.py:96-1291`).
- **Routes that launcher and tools use:** `GET /health`, `GET /v1/models`, `POST /v1/completions` (token ID prompts, `return_token_ids`, `ignore_eos`, streaming with `include_usage`), `POST /v1/chat/completions` (text and image, `chat_template_kwargs.enable_thinking`), `GET /metrics` (`vllm:kv_cache_usage_perc`, alternatively `vllm:gpu_cache_usage_perc`) (`launcher.sh:213-220, 5687, 5860-5965`; `tools/profile_request.py`). The parity program `rust/parity/reference.py` additionally needs `POST /tokenize` (prompt and messages with `add_generation_prompt` and `chat_template_kwargs`) and in `/v1/completions` the logprobs in the Completions format with `return_tokens_as_token_ids` and `prompt_token_ids` in the response.

### 2.8 Images

- **Decoding:** Pillow, EXIF rotation, RGB; transparency onto white (`multimodal/image.py:18-115`).
- **Preprocessing:** `Qwen3VLMultiModalProcessor` (`model_executor/models/qwen3_vl.py:1349ff`, registered for Qwen4 in `nvidia/model.py:1146-1150`) with the image processor from transformers; target size and token count via `smart_resize` with factor patch × merge = 32 and the limits from `--mm-processor-kwargs` (`Qwen3VLProcessingInfo`, `qwen3_vl.py:932-1024`). The checkpoint names `Qwen2VLImageProcessorFast`. According to building block 1, in the server `Qwen2VLImageProcessor` from transformers 5.22 scales via torchvision 0.29: uint8 tensor on the CPU, bicubic ([FINDINGS-PHASE5.md](FINDINGS-PHASE5.md), section 3). The goal is "pixel-identical to the reference", not "pixel-identical to PIL".
- **Normalization** on the GPU in fp32 from the raw pixels (`config/multimodal.py:351, 728-738`; `layers/fusion/mm_input_norm.py:145-235`).
- **Vision tower:** `Qwen3_VisionTransformer` from `qwen3_vl.py` (about 530 lines, 27 layers), Deepstack injection and 3D M-RoPE positions (`nvidia/model.py:1141-1257`; `qwen3_vl.py:2892ff`). **It is not ported, and so far no phase names it.** ARCHITECTURE.md lists it only in the crate list.

### 2.9 `vllm-frontend-rs`

- State of upstream `b23433088b` (v0.29.1rc0-33), unchanged in the fork. 15 crates, about 120 000 lines, 637 packages in the lockfile.
- **Fits:** HTTP layer with axum, OpenAI protocol types, SSE; all fields that `profile_request.py` sends.
- **Does not fit:**
  - no engine trait; the server talks to a concrete ZMQ structure (`engine-core-client`), in about 25 files;
  - for Qwen4 neither the tokenizer (tiktoken with segments) nor the chat encoding (Python encoder) nor the detokenizer (a different method from the reference's slow detokenizer) nor the parsers (Qwen3 parser instead of the fork's parser engine);
  - images via the git dependency `llm-multimodal`;
  - even the smallest usable part brings an estimated 250 to 330 packages. The port has 38 today.
- Consequence: the HTTP layer and the protocol types could be taken over. The Qwen4 parts have to be ported from the reference in any case. This touches decision 5 from Phase 0 (approval question 1).

## 3. Parity with several requests

- **The problem:** With several requests, the bits of one request depend on its neighbors in the step: GEMM shapes and thus cuBLAS algorithms, the mixed GDN path, the prefill configuration of the QSA. In the reference, the arrival time determines who computes together. Over HTTP it is not reproducible.
- **Proposal:**
  1. A hook in the reference records the plan per step: requests with token count, computed tokens, new blocks per group, prefix hits, preemptions, completions, plus the step in which each request arrived (schedule tape).
  2. The port's scheduler has to form the same plan from the same arrivals. A test without a GPU checks this against the reference's scheduler, which runs in the image on the CPU with synthetic requests (like the planner in Phase 4, building block 6).
  3. The port's parity program lets the requests arrive in the same steps and compares per request according to A6: bitwise equal up to 2 048 tokens, above that replay and spread.
- **Prefix caching:** The port does not have to form the hash values themselves (SHA-256 over a Python pickle) identically. Compared are hit lengths and block lists. In addition there are runs in which requests share a prefix.
- **Frontend without a GPU:** prompt IDs, text and parser outputs against the classes of the reference in the image, like the sampler golden in Phase 3.

## 4. What works on ki-rig

- Everything except the T10 hardware and real TP4. The profiles with several requests for 2 × 2080 Ti run on ki-rig with the same weights as the parity route.
- The parity runs need both GPUs and a free llama-swap. Benchmarks run at 260 W and only after approval.
- `profile_request.py` runs as in the launcher with the image's Python as client. This is a measurement tool, not a runtime dependency of the port.

## 5. Building blocks

**Part A – Engine**

1. **Inventory:** Recheck the line numbers of this plan. Recording `c7` in `parity` mode with several requests (mixed prefill and decode steps, prefix hits), from it the new specializations into the kernel recipe. Hook for the schedule tape. Determine the image backend of the preprocessing.
2. **Several requests per step** in model and runner: GDN mixed, PLE, QSA and indexer with decode block at the front, n-gram context, sampler over several slots, slots and batch order like the reference. Tests against a tape with several requests per step.
3. **KV block manager:** pool with free list and LRU, hybrid coordinator, prefix caching, `align` with null gaps, checkpoint blocks and the copy kernel for states. Goldens: the reference's manager, driven on the CPU.
4. **Scheduler:** both passes, cappings, preemption, stopping criteria, asynchronous delay with placeholders and extra step (approval question 3), prompt logprobs. Goldens: step sequences of the reference's scheduler from synthetic loads.
5. **Engine loop and ranks:** scheduler in rank 0, plans to the ranks without busy waiting; block count from own memory, fixed for parity runs (approval question 5).
6. **Parity of the engine:** parity set with several requests on the profiles 2×524K, 3×300K, 4×262K, with and without a shared prefix, against the reference with schedule tape.

**Part B – Text frontend**

7. **Tokenizer and chat encoding:** BPE like tiktoken with the checkpoint's special tokens; port of `encoding_qwen4.py` and `Qwen4Renderer` (approval question 2). Goldens: token IDs from the classes of the reference for a set of messages with thinking on and off, several turns, tools and image placeholders.
8. **Detokenizer and output:** slow incremental detokenizer, stop strings with abort, `bad_words` from text, `finish_reason`, `usage`, logprobs in the format of the reference.
9. **Parsers:** the fork's parser engine with Qwen3 grammar and Qwen4 changes, for thinking and tool calls, also when streaming. Goldens: the reference's parser on recorded token sequences.
10. **HTTP server:** the routes from §2.7 including `/tokenize`, with and without streaming, SSE like the reference, `/metrics` with the gauge that the launcher reads.
11. **Parity over HTTP:** the parity set with `reference.py` unchanged against the port; `profile_request.py` with all checks that the launcher requires.

**Part C – Images** (approval question 6)

12. **Decoding and preprocessing** with the backend from building block 1, pixels bitwise equal to the reference on an image set.
13. **Vision tower:** ViT, Deepstack, 3D M-RoPE positions. Kernels via recording and AOT as before, goldens bitwise equal.
14. **Parity with images** end to end over the chat path.

**Completion**

15. **Benchmarks** like the launcher (warmup, 3 × 4K/128, 1 × 32K/512) for port and reference, at 260 W and only after approval. Phase 6 proves the host targets; Phase 5 reports the measurement.
16. **Docs and status** per profile in [STATUS.md](STATUS.md).

## 6. Acceptance

- `cargo clippy -- -D warnings`, `cargo fmt --check` and `cargo test` are green. No `todo!`, `unimplemented!` or stub.
- **Scheduler and block manager:** step sequences equal to the reference's goldens, including preemption, prefix hits and `align`.
- **Several requests on 2 × 2080 Ti:** schedule tape equal; per request up to 2 048 tokens the same greedy tokens and logprobs bitwise equal, above that replay and spread according to A6.
- **Prefix caching:** equal hit lengths and block lists; the outputs as in the reference.
- **Frontend:** prompt IDs, text and parser outputs equal to the goldens; responses over HTTP equal except for IDs and timestamps; `profile_request.py` passes unchanged.
- **Images:** pixels and image embeddings bitwise equal; image prompts up to 2 048 tokens token for token equal.
- **Status** per profile kept up to date in STATUS.md.

## 7. Risks

1. **Asynchronous delay:** placeholders, extra steps and the release that comes one step late. If replicated wrongly, plan and sampling offsets deviate.
2. **`align` bookkeeping:** null gaps, checkpoints, state copies and deferred hits. Errors corrupt the GDN or PLE state silently, and only with prefix hits.
3. **Code from the checkpoint:** tokenizer, chat encoding and image processor exist only as Python in the checkpoint, not in the reference. Their behavior is tied to Python semantics (Unicode characters, `json.dumps`, rounding).
4. **Size of the parser:** about 3 800 lines with streaming subtleties.
5. **Vision tower:** a model of its own with kernels of its own, so far not scheduled in any phase.
6. **Block count:** measured instead of computed; parity runs need a fixed number on both sides.
7. **Dependencies:** A server brings new crates in any case, several hundred with `vllm-frontend-rs`.

## 8. Approval questions and decisions

On 2026-12-21 the user decided all eight questions as proposed:

- **On 1:** a lean server of its own on axum and tokio. HTTP layer and OpenAI types come as a copy with origin and license notice from `vllm-frontend-rs`, as far as they correspond to the reference; the Qwen4 parts are ported from the reference. New crates are approved for this (tokio, axum with hyper and tower, a regex crate with lookahead, base64). For the frontend this replaces decision 5 from Phase 0.
- **On 2:** Approved is the download of the Python and JSON files of tokenizer and processor from the upstream model (together under 1 MB, no weights), to compare them with the files of the NVFP4 checkpoint. If they are equal, Apache-2.0 applies with a notice referring to Alibaba Cloud / Qwen Team. If they differ, I stop and ask.
- **On 3:** The port replicates asynchronous scheduling, with placeholders and extra step.
- **On 4:** prefix caching in the parity reference as in the launcher: on with `align` for FP8 KV, off for NVFP4 KV.
- **On 5:** The port measures the block count itself. For parity runs it is fixed on both sides, in the reference via `--kv-cache-memory-bytes`.
- **On 6:** Images and vision tower belong to Phase 5 as part C.
- **On 7:** Phase 5 ports the tool parser, not decoding with a grammar. Requests that need it get an error.
  Addendum from building block 1: With `ENABLE_AUTO_TOOL_CHOICE=1` the launcher also sets `VLLM_ENFORCE_STRICT_TOOL_CALLING=1` (`launcher.sh:6662-6676`). A request then gets a grammar only with `tool_choice` `required` or a named function, or with a tool with `strict: true`. `tool_choice` `auto` without `strict` runs without a grammar (`parser/beam.py:156-172`; `tool_parsers/structural_tag_registry.py:175-197`). Only these three cases get an error in the port.
  Correction from building block 9: Authoritative for Qwen4 is not `parser/beam.py` but `DelegatingParser._apply_structural_tag` in `parser/abstract_parser.py:513`. There a fourth case is added: `tool_choice` `auto` with `parallel_tool_calls: false` ([FINDINGS-PHASE5](FINDINGS-PHASE5.md) §15.4).
- **On 8:** part A, then B, then C. The branch `rust-port/phase5-server` begins at `da61382e6a`, the completion of Phase 4 (`94b474941d`) plus this plan draft. Each building block starts on explicit request.

The questions verbatim:

1. **Frontend basis.**
   - (a) *Proposal:* a lean server of its own in the port on axum and tokio. The HTTP layer and the OpenAI types are taken over from `vllm-frontend-rs`, as a copy with origin and license notice, as far as they correspond to the reference. Tokenizer, chat encoding, detokenizer and parsers are ported from the reference. New crates: tokio, axum (with hyper and tower), a regex crate with lookahead, base64; an estimated 80 to 120 packages instead of 38 today.
   - (b) a subset of `vllm-frontend-rs` as workspace members with an in-process replacement for the ZMQ client. An estimated 250 to 330 packages. The Qwen4 parts have to be ported anyway.
   - (a) deviates from decision 5 from Phase 0 ("reuse `vllm-frontend-rs`"). Reason: for Qwen4 only the HTTP layer there fits (§2.9).
2. **Code from the checkpoint.** Porting tokenizer, chat encoding and image processor means deriving from `tokenization_qwen4.py`, `encoding_qwen4.py` and `processing_qwen4.py`. The files are in the NVFP4 checkpoint, whose license (DealignAI) exempts unchanged upstream parts; upstream is Qwen under Apache-2.0. Proposal: download the same files from the upstream model (a few Python and JSON files, together under 1 MB) and compare. If they are equal, Apache-2.0 applies with a notice referring to Alibaba Cloud / Qwen Team in the derived files. If they differ, I stop and ask. The download needs an approval.
3. **Asynchronous scheduling.** Proposal: replicate it in the port, including placeholders and extra step. The profiles run asynchronously, and the Philox offsets of the FlashInfer sampler depend on the extra steps (Phase 3, building block 8). Alternative: reference for parity with `--no-async-scheduling`; then parity does not check what is shipped.
4. **Prefix caching in the parity reference.** Proposal: for FP8 KV routes like the launcher, so on with `align`; NVFP4 KV stays without, as in the launcher. So far all parity runs ran without.
5. **Block count.** Proposal: the port measures it from its own memory; the goal is at least the capacity of the reference (host target, Phase 6). For parity runs it is fixed on both sides, in the reference via `--kv-cache-memory-bytes`. This turns off the extensible KV cache there; according to Phase 4 (FINDINGS-PHASE4 §1.2) it changes only storage location and block count, not the computation (inferred).
6. **Images and vision tower.** Proposal: as part C in Phase 5, after the text server. Alternative: a phase of its own afterwards. The profiles are all `text+image`; without part C the port serves only text.
7. **Tool calls.** The launcher does not turn them on by default. Proposal: Phase 5 ports the tool parser for the output, but not grammar-constrained decoding (xgrammar, "strict tool calling"). Requests that need it get an error. Decoding with a grammar would come later, with its own approval.
8. **Order and branch.** Proposal: part A, then B, then C, on the branch `rust-port/phase5-server` from `94b474941d`. Each building block starts, as before, on explicit request.
