<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

# Phase 6 – DFlash2, CUDA graphs, launch modes: plan

As of: 2026-12-23. The user approved the plan with all proposals on 2026-12-23 and decided two questions from building block 1 on 2026-12-24 (section 9). The plan was written without GPU runs. It is based on:
- the code of the reference v0.3.5-post8 (Python sources from the image `vllm-2080ti:0.3.5-post8-vllm0.34.0`, paths below relative to the package `vllm/`);
- `launcher.sh`, `tools/docker_runtime.sh` and `profiles/` at the tag `v0.3.5-post8`;
- configuration and tensor list of the draft checkpoint `Qwen4-35B-A3B-Dflash2`, read on ki-rig;
- the server logs and kernel recipes of the four modes from phase 0 and 1 (route 1×1M).

The line references come from my own review and three reviews with helper agents. The load-bearing statements have been proofread, the rest was verified in building block 1 ([FINDINGS-PHASE6.md](FINDINGS-PHASE6.md), §1). Whatever is only inferred is marked "inferred".

## 1. Scope

According to [PHASE-PLAN.md](PHASE-PLAN.md):
- DFlash2 with 7 drafts, CUDA graphs via `at::cuda::CUDAGraph`, the modes `fast`, `normal`, `aggressive` and `safe`;
- parity and throughput against the validated route for each mode;
- proof of the host targets.

Carried over from earlier phases:
- **Phase 3:** NVFP4 KV in the setting that the launcher allows (`fast`, DFlash2), with short prefill and the WMMA path; zeroing during warm-up; Humming tables of the other modes.
- **Phase 4:** DFlash2 with DCP, the decode split of the indexer over the DCP pair, the settings that TP4 has only in `fast`.
- **Phase 5:** copying the states afterwards with spec decode; scheduler comparison with DFlash2 and the threshold for long prefills.

Not in phase 6:
- the launcher (phase 7);
- MTP as a draft method. All 12 profiles in scope use DFlash2; the MTP weights stay unloaded;
- variants that no profile of the target model switches on: `draft_sample_method=probabilistic`, adaptive and block-wise verification, watermarking. The port rejects them.

**Where the port stands today** (launcher's benchmark, 4 096/128, 1×1M, 260 W, prefill / decode in tokens/s, [STATUS.md](STATUS.md)):

| Setting | Prefill | Decode |
|---|---:|---:|
| Port, `safe` without draft | 3 428 | 50.9 |
| Reference, `safe` without draft | 3 433 | 13.3 |
| Reference, `fast` without draft | 3 409 | 87.4 |
| Reference as shipped, `fast` with DFlash2 | 6 144 | 412.7 |

Both gaps close only in `fast` with DFlash2: decode through graphs and drafts together, prefill through compute paths that the launcher switches on only in this combination (§2.6).

## 2. What the reference does

### 2.1 Modes

The launcher translates the mode like this (`launcher.sh:507-534, 5003-5013, 5305-5333, 5490-5512`):

| Mode | Target | Draft | Special paths (`QWEN4_SM75_TUNING`, `--enable-hc-sp`) |
|---|---|---|---|
| `safe` | eager | eager | no |
| `normal` | PIECEWISE | eager | no |
| `fast` (default) | FULL, decode only | FULL | yes |
| `aggressive` | FULL and PIECEWISE | FULL | no |

- **No torch.compile in any mode.** Qwen4 is on the list of "breakable" architectures, which forces `CompilationMode.NONE` (`config/vllm.py:99-137, 813-837`; confirmed in the server logs of all modes). PIECEWISE therefore means: an ordinary capture that is interrupted at marked places. This can be rebuilt without Python.
- The launcher allows **NVFP4 KV** only with `fast` and DFlash2 n = 7 (`launcher.sh:6634-6650`).
- **Measurement from phase 0** (1×1M, DFlash2 in all modes, runs with trace, 4 096/128, prefill / decode in tokens/s): `fast` 6 727 / 385.8, `aggressive` 3 580 / 410.1, `normal` 3 639 / 281.4, `safe` 3 635 / 86.2 ([BASELINE.md](BASELINE.md) §5). The prompts of this test are almost completely predictable for the draft (about 8 tokens per step). On real tasks, the fork's documentation states 34 to 46 % accepted drafts (`docs/nvfp4-marlin-fp16-overflow.md`, 4 × T10).

### 2.2 A decode step with DFlash2

1. **Plan:** In steady operation the scheduler plans 8 tokens per request: the last token and 7 placeholders for drafts. It does not know the drafts; they stay on the GPU (`v1/core/sched/scheduler.py:898-916`, `async_scheduler.py:18-41`).
2. **Inputs:** Kernels insert the last token and the 7 drafts. Positions and lengths come from a counter on the GPU (`v1/worker/gpu/input_batch.py:418`, `model_runner.py:1460-1665`).
3. **N-gram rows (PLE):** The host waits for the IDs including the drafts, reads the rows and copies them to the GPU (`models/qwen4_exp/nvidia/ngram_embedding.py:864-890`). So one waiting point per step remains in the reference too.
4. **Forward** over 8 rows per request, giving 8 logit rows.
5. **Verification** in the rejection sampler for the whole batch, also for prefill rows (`model_runner.py:1751-1763`).
6. Update the **states** (§2.4), then the draft generates the next 7 tokens in a single pass.
7. **Way back:** The scheduler subtracts the rejected tokens from computed tokens and placeholders (`scheduler.py:2439-2457`). At this point the next step is already planned; until then its numbers are upper bounds.

Special cases: Drafting starts immediately after the last prefill chunk. If a waiting request has only 1 token left to compute, the scheduler pads it to 8 rows so that the full graph fits (`scheduler.py:1405-1428`). Tokens after a stop are discarded.

### 2.3 Draft and verification

- **Checkpoint:** one file of 790 MB in BF16, located on ki-rig, no download needed. 5 layers, width 2 048, 16 heads with 2 KV heads, sliding window 2 048, block 8, selector with rank 256 and top-16. Embedding and `lm_head` come from the target.
- **Input:** the attention inputs of target layers 20, 24, 28, 32 and 36 with all tokens (`target_layer_ids` 19 to 35 plus one, `models/qwen4_exp/nvidia/model.py:1162-1177`), concatenated and projected to 2 048 by `fc`. The draft's context K/V are built from this; only 8 query tokens per request pass through the network.
- **SM75 variant** (`model_executor/models/dflash2_sm75.py`): GEMMs in FP16, residual in FP32 with scaling and BF16 rounding in software, per-row scale in the MLP with an all-gather between the ranks.
- **Selection:** top-16 per vocabulary half, all-gather, top-16 again, edge values, greedy path over 7 steps. The draft never draws at random, not even for sampled requests.
- **Rejection sampler** (`v1/worker/gpu/spec_decode/rejection_sampler_utils.py`): Greedy, a draft counts if it is the target's argmax. Sampled, it counts if the target's log probability is above `log(u)`; `u` comes from Philox with seed and position. After a rejection, a token is drawn from the target without the rejected token. The sampling parameters apply per row and see the drafts before it.
- **Rejected with HTTP 400:** `min_p` and `logit_bias` (`sampling_params.py:1188-1201`).

### 2.4 KV layout, states and block allocation

- **DFlash2 also changes the layout of the target.** The block size rises from 2 112 to 2 304 tokens, the QSA ring from 4 to 12 rows (`platforms/interface.py:1105-1137`; in the log: groups 2304, 2304, 2304, 2304, 12, 2304, 2304). Chunk boundaries, hashes and prefix hits shift. The goldens of phase 5 for block manager and scheduler apply to 2 112 and have to be created anew for 2 304.
- **GDN and PLE state:** The kernel stores the state after each of the 8 tokens in its own slot; the next step starts from the slot of the last accepted token. Per group and request, 7 blocks are added (`v1/core/single_type_kv_cache_manager.py:1758-1823`). If the accepted sequence crosses a block boundary, a kernel copies the state afterwards exactly at the boundary (`v1/worker/mamba_utils.py:363`, before that `_scatter_num_accepted_kernel` in `model_states/mamba_hybrid.py:489`).
  Correction to [FINDINGS-PHASE5](FINDINGS-PHASE5.md) §9.6: `_scatter_num_accepted_kernel` is what is needed; `_fill_num_accepted_kernel` runs only with pipeline parallelism.
- **QSA and draft KV:** no rollback. The next step overwrites the positions.
- **Draft KV:** FP16, its own group with a sliding window in the shared block pool. A prefix hit also needs a cached draft block.
- **Threshold for long prefills:** 2 560 tokens with more than one request (`launcher.sh:5212-5218`).

### 2.5 CUDA graphs

- **Sizes** (computed from the capture sizes in `config/vllm.py:2338-2753`; confirmed in the logs for one request):

| Requests | FULL, target and draft (tokens) | PIECEWISE (tokens) |
|---|---|---|
| 1 | 8 | 1, 2, 4, 8, 16 |
| 2 | 8, 16 | 1, 2, 4, then in steps of 8 up to 32 |
| 3 | 8, 16, 24 | 1, 2, 4, then in steps of 8 up to 48 |
| 4 | 8, 16, 24, 32 | 1, 2, 4, then in steps of 8 up to 64 |

- **Which step uses which graph** (`v1/worker/gpu/cudagraph_utils.py:581-642`):

| Step | `fast` | `normal` | `aggressive` |
|---|---|---|---|
| Decode, every request with 8 tokens | FULL | PIECEWISE | FULL |
| Decode, uneven | eager | PIECEWISE, padded | PIECEWISE, padded |
| short prefill or mixed, up to 16 tokens per request slot | eager | PIECEWISE, padded | PIECEWISE, padded |
| everything longer | eager | eager | eager |

- **Full graphs:** warm-up run, then capture; one shared memory pool for target and draft. The replay gets no arguments, everything is in buffers with fixed addresses. **Outside** the graph are token embedding, metadata, N-gram rows and state copies beforehand, logits and sampler afterwards.
- **Draft graph:** It also contains the context step for the first 8 rows per request. Context rows beyond that (after a prefill) are computed eagerly by the reference beforehand (`v1/worker/gpu/spec_decode/dflash/speculator.py:187-234`). The same matrix therefore runs in different pieces than in `safe`.
- **PIECEWISE** (`compilation/breakable_cudagraph.py`): The interruptions are at GDN, QSA and the PLE convolution, measured 42 parts per graph (FINDINGS-PHASE6 §2).
- **Collectives in the graph:** The custom all-reduce reads and writes the graph buffers directly; for this the ranks exchange CUDA IPC handles after the capture (`distributed/device_communicators/custom_all_reduce.py:470-498, 553-575`). For memory that cannot be shared this way, the reference copies into the pre-registered buffer instead (`register_graph_buffers=False`).
- **Memory:** Before sizing the KV cache, the reference estimates the demand with a trial capture. In `fast` it was 0.12 GiB estimated and 0.09 GiB occupied, target and draft together (server log `r2`). With the draft, the KV cache drops to 6.66 GiB per card.

### 2.6 Special paths of `fast`

`QWEN4_SM75_TUNING=1` sets further environment variables (`tools/docker_runtime.sh:152-172`). The following take effect on two cards (places with `nvidia/` under `models/qwen4_exp/`):

| Path | When | Place |
|---|---|---|
| **Short QSA prefill** via two Triton kernels and two `torch.mm` | one request, more than 32 tokens, context up to 4 096 | `models/qwen4_exp/nvidia/qsa.py:323-346`, `qsa_sm75_prefill.py` |
| **WMMA attention** as the fork's CUDA kernel | other prefills | `nvidia/ops/qsa.py:799-818` |
| **Indexer with cuBLAS**, query rows distributed over the ranks | context from 16 384 | `nvidia/ops/qsa_indexer.py:738-790` |
| **HC sequence parallelism:** each rank computes half of the positions | more than 128 tokens | `nvidia/model.py:380-507, 692-694` |
| **All-reduce over PCIe IPC** (FlashInfer) | exactly the shapes of the full graphs | `distributed/device_communicators/flashinfer_pcie_ipc_all_reduce.py` |

- The PCIe IPC method requires a tuning at startup, whose result the reference stores in a file.
- The GDN setting with 16 state columns takes effect only with 4 heads per rank, that is, with TP4 (`third_party/flash_linear_attention/ops/fused_sigmoid_gating.py:225-245`).
- The indexer budget of 32 MB applies on two cards in every mode. The port already has it.

## 3. What the port lacks

- **Spec decode is hard-disabled everywhere:** `NUM_SPECULATIVE_TOKENS = 0` (`vllm-runner/src/kv_cache.rs:68`), `DECODE_QUERY_LEN = 1` (`runner.rs:79`), `MAX_DECODE_QUERY_LEN = 1` (`qsa.rs:77`); GDN and PLE know only one token per decode request. The scheduler can already accept several tokens per output; placeholders for drafts are missing. (Since building block 4 it plans with drafts, FINDINGS-PHASE6 §10. Since building block 5, GDN, PLE and QSA compute with eight tokens per request, FINDINGS-PHASE6 §11.)
- **To be built:** draft model and speculator (present since building block 6, FINDINGS-PHASE6 §12), rejection sampler (present since building block 7, FINDINGS-PHASE6 §13), draft KV with sliding window (layout and block manager present since building block 3, FINDINGS-PHASE6 §9), copying the states afterwards (present since building block 5, FINDINGS-PHASE6 §11), the output fields and counters for spec decode (present since building block 8, FINDINGS-PHASE6 §14).
- **Graphs:** There is no binding in `vllm-sys` (present since building block 2, FINDINGS-PHASE6 §8). Today the forward cannot tolerate a capture:
  - It reads the N-gram rows from the host in the middle (`vllm-model/src/ngram.rs:270-288`).
  - Inputs and metadata are created at new addresses in every step (`Tensor::from_slice`, `runner.rs:1060-1081`).
  - When memory runs short, the shim empties the allocator cache and tries again (`shim.cpp:271-279`); that is not possible during a capture. (Since building block 2 the error comes back there instead.)
- **Waiting costs cores:** Both rank processes occupy one core each permanently. At 440 tokens/s that would be about 4.5 ms of CPU per token (own calculation). The target is half of the reference, that is, 3.52 ms.
- **Kernel recipes:** Only 1×1M has recipes for the four modes with DFlash2 (297 specializations). The other five routes have only `parity`, and there are no Humming tables for any of the four modes. On two cards, 21 combinations of route and mode are allowed (five FP8-KV routes with four modes each, NVFP4 KV with `fast`); 17 of them need a new recording. (State of the plan. Since building block 1, all 21 combinations have recipes, kernels and tables, FINDINGS-PHASE6 §5.)

## 4. Parity reference

- **The reference is the same route in the same mode with DFlash2** (deviation A2). Only spec decode against spec decode can be compared bitwise: with 8 instead of 1 row, GEMM shapes and kernels change.
- **Up to 2 048 tokens of context:** equal tokens and bitwise equal logprobs under greedy, plus equal accepted drafts per step. With one request at a time, the reference repeats itself in all four modes (FINDINGS-PHASE6 §3.1), INT4 excepted.
- **Above that:** replay with the block selection of the reference and spread according to A6. This works in all four modes: the probe records the selection in CUDA graphs too (FINDINGS-PHASE6 §2).
- **Sampled:** exact only with a seed, as decided in phase 3. With a seed, the reference also gives different tokens than without a draft.
- **Several requests at once:** With DFlash2, even short ones spread there as soon as a long request runs alongside. With replayed block selection the reference is bitwise equal (FINDINGS-PHASE6 §3.4). I therefore compare such runs as a whole with replay, exactly and at every length. In addition there is a run with short requests only, exact and without intervention (decision on question 9).
- **Block count:** fixed on both sides, as in phase 5; values in FINDINGS-PHASE6 §6. The startup check is switched off on both sides in these runs (decision on question 8).

Depth per route and mode (decision on question 3):

| Route | `safe` | `fast` | `normal` | `aggressive` |
|---|---|---|---|---|
| 1×1M | full | full | full | full |
| 2×524K, 3×300K | short | full | short | short |
| 4×262K | full | full | full | full |
| INT4 1×420K | short | full | short | short |
| NVFP4-KV 1×208K | not allowed | full | not allowed | not allowed |

- *Full* is the set from phase 5: 50 prompts, sampling with seed, the single requests over HTTP, several requests at once where the profile allows it, and the image chats.
- *Short* is the prompts up to 2 048 tokens and, where possible, one run with several requests at once.

## 5. What works on ki-rig

- Everything for two cards. Both GPUs must be free; llama-swap stays off for this.
- Recordings, goldens and parity runs need no 260 W window. The benchmarks in building block 18 need it and start only after approval.
- Real TP4 is not possible. It stays with goldens and the simulation from phase 4 (decision on question 4).

## 6. Building blocks

**Part A – DFlash2 without graphs (`safe`)**

1. **Inventory:** Verify the line references of this plan. Does the reference with DFlash2 repeat itself, per mode? Hooks for drafts, accepted tokens and block selection, also in the graph. Recordings of the 17 missing combinations, and from them recipes, AOT kernels and Humming tables; for 1×1M only the tables. Fixed block count for the parity runs. **Done on 2026-12-24**, [FINDINGS-PHASE6.md](FINDINGS-PHASE6.md); the two decisions resulting from it are in section 9.
2. **Probe on the graphs:** Binding of `CUDAGraph` in `vllm-sys` with pool and own stream. A small test on two ranks captures Triton kernels, cuBLAS and custom all-reduce and replays them, with and without expandable segments. This comes early because it decides what part B looks like (risk 2). **Done on 2026-12-24**, [FINDINGS-PHASE6.md](FINDINGS-PHASE6.md) §8: the graphs' pool in plain segments, inputs of the all-reduce read directly as in the reference.
3. **KV layout and block manager:** blocks of 2 304, ring of 12, 7 additional blocks per state group, draft group with sliding window and prefix caching. Goldens: the reference's manager on the CPU, as in phase 5. **Done on 2026-12-24**, [FINDINGS-PHASE6.md](FINDINGS-PHASE6.md) §9.
4. **Scheduler:** placeholders for drafts, rollback, padding to 8, preemption with output in flight, threshold 2 560. Goldens: step sequences of the reference's scheduler with prescribed acceptances. **Done on 2026-12-24**, [FINDINGS-PHASE6.md](FINDINGS-PHASE6.md) §10.
5. **Target model with 8 tokens per request:** GDN, PLE, QSA and indexer; state slots and copying afterwards across block boundaries, with a targeted test for it; output of the five intermediate states. **Done on 2026-12-24**, [FINDINGS-PHASE6.md](FINDINGS-PHASE6.md) §11.
6. **Draft model:** weights, SM75 variant, attention with sliding window, context K/V, candidates and path choice. Goldens per module. **Done on 2026-12-25**, [FINDINGS-PHASE6.md](FINDINGS-PHASE6.md) §12.
7. **Rejection sampler:** all sampling parameters that the port knows today, per row with draft prefix; logprobs for several tokens per step. **Done on 2026-12-25**, [FINDINGS-PHASE6.md](FINDINGS-PHASE6.md) §13.
8. **Runner, engine and frontend:** counter on the GPU, drafts without a detour through the host, several tokens per step up to the detokenizer, HTTP 400 for `min_p` and `logit_bias`, counters in `/metrics` and `metrics.speculative_decoding` in the response. In addition, the startup check with several requests (decision on question 8). **Done on 2026-12-25**, [FINDINGS-PHASE6.md](FINDINGS-PHASE6.md) §14.
9. **Parity in `safe`** according to §4. **Done on 2026-12-25**, [FINDINGS-PHASE6.md](FINDINGS-PHASE6.md) §15.

**Part B – `fast`**

10. **Step with fixed addresses:** inputs and metadata into fixed buffers, N-gram rows and embedding before the forward. Built without graphs and checked bitwise against part A. **Done on 2026-12-26**, [FINDINGS-PHASE6.md](FINDINGS-PHASE6.md) §16.
11. **Full graphs** for target and draft: warm-up, capture per request count, selection per step, split of the context step as in §2.5, graph memory in the block count. **Done on 2026-12-26**, [FINDINGS-PHASE6.md](FINDINGS-PHASE6.md) §17.
12. **Prefill paths:** short prefill for FP8 and NVFP4 KV, WMMA attention, cuBLAS indexer with split over the ranks, HC sequence parallelism. Goldens per path. **Done on 2026-12-26**, [FINDINGS-PHASE6.md](FINDINGS-PHASE6.md) §18.
13. **All-reduce over PCIe IPC** including tuning at startup. **Done on 2026-12-26**, [FINDINGS-PHASE6.md](FINDINGS-PHASE6.md) §19.
14. **Waiting without continuous load:** blocking events instead of spinning; latency and CPU per token before and after. **Done on 2026-12-26**, [FINDINGS-PHASE6.md](FINDINGS-PHASE6.md) §20.
15. **Parity in `fast`** on all six routes according to §4. **Done on 2026-12-26**, [FINDINGS-PHASE6.md](FINDINGS-PHASE6.md) §21.

**Part C – `normal` and `aggressive`**

16. **Interrupted graphs:** segments with break points at GDN, QSA and the PLE convolution, padding to the capture size. **Done on 2026-12-26**, [FINDINGS-PHASE6.md](FINDINGS-PHASE6.md) §22.
17. **Parity in `normal` and `aggressive`** according to §4. **Done on 2026-12-26**, [FINDINGS-PHASE6.md](FINDINGS-PHASE6.md) §23.

**Part D – completion for two cards**

18. **Benchmark and host targets** at 260 W, only after approval. In addition the quantities not measured so far: cold start, load time of libtorch, throughput with several requests at once. **Done on 2026-12-27**, [FINDINGS-PHASE6.md](FINDINGS-PHASE6.md) §24. One target is missed, the first token after an image outside `fast` (§24.4); the user accepted the measured value on 2026-12-27.
19. **Documentation, status and acceptance** per profile and mode. **Done on 2026-12-27**, [FINDINGS-PHASE6.md](FINDINGS-PHASE6.md) §25.

**Part E – TP4 with DCP2** (after acceptance for two cards, only at the user's request; decision on question 4)

20. Draft on four ranks, decode split of the indexer over the DCP pair, the DCP branches of the prefill paths, the GDN setting from §2.6, memory partitioning of the profiles. Evidence as in phase 4: goldens and a simulated run.

## 7. Acceptance

- `cargo clippy -- -D warnings`, `cargo fmt --check` and `cargo test` are green. No `todo!`, `unimplemented!` or stub.
- **Block manager and scheduler:** step sequences equal to the goldens of the reference, with acceptances, rejections, preemption and prefix hits.
- **Parity per mode** according to §4: up to 2 048 tokens equal tokens, bitwise equal logprobs and equal acceptances per step; above that replay and spread according to A6. With several requests at once the decision on question 9 applies, for INT4 at every length the spread of the reference (decision on question 6).
- **Graph against eager in the port:** bitwise equal for equal shapes.
- **HTTP:** responses equal except for IDs, timestamps and measured values; `profile_request.py` passes unchanged.
- **Host targets** from [PHASE-PLAN.md](PHASE-PLAN.md), throughput according to the decision on question 5. Whatever is not reached, I document with measurements and ask.
- **Combinations without a recipe** are rejected by the server at startup with a clear message, as are starts with a KV cache that is too small (decision on question 8).

## 8. Risks

1. **The reference may not repeat itself with DFlash2.** One deviating acceptance shifts all following steps. Measured in building block 1: with one request at a time this does not happen, with several it does (§4).
2. **Expandable segments against graph buffers.** The server has switched them on since phase 5 to close the memory margin. Such buffers presumably cannot be shared directly between the cards. Ways out: switch the segments off only for the graph pool, or copy into the registered buffer as the reference does in such cases. Building block 2 measures both. If every way out costs noticeable throughput or KV blocks, I stop and ask. **Resolved in building block 2:** A graph pool in plain segments costs no measurable time and in the probe less than one KV block; copying costs about 0.15 ms per step.
3. **Silent errors in the states.** A wrong slot after a partial acceptance corrupts GDN or PLE without anything aborting. It rarely hits block boundaries, hence the targeted test in building block 5.
4. **Upper bound against real count:** Scheduler and GPU count differently until the result is back. Preemption in this window is the hardest case.
5. **Frozen decisions:** Every branch in the host code that depends on data is fixed after the capture. Late module loads during the capture can hang, as in phase 2. This did not happen in the probe of building block 2 (FINDINGS-PHASE6 §8.4).
6. **Ties in the top-16** depend on the order, twice in succession.
7. **Throughput targets:** With the same kernels, at most 1.09 times is possible in decode and 1.1 times in prefill. The port has to avoid almost every loss on the host to reach "≥ reference".
8. **Scope of the recordings:** If a kernel variant is missing, for example with mixed steps with four requests, this shows up only in the run. The server then reports it instead of computing wrongly.

## 9. Approval questions and decisions

On 2026-12-23 the user decided all seven questions as proposed:

- **On 1:** Part A, then B, C and D. DFlash2 first becomes bitwise equal in `safe`.
- **On 2:** The reference is the same route in the same mode with DFlash2. Exact up to 2 048 tokens, A6 above that. If the reference does not repeat itself in a mode, I stop after building block 1 and present the measurements.
- **On 3:** Depth according to the table in §4, with all 17 recordings.
- **On 4:** TP4 with DCP2 is part E after acceptance for two cards. The user decides then whether it is built.
- **On 5:** Port and reference are measured alternately on the same day, at least three runs each. The throughput target is reached if the median of the port is at most 1 % below that of the reference, per route in `fast`.
- **On 6:** For INT4, `GPU_UTIL` 0.95 in the parity runs and the spread of the reference as the criterion at every length are confirmed. This removes the reservation from phase 3 and 5.
- **On 7:** Branch `rust-port/phase6-spec-decode`, from `1b3e5a207e`, the completion of phase 5 (`1cbbbc9f99`) plus this plan draft. Every building block starts on explicit request. Since 2026-12-26 the building blocks continue on request without this query; the benchmark (building block 18) and part E still need their own approval.

On 2026-12-24, after building block 1, two decisions were added, both as proposed. Proposals and alternatives are in [FINDINGS-PHASE6.md](FINDINGS-PHASE6.md) §7.

- **On 8, startup check:** With more than one request, the port checks, like the launcher of the reference, whether the KV cache holds all requests at full length. It calculates with its own block count and refuses to start if that is not enough. The parity runs according to the table in §4 stay complete. They run with a fixed block count and the check switched off.
- **On 9, parity with several requests at once:** The whole run is compared exactly with replayed block selection: schedules, drafts, acceptances, tokens and logprobs, at every length. In addition there is a run with short requests only, exact and without intervention. For one request at a time, the decision on question 2 remains.

Questions 1 to 7 verbatim:

1. **Order.** Proposal: A, B, C, D as above, that is, first DFlash2 bitwise equal in `safe`, then `fast`, then the two remaining modes. Alternative: graphs first, without draft. That would bring more speed earlier, but in a setting that no profile ships.
2. **Parity criterion.** Proposal: as in §4, that is, reference in the same mode with DFlash2, exact up to 2 048 tokens, A6 above that. If the reference does not repeat itself in a mode, I stop after building block 1 and present the measurements.
3. **Depth per route and mode.** Proposal: the table in §4 with all 17 recordings. Alternative: `normal` and `aggressive` only on 1×1M; on the other routes the server would reject them.
4. **TP4 with DCP2.** Proposal: as part E after acceptance for two cards. Phase 6 can then be completed for two cards, and you decide afterwards whether part E is still worthwhile without target hardware. Alternative: build it right away; that extends part A and B without any way to check it on ki-rig.
5. **Yardstick for the throughput targets.** The fixed numbers date from 19.12. (prefill 6 545). The same reference reached 6 144 in the comparison for phase 5. Proposal: measure port and reference alternately on the same day, at least three runs each; the target counts as reached if the median of the port is at most 1 % below that of the reference. This applies per route in `fast`. Alternative: the fixed numbers.
6. **INT4, open since phase 3.** Proposal: confirm both points. The parity runs use `GPU_UTIL` 0.95 instead of 0.9685 because the reference with the profile value on 2 × 2080 Ti without draft aborted out of memory. And because it does not repeat itself there even below 2 048 tokens, for INT4 it is enough at every length that the port lies within its spread.
7. **Branch.** Proposal: `rust-port/phase6-spec-decode`, from the commit of this draft. Every building block starts, as before, on explicit request.
