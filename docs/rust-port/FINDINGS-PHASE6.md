# Findings phase 6 – DFlash2, CUDA graphs, launch modes

Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
based on upstream vLLM. License: Apache-2.0.

As of: 2026-12-27. Building block 1 (inventory) is in §1 to §7, building block 2 (probe on the graphs) in §8, building block 3 (KV layout and block manager) in §9, building block 4 (scheduler) in §10, building block 5 (target model with eight tokens per request) in §11, building block 6 (draft model) in §12, building block 7 (rejection sampler) in §13, building block 8 (runner, engine and frontend) in §14, building block 9 (parity in `safe`) in §15, building block 10 (step with fixed addresses) in §16, building block 11 (full graphs) in §17, building block 12 (prefill paths of `fast`) in §18, building block 13 (all-reduce over PCIe IPC) in §19, building block 14 (waiting without continuous load) in §20, building block 15 (parity in `fast`) in §21, building block 16 (interrupted graphs) in §22, building block 17 (parity in `normal` and `aggressive`) in §23, building block 18 (benchmark and host targets) in §24, building block 19 (documentation, status and acceptance) in §25. Plan and decisions are in [PLAN-PHASE6.md](PLAN-PHASE6.md).

## 1. Line references of the plan (building block 1)

I opened all 34 references of the plan (40 line ranges) against the sources: the Python sources of vLLM from the image `vllm-2080ti:0.3.5-post8-vllm0.34.0` as well as `launcher.sh` and `tools/docker_runtime.sh` at the tag `v0.3.5-post8`. All are correct.

## 2. Probes in the reference

Two modules under `rust/parity/probes/` record speculative decoding ([README](../../rust/parity/probes/README.md)):

- **`rp_spec.py`** writes one line per step with sampling: input, checked drafts, accepted tokens, new drafts and the number of CUDA graphs replayed.
- **`rp_topk.py`** now records the block selection of the QSA indexer in CUDA graphs too. A replayed graph executes no Python; the probe therefore captures copies of the selection into the graph and reads them after every replay.

**This answers the open question from PLAN-PHASE6 §4:** Replay with the block selection of the reference also works for decode in `fast`. The fallback rule (only spread there) is not needed.

`tape_check.py` checks both recordings against each other. A query at position p sees p // 4 or p // 4 + 1 compressed blocks; a copy from a wrong step therefore shows up. Checked on one complete run per mode on 1×1M, both ranks:

| Mode | Steps with drafts | of those in the graph | other steps | wrong steps |
|---|---|---|---|---|
| `safe` | 9 217 | 0 | 439 | 0 |
| `fast` | 9 285 | 9 285 (one full graph) | 439 eager | 0 |
| `normal` | 9 239 | 9 239 (42 parts per step) | 21 in parts, 418 eager | 0 |
| `aggressive` | 9 206 | 9 206 (one full graph) | 21 in parts, 418 eager | 0 |

- The same with four requests at once (4×262K, §3.4): 1 328 to 1 375 steps per mode, 0 wrong on both ranks.
- Cross-check: The test reports a tape shifted by one step as wrong.
- The probes do not change the result: runs with and without probes are bitwise equal up to 2 048 tokens (§3).
- The plan names about 41 break points per interrupted graph (inferred). Measured are 42 parts, which fits.

## 3. Does the reference repeat itself?

### 3.1 One request at a time, 1×1M

Three server starts with DFlash2 (n = 7) per mode: one without probes, one with `rp_schedule` and `rp_spec`, one additionally with `rp_topk`. Each is compared with the first, and in the third run also the second pass with the first in the same server. Tools: `run_repeat.sh` and `repeat_report.py`.

| up to 2 048 tokens | `safe` | `fast` | `normal` | `aggressive` |
|---|---|---|---|---|
| Prompts, tokens and logprobs bitwise equal | 32/32 | 32/32 | 32/32 | 32/32 |
| Sampling with seed, bitwise equal | 25/25 | 25/25 | 25/25 | 25/25 |
| Responses over HTTP equal | 56/56 | 56/56 | 56/56 | 56/56 |
| Requests with equal drafts and acceptances in every step | 102/102 | 102/102 | 102/102 | 102/102 |
| Steps with drafts therein | 5 647 | 5 685 | 5 659 | 5 654 |
| accepted drafts | 10 735 of 39 529 | 10 771 of 39 795 | 10 719 of 39 613 | 10 722 of 39 578 |

- **The reference repeats itself in all four modes, also across server starts.** Risk 1 of the plan does not occur with one request at a time, the criterion from §4 of the plan applies unchanged.
- **Above 2 048 tokens it spreads as without drafts** (A6): In `fast`, none of the 18 long prompts is bitwise equal between two server starts, 3 have the same tokens.
- The acceptance rate is that of this prompt set and not a performance value.

### 3.2 The modes among each other

The same requests in the other modes against `safe`, up to 2 048 tokens:

| against `safe` | `normal` | `aggressive` | `fast` |
|---|---|---|---|
| Prompts bitwise equal | 31/32 | 31/32 | 1/32 |
| Sampling with seed bitwise equal | 25/25 | 21/25 | 1/25 |

- **The target model computes bitwise equal to `safe` in `normal` and `aggressive`**, whether eager, in parts or as a full graph.
- **The one exception is a prompt with 13 tokens.** Prefills up to 16 tokens run as an interrupted graph in both modes and are padded for this to the next capture size (1, 2, 4, 8, 16), here to 16. The logprobs deviate from the first position on. A prompt with 1 token hits a capture size exactly and is bitwise equal.
- **The full draft graph proposes partly different drafts than the eagerly computed draft.** It computes the context step in different pieces (PLAN-PHASE6 §2.5). Under greedy this does not change the output. With sampling it changes it, because acceptance and replacement token depend on the draft: four of the 25 runs in `aggressive`.
- `fast` takes different compute paths in prefill (PLAN-PHASE6 §2.6) and therefore almost always deviates.

**Consequence for the port:** Parity in `normal` and `aggressive` (building block 17) relies on `safe` for the target model. Padding, break points and the full draft graph need their own check there.

### 3.3 NVFP4 KV and INT4 in `fast`

Two server starts each with the same probes, otherwise as in §3.1:

| up to 2 048 tokens | NVFP4-KV 1×208K | INT4 1×420K |
|---|---|---|
| Prompts bitwise equal | 32/32 | 0/32 |
| Sampling with seed bitwise equal | 25/25 | 0/25 |
| Responses over HTTP equal | 56/56 | 33/56, one more only chunked differently |
| Requests with equal drafts and acceptances in every step | 102/102 | 7/102 |

- **NVFP4 KV repeats itself** like the FP8-KV route.
- **INT4 does not repeat itself at any length with DFlash2 either.** This is the finding from phase 3 ([FINDINGS-PHASE3](FINDINGS-PHASE3.md), building block 10): The experts of the INT4 route are not deterministic. The criterion there is the spread of the reference at every length (PLAN-PHASE6 §9, question 6). The comparison of acceptances per step is therefore dropped for INT4.

### 3.4 Four requests at once, 4×262K

Load set `main` from phase 5 (84 requests, of which 43 up to 2 048 tokens with seed or greedy, 39 above, 2 without seed), fixed 400 blocks, DFlash2. The second run lets every request enter at the same place as the first (`run_engine.sh … repeat`). How the route starts for this is in §4.

**Without intervention the reference repeats itself in no mode:**

| bitwise equal requests | `safe` | `fast` | `normal` | `aggressive` |
|---|---|---|---|---|
| up to 2 048 tokens | 3/43 | 3/43 | 2/43 | 3/43 |
| above | 0/39 | 0/39 | 0/39 | 0/39 |

Without drafts it was 43/43 up to 2 048 tokens in phase 5. The sequence is the same in all four modes:

1. A request above the indexer budget selects different blocks (A6) and gets different drafts or accepts different ones.
2. It thereby advances by a different number of tokens. From step 30 to 44 on, the schedules differ.
3. The short requests next to it run from then on in batches composed differently. This changes their computation, first from step 50 to 84 on.

**With the block selection of the first run, the second is bitwise equal.** `RUSTPORT_TOPK=replay` gives the reference back the selection it made in the first run, also in the CUDA graphs:

| with replayed selection | `safe` | `fast` | `normal` | `aggressive` |
|---|---|---|---|---|
| Schedules, event by event | equal | equal | equal | equal |
| Steps with equal drafts and acceptances | 1 375/1 375 | 1 328/1 328 | 1 354/1 354 | 1 343/1 343 |
| up to 2 048 tokens bitwise equal | 43/43 | 43/43 | 43/43 | 43/43 |
| above bitwise equal | 39/39 | 39/39 | 39/39 | 39/39 |
| without seed bitwise equal | 2/2 | 2/2 | 2/2 | 2/2 |

**Only short requests repeat themselves on their own.** The load set `short` contains the 43 requests from `main` up to 2 048 tokens with seed or greedy, again four at once, two server starts, without replayed selection:

| Load set `short`, without intervention | `safe` | `fast` | `normal` | `aggressive` |
|---|---|---|---|---|
| Schedules, event by event | equal | equal | equal | equal |
| Steps with equal drafts and acceptances | 938/938 | 896/896 | 896/896 | 913/913 |
| bitwise equal requests | 43/43 | 43/43 | 43/43 | 43/43 |

**Consequence for the parity criterion:** The block selection above 2 048 tokens (A6) is the only source of the spread. The port can be compared exactly if it gets the recorded selection of the reference, as already in phase 5. With several requests at once, however, the replay then has to apply to the whole run, also for the comparison of the short requests.

## 4. Several requests: the reference does not accept every route

With more than one request, the launcher checks after startup whether the KV cache holds all requests at full length (`launcher.sh:178-206`). If it is not enough, it terminates the server with "configured concurrency cannot be admitted by the allocated GPU KV cache". Without drafts all routes passed in phase 5. **With DFlash2, ten of the twelve combinations fail on 2×2080 Ti:**

| Route | blocks needed | `safe` | `fast` | `normal` | `aggressive` |
|---|---|---|---|---|---|
| 1×1M | 499 | 538 | 538 | 527 | 520 |
| 2×524K | 542 | **539** | **537** | **508** | **500** |
| 3×300K | 522 | 539 | 536 | **505** | **496** |
| 4×262K | 628 | **538** | **520** | **499** | **492** |
| INT4 1×420K | 226 | 676 | 676 | 664 | 658 |

Bold: too few, the launcher refuses. With one request (1×1M, INT4) it does not check; the space is enough. NVFP4 KV has fixed 9 blocks (1.03 GiB) in the profile for its one request. Measured with `GPU_UTIL` 0.95 from the profile in the recordings from §5 and the runs from §3.1. A second start of 4×262K in `fast` reached 519.

**Why more space is needed than without drafts:**

- A request with L tokens occupies ceil(L / 2 304) + 43 blocks: 36 for the four state groups (2 + 7 slots for drafts each), one for the QSA ring and 6 for the draft's window. The formula matches every token count in the server logs, for example 536 / 174 × 300 000 = 924 137.
- The fixed share counts per request. Four requests pay it four times.
- At the same time only 6.1 to 6.7 instead of 7.6 GiB per card remain for the KV cache. The rest goes to the draft and to the estimate for the graphs.

**The graphs cost mainly what the reference overestimates:**

| 4×262K | `fast` | `normal` | `aggressive` |
|---|---|---|---|
| estimated | 0.35 GiB | 0.48 GiB | 0.57 GiB |
| occupied | 0.13 GiB | 0.05 GiB | 0.13 GiB |

**Consequence for the port.** The port measures its block count itself. In phase 5 it needed 0.66 GiB less than the reference outside the KV cache, which would be about 53 blocks here. If it reserves space for prompt logprobs as it does today, the lead is used up (FINDINGS-PHASE5 §11.3). What remains with DFlash2 is not measured. Extrapolated:

- 4×262K does not fit even then: 628 blocks are 7.76 GiB, the largest cache of the reference has 6.66 GiB.
- 2×524K and the two rejected modes of 3×300K are in the range of the lead: 3 to 42 blocks are missing.

The port checks such starts like the launcher, with its own block count (decision 1 in §7).

**For the measurements of this building block**, the check is switched off in the parity copy (`RUSTPORT_ALLOW_TIGHT_KV=1`). The engine itself accepts the smaller cache; if a request does not fit, it waits or is preempted.

## 5. Recordings, recipes and kernels

One recording with DFlash2 per allowed combination of route and mode (`kernels-aot/capture/capture.sh`), 21 in total: 17 new combinations with all phases and four times 1×1M with a shorter set, because only the Humming tables were missing there. From old and new recordings together, one recipe per route was created that contains all modes:

| Route | Recordings | Specializations before → now | of those only `fast` | Full build, variants |
|---|---|---|---|---|
| 1×1M | c17, c22, c27, c32 | 297 → 304 | 92 | 8 445 |
| 2×524K | c15, c20, c25, c30 | 136 → 323 | 104 | 8 499 |
| 3×300K | c14, c19, c24, c29 | 136 → 339 | 98 | 8 549 |
| 4×262K | c13, c18, c23, c28 | 131 → 309 | 94 | 8 488 |
| INT4 1×420K | c16, c21, c26, c31 | 123 → 305 | 92 | 8 446 |
| NVFP4-KV 1×208K | c12 (only `fast`) | 114 → 315 | 201 ¹ | 12 544 |

¹ NVFP4 KV has no other DFlash2 mode; here all variants count that `parity` does not have.

Building block 5 added 12 variants each on 2×524K, 3×300K and 4×262K (now 8 511, 8 561 and 8 500) and 15 on NVFP4-KV (12 559), see §11.3. Building block 7 extended all six recipes, see §13.3.

- **All recorded variants are rebuilt byte-identical to the reference**, Triton and Humming.
- **Every built variant is found:** The test `triton_cache` selects, on every route, every reachable variant with its own arguments.
- **The enumeration works:** On 1×1M seven variants were added, all of which `enumerate.py` had already supplemented. The full build stayed the same.
- **No old build loses anything:** All variants from phase 1 to 5 are contained byte-identical in the new ones.
- **Errors in the recordings** occur only where the reference itself refuses: `min_p` and `logit_bias` with HTTP 400.
- **The same 84 kernels** cover all FP8-KV routes. NVFP4 KV needs only 81, two of which no other route has.
- **Rules:** The five other routes now have the same four rules in `rules.json` as 1×1M. For NVFP4 KV a fifth is added (`_unpack_rows`), since building block 5 a sixth only for parity.
- **Humming:** Kernels and dispatch tables are the same in all modes.

**`normal` and `aggressive` need hardly any variants of their own.** On the routes with several requests it is at most three compared with `safe`, if one subtracts the special case of the block count in the next paragraph. Two of them are triggered by the full graph (PLE convolution with dense state indices). With one request (1×1M, INT4) it is 16 to 21, mainly for other row counts of the QSA kernels.

**The block count takes part in the selection.** Triton specializes the QSA kernels on whether the KV block count is divisible by 16. On 3×300K, `aggressive` happened to have 496 blocks and therefore 21 variants that no other run has. 2×524K, 4×262K and INT4 have only the variants for non-divisible numbers. The port therefore has been rounding a measured number down since phase 5. The same applies to the fixed number of the parity runs (§6).

**The port runs with the new builds as before.** On 2026-12-24 on ki-rig: 194 GPU tests (`vllm-sys`, `vllm-model`, `vllm-runner`) and 169 tests without GPU passed, none skipped, `clippy -D warnings` and `fmt --check` clean. That is the same scope as at the completion of phase 5. Building block 1 did not change Rust code.

## 6. Fixed block count for the parity runs

As in phase 5, port and reference get the same block count via `--kv-cache-memory-bytes`. Otherwise prefix hits and preemptions turn out differently. With DFlash2 a block has 2 304 tokens and on the FP8-KV routes 13 271 040 bytes per rank.

| Route | needed for one request at full length | smallest measured number of the four modes | fixed |
|---|---|---|---|
| 1×1M | 499 | 520 | **510** |
| 2×524K | 271 | 500 | **399** |
| 3×300K | 174 | 496 | **399** |
| 4×262K | 157 | 492 | **399** |
| INT4 1×420K | 226 | 658 | **399** |
| NVFP4-KV 1×208K | – (own block size) | 9 | **9**, from the profile |

- **One number for all modes:** It is below the smallest measured one, otherwise every mode would have to get its own.
- **Not a multiple of 16**, because of the kernel variants (§5).
- **Space for prompt logprobs:** 4×262K ran through the whole load set with 400 blocks in all four modes, with full prompt logprobs. 1×1M leaves only 10 blocks of margin.
- **Checked with 399:** 3×300K and 2×524K in `fast` with the same load set, 84 of 84 requests answered each, no preemption (1 721 and 2 546 steps).
- `run_engine.sh` now takes 399 as default with DFlash2. The scripts for HTTP and images still calculate with blocks of 2 112 tokens; building block 9 changes that.

The port reaches 559 blocks in `fast` alongside its graphs on 1×1M, that is, far above 510 (building block 11, §17.4).

## 7. Decisions of the user

**On 2026-12-24 the user adopted both proposals.** In the plan they are recorded as decisions on questions 8 and 9 ([PLAN-PHASE6.md](PLAN-PHASE6.md) §9).

1. **Routes whose start the reference's launcher refuses with DFlash2** (§4: 4×262K and 2×524K in all modes, 3×300K in `normal` and `aggressive`).
   - *Proposal:* The port checks like the launcher, with its own block count, and refuses what does not fit. It thereby takes over the state of the reference, and a route additionally starts only where the port really has enough blocks. The parity runs stay as approved, with a fixed block count and the check switched off. They check the paths for two to four requests.
   - *Alternative:* The refused combinations are dropped in phase 6. Several requests with DFlash2 are then checked only by 3×300K in `fast` and `safe`. This saves parity runs but leaves steps with four requests unchecked.
2. **Parity criterion with several requests at once** (§3.4). The approved criterion requires exact equality up to 2 048 tokens. Next to long requests, the reference itself does not meet it.
   - *Proposal:* The whole run is compared with replayed block selection, and exactly: schedules, drafts, acceptances, tokens and logprobs, at every length. In addition there is a run with short requests only, also exact and without intervention. This is stricter than the spread according to A6.
   - *Alternative:* With several requests only the spread of the reference applies. That is simpler but hides errors in the scheduler.

For one request at a time, the approved criterion applies unchanged (§3.1).

## 8. Probe on the CUDA graphs (building block 2)

**Result:** The port can capture and replay CUDA graphs, also with all-reduce over two ranks. The replay is bitwise equal to the same computation without a graph. Expandable segments stay switched on; only the memory pool of the graphs goes into plain segments. This costs no measurable time and in the probe at most 8 MiB per rank, that is, less than one KV block. Risk 2 of the plan is thus resolved, and no decision is needed.

### 8.1 Binding

- **`vllm_sys::GraphPool`** captures like `torch.cuda.graph`: wait for the device, empty allocator caches, capture on an own stream. `Graph::replay` replays. If the capture fails, the error comes back, and the process remains usable.
- **`TpCommunicator::graph_capture`** corresponds to `CustomAllreduce.capture()`: afterwards the ranks exchange the CUDA IPC handles of the buffers. This is also needed if the graph copies the inputs. Without the exchange, the kernel accesses invalid addresses; the reference also exchanges in every case.
- **`cuda::without_expandable_segments`** switches the segments off temporarily, like the reference's `non_expandable_allocations()`.

### 8.2 Bitwise equality

`crates/vllm-sys/tests/cuda_graph.rs` computes a scaled-down decode step: per layer a cuBLAS product in FP16, the all-reduce and a Triton kernel, at the end an all-gather over NCCL. Two graphs of different size share a pool and run alternately with steps without a graph.

| Segments in the process | Pool of the graphs | Inputs of the all-reduce | Result |
|---|---|---|---|
| plain | plain | read directly | bitwise equal |
| plain | plain | copied | bitwise equal |
| expandable | expandable | copied | bitwise equal |
| expandable | **plain** | **read directly** | bitwise equal |
| expandable | expandable | read directly | not possible; the port reports it at capture |

The last case confirms the presumption of the plan: CUDA IPC cannot share expandable segments.

### 8.3 Cost of the two ways out

Measured on 2026-12-24 on 2 × RTX 2080 Ti (260 W) with `crates/vllm-sys/examples/graph_probe.rs`: 80 layers, that is, as many all-reduces as a decode step with 40 layers, 300 rounds per process, the paths alternating. **This is a substitute model.** The times compare the paths and say nothing about tokens per second.

Time per step, median in ms:

| Requests (rows) | Segments in the process | without graph | graph, read directly | graph, copied |
|---|---|---:|---:|---:|
| 1 (8) | plain | 3.034 | 2.899 | 3.048 |
| 1 (8) | expandable | 3.023 | 2.901 | 3.052 |
| 4 (32) | plain | 4.041 | 4.052 | 4.212 |
| 4 (32) | expandable | 4.036 | 4.053 | 4.215 |

The 10th and 90th percentile are at most 0.004 ms from the median for the graphs.

Memory of the pool per rank, all graph sizes of a route together:

| Requests | Additional intermediate tensors | expandable pool (copied) | plain pool (read directly) |
|---|---|---:|---:|
| 1 | none | 2 MiB | 4 MiB |
| 1 | artificial, 1.5 to 25 MiB | 42 MiB | 50 MiB |
| 4 | none | 4 MiB | 6 MiB |
| 4 | artificial, 6 to 102 MiB | 124 MiB | 128 MiB |

- **Copying costs 0.15 to 0.16 ms per step**, just under 2 µs per all-reduce. A step of the reference in `fast` takes about 19 ms in the throughput benchmark (own calculation: 259 graph launches for 1 024 tokens, that is, two graphs and just under 8 tokens per step, at 412.7 tokens/s). That would be about 0.8 %, almost the whole gap of 1 % that the throughput target allows.
- **The plain pool costs 2 to 8 MiB more** than an expandable one. A KV block has 12.7 MiB.
- **How large the pool of the real model becomes is not measured.** Building block 11 shows this; it includes the graph memory in the block count.

**Fixed for part B:** pool in plain segments, inputs read directly. The reference also captures this way on this route. The copying path stays built in and checked.

### 8.4 What stood out

1. **libtorch frees, with every graph, the cuBLAS workspace memory of its stream**, also after a failed capture. Other graphs of the same stream keep computing with it. That would give wrong values without an error message. The pool therefore frees its graphs only all together.
2. **NCCL waits forever, when closing a communicator, for graphs that use it.** The measurement program hung on this when exiting. The pool now holds the communicators until its graphs are gone; the order during cleanup therefore does not matter.
3. **Warm-up belongs on the capture stream.** Otherwise the cuBLAS workspace memory (8.1 MiB) ends up in the pool, which in the probe grows from 2 to 22 MiB.
4. **Late module loads do not disturb the capture** (risk 5): One rank loads a kernel between two captured all-reduces, and the replay is bitwise equal. During the capture nothing runs on the GPU that the driver would have to wait for. This does not hold for steps without a graph; there it remains with loading in advance.
5. **Memory for the first launch of a kernel** is only fetched by the driver at the end of the capture. If it is not enough, the capture fails with a clear message. The shim no longer empties the allocator cache during a capture; that is not possible there.

### 8.5 Checks

On 2026-12-24 on ki-rig: 197 GPU tests (`vllm-sys`, `vllm-model`, `vllm-runner`) and 169 tests without GPU passed, none skipped, `clippy -D warnings` and `fmt --check` clean. Three tests are new. The model itself does not use the graphs yet; that follows in part B.

## 9. KV layout and block manager (building block 3)

**Result:** The port sets up the KV cache with DFlash2 on all routes for two cards exactly like the reference. Its block manager makes every decision the same way under the same loads. The port cannot compute with it yet: the runner refuses a layout with a draft until draft model and step are there (building blocks 5 to 8).

### 9.1 Layout

| | without drafts | with DFlash2 |
|---|---:|---:|
| Tokens per block | 2 112 | 2 304 |
| Rows in the ring of the indexer | 4 | 12 |
| Rows in the conv state, GDN / PLE | 3 / 9 | 10 / 16 |
| Blocks per request and state group, with prefix caching | 2 | 9 |
| without prefix caching | 1 | 8 |
| Draft group (5 layers, window 2 048 tokens) | – | at most 6 blocks, NVFP4-KV 4 |

A request of full length needs ⌈length / 2 304⌉ + 43 blocks in the shared pool: 157 on 4×262K, 174 on 3×300K, 271 on 2×524K, 499 on 1×1M and 226 on INT4 1×420K. NVFP4-KV has its own pool per group.

`crates/vllm-runner/tests/kv_draft.rs` compares with the plan of the reference: groups, page sizes, block counts, the offset of all 66 layer caches and the settings that the scheduler gets from it.

### 9.2 Block manager

- **Sliding window:** The draft group frees blocks as soon as the window has left them. A prefix hit there needs only the last block before the hit position. When a request is admitted, at most the blocks from the table (window plus tokens in flight) count for this group, not the whole prompt.
- **Additional blocks:** Every state group holds seven further blocks behind its state, one per draft. When the state moves one block further, it takes the first of them, and a new one is added at the back.

### 9.3 Goldens

Run `p6-kv-manager` of 2026-12-24: scheduler and manager of the reference on the CPU, with seven drafts per step and prescribed acceptances. The port repeats every call and compares result, free blocks, order of the free blocks and state of every group.

| | Phase 5, without drafts | Phase 6, with DFlash2 |
|---|---:|---:|
| Routes / loads | 5 / 40 | 10 / 239 |
| Calls of the manager | 16 768 | 185 524 |
| Comparisons of the whole state | 2 135 | 24 006 |
| Prefix hits | 63 | 679 |
| refused allocations | 5 | 3 005 |
| Preemptions | 2 | 84 |

**Everything equal.** Two of the ten routes are 1×1M with 9 216 and 23 040 tokens per step. That is not a profile of the reference but serves only for checking (§9.4).

### 9.4 What stood out

1. **On the routes with prefix caching the port counted too few blocks per request**, already in phase 5 too: one instead of two per state group, four in total. Only the check at startup was affected, whether a request of full length fits into the pool. It now counts like the reference.
2. **The first goldens missed three of ten deliberately built-in errors.** For this, loads exactly at the window edge and the two routes with larger steps were added. The cross-check with 13 errors now finds all of them, eleven of them in the goldens. Two show up only in a unit test: they concern a prefix hit of the draft group behind which blocks have already been evicted. This occurred in no load.
3. **Additional blocks never move on the routes.** That happens only if a step takes two block boundaries at once. With 4 096 tokens per step this does not occur because the pieces of a prompt end at block boundaries. It is built in nevertheless, for larger values of `MAX_NUM_BATCHED_TOKENS`.
4. **Not yet checked against the reference** is which bytes the port deletes when zeroing new draft blocks. This follows the reference according to the code; the comparison comes with the parity runs in building block 9.

### 9.5 Checks

On 2026-12-24 on ki-rig: 199 GPU tests (`vllm-sys`, `vllm-model`, `vllm-runner`) and 173 tests without GPU passed, none skipped, `clippy -D warnings` and `fmt --check` clean. Six tests are new. The goldens from phase 5 pass unchanged.

## 10. Scheduler (building block 4)

**Result:** With DFlash2, on all routes for two cards, the port's scheduler plans step by step the same as the reference. It is checked with prescribed acceptances on the CPU. The port cannot yet generate and check drafts: the engine refuses a schedule with drafts, and the routes keep running without (building blocks 5 to 8).

### 10.1 What the scheduler does now

- **Placeholders:** A running request gets eight rows per step, one for the last token and seven for the drafts. The planning is as if all were accepted.
- **Rollback:** When the output comes back, the scheduler subtracts the rejected drafts again. The next step is then already planned; its numbers are upper bounds that the worker corrects.
- **Padding to 8:** A waiting request with only one open token also gets eight rows if it joins running requests or has a prefix hit. This is omitted as long as a running request is still in prefill, and if the rows no longer fit into the context length. If the budget of the step is not enough, it waits.
- **Preemption with output in flight:** The request starts over and loses its drafts. The client still gets the tokens of the step that is still on the way, and a stop in it ends the request.
- **Threshold:** `dflash_long_prefill_token_threshold` (since Phase 8 `Route::long_prefill_token_threshold` in `vllm-runner/src/route.rs`) returns the value of the launcher: 2 560 from two requests, 512 from TP4, no threshold with one request. The server sets it itself only in building block 8; until then there is only `--long-prefill-token-threshold`.
- **Counters:** steps with drafts, checked and accepted drafts, also per position, in total and per request. `/metrics` and the response show them from building block 8 on.

### 10.2 Goldens

Runs `p6-scheduler` and `p6-scheduler-images` of 2026-12-24. The reference's scheduler runs on the CPU with two steps in flight; a simulated worker accepts a prescribed number of drafts per step. The port plans every step itself. Compared are schedule, outputs, state of every request, free blocks and all counters.

| | Phase 5, without drafts | with DFlash2 | images with DFlash2 |
|---|---:|---:|---:|
| Routes / loads | 7 / 235 | 10 / 2 331 | 5 / 177 |
| Steps | 32 628 | 145 444 | 16 827 |
| compared events | 67 646 | 311 247 | 36 246 |
| Preemptions | 141 | 1 991 | 12 |
| Stop in the output of a preempted step | 0 | 51 | 0 |
| requests padded to eight rows | – | 389 | 0 |
| Steps with shortened drafts (end of context) | – | 324 | 0 |

**Everything equal.** In the text loads the steps checked 1 010 251 drafts together, of which 413 563 were accepted. Two of the ten routes, 4×16 136 and 4×16 137 tokens, are not profiles of the reference: between these two lengths lies the limit from which a request is no longer padded.

### 10.3 What stood out

1. **With DFlash2, images come up one token earlier.** The draft model reads the token behind the step. If an image begins there, the reference computes it already in this step. If there is no room for it, the step runs unchanged, and the draft reads the ordinary token embedding at this position (important for building block 6).
2. **The reference leaves out the draft model when nobody needs the drafts:** for prefill pieces before the end and before the last token because of `max_tokens`. The schedule says this with `skip_drafts`; building block 8 has to evaluate it.
3. **Freeing of images:** The reference goes through the images of a request in the order of a Python set. From nine images in one request on, it can differ from the order in the prompt, and on that depends which embedding a full cache evicts first. FINDINGS-PHASE5 §19.6 listed this as a deviation without visible consequence; here it became visible. The port now reproduces the order (`py_set.rs`, checked with 200 000 steps against the Python 3.12 of the image).
4. **Not defined** is the order when several requests fail on a contradictory image in the same step: the reference rolls it anew per process. The test compares these messages without order.

### 10.4 Built-in errors

32 deliberately built-in errors, each on its own in a copy of the scheduler: 30 are noticed, all in the comparisons with the reference or in the test on the number of running requests. Two remain without effect because the situation does not exist:

- **Rolling back shortened tokens of an outdated output:** After the preemption, the counters of the request are already at zero.
- **Keeping the padding after a shortening at the block boundary:** Only a single token at the start or behind a hit is padded, and hits end at block boundaries. Eight rows from there reach no boundary.

In the first pass three more survived. One error was built such that it could change nothing and has been replaced by a sharper one. For a second one the responsible test did not run along. The third showed a superfluous condition in the port; it has been removed, and an error at the same place is now noticed.

### 10.5 Checks

On 2026-12-24 on ki-rig: 200 GPU tests (`vllm-sys`, `vllm-model`, `vllm-runner`) and 181 tests without GPU passed, none skipped, `clippy -D warnings` and `fmt --check` clean. Nine tests are new. After the GPU run, one loop in `py_set.rs` still changed (notation only, a hint from `clippy`); after that all tests without GPU and the GPU test with images ran once more.

The goldens from phase 5 still pass. Without drafts, the changed generator writes the same loads and events for 4×262K as back then (74 files; only counters and configuration fields are new).

## 11. Target model with eight tokens per request (building block 5)

**Result:** The target model checks seven drafts per request and step bit-exactly like the reference in `safe`, also across block boundaries. The drafts and the accepted tokens come from recordings of the reference. The port can generate them only with draft model and sampler (building blocks 6 and 7); until building block 8 the engine still refuses a schedule with drafts.

### 11.1 What is new

- **States per token:** GDN and PLE store, for every decoding request, the state after each of the up to eight tokens. The next step starts from the state behind the last accepted token. The number of accepted tokens is held per slot on the GPU.
- **Copying afterwards:** If a request ends at or crosses a block with the accepted tokens, the port copies the state exactly at the boundary into the block that ends there. The copy before the step (since phase 5) now also takes the accepted tokens into account.
- **QSA and indexer:** Up to eight tokens count as decode. The length of the request comes from the scheduler and is an upper bound because it plans all drafts as accepted.
- **Order in the step:** requests with drafts first, then the others with eight tokens, then by length.
- **Five intermediate states:** The text model also outputs the inputs of layers 20, 24, 28, 32 and 36 for the draft model.
- **`Runner::verify_given`** computes a step with prescribed drafts and accepted tokens. The tests use it; in operation nobody calls it.

### 11.2 Goldens

Five recordings of 2026-12-24, all in `safe` with DFlash2: four on 4×262K with 399 blocks, one on NVFP4-KV 1×208K with the copy of the reference that allows `safe` there. Compared per step and rank:

- the logits of all eight rows, the output of the text model and the five intermediate states; in `spec-short` and `spec-alone` every module output;
- slot, computed and accepted tokens and state column of every request;
- the GDN and PLE states from which the next step starts, and those at a block boundary, as SHA-256.

| Scenario | Requests | Steps | accepted drafts | States per rank | What it covers |
|---|---:|---:|---:|---:|---|
| `spec-short` | 5 | 14 | 72 of 210 | 1 054 | short prompts, one of one token |
| `spec-medium` | 4 | 12 | 47 of 154 | 806 | drafts next to prefills of 1 500 tokens |
| `spec-blocks` | 8 | 23 | 93 of 378 | 2 170 | every request passes a block end, each from a different distance |
| `spec-prefix` | 4 | 24 | 31 of 196 | 1 209 | prefill pieces, last piece of one token |
| `spec-hit` | 3 | 18 | 38 of 91 | 651 | start from a state from the prefix cache |
| `spec-slots` | 4 | 50 | 181 of 448 | 2 108 | requests padded to eight rows in a used slot |
| `spec-mixed` | 4 | 21 | 136 of 287 | 1 581 | prompts of one and eight tokens next to a prefill of 9 000 tokens |
| `spec-alone` | 2 | 9 | 46 of 49 | 279 | NVFP4-KV, short |
| `spec-alone-long` | 1 | 11 | 24 of 63 | 341 | NVFP4-KV, 2 290 tokens |

**Everything equal.** The port gets the recorded block selection of the reference for this because it does not repeat itself from 2 048 tokens on (§3). Only in `spec-medium` does it select itself.

**The targeted test on the block boundary** checks the copies alone, without model and without reference. For every number of accepted tokens from 1 to 8 and every position of the boundary in it, it compares the whole KV buffer with a copy that the host performs by the rule of the reference. These are 43 cases in which the accepted tokens reach the boundary, and 3 in which they do not. In addition there is the copy before the step for every number of accepted tokens.

### 11.3 What stood out

1. **The reference reads positions behind the prompt from an old buffer.** If the scheduler pads a request with one open token to eight rows, seven rows lie behind the prompt. The reference reads their positions from the buffer of the slot, and nobody clears it: the positions of an earlier, longer prompt are there, zeros on a fresh slot. The port first simply counted on and deviated in `spec-short` from step 2. It now reproduces the buffer (`SlotPositions` in `rope.rs`); `spec-slots` checks a used slot.
2. **With a prompt of one token, the seven placeholders go into the state.** If such a request joins running ones, the reference computes it as a prefill of eight tokens, and GDN and PLE keep the state after the last placeholder. Together with point 1, the answer therefore depends on whether the request starts alone and who had the slot before. This is the behavior of the reference; the port takes it over and repairs nothing.
3. **A state at a block boundary in the middle of the output does not enter the prefix cache.** The reference does copy it, but with the setting of the routes the block manager remembers only states at the end of a prompt. In `spec-prefix` the continuation of an answer therefore starts from the beginning; in `spec-hit` only the third request hits, at token 4 608 from the prompt of the second.
4. **On the routes for several requests a kernel was missing.** If a prompt of one token arrives while a request is in prefill, the scheduler does not pad it. If in the same step someone else still checks drafts, the reference computes it with its own variant of the PLE convolution. No recording had this situation, so the variant was missing in the recipes. The reference compiles it on demand, the port would have stopped with an error. A new rule adds it on 2×524K, 3×300K and 4×262K (12 more variants each, all previous ones byte-identical); `spec-mixed` checks it on 4×262K. Without DFlash2 the case does not occur. This does not rule out that further rare situations need an unbuilt kernel.
5. **NVFP4 KV needed 15 further kernel variants.** The launcher allows the route only in `fast`, and they do not occur there. In `safe` the QSA splits a step of 25 rows or more differently. The variants serve only parity; the other 12 544 are unchanged.

### 11.4 Built-in errors

30 deliberately built-in errors, each on its own in a copy of the port: 27 are noticed. Three remain without effect because they change no result on the routes in `safe`:

- **Length of the request from the port's own state instead of from the scheduler's schedule:** The two are at most seven tokens apart. In `safe` only the width of a buffer and the split of long prefills over the ranks depend on it, not the result. In `fast` the length also chooses between short and long prefill; there the value has to come from the scheduler (building block 12).
- **Prefill setting of the QSA already from two tokens:** It changes something only if rows times KV heads exceed 2 048. If every request has at most eight tokens, there are at most 32 rows.
- **PLE computes a prompt of one token as prefill instead of as decode:** The result is bitwise equal. The recording for it (`spec-mixed`) did, however, uncover the missing kernel (§11.3, point 4).

In the first pass three more survived because the responsible test did not run along. With it they are noticed.

### 11.5 Checks

On 2026-12-24 on ki-rig: 208 GPU tests (`vllm-sys`, `vllm-model`, `vllm-runner`) and 181 tests without GPU passed, none skipped. After that `spec-mixed` with a further GPU test and the extended kernel sets were added. With that, the seven tests in `drafts.rs`, the test `triton_cache` per route, `clippy -D warnings` and `fmt --check` ran once more, all clean. Nine tests are new.

Still open:

- The recordings cover 4×262K and NVFP4-KV. The other routes follow with the parity runs in building block 9, as do images next to drafts.
- A self-measured KV pool with draft model is refused until the profiling run contains the draft model (building block 8). Fixed block counts work.

## 12. Draft model (building block 6)

**Result:** The draft model computes every recorded step bit-exactly like the reference in `safe`, with the kernel sets of all six routes for two cards. So far it runs only in tests, without the target model: what the target model leaves behind per step comes from recordings. The two are connected in building block 8, after building block 7 delivers the sampler that accepts or discards drafts.

### 12.1 What is new

Everything is in `vllm-model/src/dflash/`:

- **Weights:** The port loads the draft checkpoint `Qwen4-35B-A3B-Dflash2` (BF16, five layers) as FP16 and splits attention and MLP over the ranks. Embedding and output head are those of the target model. It refuses a checkpoint with its own, as well as every setting for which the reference would take another path.
- **SM75 variant:** The layers compute in FP16 on scaled-down values, the residual stream stays in FP32. The MLP gives every row its own scale, which the two ranks align before summing.
- **Context:** After every step, the five intermediate states of the target model become K/V of all five layers and land in the draft part of the KV cache. The kernel does not write discarded drafts. In a step without need for drafts it stays at that (`DraftModel::store_context`).
- **Proposal:** One pass over eight tokens per request, the last accepted one and seven masks, with a window of 2 048 tokens. The output head delivers 16 candidates per mask, a scoring head every pair of adjacent candidates, and the path choice takes the best successor at every step (`DraftModel::propose`).
- **No detour through the host:** How many drafts held and which token came last is read by the first kernel on the GPU. The host knows only the schedule.

### 12.2 Goldens

Three recordings of 2026-12-25, all in `safe` with DFlash2. The recording stores every module output of the draft model, plus the inputs and the steps between the modules. The test feeds the draft model with what the target model left behind and lets it compute all steps in order on its own KV cache. A wrongly written K or V therefore shows up in a later step.

| Scenario | Route | Steps | accepted drafts | What it covers |
|---|---|---:|---:|---|
| `draft-short` | 4×262K | 14 | 72 of 210 | one to four requests, every number of discarded drafts from 0 to 7 |
| `draft-window` | 4×262K | 21 | 130 of 245 | prompt with 9 000 tokens in pieces, context beyond window and block, returned blocks |
| `draft-alone` | 1×1M | 11 | 44 of 56 | one request at a time, one step without drafts |
| `draft-alone` | NVFP4-KV | 11 | 46 of 49 | own pool per KV group, two steps without drafts |

**Everything equal:** 6 774 outputs per rank, bit for bit. The same recordings also run with the kernels and the KV layout of 2×524K, 3×300K and INT4, also bitwise equal.

In addition there are two tests on one GPU:

- **Weights:** 81 tensors and bounds per rank against the reference, as SHA-256. Among them are also the values that it derives once from the weights.
- **Inputs:** 400 invented steps against a reimplementation of the kernel on the host. They hit what a recording rarely has: texts at the length limit (117 steps), context without a block (53 requests) and tokens of the proposal without a block (215).

### 12.3 What stood out

1. **No kernel was missing.** The sets from building block 1 contain, for all six routes, what the draft model needs in the recordings.
2. **Next to other requests an unfinished prompt also gets proposals.** If a request is still working on its prompt while another is decoding, the reference proposes for both. The next token of the prompt then serves as the last token. The port does it the same way.
3. **The attention has only one shape.** The reference divides the context of a head into 16 pieces as long as there are at most eight tokens per request and 128 blocks of request rows. With four requests there are 16 blocks. Above that it would take another shape of the kernel, which is built for no route; the port refuses that with a message.

### 12.4 Built-in errors

22 deliberately built-in errors, each on its own in a copy of the port: all are noticed.

- 14 by module outputs that deviate from the reference, or by a module that did not run;
- 6 already by there being no kernel for the wrong call. Five times the value is fixed in the compiled kernel, for example the window of 2 048 tokens; once it is the stride of a tensor, by which Triton distinguishes variants. Whether the outputs also deviated, these six probes do not show;
- 2 by the location of the K/V in the buffer. With the wrong pool, the draft model would remain consistent in itself and would only overwrite states of the target model, which does not run in this test. The test therefore also compares the addresses.

The unchanged sources pass when built and started the same way. The first control failed because its binary came from another directory and the checksum of the FlashInfer library did not match. Control and probes then ran once more.

### 12.5 Checks

On 2026-12-25 on ki-rig: 219 GPU tests (`vllm-sys`, `vllm-model`, `vllm-runner`) and 181 tests without GPU passed, none skipped, `clippy -D warnings` and `fmt --check` clean. Ten tests are new. After the GPU run, only the line endings changed in four files; after that the eight GPU tests of the draft model, all tests without GPU, `clippy` and `fmt` ran once more.

Still open:

- There are own recordings of the draft model for 4×262K, 1×1M and NVFP4-KV. The other routes follow with the parity runs in building block 9.
- Images next to drafts are not checked, they also follow in building block 9.
- The port still does not allow a self-measured KV pool with draft model (building block 8).
- This building block says nothing about throughput. It is measured in §24.

## 13. Rejection sampler (building block 7)

**Result:** The port checks drafts bit-exactly like the reference: processed logits, accepted tokens, counters and logprobs, with the kernel sets of all six routes for two cards. So far it does this only in tests. Runner and engine call the sampler from building block 8 on.

Along the way an error stood out that already affected the server from phase 5: a request with `top_logprobs: 15` terminated the engine (§13.3).

### 13.1 What is new

- **`Sampler::verify`** (`vllm-model/src/sampler/rejection.rs`) takes the whole batch as soon as one request has drafts, also prompt rows and requests without drafts. A request has one row for the token before the drafts and one per draft.
- **Sampling parameters per row:** Every row passes through the same stages as in the ordinary sampler. Penalties, banned words, `min_tokens` and the thinking budget count the drafts before it as output. For this the sampler now distinguishes between the slot of a request and that of a row.
- **Accept and discard:** Greedy, a draft holds if it is the argmax of its row. Sampled, the noise from seed and position decides. After the first discarded draft, the sampler draws from the row without this token; if all hold, one more is added.
- **Logprobs** exist for every row, from the raw logits. `Logprobs::rows_of` names the rows of a request.
- **Refused** are more than 1 081 rows in one step; the reference splits them up. On the routes there are at most 32.

### 13.2 Goldens

`rust/parity/rejection_golden.py` drives the sampler of the reference itself through 230 cases with 437 steps. Two recordings of 2026-12-25 are byte-identical. Covered are:

- every sampling parameter of the port together with drafts, among them a `min_tokens` limit, a banned word and a thinking budget that fall in the middle of the drafts;
- every number of accepted drafts from 0 to 7, greedy and sampled, plus placeholders at the end of a prompt and prompt pieces;
- one to four requests with different numbers of drafts;
- every width of the logprobs for which there is its own kernel variant.

**Everything equal:** 2 995 tensors and every row of the processed logits (as SHA-256), bit for bit. Every case runs on every route that allows that many requests. What lies behind the tokens of a request in the buffer is not set in the reference and is not compared.

### 13.3 What stood out

1. **A permissible request could terminate the server.** Triton compiles a separate kernel per width of the logprobs and also distinguishes whether the width is divisible by 16. The recipes knew only what a recording hit. Missing were:
   - 16 columns, that is, `top_logprobs: 15`;
   - `logprob_token_ids` with one, two or more than four entries (128 are permissible);
   - `logprob_token_ids` of one request next to `top_logprobs` of another.

   The reference compiles such variants on demand. The port finds no kernel, the step fails, and the engine ends with all open requests. Reproduced on 2026-12-25 on 1×1M: with the kernels from before this building block, `logprobs: 15` gets HTTP 500, after which the server accepts nothing more. With the new ones all 61 answers of `http_answers.py` agree with the reference, among them five new ones with 16 columns and with 1, 5 and 128 `logprob_token_ids`.
2. **The rejection sampler lacked a variant on five routes.** A request with a temperature other than 0 and 1 that explicitly switches off `top_k` and `top_p` needs processed logits but masks nothing. Only the recording of INT4 had the case because its `generation_config` prescribes neither. The new cubin is byte-identical on all five routes with that of INT4.
3. **New rules, new sets.** A rule can now also name the value of an integer that goes with the constants. All six sets are newly built. Per set, six variants that no call reaches are dropped (such as 32 columns with one entry). All others are byte-identical with the old ones, the recorded ones also with the reference:

   | Route | Variants before | now | new |
   |---|---:|---:|---:|
   | 1×1M | 8 445 | 8 458 | 19 |
   | 2×524K | 8 511 | 8 690 | 185 |
   | 3×300K | 8 561 | 8 740 | 185 |
   | 4×262K | 8 500 | 8 679 | 185 |
   | INT4 1×420K | 8 446 | 8 458 | 18 |
   | NVFP4-KV 1×208K | 12 559 | 12 572 | 19 |

4. **The other kernels of the sampler** I have looked through for sizes that a request determines. Only one variant for structured output remains open, which the port does not have.

### 13.4 Built-in errors

25 errors, each built in individually, plus on every card the unchanged sources as a cross-check. **24 are noticed**, the cross-checks pass. Examples:

| Error | Deviations | first in |
|---|---:|---|
| Placeholders count as drafts | 409 | `greedy`, checked drafts |
| Temperature of another slot | 962 | `greedy`, number of tokens |
| Noise by row number instead of position | 377 | `temp-1` (temperature 1), tokens |
| `top_k`/`top_p` of the first request for all rows | 122 | `two`, logits |
| Thinking budget sees no drafts | 7 | `thinking-budget-ends`, number of tokens |
| Banned words see no drafts | 19 | `bad-words`, number of tokens |
| Logit bias at the position of the first token | 28 | `min-tokens`, number of tokens |
| Prompt pieces deliver tokens | 42 | `three`, number of tokens |

**One is not noticed and cannot be:** If the log sums of target model and draft are swapped, nothing changes. The kernel reads them only with draft logits. The reference keeps these only with `draft_sample_method=probabilistic`. On the routes of the port `greedy` applies; only the profiles of `inkling-2-mini`, which are not in scope, set `probabilistic`.

### 13.5 Checks

On 2026-12-25 on ki-rig with the new kernel sets: 221 GPU tests (`vllm-sys`, `vllm-model`, `vllm-runner`) and 182 tests without GPU passed, none skipped, `clippy -D warnings` and `fmt --check` clean. Three tests are new.

**A test from phase 5 failed once**, shortly after the fault probes: `answers_of_a_server` in `vllm-media`, 1 of 568 cases. An image behind 1 024 empty gzip members is supposed to fail because at most 1 024 members are allowed at once. The reference, however, counts per received piece, and so does the port. If the 20 KB arrive in two pieces, the image goes through; the reference shows this too in the case with distributed delivery. The test now accepts both results.

The new test of the limit without network showed a small error in the port: if a gzip member ends exactly at the end of a piece, the reference (aiohttp 3.14.5) starts counting anew in the next piece. The port counted the finished member along and would have refused 1 024 following ones. It is corrected; the test records seven splits measured on the reference for `gzip` and `deflate`.

**Still open:**

- Runner and engine do not yet give the sampler any drafts (building block 8).
- The comparison is with artificial logits, not with those of the model; that follows with parity in building block 9.
- Four ranks are not checked (part E).

## 14. Runner, engine and frontend (building block 8)

**Result:** The server now runs with DFlash2, in the mode `safe`. On 1×1M and on 4×262K, all 61 answers of `http_answers.py` and all 20 compared counters of `/metrics` agree with the reference on each. On 1×1M these were 436 checks with 3 052 drafts, 667 of them accepted; on 4×262K 439 with 3 073 and 662.

This is not yet the parity according to §4 of the plan. These comparisons issue one request at a time and use prompts up to 3 704 tokens; the rest follows in building block 9.

### 14.1 What is new

- **Counters on the GPU:** How many tokens of a request are computed, which token came last and which drafts are checked next is held in buffers of the card (`vllm-model/src/input_batch.rs`). A step reads its inputs from there and advances them at the end with the kernels of the reference. The drafts never go through the host.
- **One step** computes the target model, checks the drafts, updates the counters and lets the draft model propose new ones. The copy of the tokens to the host starts right after the check (`vllm-runner/src/sampled.rs`). If no request of the step can need drafts, the draft model only follows the context.
- **Several tokens per step** go up to the detokenizer. If a request ends in the middle of them, the tokens behind are dropped, along with their logprobs.
- **Server:** `--speculative-config` accepts exactly the settings that the launcher writes for DFlash2 and refuses others. `min_p` above 0.00001 and every `logit_bias` give HTTP 400 with the text of the reference. `/metrics` shows the four draft counters, the response `metrics.speculative_decoding` like the reference: only with one answer per request, in the stream only in the last chunk with `usage`, and not after a stop string.
- **Startup check** (decision on question 8): With more than one request, the server starts only if the KV cache holds all at full length. `--allow-tight-kv` switches this off for the parity runs.
- **Memory profile:** It now also computes the draft model. So far the port required a fixed block count with drafts.

### 14.2 Goldens

- **Recordings:** The runner replays the eight recordings from building blocks 5 and 8, with one to four requests per step, on 4×262K, 1×1M and NVFP4-KV. From the recording it gets only the scheduler's schedule and the block selection of the QSA. Drafts, tokens and counters it manages itself. Together these are 47 requests in 13 scenarios with 2 422 checked drafts, 958 of them accepted.
- **Equal per step, bit for bit:** the checked drafts, the tokens with logprobs, the counters on the card, the GDN and PLE states (SHA-256) and every output of the draft model.
- **Engine:** On 1×1M and NVFP4-KV the port's scheduler plans the steps itself. Every step has the same tokens and drafts as in the recording.
- **Server:** 2 500 recorded requests with drafts, without GPU, plus the page `/metrics`.
- **Startup check:** The capacities and limits agree with the numbers that the reference writes to the log on all routes.

### 14.3 What stood out

1. **4×262K does not start with DFlash2**, neither in the reference nor in the port. For four requests at full length it needs 628 blocks. Measured with `--gpu-memory-utilization 0.95` and per route with the image settings of its profile:

   | Route | needed | Reference in `safe` | Port, server | Port starts |
   |---|---:|---:|---:|---|
   | 1×1M | 499 | 538 | 556 | yes |
   | 2×524K | 542 | 539, refuses | 556 | **yes** |
   | 3×300K | 522 | 539 | 556 | yes |
   | 4×262K | 628 | 538, refuses | 555 | no |

   The port has more blocks because it uses expandable segments ([FINDINGS-PHASE5.md](FINDINGS-PHASE5.md) §23). That is why it starts on 2×524K, where the reference aborts in `safe`. The server has only started there so far; it has not yet answered requests with drafts on this route.
2. **Larger images cost blocks.** Without the image settings of the profile, the server measures only 402 blocks instead of 555 on 4×262K because the memory profile then calculates with much larger images. It then also refuses 2×524K and 3×300K, and 4×262K itself without draft model. Whoever starts the server by hand has to set `--mm-processor-kwargs` and `--limit-mm-per-prompt` like the launcher. They were missing in the example in the [README](../../rust/README.md); with the new check it would no longer have started. It is completed and has started with 681 blocks.
3. **A test was missing for the engine.** The runner's tests get their schedule from the recording. An error between scheduler and runner that omits drafts too often did not show up in them. There are now two tests for this in which the engine plans itself.

### 14.4 Built-in errors

26 errors, each built in individually, plus the unchanged sources as a cross-check. **All are noticed**, the cross-checks pass. 16 are in server, text output and startup check and run without GPU, ten in runner and engine. Examples:

| Error | noticed in |
|---|---|
| `min_p` is accepted with drafts | 39 of 2 500 HTTP answers |
| Acceptance rate per step instead of per draft | 411 HTTP answers |
| After a stop string the draft numbers remain | 711 HTTP answers |
| Startup check does not count the null block | capacity on 1×1M |
| A prompt piece gives the draft model no context | `draft-short`, step 11 |
| Discarded drafts count as computed | counter in the next step |
| State at the block boundary is not saved | `draft-window`, step 9 |
| Drafts are omitted too often | only in the two new engine tests |

### 14.5 Checks

On 2026-12-25 on ki-rig: 231 GPU tests (`vllm-sys`, `vllm-model`, `vllm-runner`) and 186 tests without GPU passed, none skipped, `clippy -D warnings` and `fmt --check` clean.

HTTP comparison via `run_http.sh`, both sides in `safe` with DFlash2 and fixed block count, the port with `--allow-tight-kv`: 1×1M with 510 blocks, 4×262K with 399.

**Still open** (building block 9, unless stated otherwise):

- The parity set according to §4 of the plan, with long prompts and several requests at once over the server.
- 2×524K, 3×300K, INT4 and NVFP4-KV with drafts over HTTP. The engine is checked on NVFP4-KV, the other three routes so far only in the tests of building blocks 6 and 7.
- Images together with drafts.
- Preempting and resuming a request with drafts. The scheduler is checked against the reference for this (§10), the runner not yet.
- Forced output with drafts. INT4 needs it for its spread criterion. The runner can do it, `rustport-engine` does not yet pass drafts.
- Throughput with drafts. Measured in §24.

## 15. Parity in `safe` (building block 9)

**Result:** With DFlash2 in the mode `safe`, the port keeps parity on all six routes for two cards. Up to 2 048 tokens, tokens, logprobs and the accepted drafts of every step are bitwise equal. Above that the same applies if the port replays the block selection of the reference; without replay it lies within its spread. INT4 is, as before, measured against the spread at every length, because the reference does not repeat itself there.

Checked on 2 × 2080 Ti, with fixed block count and the startup check switched off (decision on question 8): 510 blocks on 1×1M, otherwise 399. Only NVFP4-KV sizes its cache itself. `fast`, `normal` and `aggressive` are still missing, as is any speed measurement.

### 15.1 Engine against engine

`run_engine.sh` records in the reference when which request arrived, what the scheduler planned and which drafts every step checked. `rustport-engine` gets only the arrivals and plans, checks and proposes itself. With "with block selection" it additionally replays the selection of the QSA indexer, nothing else.

| Route | Load | Steps | accepted / checked drafts | requests bitwise equal up to 2 048 | above |
|---|---|---:|---:|---:|---:|
| 4×262K | all requests, with block selection | 1 344 | 9 745 / 31 787 | 43/43 | 39/39 |
| 3×300K | all requests, with block selection | 1 723 | 9 697 / 31 745 | 43/43 | 39/39 |
| 2×524K | all requests, with block selection | 2 484 | 9 865 / 31 745 | 43/43 | 39/39 |
| 1×1M | without long prompt logprobs, with block selection | 4 902 | 9 776 / 31 598 | 42/42 | 37/37 |
| 4×262K | short only, without intervention | 893 | 6 921 / 22 449 | 43/43 | – |
| 3×300K | short only, without intervention | 1 118 | 6 939 / 22 092 | 43/43 | – |
| 2×524K | short only, without intervention | 1 671 | 7 051 / 22 302 | 43/43 | – |
| 4×262K | preemption, 235 blocks, with block selection | 485 | 2 025 / 5 754 | 5/5 | 6/6 |

- **Schedule and drafts are equal in every step of all eight runs.** In the four runs with all requests, 99 072 tokens each came from the prefix cache.
- **Preemption:** Four times a request with drafts lost its blocks and continued later, among them one with prompt logprobs.
- **In the runs with all requests and on 1×1M, two sample without a seed.** Their tokens change from process to process, and with other tokens the port would accept other drafts; from then on all steps would shift. They therefore get the tokens of the reference prescribed and do not count in the table. With this the forced output with drafts is also checked (open from §14.5).

### 15.2 Server against server

The same requests over HTTP, one at a time, without intervention:

| Route | Prompts up to 2 048 | above | Sampling with seed | Single requests | Chats with images up to 2 048 | above |
|---|---|---|---|---|---|---|
| 1×1M | 32/32 bitwise equal | 18 within the spread | 25/25 bitwise equal | 61/61 equal | 37/37 bitwise equal | 20 within the spread |
| 4×262K | 32/32 bitwise equal | 18 within the spread | 25/25 bitwise equal | 61/61 equal | 37/37 bitwise equal | 20 within the spread |
| 3×300K | 32/32 bitwise equal | – | 25/25 bitwise equal | 61/61 equal | – | – |
| 2×524K | 32/32 bitwise equal | – | 25/25 bitwise equal | 61/61 equal | – | – |
| NVFP4-KV 1×208K | 32/32 bitwise equal | – | 25/25 bitwise equal | 61/61 equal | – | – |
| INT4 1×420K | 32 within the spread | – | 25 within the spread | see below | – | – |

- **Depth:** 1×1M and 4×262K full, the others short, according to the table in [PLAN-PHASE6.md](PLAN-PHASE6.md) §4. NVFP4-KV is an extra: the launcher allows this profile only in `fast`, here its lock was bypassed.
- **Images:** On both full routes the 27 single requests with images are equal too. On 4×262K, 37 image chats with several at once ran in addition: up to 2 048 tokens 32/32 bitwise equal, five lie above.
- **From the prefix cache:** 17 prompts and 19 image chats, all above 2 048 tokens, run a second time. They too lie within the spread.
- **`/metrics`:** On 3×300K, 2×524K and NVFP4-KV all 20 counters are equal. On 1×1M and 4×262K only the draft counters deviate. They run along over all requests, and above 2 048 tokens other tokens come.

**Spread above 2 048 tokens** (`spread.py`, port against two or three reference runs). If the port were just another run of the reference, it would on average be farthest off as often as "expected":

| Route, step | Port farthest off | expected | p | accepted drafts port | reference |
|---|---:|---:|---:|---:|---:|
| 4×262K, prompts | 11 of 18 | 9.0 | 0.24 | 33.1 % | 32.0 / 31.5 / 32.3 % |
| 4×262K, prompts from the cache | 11 of 17 | 11.3 | 0.67 | 31.2 % | 30.0 / 31.8 % |
| 4×262K, images | 14 of 20 | 13.3 | 0.48 | 22.3 % | 21.5 / 19.9 % |
| 4×262K, images from the cache | 12 of 19 | 12.7 | 0.72 | 23.6 % | 22.4 / 22.0 % |
| 1×1M, prompts | 9 of 18 | 9.0 | 0.59 | 31.6 % | 32.5 / 32.0 / 31.5 % |
| 1×1M, prompts from the cache | 11 of 17 | 11.3 | 0.67 | 32.0 % | 31.1 / 32.3 % |
| 1×1M, images | 15 of 20 | 13.3 | 0.30 | 21.9 % | 22.3 / 22.4 % |
| 1×1M, images from the cache | 11 of 19 | 12.7 | 0.85 | 23.9 % | 21.3 / 22.3 % |
| INT4, prompts | 16 of 32 | 16.0 | 0.57 | 31.9 % | 33.2 / 32.0 / 32.5 % |
| INT4, sampling | 10 of 25 | 12.5 | 0.89 | 22.6 % | 24.0 / 23.1 / 24.2 % |

**The five long image chats at once** I checked more closely because in the first run the port was farthest off in all five (p = 0.13). With three runs of the port and four of the reference, the two sides cannot be told apart: a permutation test over all 35 splits of the seven runs gives p = 0.14 for the largest and p = 0.71 for the mean distance of the logprobs at the first token. With five chats and seven runs, however, it finds only coarse deviations. Exactly, with replayed block selection, several long requests at once have been compared only with text (§15.1).

**INT4, single requests:** The port agrees with the three reference runs in 30 to 35 of 61 answers, the reference runs among each other in 32 to 34. 36 answers are equal to one of the three recordings, for 23 the recordings do not agree with each other either. Two answers in the stream deviate from all three: in `text-stream` a different token came, in `tool-thinking-stream` the same text is distributed differently over the events because other drafts were accepted. A second run of the port splits it the same way. I therefore issued both servers the same request as a whole answer 20 times each: the port takes this path in 14 of 20 cases, the reference in 13 of 20. So it is chance that all three recordings took the other path.

### 15.3 What stood out

1. **On 1×1M the reference with DFlash2 lacks the memory for long prompt logprobs.** With 510 blocks it ends with `torch.OutOfMemoryError` on a prompt of 1 515 tokens: 486 MiB are requested, about 466 MiB free. With 500 blocks, the smallest number for a request at full length, it gets further and aborts on the prompt with 3 623 tokens; 103 MiB are still free there. After that every request gets HTTP 500. As shipped, the profile has 538 blocks in `safe`, that is, even less space. Without DFlash2 this is known from phase 5 ([FINDINGS-PHASE5.md](FINDINGS-PHASE5.md) §12.3). The load `single` leaves out the three requests with prompt logprobs; on the three other FP8-KV routes they are compared and equal.
2. **A prompt of a single token gets seven drafts already at recording.** They are zero because the draft model has not proposed anything yet. The port does the same; only the port's recording did not know the case and aborted. It has been extended.
3. **With drafts, requests are done faster.** `image_groups.py` keeps the slots occupied with short requests until all chats of a group are queued. 160 tokens were no longer enough for the port for this; now it is 480, on both sides.
4. **`tight` does not run with drafts.** This load from phase 5 checks waiting for blocks and is tailored to blocks of 2 112 tokens. `preempt` covers the waiting too.

### 15.4 Tools

- `reference.py`, `sampling.py` and `image_set.py` record per step how many drafts were accepted; `compare.py` and `spread.py` compare that too.
- `rustport-engine` accepts a draft model and writes the drafts in the format of the probe `rp_spec.py`. `engine_compare.py` compares them; if the recording is missing on one side, that counts as a deviation.
- `run_http.sh` has a ninth step (sampling with seed) and `RUSTPORT_DEPTH=short`, `run_engine.sh` the loads `short` and `single` ([README](../../rust/README.md)).

### 15.5 Built-in errors

Ten errors, each built in individually, six in the recording of the drafts (unit tests without GPU) and four in runner and engine comparison on both cards. In addition nine recordings falsified by hand. **All are noticed**, the unchanged sources and recordings pass. The four on the cards:

| Error | noticed in |
|---|---|
| A slot keeps the number of accepted tokens of its last request | 4×262K, all requests: the forward sees other blocks |
| The recording shows the drafts of the first request for all requests | step 0 |
| Drafts at recording are not zero | step 86, the prompt with one token |
| Requests without a seed sample on their own | 4×262K, all requests: the forward sees other blocks |

The first error is not found by the short load: the old number has an effect only if a request starts from the prefix cache, and none starts there.

### 15.6 Checks

On 2026-12-25 on ki-rig: 233 GPU tests (`vllm-sys`, `vllm-model`, `vllm-runner`) and 186 tests without GPU passed, none skipped, `clippy -D warnings` and `fmt --check` clean.

**Still open:**

- Speed with drafts. Measured in §24.
- 2×524K, 3×300K, INT4 and NVFP4-KV with drafts over HTTP are checked only with prompts up to 2 048 tokens, without images. The engine has been compared above that too on 2×524K and 3×300K.
- Preemption with drafts has run only on 4×262K.

## 16. Step with fixed addresses (building block 10)

**Result:** Everything that a step passes to the target model now lies, before the forward, in buffers that live as long as the runner. If all requests of a step verify their seven drafts, the forward reads only from there, and with the same number of requests always at the same addresses. Building block 11 needs this for the full graphs. No graphs run yet. The computation is the same as before: up to 2 048 tokens, tokens, logprobs and drafts in `safe` are still bitwise equal to the reference.

### 16.1 What is new

- **Fixed buffers** (`vllm-model/src/step_buffer.rs`, `vllm-runner/src/step_metadata.rs`) for positions, state slots of GDN and PLE, accepted tokens, the block tables of QSA and draft model, the remaining metadata of the QSA, token embedding and N-gram rows. Before, these tensors were created anew in every step.
- **Writing without waiting** (`Tensor::write`): The values go through pinned memory behind the work that is already in the card's queue. During a graph capture this is an error, because the graph would copy the old values on every replay.
- **Embedding and N-gram rows before the forward** (`TextModel::embed`), in the order of the reference: metadata, state copies at block boundaries, metadata of the attention, embedding with images, N-gram rows. The host waits once for the N-gram numbers because it reads their rows from disk. After that, the forward no longer needs the host.
- **Check in the runner:** With `full_graphs` it compares every step that a graph could execute with the first one with the same number of requests: address, type, shape and stride of every tensor, plus the numbers that the host fills in. If anything differs, it aborts. All routes still have `full_graphs` off; so far only the tests switch it on.

**One kernel variant is different in the modes with full graphs.** There the reference copies the state slots of the PLE convolution into a dense buffer instead of reading every eighth position of a table. Triton compiles `_ple_conv_kernel` and `_ple_conv_writeback_kernel` separately for this. The port does the same with `full_graphs`. The kernels for this are present in the recipes of all six routes (§5). In steps in which even one request verifies no drafts, the table stays.

### 16.2 Goldens

The runner replays the recordings from building blocks 5 and 8, all in the previous setting and three of them additionally with `full_graphs`. Tokens, logprobs, drafts, states and outputs of the draft model are bitwise equal to the reference in `safe` in both settings in every step.

| Recording with `full_graphs` | Steps for graphs with 1 / 2 / 3 / 4 requests |
|---|---|
| `spec-short`, `-medium`, `-blocks`, `-prefix` (4×262K) | 26 / 11 / 5 / 12 |
| `draft-alone` (1×1M) | 8 / – / – / – |
| `spec-alone`, `spec-alone-long` (NVFP4-KV) | 16 / – / – / – |

The test itself counts the number of steps for graphs from the plan and compares it with the runner's. In addition, every run with recordings checks that exactly the PLE variants of the respective mode ran.

### 16.3 Comparison with part A

The same reference runs as in §15, all in `safe` with DFlash2.

**Engine,** short requests only, without intervention: On 4×262K, 3×300K and 2×524K, schedule and drafts are the same in every step and 43 of 43 compared requests each are bitwise equal, with the same numbers as in §15.1.

**Server:**

| Route | Prompts up to 2 048 | above | Sampling with seed | Single requests | Image chats up to 2 048 | above |
|---|---|---|---|---|---|---|
| 1×1M | 32/32 bitwise equal | 18 within the spread | 25/25 bitwise equal | 61/61 same | 37/37 bitwise equal | 20 within the spread |
| 4×262K | 32/32 bitwise equal | 18 within the spread | 25/25 bitwise equal | 61/61 same | 37/37 bitwise equal | 20 within the spread |
| 3×300K | 32/32 bitwise equal | – | 25/25 bitwise equal | 61/61 same | – | – |
| 2×524K | 32/32 bitwise equal | – | 25/25 bitwise equal | 61/61 same | – | – |
| NVFP4-KV 1×208K | 32/32 bitwise equal | – | 25/25 bitwise equal | 61/61 same | – | – |
| INT4 1×420K | 32 within the spread | – | 25 within the spread | see below | – | – |

- On 1×1M and 4×262K the 27 single requests with images are also the same, and on 4×262K in addition 32/32 image chats with several at once; five are above 2 048 tokens and are farthest away in 3 of 5, 2.5 expected.
- Above 2 048 tokens the port is not conspicuously often farthest away in any step. The smallest p-value is 0.15 (4×262K, images: 16 of 20, 13.3 expected).
- **INT4** does not repeat itself in the reference either; its spread applies at every length. For the prompts the port is farthest away in 15 of 32 cases (16 expected, p = 0.70), for sampling with seed in 11 of 25 (p = 0.79). Of the single requests, 36 are the same, 21 already vary between the reference runs, and four differ: `chat-logprobs-15`, `tool`, `tool-thinking-stream` and `tool-two-stream`. In part A there were two. `tool` and `tool-two` therefore ran 30 times each on both sides. The tool call is the same every time, only an introductory sentence before it is sometimes added: for `tool` in 1 of 30 runs of the port and 3 of 30 of the reference, for `tool-two` in 1 of 30 and 0 of 30. With so few cases the sides do not differ detectably. I did not repeat `chat-logprobs-15`.

### 16.4 What was noticed

1. **The port measures two to three KV blocks fewer:** on 1×1M, 2×524K and 3×300K 554 instead of 556 (`--gpu-memory-utilization 0.95`, image settings of the profile). On 4×262K it is 552 instead of 555. The buffers for the embedding (16 MiB) and the N-gram rows (8 MiB) are now permanently allocated; the reference holds the embedding this way too. Which routes start does not change: 499, 542 and 522 blocks are needed, and the port still refuses 4×262K (§14.3).
2. **A write access failed at first.** The operators run in libtorch's inference mode; their outputs may only be overwritten there. The tests on the CPU and one card had only written to newly created tensors. The case is now in the test.

### 16.5 Injected faults

22 faults, each injected on its own, plus the unchanged sources as a cross-check. **All are noticed,** three of them only with sharper tests. The CPU suite looks for twelve, a test on one card for three, the recordings on both cards for seven.

| Not noticed at first | is now noticed by |
|---|---|
| The check for fixed slots skips the strides of a tensor | the extended unit test |
| The embedding lies in its own tensor instead of the fixed buffer | the check in the runner. The allocator happened to return the same address in every step before; the test now occupies the free slots |
| All state groups share one buffer | a new test that checks the slots per group |

### 16.6 Checks

On 2026-12-26 on ki-rig: 246 GPU tests (`vllm-sys`, `vllm-model`, `vllm-runner`) and 186 tests without GPU passed, none skipped, `clippy -D warnings` and `fmt --check` clean.

**Still open** (building block 11 unless stated otherwise):

- The port does not capture any graph of the model yet.
- The draft model gets only its block table from a fixed buffer. Its other inputs, among them the first eight rows of context per request, follow with the splitting of the context step.
- `full_graphs` is checked with recordings from `safe`, on 4×262K, 1×1M and NVFP4-KV. The comparison against the reference in `fast` is in §21.
- Speed. Measured in §24.

## 17. Full graphs (building block 11)

**Result:** Target and draft run in full CUDA graphs, one per number of requests. The replay is bitwise equal to the same computation without a graph, on 4×262K with one to four requests, on 1×1M and on NVFP4-KV. The `fast` mode is not finished with this yet: its prefill paths (building block 12) and the all-reduce over PCIe IPC (building block 13) are missing.

### 17.1 What is new

- **Capture at startup** (`Runner::capture_graphs`, `vllm-runner/src/graphs.rs`): per number of requests one graph for the target and one for the draft, the largest first, all in one pool of plain segments, the inputs of the all-reduce read directly (§8.3). The reference captures with placeholders. The port lets requests with 17 tokens compute for this and captures the step after that, which verifies their drafts. The graph thus sees exactly what every later step brings, and the check from §16.1 compares every later step with it.
- **Selection per step:** If all requests verify their seven drafts, the target runs in the graph, otherwise without. The draft always runs in its graph.
- **Split context step** (`DraftModel::prepare_graph`, `graph_pass`): The draft graph computes the context of the first 8 tokens per request. What a prefill brings beyond that, the port computes beforehand without a graph, like the reference. Rows that a shorter step does not fill write no K/V.
- **Memory in the block count** (`Runner::measure_graphs`): Before sizing the KV cache, the port captures all graphs once, measures their memory and releases them again. The reference captures two and extrapolates.
- **Abort with graphs** (`RankSetup::in_group_with`): If rank 0 fails, it releases the graphs first and then the communicators.

### 17.2 Checks against the recordings

The runner replays the recordings from building blocks 5 and 8 three times: target and draft in the graph, only the draft in the graph, both without a graph. Tokens, logprobs, states and accepted drafts are bitwise equal to the reference in every pass. Proposed drafts and the K/V that the draft writes are the same in all passes.

| Recording | Target in graph | Steps for graphs with 1 / 2 / 3 / 4 requests |
|---|---|---|
| `spec-short`, `spec-medium` (4×262K) | yes | 7 / 7 / – / 6 |
| the same and `spec-blocks`, `spec-prefix` (4×262K) | no, only the draft | 26 / 11 / 5 / 12 |
| `draft-alone` (1×1M) | no, only the draft | 8 / – / – / – |
| `spec-alone` (NVFP4-KV) | yes | 7 / – / – / – |
| `spec-alone`, `spec-alone-long` (NVFP4-KV) | no, only the draft | 16 / – / – / – |

The test also requires that in the steps with a graph no module of the model runs individually.

### 17.3 What was noticed

1. **After a prefill, the draft in `fast` sometimes proposes something different from `safe`.** This comes from the split context step: FP16 products depend on the number of rows. Without a graph, but with the same split, exactly the same drafts come out in the port as in the graph. It is the same in the reference (§3). Recordings from `safe` are therefore not suitable as a template for the drafts of `fast`. The tests give the target the drafts of the recording; building block 12 compares the drafts themselves with recordings from `fast`.
2. **Above 2 048 tokens of context, a target graph cannot be checked bit-exactly against a recording.** There the block selection of the QSA indexer varies (deviation A6), and the port cannot inject a recorded selection into a graph. With its own selection, `spec-alone-long` differs just as much without a graph as with one. For these lengths the spread applies (§21.2).
3. **The probe requests of the capture left their positions in the slots.** A request with only one token of prompt immediately gets seven placeholders as drafts; the reference reads their positions behind the prompt, where zeros stand after startup. In the port the positions of the probe requests stood there, and the seven rows computed differently. The port now clears the slots after the capture.
4. **An abort of rank 0 hung.** The new failure test makes a rank fail between two graphs. Rank 0 reported the error but did not exit: `ncclCommAbort` waits for the graphs that use the communicator, and the port released them only afterwards. With the reverse order the group ends after 18.5 s, including loading the model.
5. **At first the port counted 0.2 GiB too much for the graphs.** The driver keeps this much memory for kernels that the short prefill of the probe requests is the first to start. Every normal request would occupy it just the same. The reference does not count it because its capture computes no prefill. The port now measures the graphs only after this prefill.

### 17.4 Memory and block count

Measured at startup with `GPU_UTIL` 0.95 and the image settings of the profile, without the prefill paths from building block 12. The values of the reference come from §4. The block counts of all modes that are valid today are in §22.4.

| Route | blocks needed | Port in `fast` | Reference in `fast` | reserved for graphs, port / reference |
|---|---|---|---|---|
| 1×1M | 499 | 559 | 538 | 0.04 / 0.12 GiB |
| 2×524K | 542 | 546 | 537 | 0.10 / 0.14 GiB |
| 3×300K | 522 | 558 | 536 | 0.06 / 0.15 GiB |
| 4×262K | 628 | 557 | 520 | 0.07 / 0.35 GiB |

- **2×524K starts in the port in `fast` too,** with four blocks of reserve. The reference refuses to start.
- **The port also refuses 4×262K,** as in `safe`: 71 blocks are missing.
- The port measures all graphs, the reference two and extrapolates. Hence the large gap with four requests.
- After startup, 0.23 to 0.49 GiB per card are still free. Startup with the double capture takes 17 to 19 s.

### 17.5 Injected faults

Twelve faults, each injected on its own, plus the unchanged sources as a cross-check. Ten were noticed immediately: swapped graphs, missing outputs and states, positions left behind, miscounted memory, a target without graphs, an abort in the wrong order. Two not at first:

| Not noticed at first | is now noticed by |
|---|---|
| The probe requests keep their slots | the capture with several requests. With only one request there is also only one slot, where the fault has no consequences |
| The probe requests draw random numbers | a new unit test. Only requests without a seed would be affected, and no parity run compares those |

### 17.6 Checks

On 2026-12-26 on ki-rig: 249 GPU tests (`vllm-sys`, `vllm-model`, `vllm-runner`) and 186 tests without GPU passed, none skipped, `clippy -D warnings` and `fmt --check` clean.

**Still open:**

- The prefill paths of `fast` (building block 12) and the all-reduce over PCIe IPC (building block 13).
- Drafts and block selection against the reference in `fast` (building blocks 12 and 15).
- Speed. Measured in §24.

## 18. Prefill paths of `fast` (building block 12)

**Result:** The port computes prefills in `fast` on the same paths as the reference: short prefill, the fork's WMMA kernel, indexer via cuBLAS and sequence parallelism of the hyper-connections. Recordings of the reference from `fast` are replayed bitwise equal on 4×262K, 1×1M and NVFP4-KV, including the drafts.

### 18.1 What is new

| Path | Condition in the reference | in the port |
|---|---|---|
| Short prefill: dense scores from `torch.mm`, masked to the selected tokens | one prefill alone in the step, more than 32 rows, context up to 4 096 tokens | `vllm-model/src/qsa_prefill.rs`, `short_prefill` |
| The fork's WMMA kernel (`qsa_attn_wmma_launch`) | every other step in which a request brings more than 8 tokens | `launch_paged_wmma` |
| Block scoring of the indexer via cuBLAS, split across the ranks | prefill with a context from 16 384 tokens, not in the graph | `qsa.rs`, `prefill_logits_cublas` |
| Sequence parallelism (`--enable-hc-sp`): each rank holds only its share of the hyper-connection rows | step with more than 128 tokens | `sequence_parallel.rs`, `SharedRows` |

- The launcher switches these paths on only in `fast` (`QWEN4_SM75_TUNING=1`, `--enable-hc-sp`). In `normal` and `aggressive` they do not exist. The port records this per route in `Route::sm75_tuning`.
- This applies to all six routes, also to INT4 and NVFP4-KV (`launcher.sh` of the reference, v0.3.5-post8, lines 5309 to 5333). [INVENTORY.md](INVENTORY.md) did not name these two and has been supplemented.
- The draft model does not use the sequence parallelism in the reference either.
- The WMMA kernel is the library from the reference image, called via FFI. No kernel is newly written.

### 18.2 Checks

- **Individual functions** (`vllm-model/tests/fast_prefill.rs`, golden `p6-fast-prefill`): short prefill and WMMA kernel with 1 to 64 parts in both KV formats, cuBLAS scoring as a whole and in the shares of one rank, the table of byte values. All bitwise equal.
- **Collectives** (`vllm-sys/tests/tp_comm.rs`): reduce-scatter and all-gather of the sequence parallelism against the reference.
- **Whole steps** (`vllm-runner/tests/drafts.rs`, `fast_steps_of_…`): recordings of the reference from `fast` on 4×262K, 1×1M and NVFP4-KV. The port replays them with graphs and compares tokens, logprobs, states, drafts and acceptances. The test also checks for every step which of the three QSA paths ran.

### 18.3 What was noticed

1. **The WMMA kernel was not registered at first.** In the port, the first prefill in `fast` now loads its library, once per process.
2. **The table of NVFP4 byte values must be created on the CPU,** as in the reference. A GPU converts NaN into different bits.
3. **There is no BF16 in reduce-scatter on SM 7.5.** The image's module `_C_custom_ar` has no kernel for it. The route needs only FP16 and FP32; the port does not accept more either.
4. **One process per route for the memory measurement.** So far the memory test measured four routes one after another in the same process. What the kernels of one route occupy on the card stays until the process ends, however, and the second setup of PCIe IPC fails completely (§19.3). Each route now runs in its own processes, as in the server. The valid block counts of all modes are in §22.4; the table in §17.4 is the state before the prefill paths.

### 18.4 Injected faults

Twelve faults, each injected on its own, plus the unchanged sources as a cross-check. Ten were noticed immediately: swapped shares of the ranks, shifted limits of the four paths, a WMMA kernel that was not started, a tile that was too small and negative values left standing with cuBLAS, the byte table converted on the GPU, a draft that skips the context behind the graph. Two not at first:

| Not noticed at first | is now noticed by |
|---|---|
| The short prefill reads invalid pages | the single test. Invalid pages point to the last block of the pool, and in the golden that block contained harmless values; the test now appends a block of NaN |
| Behind a shorter step, the draft's graph keeps the slots of the previous one | a new test with shortened steps. The recordings contain no such step in which it would have consequences |

## 19. All-reduce over PCIe IPC (building block 13)

**Result:** In `fast`, the all-reduce of the FP16 states runs over FlashInfer's PCIe IPC kernel, in the graph and in steps with few rows without a graph. The sums are bitwise equal to those of the reference.

### 19.1 What is new

- **`vllm_sys::pcie_ipc`:** Each rank holds a buffer that the other one has mapped via CUDA IPC. The kernel writes its own values into the other side's buffer, waits for that side's values in its own and adds. The kernel comes unchanged from FlashInfer 0.7.3 in the reference image.
- **Order of the backends** as in the reference: PCIe IPC, then custom all-reduce, then NCCL. PCIe IPC takes only two-dimensional FP16 tensors with the width of the model, up to the number of rows of the largest graph.
- **Tuning at startup:** Grid and block size of the kernel change only the time, not the result. The reference measures them per number of rows of the graphs, the port likewise. The chosen values vary in the reference from run to run; the port therefore measures anew at every startup and creates no file. For the four sizes of 4×262K this takes 0.19 s.
- **Only two ranks.** The variants for four and eight GPUs, including the look at the PCIe topology, are missing; they belong to part E.
- The derived code names FlashInfer (Apache-2.0) in the header.

### 19.2 Checks

- `vllm-sys/tests/pcie_ipc.rs`: sums against the reference computation, with and without a graph, plus the limits (width, type, size) at which the backend refuses.
- The recordings from `fast` (§18.2) run over this backend. The test requires that it is in first place in `fast` and does not occur otherwise.
- Signs of zeros can come out differently from the custom all-reduce. It is the same in the reference.

### 19.3 Limit: once per process

The mapping of the other side's buffer persists until the process ends, because `_C_custom_ar` has no call that closes it. If the same process sets up the path a second time, it fails with "resource already mapped". It is the same in the reference. A server sets it up once at startup; only one test was affected (§18.3).

### 19.4 Injected faults

Three faults, each injected on its own. Without the new path and with tensors that are too large, the tests notice immediately. The third not at first: an all-reduce that does not wait for the previous one went unnoticed because the test used only one stream. It now starts two all-reduces on different streams and checks that the second one waits.

## 20. Waiting without constant load (building block 14)

**Result:** In `fast` the port needs 1.29 ms CPU per token, the reference under the same load 18.11 ms, that is, about one fourteenth. The target from the plan, at most half, is reached for this load. The steps take equally long (median 17.57 against 17.60 ms).

### 20.1 Measurement

`rust/parity/cpu_profile.py` sends a request as a stream to a running server and reads the CPU time of every thread from `/proc` before and after. Measured on 2026-12-26 on ki-rig: 1×1M, NVFP4 with FP8-KV, DFlash2, one request with 512 tokens of output, median of three runs, port and reference directly one after the other. In `fast` the request needs 172 steps on both sides, so about three tokens per step.

| | CPU per token | CPU per step | cores occupied | median per step |
|---|---|---|---|---|
| Reference `fast` | 18.11 ms | 53.6 ms | 3.05 | 17.60 ms |
| Port `fast` | 1.29 ms | 3.8 ms | 0.22 | 17.57 ms |
| Port `fast` before the change from §20.3 | 2.55 ms | 7.6 ms | 0.42 | 17.71 ms |
| Port `safe` | 15.47 ms | 49.2 ms | 1.94 | 25.27 ms |

- **Reference:** Engine and both workers wait actively and occupy one core each. Per token this is all the more expensive the fewer drafts are accepted. The 7.04 ms from [BASELINE.md](BASELINE.md) apply to a load with about eight tokens per step.
- **Port `safe`:** Without graphs, each rank starts all kernels individually and thereby occupies a whole core. Different waiting changes nothing about that.
- This is not a benchmark. Throughput and the targets for the load from BASELINE.md are in §24.

### 20.2 Where the port waits

| Place | Kind |
|---|---|
| Tokens and logprobs of a step (`HostCopy`) | blocking event, since Phase 5 |
| Rank 1 for the plan of rank 0 | blocking read from the socket, since Phase 5 |
| N-gram ids before reading the PLE rows | **new:** copy into pinned memory and blocking event (`Runtime::launched`) instead of libtorch's waiting copy |

### 20.3 Found: The step waited for the previous draft

Time marks in the step showed that in `fast` the host stood for 2.4 ms before the inputs of the next step, as long as the draft computes on the GPU. The port copied the values of the sampling parameters in a blocking way (`SlotValues::upload`), and libtorch waits actively while doing so. The reference writes them into mapped memory without waiting.

- **Consequence:** Only after the draft did the host prepare the next step. The GPU stood idle for 0.45 ms until the N-gram ids came.
- **Fixed:** What a step brings along from the host now goes through `Tensor::from_slice_async` and `Tensor::write`, that is, through pinned memory and without waiting. The gap shrinks to 0.11 ms, the CPU time per step halves.
- **Test:** `vllm-runner/tests/drafts.rs` keeps the GPU busy for about 40 ms before every step and requires that the host starts the embedding beforehand nevertheless. With the old copy it fails in the second step.

## 21. Parity in `fast` (building block 15)

**Result:** In `fast` with DFlash2, that is, the way the launcher ships the profiles, the port holds parity on all six routes for two cards. Up to 2 048 tokens, tokens, logprobs and the accepted drafts of every step are bitwise equal. Above that, the same applies if the port replays the reference's block selection; without replaying, it is within its spread. INT4 is, as before, measured against the spread at every length.

Both sides ran with CUDA graphs, all prefill paths from §18 and the all-reduce over PCIe IPC. One exception: if the port replays the block selection, it computes the decode of the target model without a graph, in the same shapes (§17); the draft keeps its own. With all graphs, the short loads from §21.1 and everything over HTTP ran. Block count and startup check are fixed as in §15. Speed is therefore not measured.

### 21.1 Engine against engine

Setup and loads as in §15.1, both sides in `fast` with DFlash2:

| Route | Load | Steps | accepted / verified drafts | requests bitwise equal up to 2 048 | above |
|---|---|---:|---:|---:|---:|
| 4×262K | all requests, with block selection | 1 353 | 9 650 / 32 130 | 43/43 | 39/39 |
| 3×300K | all requests, with block selection | 1 697 | 9 787 / 31 318 | 43/43 | 39/39 |
| 2×524K | all requests, with block selection | 2 545 | 9 741 / 32 662 | 43/43 | 39/39 |
| 1×1M | without long prompt logprobs, with block selection | 4 954 | 9 633 / 31 962 | 42/42 | 37/37 |
| 4×262K | short ones only, without intervention | 894 | 6 882 / 22 764 | 43/43 | – |
| 3×300K | short ones only, without intervention | 1 115 | 6 937 / 22 358 | 43/43 | – |
| 2×524K | short ones only, without intervention | 1 687 | 7 003 / 22 764 | 43/43 | – |
| 4×262K | preemption, 235 blocks, with block selection | 440 | 2 072 / 5 481 | 5/5 | 6/6 |

- **Schedule and drafts are the same in every step of all eight runs.** In the three runs with all requests and on 1×1M, 99 072 tokens each came from the prefix cache. In the run with preemption, a request lost its blocks twice and continued later.
- **Two requests without a seed** per run with all requests and on 1×1M are not counted in the table. As in §15.1, they are given the reference's tokens.
- 4×262K with all requests ran twice: before and after the change from §20.3, the same both times.

### 21.2 Server against server

Full set on all routes, one request at a time, without intervention:

| Route | Prompts up to 2 048 | above | Sampling with seed | Single requests, without / with images | Chats with images up to 2 048 | above | several chats with images at once |
|---|---|---|---|---|---|---|---|
| 1×1M | 32/32 bitwise equal | 18 within the spread | 25/25 bitwise equal | 61/61, 27/27 same | 37/37 bitwise equal | 20 within the spread | – |
| 4×262K | 32/32 bitwise equal | 18 within the spread | 25/25 bitwise equal | 61/61, 27/27 same | 37/37 bitwise equal | 20 within the spread | 32/32 bitwise equal |
| 3×300K | 32/32 bitwise equal | 18 within the spread | 25/25 bitwise equal | 61/61, 27/27 same | 37/37 bitwise equal | 20 within the spread | 32/32 bitwise equal |
| 2×524K | 32/32 bitwise equal | 18 within the spread | 25/25 bitwise equal | 61/61, 27/27 same | 37/37 bitwise equal | 20 within the spread | 32/32 bitwise equal |
| NVFP4-KV 1×208K | 32/32 bitwise equal | 17 within the spread | 25/25 bitwise equal | 61/61, 27/27 same | 40/40 bitwise equal | 12 within the spread | – |
| INT4 1×420K | 50 within the spread, all lengths | | 25 within the spread | see below | 57 within the spread, all lengths | | – |

- **From the prefix cache,** 17 prompts and 19 image chats run a second time on the FP8-KV routes, all above 2 048 tokens. They too are within the spread.
- **Several image chats at once** (37 each): Five are above 2 048 tokens. The port is farthest away on 2×524K for one of them, on 3×300K for four, on 4×262K for three and in a second run (§21.3, item 5) for four; expected are 2.5 / 2.5 / 3.3 / 2.5, p = 0.97 / 0.19 / 0.79 / 0.19.
- **`/metrics`:** The launcher switches the statistics off in `fast`, then the reference shows no counters of the engine. The port now does the same (§21.3).

**Spread** (`spread.py`; setup as in §15.2). On 2×524K and 3×300K, the three reference runs of 4×262K are counted too, because with one request at a time the three routes compute the same:

| Route, step | Port farthest | expected | p | accepted drafts port | reference |
|---|---:|---:|---:|---:|---:|
| 1×1M, prompts | 7 of 18 | 9.0 | 0.88 | 32.1 % | 30.3 / 31.7 / 31.6 % |
| 1×1M, prompts from the cache | 10 of 17 | 11.3 | 0.83 | 30.5 % | 30.2 / 30.6 % |
| 1×1M, images | 12 of 20 | 13.3 | 0.81 | 22.8 % | 22.4 / 22.1 % |
| 1×1M, images from the cache | 9 of 19 | 12.7 | 0.98 | 21.9 % | 21.7 / 22.1 % |
| 4×262K, prompts | 3 of 18 | 9.0 | > 0.99 | 31.5 % | 31.6 / 31.1 / 32.6 % |
| 4×262K, prompts from the cache | 7 of 17 | 11.3 | 0.99 | 30.8 % | 29.9 / 32.7 % |
| 4×262K, images | 10 of 20 | 13.3 | 0.96 | 22.8 % | 24.0 / 22.2 % |
| 4×262K, images from the cache | 8 of 19 | 12.7 | 0.99 | 22.9 % | 22.4 / 21.4 % |
| 3×300K, prompts | 5 of 18 | 7.2 | 0.91 | 32.3 % | 30.7 / 31.6 / 31.1 / 32.6 % |
| 3×300K, prompts from the cache | 8 of 17 | 8.5 | 0.69 | 31.0 % | 30.5 / 29.9 / 32.7 % |
| 3×300K, images | 7 of 20 | 10.0 | 0.94 | 22.3 % | 22.8 / 24.0 / 22.2 % |
| 3×300K, images from the cache | 8 of 19 | 9.5 | 0.82 | 22.7 % | 22.4 / 22.4 / 21.4 % |
| 2×524K, prompts | 4 of 18 | 7.2 | 0.97 | 32.3 % | 32.5 / 31.6 / 31.1 / 32.6 % |
| 2×524K, prompts from the cache | 3 of 17 | 8.5 | > 0.99 | 32.3 % | 31.3 / 29.9 / 32.7 % |
| 2×524K, images | 10 of 20 | 10.0 | 0.59 | 22.9 % | 24.1 / 24.0 / 22.2 % |
| 2×524K, images from the cache | 9 of 19 | 9.5 | 0.68 | 23.4 % | 22.1 / 22.4 / 21.4 % |
| NVFP4-KV, prompts | 7 of 17 | 8.5 | 0.83 | 31.9 % | 32.8 / 32.3 / 29.9 % |
| NVFP4-KV, images | 5 of 12 | 8.0 | 0.98 | 20.0 % | 21.2 / 20.0 % |
| INT4, prompts | 21 of 50 | 25.0 | 0.90 | 32.9 % | 32.9 / 31.9 / 31.5 % |
| INT4, prompts from the cache | 9 of 17 | 8.5 | 0.50 | 30.7 % | 32.1 / 30.4 / 31.9 % |
| INT4, sampling | 16 of 25 | 12.5 | 0.12 | 23.7 % | 24.3 / 23.9 / 24.6 % |
| INT4, images | 36 of 57 | 28.5 | 0.03 | 23.8 % | 25.0 / 24.1 / 25.0 % |
| INT4, images from the cache | 7 of 19 | 9.5 | 0.92 | 21.6 % | 22.7 / 23.5 / 23.0 % |

I checked two anomalies:

- **On the NVFP4 routes, the port is farthest away less often than expected.** The criterion only requires the opposite. Nevertheless the question whether it spreads differently: `permutation.py` sets the three runs of the port on 2×524K, 3×300K and 4×262K against the four or five of the reference and compares with all other splits of the same runs. Between the sides the runs are as far apart as within: the share of splits with at least as large a distance is 0.63 for prompts, 1.00 for prompts from the cache, 0.71 for images and 0.14 for images from the cache.
- **INT4, images (p = 0.03).** Among 23 rows, about one such row is to be expected. To clarify this, the image chats ran four more times in the port and three times in the reference. The first run of the port does not count in the test, because it triggered the check. After the first half of these runs the value stood at 0.13; with only two runs of the port that says little. Before the second half I therefore fixed what counts: the four new runs against all six of the reference, mean distance, limit 0.05. Result: 0.19, for the largest distance 0.47. The port cannot be distinguished from the reference.

**INT4, single requests:** The port agrees with the three reference runs in 31 to 35 of 61 answers, the reference runs among each other in 31 to 35. With images it is 13 to 16 of 27 against 11 to 14. The report names four answers without images and one with as deviating; one more distributes the same text differently across the events. Deviating means: the three recordings agree with each other and the port does not, or its answer has a different form from all three. If each of the four runs is set against the three others, it looks similar for all: without images, 4 answers are deviating for the port, 3 each for the reference runs; with images, one for the port, 0 to 2 for the reference runs.

### 21.3 What was noticed

1. **`--disable-log-stats` was missing.** The launcher sets the switch in all modes except `safe`. The port's server now knows it and then, like the reference, shows no counters of the engine. The run on 1×1M was older; for it the counters are only on the port's side.
2. **The step waited for the previous draft.** This was found while measuring the CPU time and is in §20.3. It affected only the time, not the results.
3. **On 2×524K and 3×300K the slots became free too early.** `image_groups.py` keeps them occupied until all chats of a group are queued. With two or three slots, `fast` was too quick for this, on both sides: three runs aborted in this step. The filler requests now get the more tokens the fewer slots there are. The missing steps were then run afterwards on both sides.
4. **The report showed aborted runs as passed.** It compared zero prompts and reported "PASS". Now it names every missing step and fails.
5. **Several image chats at once depend on the lead-up.** If an image from the previous step is still in the encoder cache, the image encoder computes the next one alone instead of together with it, and the bits of both change. On 4×262K the reference runs therefore fall into two classes: with the image chats before and without. Within a class they are bitwise equal, between them 12 of 32 chats differ. The port behaves in exactly the same way: with the image chats before, it is equal to the one class, without them equal to the other, 32/32 each. The report now compares these groups only with the same lead-up.

### 21.4 Tools

- `http_report.sh` names missing steps and, for image groups, leaves out runs with a different lead-up; `compare.py` rejects an empty recording.
- `permutation.py` is new: a permutation test over several runs of both sides, with the distance from `spread.py`.
- `image_groups.py` sets the length of the filler requests according to the number of slots.

### 21.5 Checks

On 2026-12-26 on ki-rig: 188 tests without GPU passed, none skipped, `clippy -D warnings` and `fmt --check` clean. The whole set of the 275 GPU tests last ran after building block 16 (§22.6). Since then only the server has changed in the Rust code (`--disable-log-stats`).

**Still open:**

- Speed with drafts. Measured in §24.
- The reference starts 4×262K and 2×524K with DFlash2 on this machine only with the startup check switched off (§4). Parity there applies to 399 blocks, not to full contexts in all slots.
- Preemption with drafts has only run on 4×262K.

## 22. Piecewise graphs (building block 16)

**Result:** The port captures the piecewise graphs of `normal` and `aggressive` and replays them: 42 subgraphs per size, and in between GDN, QSA and the convolution of the N-gram layer run without a graph. Recordings of the reference from both modes are replayed bitwise equal, padded steps included.

### 22.1 Which step runs in which graph

| Step | `normal` | `aggressive` |
|---|---|---|
| all requests verify their seven drafts | piecewise graph | full graph |
| other step with up to 16 tokens per possible request | piecewise graph | piecewise graph |
| longer step | without graph | without graph |
| Draft model | without graph | full graph |

- **Sizes** as in the reference (`_set_cudagraph_sizes`): 1, 2, 4, then in steps of eight up to 16 tokens per possible request, so 5 graphs on 1×1M and 11 on 4×262K. A step takes the smallest one that is large enough and pads.
- **Padding:** The rows behind the step keep what earlier steps left there. The MoE layers skip them via the mask `is_padding`, the cores at the breakpoints see only the real rows, and the output is cut to them. In all other layers every row computes on its own.

### 22.2 What is new

- **Cores** (`vllm-model/src/cores.rs`): What runs at the breakpoints is a step of its own in the port, which reads its inputs from fixed addresses and writes its output there. Without a graph the same code runs.
- **Capture in pieces** (`DecoderModel::forward_in_pieces`, `vllm_sys::GraphPool::pieces`): The pool keeps the memory across all pieces. What a piece passes on to the next core or piece stays reachable as an alias without ownership, like `weak_ref_tensors` in the reference.
- **Order of the capture** as in the reference: first the piecewise graphs from the largest to the smallest, then the full ones, then the draft, all in one pool.
- **Memory:** The measurement from §17.1 counts the piecewise graphs too.
- `rustport-server` and `rustport-engine` accept `--mode normal` and `--mode aggressive`.

### 22.3 Checks

- **Graphs in pieces** (`vllm-sys/tests/cuda_graph.rs`): capture with breakpoints and replay against the same computation without a graph.
- **Whole steps** (`vllm-runner/tests/drafts.rs`): recordings of the reference from both modes on 4×262K and 1×1M, replayed with graphs and without. Tokens, logprobs, states, drafts and acceptances are bitwise equal. The test also records which step ran in which graph:

| Recording | Steps in piecewise graphs, by size |
|---|---|
| `normal`, 4×262K | 8: 35, 16: 18, 24: 7, 32: 4, 40: 1, 48: 1, 56: 1 |
| `normal`, 1×1M | 8: 33 |
| `aggressive`, 1×1M | none; 32 steps in the full graph |

- **Failure** (`vllm-runner/tests/failures.rs`): If a rank fails between two graphs, both end.

### 22.4 Memory and block count in all modes

With DFlash2, `GPU_UTIL` 0.95 and the image settings of the profile, each route measured in its own processes (`vllm-runner/tests/engine.rs`). Port / reference (§4):

| Route | needed | `safe` | `fast` | `normal` | `aggressive` |
|---|---|---|---|---|---|
| 1×1M | 499 | 554 / 538 | 548 / 538 | 543 / 527 | 542 / 520 |
| 2×524K | 542 | 554 / 539 | 546 / 537 | 540 / 508 | 537 / 500 |
| 3×300K | 522 | 554 / 539 | 545 / 536 | 537 / 505 | 533 / 496 |
| 4×262K | 628 | 552 / 538 | 525 / 520 | 533 / 499 | 527 / 492 |

- **2×524K** starts in the port in `safe` and `fast`; in `normal` 2 blocks are missing, in `aggressive` 5. The reference does not start the route in any mode.
- **3×300K** starts in the port in all modes, in the reference only in `safe` and `fast`.
- **4×262K** does not start in any mode on either side.
- The graphs take 0.08 to 0.33 GiB. After startup, 0.47 to 0.72 GiB per card are free. Startup takes 18 to 20 s.

### 22.5 Injected faults

Six faults, each injected on its own. Four were noticed immediately: a graph that was too large, wrong positions, a missing last piece, full graphs skipped in `aggressive`. Two not at first:

| Not noticed at first | is now noticed by |
|---|---|
| No row counts as padded | a new unit test of the mask. The output of the real rows does not change, because each computes on its own |
| The inputs of the cores stay allocated during the capture | the memory measurement, which now requires an upper limit of 0.35 GiB for the graphs. The fault costs only memory: on 4×262K in `normal` 0.44 instead of 0.24 GiB |

### 22.6 Checks

On 2026-12-26 on ki-rig, for building blocks 12 to 14 and 16 together: 275 GPU tests (`vllm-sys`, `vllm-model`, `vllm-runner`) and 187 tests without GPU passed, none skipped, `clippy -D warnings` and `fmt --check` clean.

In the whole run, at first 274 of the 275 GPU tests passed. The test of the simulated TP group (`vllm-sys/tests/sim_tp.rs`) did not know the cases of sequence parallelism that building block 12 added to the reference computation. It now checks them too and passes; for this, the four test programs of the collectives ran again afterwards, not the whole set.

**Still open:** nothing from this building block. Parity in both modes is in §23, speed in §24.

## 23. Parity in `normal` and `aggressive` (building block 17)

**Result:** In `normal` and `aggressive` with DFlash2 too, the port holds parity, on all five routes that permit these modes. NVFP4-KV runs only in `fast`. Up to 2 048 tokens, tokens, logprobs and the accepted drafts of every step are bitwise equal. Above that, the same applies if the port replays the reference's block selection; without replaying, it is within its spread. INT4 is measured against the spread at every length.

The depth follows the table in [PLAN-PHASE6.md](PLAN-PHASE6.md) §4: the full set on 1×1M and 4×262K, the short one (prompts up to 2 048 tokens, without images) on 2×524K, 3×300K and INT4. Both sides ran with the graphs of their mode (§22.1). When the block selection is replayed, the piecewise graphs stay in operation, because the selection is made at a breakpoint. Only the full graphs of the target model in `aggressive` are then dropped, as in §21. Block count and startup check are fixed as in §15. Speed is therefore not measured.

### 23.1 Engine against engine

| Mode | Route | Load | Steps | accepted / verified drafts | requests bitwise equal up to 2 048 | above |
|---|---|---|---:|---:|---:|---:|
| `normal` | 4×262K | all requests, with block selection | 1 331 | 9 708 / 31 514 | 43/43 | 39/39 |
| `normal` | 1×1M | without long prompt logprobs, with block selection | 4 888 | 9 766 / 31 500 | 42/42 | 37/37 |
| `normal` | 4×262K | short ones only, without intervention | 903 | 6 799 / 22 771 | 43/43 | – |
| `normal` | 3×300K | short ones only, without intervention | 1 133 | 6 989 / 22 414 | 43/43 | – |
| `normal` | 2×524K | short ones only, without intervention | 1 676 | 7 034 / 22 505 | 43/43 | – |
| `normal` | 4×262K | preemption, 235 blocks, with block selection | 452 | 2 059 / 5 341 | 5/5 | 6/6 |
| `aggressive` | 4×262K | all requests, with block selection | 1 327 | 9 671 / 31 542 | 43/43 | 39/39 |
| `aggressive` | 1×1M | without long prompt logprobs, with block selection | 4 919 | 9 728 / 31 717 | 42/42 | 37/37 |
| `aggressive` | 4×262K | short ones only, without intervention | 913 | 6 804 / 22 568 | 43/43 | – |
| `aggressive` | 3×300K | short ones only, without intervention | 1 124 | 7 006 / 22 491 | 43/43 | – |
| `aggressive` | 2×524K | short ones only, without intervention | 1 675 | 7 008 / 22 540 | 43/43 | – |
| `aggressive` | 4×262K | preemption, 235 blocks, with block selection | 449 | 2 049 / 5 586 | 5/5 | 6/6 |

- **Schedule and drafts are the same in every step of all twelve runs.** In the runs with all requests and on 1×1M, 99 072 tokens each came from the prefix cache. In the runs with preemption, a request lost its blocks and continued later four times in `normal`, two times in `aggressive`. The table in PLAN-PHASE6 §4 does not require these runs; they were added because they were still missing in both modes.
- **Two requests without a seed** per run with all requests and on 1×1M are not counted in the table. As in §15.1, they are given the reference's tokens.

### 23.2 Server against server

One request at a time, without intervention. Both modes have the same result:

| Route | Set | Prompts up to 2 048 | above | Sampling with seed | Single requests, without / with images | Chats with images up to 2 048 | above | several chats with images at once |
|---|---|---|---|---|---|---|---|---|
| 1×1M | full | 32/32 bitwise equal | 18 within the spread | 25/25 bitwise equal | 61/61, 27/27 same | 37/37 bitwise equal | 20 within the spread | – |
| 4×262K | full | 32/32 bitwise equal | 18 within the spread | 25/25 bitwise equal | 61/61, 27/27 same | 37/37 bitwise equal | 20 within the spread | 32/32 bitwise equal |
| 3×300K | short | 32/32 bitwise equal | – | 25/25 bitwise equal | 61/61 same | – | – | – |
| 2×524K | short | 32/32 bitwise equal | – | 25/25 bitwise equal | 61/61 same | – | – | – |
| INT4 1×420K | short | 32 within the spread | – | 25 within the spread | see below | – | – | – |

- **From the prefix cache,** 17 prompts and 19 image chats run a second time on 1×1M and 4×262K, all above 2 048 tokens. They too are within the spread.
- **Several image chats at once** on 4×262K (37 each, five of them above 2 048 tokens) ran with and without the image chats before (§21.3, item 5), compared in each case with the reference runs with the same history: 32/32 bitwise equal every time. For the five long ones, the port in `normal` is farthest away for 5 and 1 (expected 3.3 and 2.5, p = 0.13 and 0.97), in `aggressive` for 5 and 2 (p = 0.13 and 0.81).
- **Startup checks of the launcher:** Its unchanged scripts pass on 1×1M and 4×262K in both modes against the port.
- **`/metrics`** shows no counters of the engine on either side, as in `fast`.

**Spread** (`spread.py`; setup as in §15.2):

| Mode | Route, step | Port farthest | expected | p | accepted drafts port | reference |
|---|---|---:|---:|---:|---:|---:|
| `normal` | 1×1M, prompts | 10 of 18 | 9.0 | 0.41 | 32.0 % | 30.7 / 31.3 / 32.1 % |
| `normal` | 1×1M, prompts from the cache | 11 of 17 | 11.3 | 0.67 | 31.1 % | 30.1 / 31.4 % |
| `normal` | 1×1M, images | 14 of 20 | 13.3 | 0.48 | 21.4 % | 20.9 / 22.4 % |
| `normal` | 1×1M, images from the cache | 14 of 19 | 12.7 | 0.35 | 22.3 % | 20.1 / 22.4 % |
| `normal` | 4×262K, prompts | 8 of 18 | 9.0 | 0.76 | 33.8 % | 33.0 / 30.3 / 31.4 % |
| `normal` | 4×262K, prompts from the cache | 11 of 17 | 11.3 | 0.67 | 30.5 % | 30.8 / 32.8 % |
| `normal` | 4×262K, images | 16 of 20 | 13.3 | 0.15 | 22.6 % | 22.2 / 22.3 % |
| `normal` | 4×262K, images from the cache | 16 of 19 | 12.7 | 0.08 | 20.6 % | 22.2 / 22.0 % |
| `normal` | INT4, prompts | 17 of 32 | 16.0 | 0.43 | 32.3 % | 32.3 / 31.6 / 31.6 % |
| `normal` | INT4, sampling | 12 of 25 | 12.5 | 0.66 | 23.2 % | 24.4 / 23.7 / 23.3 % |
| `aggressive` | 1×1M, prompts | 5 of 18 | 9.0 | 0.99 | 32.2 % | 31.9 / 31.9 / 31.0 % |
| `aggressive` | 1×1M, prompts from the cache | 11 of 17 | 11.3 | 0.67 | 32.1 % | 32.0 / 31.5 % |
| `aggressive` | 1×1M, images | 9 of 20 | 13.3 | 0.99 | 23.2 % | 21.4 / 22.4 % |
| `aggressive` | 1×1M, images from the cache | 15 of 19 | 12.7 | 0.19 | 22.5 % | 24.2 / 22.2 % |
| `aggressive` | 4×262K, prompts | 6 of 18 | 9.0 | 0.95 | 31.9 % | 31.8 / 31.3 / 32.8 % |
| `aggressive` | 4×262K, prompts from the cache | 10 of 17 | 11.3 | 0.83 | 30.6 % | 31.8 / 32.6 % |
| `aggressive` | 4×262K, images | 14 of 20 | 13.3 | 0.48 | 21.2 % | 23.1 / 23.0 % |
| `aggressive` | 4×262K, images from the cache | 11 of 19 | 12.7 | 0.85 | 23.1 % | 22.6 / 22.5 % |
| `aggressive` | INT4, prompts | 15 of 32 | 16.0 | 0.70 | 31.9 % | 30.6 / 30.4 / 30.2 % |
| `aggressive` | INT4, sampling | 7 of 25 | 12.5 | 0.99 | 22.9 % | 25.3 / 23.3 / 25.5 % |

I checked two places with further runs. What counts as passed was fixed beforehand: the mean distance in the permutation test (`permutation.py`), limit 0.05 for the single requests and 0.025 per step for the images. The run of the port that triggered the check is not counted in either case.

| Check | Runs port / reference | Distance within the port | within the reference | between both | p |
|---|---|---:|---:|---:|---:|
| `aggressive`, INT4, single requests (share of different answers) | 4 / 6 | 0.432 | 0.437 | 0.429 | 0.85 |
| `normal`, 4×262K, images | 4 / 4 | 1.65 | 1.68 | 1.68 | 0.37 |
| `normal`, 4×262K, images from the cache | 4 / 4 | 1.71 | 1.70 | 1.76 | 0.20 |

- **INT4, single requests in `aggressive`:** If each of the first four runs is set against the three others, `http_compare.py` names 5 of 61 answers as deviating for the port, 3, 0 and 1 for the reference runs. Deviating means: the three others agree with each other and this run does not, or its answer has a different form from all three. With the new runs the difference disappears: port and reference are as far apart from each other as the reference runs are among themselves.
- **INT4, single requests in `normal`:** Here one answer is deviating for the port, for the reference runs it is 6, 0 and 1. In this one, `chat-stream`, the end of the text came in an event of its own; the last event then carries no text anymore.
- **4×262K, images in `normal`:** In both steps the port was farthest away for 16 chats (p = 0.15 and 0.08). The mean distance does not confirm this. The second metric of `permutation.py`, for how many chats the pair farthest apart consists of a run of the port and one of the reference, is conspicuous for the images from the cache: 16 of 19, share 0.029. With the first run of the port added it is 12 of 19, share 0.35. I rate this as chance: it is one of six metrics of these three checks, and the mean distances are almost on par.

### 23.3 Tools

With `--answers`, `permutation.py` now also compares the single requests of several runs. The distance between two answers is then 1 if `http_compare.py` calls them different, otherwise 0.

### 23.4 Checks

The Rust code is unchanged since the checks in §21.5; there, on the same day, 188 tests without GPU, `clippy -D warnings` and `fmt --check` passed. All runs of this section are from 2026-12-26 and ended without errors. After that, on the same state, the whole set of GPU tests ran in one pass: 275 passed, none skipped.

**Still open:**

- Speed with drafts. Measured in §24.
- 2×524K, 3×300K and INT4 ran in these modes only with the short set and without images.
- The reference starts 2×524K, 3×300K and 4×262K in these modes on this machine only with the startup check switched off (§4). Parity there applies to 399 blocks, not to full contexts in all slots.
- Preemption with drafts has only run on 4×262K.


## 24. Benchmark and host targets (building block 18)

**Result:** In the shipped setting `fast` with DFlash2, the port reaches all targets on all six routes: prefill and decode on par with the reference (−0.7 to +1.2 %), the first token after an image in 61 to 68 % of its time, one fourteenth of the server CPU, one quarter of the startup time. In `normal`, `aggressive` and `safe` it narrowly misses one target on 1×1M: the first token after an image needs 0.81 to 0.82 of the reference time instead of at most 0.8 (§24.4).

### 24.1 Measurement setup

- **Hardware:** 2 × RTX 2080 Ti 22 GB, 260 W per card (approved on 2026-12-26, checked before every run), 64 GB RAM, Ryzen 5 5600X, no other load. Under load at most 80 °C, 227 to 257 W and 1 830 to 1 905 MHz.
- **Setting:** the profiles with DFlash2 (seven tokens) and prefix caching, `GPU_UTIL` as in the profile, for INT4 0.95. Each side determines its own block count. Routes whose KV cache does not hold all requests at full length start without this check (§4).
- **Nine rounds, alternating**, one run of both sides per round; the order changes from round to round. `fast` on all six routes, the three other modes on 1×1M. Rounds 1 to 3 (state 85befeed83) and 4 to 6 (f2e094fd78) showed two of the defects from §24.2, rounds 7 to 9 run on the final state (b8f3348550, 2026-12-27).
- **Which rounds count** was fixed before rounds 7 to 9: for the launcher's benchmark the median of rounds 4 to 9, for everything else only 7 to 9.
- **Loads:** the launcher's benchmark (3 × 4 096/128, 1 × 32 768/512) and the client from Phase 0 as in [FINDINGS-PHASE5](FINDINGS-PHASE5.md) §21.1. New is `bench_parallel.py`: on routes with several requests, all slots are occupied at the same time.
- **Cold start:** [BASELINE.md](BASELINE.md) means by this an empty Triton and FlashInfer cache, that is, a start at which the reference recompiles its kernels. Here a second case is added: `cold_cache.py` first removes the files of the image, the checkpoint and the kernels from the page cache, so that everything comes from disk.

**Same prompts for both sides.** With DFlash2 the decode depends on the text, because the text determines how many drafts the target accepts. At 32 768/512 these are 64 to 67 steps, and each one makes up 1.5 %. The launcher writes the time of day into its prompts, the client the name of the run. As a result, the two sides had different texts. `RUSTPORT_BENCH_ROUND` now fixes the prompts per round.

**Pause before every request.** After the last token, both sides still compute one step that was already scheduled. The client sent the next request immediately, and it waited for this remainder. This hit the port with about 14 ms, the reference with 4 ms, because for the reference the client takes longer to read the CPU time of its six processes. For images in `aggressive` this meant 114 against 124 ms instead of 100 against 120 ms. The client now waits 0.3 s before every request.

### 24.2 What the measurement showed

Four places in the port cost time. At all of them the results stay bitwise equal, which is why the parity runs did not show them.

**The wrong GDN kernel in the prefill of `fast`.** The first measurement showed on 1×1M 6.2 % less prefill at 4 096 tokens and 5.7 % less at 32 768. A comparison of all kernels with the traces from Phase 0 led to the prefill of GDN: with `VLLM_QWEN4_SM75_TUNING=1` the reference takes a second version from the fork library. [INVENTORY.md](INVENTORY.md) names both versions, the port always took the first one. It now selects it like the reference, including `VLLM_QWEN4_SM75_GDN_WARPS=2`, the launcher's value. `vllm-runner/tests/drafts.rs` compares the selected version with the recording in every step; with the old kernel the test fails.

In the reference the variable takes effect in eight places: `model.py` (two), `qsa.py` (five, three paths in total) and in the GDN prefill. A ninth one in `fused_sigmoid_gating.py` applies only with TP4. With the correction, all eight are covered. The same comparison for `normal`, `aggressive` and `safe` showed no further differences.

**One padding mask per MoE layer.** The port built the mask of the padded rows anew in every layer, the reference once per step. Now the port does it that way too.

**Reading the N-gram table.** The table stays on disk. Every step reads its rows from the checkpoint, 16 per token at 128 bytes, and during that time the GPU stands still. The benchmark shows little of this: its prompts repeat a short text and need only a few different rows. `run_texts.sh` therefore also measures real texts (§24.6). Two steps made the reading faster:

- *From disk:* The port read the rows one after another, and each access waited on its own. The reference announces all pages beforehand (`posix_fadvise`). With real texts and a cold page cache, the first token came after 3.8 to 5.8 s, in the reference after 0.9 to 1.5 s (eight texts with 2 263 to 5 332 tokens, one run each). The port now does the same and reads directly into the memory from which the rows go to the GPU.
- *From the page cache:* There too, 65 536 different rows, that is, 4 096 tokens without repetition, cost about 100 ms with one thread. Up to four threads now share the rows of a step, and what is in the page cache needs only one system call instead of two (`preadv2` with `RWF_NOWAIT`). If both ranks compute at the same time, it is 27 ms.

**Loading the weights.** With a cold page cache, the port read the weights tensor by tensor, and the disk delivered about 300 MB/s. A separate thread now announces the next two layers, and it delivers about 545 MB/s, close to the limit of SATA. Startup dropped from 87 to 58 s. This changes nothing about a warm start.

**Deliberately not adopted: the second CUDA stream.** The reference computes the shared expert up to 256 rows on a stream of its own (`VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD`). In the port this brought 0 to 0.7 % in decode (4 096/128: 415.7 instead of 412.9 tokens/s; 32 768/512: 403.3 instead of 403.4; 128/2 048: 441.8 instead of 440.9; three runs each with the same prompts) and cost 24 MiB. The GPU then computes for a shorter time but waits longer for the host. The port stays with one stream.

### 24.3 Throughput

The launcher's benchmark in tokens/s, median of rounds 4 to 9. Where not stated, the mode is `fast`:

| Route | Side | Prefill 4 096 | Decode 128 | Prefill 32 768 | Decode 512 |
|---|---|---:|---:|---:|---:|
| 1×1M | Port | 6 185 | 411.5 | 5 638 | 403.8 |
|  | Reference | 6 198 | 412.1 | 5 600 | 405.3 |
| | Difference | −0.2 % | −0.1 % | +0.7 % | −0.4 % |
| 2×524K | Port | 6 196 | 415.4 | 5 623 | 409.1 |
|  | Reference | 6 158 | 415.7 | 5 605 | 410.6 |
| | Difference | +0.6 % | −0.1 % | +0.3 % | −0.4 % |
| 3×300K | Port | 6 160 | 416.2 | 5 604 | 412.4 |
|  | Reference | 6 198 | 417.0 | 5 600 | 413.6 |
| | Difference | −0.6 % | −0.2 % | +0.1 % | −0.3 % |
| 4×262K | Port | 6 228 | 416.4 | 5 611 | 412.6 |
|  | Reference | 6 171 | 417.0 | 5 597 | 413.8 |
| | Difference | +0.9 % | −0.2 % | +0.2 % | −0.3 % |
| INT4 1×420K | Port | 6 080 | 459.4 | 5 535 | 454.5 |
|  | Reference | 6 006 | 460.0 | 5 508 | 455.1 |
| | Difference | +1.2 % | −0.1 % | +0.5 % | −0.1 % |
| NVFP4-KV 1×208K | Port | 6 232 | 399.4 | 5 989 | 388.8 |
|  | Reference | 6 184 | 400.4 | 5 974 | 391.4 |
| | Difference | +0.8 % | −0.3 % | +0.3 % | −0.7 % |
| 1×1M `normal` | Port | 3 426 | 405.6 | 3 347 | 397.8 |
|  | Reference | 3 437 | 296.3 | 3 364 | 301.6 |
| | Difference | −0.3 % | +36.9 % | −0.5 % | +31.9 % |
| 1×1M `aggressive` | Port | 3 435 | 404.3 | 3 348 | 397.0 |
|  | Reference | 3 440 | 407.3 | 3 360 | 396.4 |
| | Difference | −0.1 % | −0.7 % | −0.3 % | +0.2 % |
| 1×1M `safe` | Port | 3 420 | 307.9 | 3 357 | 314.1 |
|  | Reference | 3 439 | 91.8 | 3 360 | 91.8 |
| | Difference | −0.6 % | +235.2 % | −0.1 % | +241.9 % |

- **Target** (at most 1 % below the reference of the same day, [PLAN-PHASE6](PLAN-PHASE6.md) §9): reached on all six routes in `fast`, likewise on 1×1M in the three other modes. Computed over all nine rounds, nothing changes about that; the largest deficit is then 0.7 % (`aggressive`, decode at 4 096).
- **Spread:** Three runs are not always enough for a limit of 1 %. Computed from only three rounds, individual values were up to 2.0 % below the reference: the decode at 32 768/512 on 2×524K in rounds 1 to 3, on 3×300K and INT4 in 4 to 6, the prefill at 4 096 on 1×1M `normal` in 1 to 3, on 1×1M `safe` in 4 to 6 and on 3×300K in 7 to 9. In the other rounds none of these recurred. For decode the cause is known: above 2 048 tokens, `persistent_topk` does not always select the same blocks, and one step more or less makes up 1.5 %.
- **`normal` and `safe`:** Here the port's decode is one third faster and more than three times as fast. In these modes the reference starts all or some of the kernels individually from Python and waits for the host while doing so.

**Several requests at once** (`bench_parallel.py`, all slots occupied, rounds 7 to 9, port / reference). The throughput counts the generated tokens of all requests over the whole duration:

| Route | requests at once | 4 096/128 (tokens/s) | first token (ms) | short chats, 256 tokens (tokens/s) | first token (ms) | CPU per token (ms) |
|---|---:|---:|---:|---:|---:|---:|
| 2×524K | 2 | 150.3 / 147.5 (+1.9 %) | 1 171 / 1 170 | 272.9 / 253.2 (+7.8 %) | 70 / 136 | 1.0 / 12.0 |
| 3×300K | 3 | 153.5 / 152.8 (+0.5 %) | 1 421 / 1 422 | 334.5 / 306.9 (+9.0 %) | 79 / 144 | 0.8 / 9.9 |
| 4×262K | 4 | 149.2 / 148.4 (+0.5 %) | 1 429 / 1 434 | 378.6 / 341.5 (+10.9 %) | 91 / 156 | 0.7 / 8.9 |

### 24.4 Time to first token

Median in ms from the client, port / reference, followed by the ratio. Rounds 7 to 9:

| Route | 128 tokens | 4 096 tokens | 32 768 tokens | Image 448 × 224 |
|---|---:|---:|---:|---:|
| 1×1M | 36 / 97 | 618 / 622 (0.993) | 5 786 / 5 804 | 85 / 126 (0.678) |
| 2×524K | 35 / 96 | 618 / 622 (0.994) | 5 807 / 5 808 | 85 / 126 (0.672) |
| 3×300K | 36 / 94 | 618 / 623 (0.992) | 5 806 / 5 818 | 85 / 126 (0.676) |
| 4×262K | 36 / 93 | 619 / 620 (0.998) | 5 812 / 5 816 | 85 / 126 (0.673) |
| INT4 1×420K | 40 / 103 | 629 / 630 (0.999) | 5 880 / 5 894 | 89 / 133 (0.664) |
| NVFP4-KV 1×208K | 36 / 93 | 610 / 612 (0.997) | 5 454 / 5 464 | 76 / 125 (0.607) |
| 1×1M `normal` | 39 / 97 | 1 144 / 1 144 (1.001) | 9 750 / 9 747 | 99 / 122 (0.812) |
| 1×1M `aggressive` | 39 / 88 | 1 145 / 1 144 (1.001) | 9 756 / 9 751 | 99 / 121 (0.821) |
| 1×1M `safe` | 39 / 95 | 1 144 / 1 145 (0.999) | 9 740 / 9 766 | 99 / 122 (0.812) |

- **Text with 4 096 tokens** (target: not slower): reached in `fast` on all routes. In `normal` and `aggressive` the port is 1 ms behind the reference, at about 1 145 ms. The medians of the individual runs range from 1 141 to 1 147 ms in the port and from 1 142 to 1 146 ms in the reference. I rate this as on par.
- **Image** (target: at most 0.8 of the reference): clearly reached in `fast` on all routes. **Narrowly missed in `normal`, `aggressive` and `safe`:** 99 ms, 97 to 98 would be allowed. The user accepted this value on 2026-12-27.

**Why there is no more to be had in these three modes.** A trace in `aggressive` shows where the time goes: the GPU computes for about 95 ms, first the vision tower (13 ms), then the prefill of the 391 tokens. These are the same kernels as in the reference. In `fast` only the prefill is shorter, because other kernels run there. A few milliseconds remain with the host. Reading the N-gram rows in parallel (§24.2) recovered 2 ms of that. Reading the rows already during the vision tower would, according to the trace, bring about another 0.5 ms and would change the order within the step. I left that alone.

### 24.5 CPU, startup and memory

Median of rounds 7 to 9, port / reference:

| Route | CPU per token at 128/2 048 (ms) | CPU per token at 4 096/128 (ms) | Startup to `/health` (s) | KV cache (tokens) | VRAM peak per card (MiB) | RSS of all processes (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| 1×1M | 0.5 / 7.1 | 8.2 / 22.0 | 20 / 80 | 1 151 542 / 1 130 528 | 20 873 / 21 375 | 3 734 / 9 380 |
| 2×524K | 0.5 / 7.1 | 8.2 / 22.0 | 20 / 80 | 1 056 314 / 1 038 902 | 21 031 / 21 703 | 3 772 / 9 386 |
| 3×300K | 0.5 / 7.1 | 8.2 / 21.9 | 20 / 80 | 939 655 / 924 137 | 21 027 / 21 709 | 3 806 / 9 398 |
| 4×262K | 0.5 / 7.1 | 8.2 / 21.9 | 20 / 80 | 876 596 / 868 247 | 21 011 / 21 883 | 3 831 / 9 440 |
| INT4 1×420K | 0.5 / 6.4 | 8.4 / 21.5 | 17 / 90 | 1 256 283 / 1 256 283 | 20 851 / 21 405 | 3 770 / 9 413 |
| NVFP4-KV 1×208K | 0.5 / 7.3 | 8.3 / 22.0 | 19 / 76 | 208 896 / 208 896 | 14 947 / 15 821 | 3 685 / 8 710 |
| 1×1M `normal` | 2.4 / 10.3 | 11.2 / 37.0 | 20 / 80 | 1 141 035 / 1 107 413 | 21 195 / 21 433 | 3 420 / 9 178 |
| 1×1M `aggressive` | 0.5 / 7.2 | 8.5 / 34.3 | 20 / 80 | 1 138 934 / 1 092 704 | 21 171 / 21 431 | 3 457 / 9 164 |
| 1×1M `safe` | 6.1 / 33.3 | 15.0 / 59.9 | 19 / 76 | 1 164 150 / 1 130 528 | 21 215 / 21 463 | 3 265 / 9 050 |

- **CPU per token** (target: at most half): reached in every mode, in `fast` one fourteenth.
- **KV cache** (target: not less) and **memory** (target: not more): reached on all routes. With INT4 and NVFP4-KV it is the same number of tokens.
- **Startup with warm cache** (target: at most 0.8): about one quarter of the reference.
- **Startup with empty Triton and FlashInfer cache** (target: equal to the warm value): reached, because the port compiles nothing at startup. The reference then needs 381, 335 and 332 s (three runs on 1×1M in `fast`); with this, the value from Phase 0 has also been re-measured without a Python trace.
- **Startup with cold page cache** (not a target, 1×1M in `fast`): port 57.7, 57.7, 57.6 and 57.6 s, reference 137.4 s as the median of three runs. For almost the whole time the disk, a SATA SSD, is reading.
- **Loading libtorch** (`load_time.sh`): `rustport-server` with an argument that it rejects immediately needs 0.30 s, with a cold page cache 2.57 s.

### 24.6 Real texts

`run_texts.sh` sends eight files from this repository as a prompt, first directly after the checkpoint has left the page cache and then once more. Time to first token on 1×1M in `fast`, median of three runs in ms, port / reference:

| Text | Tokens | cold page cache | warm |
|---|---:|---:|---:|
| `README.md` | 4 959 | 1 266 / 1 440 | 842 / 926 |
| `README.zh-CN.md` | 6 650 | 1 684 / 1 752 | 1 139 / 1 253 |
| `PHASENPLAN.md` (German, now `PHASE-PLAN.md`) | 3 917 | 1 173 / 1 236 | 637 / 735 |
| `CHANGELOG.md` | 4 201 | 1 150 / 1 180 | 701 / 786 |
| `LICENSE` | 2 333 | 732 / 834 | 371 / 491 |
| `launcher.sh` | 3 985 | 1 037 / 1 086 | 646 / 719 |
| `profile_request.py` | 2 863 | 848 / 891 | 463 / 528 |
| `gdn.rs` | 3 665 | 1 048 / 1 098 | 596 / 675 |

The port is faster for every text, cold by 3 to 12 % and warm by 9 to 24 %. In passing, this confirms the presumption from [FINDINGS-PHASE5](FINDINGS-PHASE5.md) §23.7: new texts take longer the first time because their N-gram rows come from disk.

### 24.7 Targets at a glance

| Quantity | Target | `fast`, six routes | 1×1M in `normal`, `aggressive`, `safe` |
|---|---|---|---|
| Prefill and decode | ≥ reference, up to 1 % below | reached | reached |
| first token, text 4 096 | ≤ reference | reached (0.992 to 0.999) | on par (0.999 to 1.001) |
| first token, image | ≤ 0.8 | reached (0.61 to 0.68) | **missed (0.81 to 0.82)**, accepted by the user |
| Server CPU per token | ≤ 0.5 | reached (0.07 to 0.08) | reached (0.07 to 0.23) |
| Startup, warm cache | ≤ 0.8 | reached (0.19 to 0.25) | reached (0.25) |
| Startup, empty kernel cache | equal to the warm value | reached | reached |
| KV capacity | ≥ reference | reached (1.00 to 1.02) | reached (1.03 to 1.04) |
| VRAM peak | ≤ reference | reached (0.95 to 0.98) | reached (0.99) |
| RSS | ≤ reference | reached (0.40 to 0.42) | reached (0.36 to 0.38) |

### 24.8 Tools

- `run_bench.sh`: `RUSTPORT_BENCH_ROUND` fixes the prompts, `RUSTPORT_COLD=1` measures startup with a cold page cache (`cold_cache.py`), `--lanes` on routes with several requests also the throughput with all slots (`bench_parallel.py`).
- `run_texts.sh` and `text_ttft.py`: time to first token with real texts.
- `bench_report.py` sets both sides against the targets and compares the KV cache in tokens.

### 24.9 Checks

On 2026-12-27 on ki-rig, in the state `b8f3348550`, with which rounds 7 to 9 were also measured:

- **Tests:** 189 without a GPU and 278 with GPUs passed, none skipped. `clippy -D warnings` and `fmt --check` clean.
- **Engine against engine**, compared with the recordings from §21.1 and §23.1. Schedule and drafts are equal in every step:

| Run | Requests | up to 2 048 tokens bitwise equal | above that, with the replayed block selection |
|---|---:|---:|---:|
| 1×1M `fast` | 81 | 42/42 | 37/37 |
| 4×262K `fast` | 84 | 43/43 | 39/39 |
| 4×262K `fast`, with two preemptions | 11 | 5/5 | 6/6 |
| 4×262K `normal` | 84 | 43/43 | 39/39 |
| 4×262K `aggressive` | 84 | 43/43 | 39/39 |

Two requests without a seed are missing from the numbers of each run with 81 and 84 requests. They are equal until the tokens part.

- **Server against server** in `fast`, compared with the reference runs from §21.2:

| Route | Prompts up to 2 048 | Sampling with seed | Single requests, without / with images | Chats with images up to 2 048 | several chats with images at once |
|---|---|---|---|---|---|
| 1×1M | 32/32 bitwise equal | 25/25 bitwise equal | 61/61, 27/27 equal | 37/37 bitwise equal | – |
| 2×524K | 32/32 bitwise equal | 25/25 bitwise equal | 61/61, 27/27 equal | 37/37 bitwise equal | 32/32 bitwise equal |
| 3×300K | 32/32 bitwise equal | 25/25 bitwise equal | 61/61, 27/27 equal | 37/37 bitwise equal | 32/32 bitwise equal |
| 4×262K | 32/32 bitwise equal | 25/25 bitwise equal | 61/61, 27/27 equal | 37/37 bitwise equal | 32/32 bitwise equal |
| NVFP4-KV 1×208K | 32/32 bitwise equal | 25/25 bitwise equal | 61/61, 27/27 equal | 40/40 bitwise equal | – |
| INT4 1×420K | within the spread | within the spread | see below | within the spread | – |

Above that, and with INT4 at every length, the port lies within the spread (`spread.py`): with one request at a time, p is between 0.58 and 0.99 in every step.

**Several image chats at once above 2 048 tokens.** There are five per route. The port is the farthest in one of them on 2×524K, in four on 3×300K and in two on 4×262K; expected are 2.5 / 2.5 / 3.3, p = 0.97 / 0.19 / 0.96. On 2×524K and 3×300K these chats ran once more on their own for this, because the reference's recordings were also made without the image chats before them (§21.3, item 5). On 3×300K it was already four of five in §21.2. I therefore added two runs of the port and one of the reference there, with a criterion fixed beforehand: the sides differ if p is below 0.05. With four runs against four, `permutation.py` gives p = 0.26 for the mean and 0.80 for the largest distance. So the two sides cannot be told apart. With five chats, however, the test finds only coarse deviations.

With INT4, 2 of 61 single requests differ from all three recordings, with images one of 27. Set against the others in the same way, the reference runs have 1, 1 and 5, with images 0, 2 and 1.

**Still open:**

- The other five routes are not measured in `normal`, `aggressive` and `safe`.
- **Only `PLE_PLACEMENT=ssd` is measured** (addendum of 2026-12-27). All runs of the reference had `--ple-placement ssd`, as the production start on ki-rig sets it. Since the upgrade to 64 GB RAM the reference's launcher would choose `ram` on this machine by default. The port does not have that yet, and the values here say nothing about it ([PLAN-PHASE7.md](PLAN-PHASE7.md) §2.4).
- For the launcher (Phase 7): it and the container must pass an externally set `VLLM_QWEN4_SM75_GDN_WARPS` on to the server, as `tools/docker_runtime.sh` does.

## 25. Documentation, status and acceptance (building block 19)

This section sets the criteria from [PLAN-PHASE6](PLAN-PHASE6.md) §7 against the evidence, for the six routes on two cards. [STATUS.md](STATUS.md) names the state per profile and mode.

### 25.1 Criteria

| Criterion | Result | Evidence |
|---|---|---|
| `cargo clippy -- -D warnings`, `cargo fmt --check`, `cargo test` | met: 189 tests without a GPU and 278 with GPUs passed, none skipped; the GPU part in the state before this building block | §24.9, §25.4 |
| No `todo!`, `unimplemented!` or stub | met: no hits in `rust/crates` | search on 2026-12-27 |
| Block manager and scheduler: sequences of steps equal to the goldens, with acceptances, rejections, preemption and prefix hits | met | §9.3, §10.2 |
| Parity per mode, depth according to PLAN-PHASE6 §4: up to 2 048 tokens equal tokens, logprobs bitwise equal, equal acceptances per step; above that replay and spread | met on the five routes with NVFP4 weights, in every mode the profile allows | §15 `safe`, §21 `fast`, §23 `normal` and `aggressive` |
| INT4: within the spread of the reference at every length | met in all four modes | §15, §21, §23 |
| Several requests at once: a whole run exact with the replayed block selection, plus a short one without intervention | met for 2×524K, 3×300K and 4×262K, on 4×262K also with preemption | §15.1, §21.1, §23.1 |
| Graph against eager in the port: bitwise equal with equal shapes | met | §8.2, §17, §22.3 |
| HTTP: answers equal except for IDs, timestamps and measured values; `profile_request.py` passes unchanged | met; with INT4 single texts differ, as they do between runs of the reference | §15.2, §21.2, §23.2 |
| Host targets | reached in `fast` on all six routes. **Missed, accepted by the user on 2026-12-27:** the first token after an image in `normal`, `aggressive` and `safe`, 0.81 to 0.82 instead of 0.8. The first token after 4 096 tokens of text is 1 ms behind in `normal` and `aggressive` (1.001), which I rate as on par | §24.4, §24.7 |
| The server rejects combinations without a recipe at startup, likewise a KV cache that is too small | met, the first half since this building block (§25.2) | §14.3, §22.4, §25.2 |

### 25.2 What stood out

**NVFP4 KV in `normal` and `aggressive`.** The reference's launcher allows NVFP4 KV only in `fast`, so there is neither a recording nor a precompiled kernel for these two modes. The port's server accepted them anyway and would have failed only at the first missing variant. It now ends at startup with "route nvfp4kv: no kernels for mode normal; with NVFP4 KV the reference runs in fast only". It still accepts `safe`, unlike the launcher: this combination has kernels and is checked against the reference (§15).

### 25.3 Language

On 2026-12-27 the user decided that the project is in English. The documents under `docs/rust-port/`, the READMEs of the port and the output of `bench_report.py` and `triton/analyze.py` are translated; the port has no Simplified Chinese versions. `BEFUND-PHASE<n>.md` is now `FINDINGS-PHASE<n>.md`, `PHASENPLAN.md` is `PHASE-PLAN.md`. A script compared headings, tables, lists, code, links and every number with the German text; the last German version is in the commit before the translation. Commit messages up to `b8f3348550` stay German, as do German prompts in the test data, because the recordings depend on them.

### 25.4 Checks

On 2026-12-27 on ki-rig, in the state of this building block:

- 189 tests without a GPU and the 95 library tests of `vllm-model` and `vllm-runner` passed, none skipped. `clippy -D warnings` and `fmt --check` clean.
- The start check of §25.2 also with the real program: with `--route nvfp4kv` and `--mode normal` or `aggressive`, `rustport-server` ends with the message and exit code 2.
- The GPU tests and parity runs of §24.9 were not repeated. Since then the Rust code has changed only in this start check and in comments.

### 25.5 What remains open

**Decided:** the user accepted the first token after an image in `normal`, `aggressive` and `safe`, 99 ms instead of 97 to 98 (§24.4), on 2026-12-27. Phase 6 is thereby completed for two cards.

**Part E:** TP4 with DCP2, only at the user's request. On ki-rig it could only be checked in simulation.

**Phase 7:** the launcher that reads `profiles/` and passes the environment variables on (§24.9).

**Hardware:** nothing is validated on 2 × T10 and 4 × T10.

**Not measured:** preemption with drafts except on 4×262K, speed in `normal`, `aggressive` and `safe` except on 1×1M.

The branch `rust-port/phase6-spec-decode` is not pushed.
