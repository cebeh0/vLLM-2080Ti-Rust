# Findings Phase 3 – Sampling, KV variants, quant routes

Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
based on upstream vLLM. License: Apache-2.0.

As of: 2026-12-21. **Phase 3 is complete** (section 8). Building blocks 1 to 11 are done (section 7). For their target hardware, NVFP4 KV, INT4 and the FP8 weights carry the status "not validated". Three confirmations were still open at completion; one of them, the tensor names of the FP8 checkpoint, has been settled since (section 8). Sections 1 to 5 record the scope as it follows from the phase plan and the reference's code; the user has decided the related questions (section 6).

Reference as in Phase 2: v0.3.5-post8, image `vllm-2080ti:0.3.5-post8-vllm0.34.0`, Model Runner v2. Read were `vllm/v1/worker/gpu/sample/*`, `vllm/v1/sample/ops/topk_topp_sampler.py`, `vllm/sampling_params.py`, `vllm/v1/core/sched/utils.py` and the fork's `tools/docker_runtime.sh`.

## 1. Scope according to the phase plan

- Sampling parameters and stopping criteria as in the reference, including the kernel path for Gumbel, top-k and top-p.
- FP8 KV on the Phase 2 route.
- Built, but validated only with the hardware at hand: NVFP4 KV (2 × T10), INT4 W4A16 (2 × T10), FP8 weights (4 × T10).
- Routes without target hardware keep the status "not validated".

Acceptance according to the assignment: logits within the tolerance of the data type, greedy tokens exactly equal. For sampled tokens the assignment names no criterion of its own.

## 2. Sampling in the reference

### Sequence per step (`v1/worker/gpu/sample/sampler.py`)

If no request in the batch needs processing, the logits go unchanged into the selection (the path from Phase 2). Otherwise:
1. Copy of the logits to FP32.
2. Logits processors in a fixed order:
   - `logit_bias` (`_bias_kernel`): `logit_bias`, `allowed_token_ids` and `min_tokens`. As long as fewer than `min_tokens` tokens have been generated, all stop tokens are blocked.
   - Penalties (`_bincount_kernel`, `_penalties_kernel`): `repetition_penalty`, `frequency_penalty`, `presence_penalty` over prompt and output tokens.
   - `bad_words` (`_bad_words_kernel`).
3. Thinking budget (`thinking_token_budget`, three kernels). It runs last so that no stage overwrites the forced end of the thinking block.
4. Temperature (`_temperature_kernel`), then `min_p` (`_min_p_kernel`).
5. Selection on one of two paths:
   - **Gumbel path** (`gumbel_sample`, Triton): `apply_top_k_top_p`, then argmax over logits plus Gumbel noise. The noise is counter-based, a Murmur3 hash of seed, position and offset. So with the same seed the result is reproducible, independent of batch and run history.
   - **FlashInfer path** (`flashinfer.sampling.top_k_top_p_sampling_from_logits` and variants, `deterministic=True`): only if top-k or top-p is set, no request in the batch is greedy and none has a seed of its own. The randomness here comes from torch's CUDA generator (Philox, seed and offset).
6. Logprobs as in Phase 2 (`compute_topk_scores`), on the route in `raw_logprobs` mode. In addition there are `logprob_token_ids` and `prompt_logprobs` with kernels of their own.

### Where the randomness comes from

- Request with `seed`: Gumbel path with this seed, so reproducible.
- Request without `seed`: `SamplingStates.add_request` draws a seed with `np.random.randint` over the whole int64 range. At startup vLLM sets the global seed 0 (`ModelConfig.seed`) for `random`, numpy and torch. The seeds therefore follow a fixed sequence per server start and depend on the number of requests since the start.
- FlashInfer path: seed and offset from torch's CUDA generator, also from seed 0. Every call advances the offset.

### Which path runs on the route

- `tools/docker_runtime.sh` turns the FlashInfer sampler off only for Qwen4 with NVFP4 KV, for Flash Next and for DeepSeek V4.1 (`VLLM_USE_FLASHINFER_SAMPLER=0`). On the Phase 2 route (FP8 KV) it is on; the default in `envs.py` is 1. The server log of the parity run `p2-ref-a` confirms it: "Using FlashInfer for top-p & top-k sampling".
- The route sets `--generation-config auto`. The checkpoint's `generation_config.json` specifies `temperature` 1.0, `top_k` 20 and `top_p` 0.95.
- A chat request without parameters of its own and without a seed therefore takes the FlashInfer path on FP8 KV and the Gumbel path on NVFP4 KV.
- With spec decode (DFlash2) the rejection sampler decides. That belongs to Phase 6; the parity reference runs without spec decode (A2).

### Not on the route

- Watermarking (`GPUWatermarkSampler`, only with `watermark_config`) and `trace_replay` are off.
- Structured outputs (grammar via xgrammar) go through the scheduler. The assignment does not name them; they are not part of Phase 3.

## 3. Stopping criteria

- **Engine** (`v1/core/sched/utils.py`, `check_stop`), after every token, in this order:
  1. eos;
  2. `stop_token_ids`;
  3. `max_model_len` or `max_tokens`;
  4. what follows below is only checked from `min_tokens` on;
  5. `repetition_detection`.

  The runner has read eos and stop tokens from the configuration since Phase 2 already (`vllm-runner/src/stop.rs`).
- **Stop strings** (`stop`, `include_stop_str_in_output`): these are not checked by the engine but by the detokenizer in the API server (`v1/engine/detokenizer.py`, `output_processor.py`), on the decoded text. This needs a tokenizer and a detokenizer. According to [ARCHITECTURE.md](ARCHITECTURE.md) section 4, they come with the server in Phase 5.

## 4. KV variants and quant routes of the Qwen4-35B-A3B family

| Route | Weights | KV | Hardware of the reference | Checkpoint on ki-rig | runnable on ki-rig |
|---|---|---|---|---|---|
| Phase 2 route | NVFP4 | FP8 | 2 × 2080 Ti | yes (45 GB) | yes, done |
| `2xT10/…/nvfp4/dflash2-nvfp4kv-1x208K` | NVFP4 | NVFP4 | 2 × T10 | yes, the same | presumably yes: same SM75, more memory per card |
| `2xT10/…/int4/dflash2-fp8kv-1x420K` | INT4 W4A16 (AutoRound, `compressed-tensors`) | FP8 | 2 × T10 | no | presumably yes, after download |
| `4xT10/…/fp8/…` | FP8 | FP8 | 4 × T10, TP4 and DCP2 | no | no: needs four GPUs |

What the variants require in the port:
- **NVFP4 KV:**
  - The route sets `VLLM_QWEN4_NVFP4_KV=1` and `VLLM_QWEN_AUDIT_COMPACT_KV=1`. The QSA long-term K/V is then in E2M1 with one E4M3 scale per 16 values, in separate pools for QSA history and bounded model state.
  - New are the KV layout, the write and read kernels and the chunks of 2 048 tokens.
  - The Triton variants of this route are missing from the AOT recipe; they need a recording of their own.
- **INT4 W4A16:** loader and conversion for `compressed-tensors`, different GEMM and MoE kernels, an AOT recording of its own.
- **FP8 weights:** loader and FP8 kernels. The route itself is TP4/DCP2, so Phase 4.

TurboQuant (`turboquant_4bit_nc`, `turboquant_k8v4`) is used by no Qwen4 route, only by Qwen3.8-27B. After the scope decision of 2026-12-19 (first family Qwen4-35B-A3B) it is therefore not part of Phase 3. A pure INT8 KV does not exist in the profiles (FINDINGS-PHASE0, section 5).

## 5. Open questions

1. **Criterion for sampled tokens.** With a seed, Gumbel tokens are reproducible and can be compared exactly. Without a seed the result depends on the random sequence since the server start: numpy seeds and torch's CUDA generator.
   - Option A: exact without a seed too. For this the port replicates the numpy sequence (MT19937, `randint`) and torch's Philox offsets, including everything that consumes randomness at startup.
   - Option B: exact only with a seed. Without a seed the following applies:
     - bitwise equal processed logits before the selection;
     - a golden test of the FlashInfer selection with fixed seed and offset;
     - a statistical check of the distribution.
2. **Stop strings.** In Phase 3 with a detokenizer of its own, or in Phase 5 with the server. In Phase 3 the engine's criteria would then come.
3. **Substitute hardware.** In the reference, NVFP4 KV and INT4 run on 2 × T10. Both can presumably be checked on ki-rig against the reference, which runs there with the parameters of the T10 route in `safe` mode without spec decode. The status would then be "parity measured on 2 × 2080 Ti, not validated on 2 × T10".
4. **Checkpoints.** INT4 W4A16 (`ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound`) and FP8 (`Qwen/Qwen4-35B-A3B-FP8`) are missing on ki-rig. The sizes are not yet known; the NVFP4 checkpoint has 45 GB, 570 GB are free. The FP8 route needs four GPUs. Without a checkpoint the kernels can only be checked individually against the reference.

## 6. Decisions (2026-12-20)

| Question | Decision |
|---|---|
| Criterion for sampled tokens | Exact only with a seed (Gumbel path). Without a seed: processed logits bitwise equal, golden test of the FlashInfer selection with fixed seed and offset, statistical check of the distribution. |
| Stop strings | Phase 5, with tokenizer and detokenizer. Phase 3 brings the engine's stopping criteria. |
| Substitute hardware | NVFP4 KV and INT4 W4A16 are checked on ki-rig against the reference: the T10 route with its parameters in `safe` mode, without spec decode. Status then "parity measured on 2 × 2080 Ti, not validated on 2 × T10". |
| Checkpoints | Only INT4 W4A16 is downloaded. The FP8 weights are checked kernel by kernel without a checkpoint; status "not validated". |

## 7. Build plan

Evidence on the randomness: the parity server of Phase 2 ran with `seed=0` (server log `p2-ref-a`, "Initializing a V1 LLM engine").

### Sampler kernels in the AOT recipe

The recording `c3-parity` already contains most sampler kernels, because its workload queries the sampling paths of the API:
- `_temperature_kernel`, `_min_p_kernel`;
- `_bincount_kernel`, `_penalties_kernel`, `_bias_kernel`, `_bad_words_kernel`;
- `_topk_topp_kernel`, `_gumbel_sample_kernel`, `_gumbel_combine_kernel`;
- `_topk_log_softmax_kernel`, `_ranks_kernel`, `_prompt_logprobs_token_ids_kernel`.

Missing are:
- **Split kernels for top-p without top-k** (`_topp_sb_stats_kernel`, `_topp_sb_step_kernel`, `_topp_sb_mask_kernel`). `apply_top_k_top_p_triton` takes them for top-p without top-k with up to 64 requests. On FP8 KV such a request without a seed ends up on the FlashInfer path, which is why they did not occur in the recording. With a seed or on NVFP4 KV (FlashInfer sampler off) they run.
- **Thinking budget** (`_thinking_budget_kernel`, `_load_effective_token`, `_update_committed_marker_cache_kernel`): the workload sets no `thinking_token_budget`.
- **`_fill_logprob_token_ids_kernel`:** the workload queries no `logprob_token_ids`.

### Building blocks

| # | Building block | Approach in the port | Check |
|---|---|---|---|
| 1 | Extend the recording | Extend the workload with cases with a seed for top-p, top-k, both and `min_p`, plus `thinking_token_budget` and `logprob_token_ids`; run `c4-sampling` in `parity` mode | Specializations byte for byte equal to the reference, as in Phase 1 |
| 2 | Sampling parameters and states | Port of `SamplingParams` (only the fields of the sampler and the engine) and `SamplingStates` including the default values from `generation_config.json` | Unit tests against the Python values |
| 3 | Logits processors | Port of the Python wrappers of `logit_bias`, penalties, `bad_words` and thinking budget; the Triton kernels come from the AOT cache | Golden test per stage against the reference in the image, bitwise equal |
| 4 | Temperature, `min_p`, top-k/top-p | Wrappers of `_temperature_kernel`, `_min_p_kernel` and `apply_top_k_top_p_triton` with buffer and table cache | Golden test, bitwise equal |
| 5 | Selection | Gumbel with seed and position (extension of Phase 2); FlashInfer path via the AOT module `sampling` with its own Philox state (seed, offset) like torch's CUDA generator | Gumbel: tokens exact. FlashInfer: golden test with fixed seed and offset, bitwise equal |
| 6 | Logprobs | `logprob_token_ids` and `prompt_logprobs` in addition to Phase 2 | Golden test, bitwise equal |
| 7 | Stopping criteria of the engine | `check_stop` with eos, `stop_token_ids`, `max_tokens`, `max_model_len`, `min_tokens`, `repetition_detection` | Unit tests following the Python code |
| 8 | Parity with sampling | Run of the reference with sampled requests with a seed, twice with a restart (determinism); run of the port with the same requests. Without a seed: processed logits and distribution | Tokens exact with a seed up to 2 048 tokens of context; above that as in A6 |
| 9 | NVFP4 KV | T10 route on ki-rig: recording of its own, separate KV pools, write and read kernels in E2M1/E4M3 | as in Phase 2: module outputs, then 50 prompts |
| 10 | INT4 W4A16 | Loader for `compressed-tensors` (AutoRound), conversion like the reference, recording of its own | as in Phase 2 |
| 11 | FP8 weights | Loader and kernels without a checkpoint | Golden tests of the kernels with synthetic weights; status "not validated" |

### Result of building block 1: recording c4

Run `c4-sampling` (2026-12-20) in `parity` mode, only the workload phases `sampling` and `chat` (new option `--phases`): 34 requests, all answered.
- **Pitfall:** The route sets `--generation-config auto`. A request that does not set `top_k` or `top_p` therefore gets `top_k` 20 and `top_p` 0.95 from the checkpoint, also via the Completions API. Top-p alone requires `top_k=0`. A first run without that did not reach the split kernels. The same rule applies later to the parity requests.
- **New variants:** 8, all byte-identical to the reference cache (`build.py --require-reference`):
  - `_topp_sb_stats_kernel`, `_topp_sb_step_kernel` (2), `_topp_sb_mask_kernel` and one further variant of `_topk_topp_kernel`;
  - `_thinking_budget_kernel` and `_update_committed_marker_cache_kernel` (the thinking budget is active on the route);
  - `_fill_logprob_token_ids_kernel`.

  The recipe now has 289 specializations in 84 kernels. Humming stays at the same 25 kernels.
- **Full build of the route:** 8433 variants, 8144 of them added.
  - `tests/triton_cache.rs`: 8430 select themselves, 3 are unreachable (previously 1).
  - The two new unreachable ones are artifacts of the enumeration, like the previous one: a "divisible by 16" variant for the integer parameters `BATCH_SIZE` (`_topk_topp_kernel`) and `ROUND` (`_topp_sb_step_kernel`), which Triton never specializes because of `do_not_specialize`.
- **Noted for Phase 5:** `_topk_topp_kernel` distinguishes batch size 1 from larger batches. With one sequence per step the captured variants are sufficient.

### Result of building blocks 2 to 7

The port is in `rust/crates/vllm-model/src/sampler/`, one module per file of the reference (`params`, `states`, `logit_bias`, `penalties`, `bad_words`, `thinking_budget`, `gumbel`, `topk_topp`, `flashinfer`, `logprob`). `sampler.rs` puts the stages together in the order of `Sampler.sample`. `check_stop` is in `rust/crates/vllm-runner/src/stop.rs`.

**Golden test** `crates/vllm-model/tests/sampling.rs` against `rust/parity/sampling_golden.py`, run `p3-golden` (2026-12-20, ki-rig, GPU 0):
- The script drives the reference's own sampler in the reference image: `Sampler` with `RequestState`, the runner's `post_update` takes over the token. Inputs are float16 logits over 248 320 tokens, randomness with a fixed seed. 23 cases with 5 steps each, one request per step.
- The cases follow the c4 recording, so that all specializations are in the recipe:
  - greedy with 5 and 20 logprobs;
  - penalties (repetition; presence and frequency);
  - temperature;
  - top-p alone, top-k alone, both, `min_p`, each without and with a seed;
  - logit bias, `allowed_token_ids`, `min_tokens`;
  - `bad_words` with a word of one and a word of two tokens;
  - thinking budget 2 (forces `</think>` in the third step);
  - `logprob_token_ids`.
- The cases without a seed run once with the FlashInfer path (like FP8 KV) and once with the Gumbel path (like NVFP4 KV).
- In addition there are:
  - prompt logprobs over two chunks: 1100 rows, `prompt_logprobs=20`, logits = `hidden * base`;
  - the next prompt tokens of a prefill (`get_prompt_logprobs_token_ids`).
- Compared per step are:
  - the logits after processing, before top-k/top-p;
  - the logits that were sampled from;
  - the token;
  - the logprobs (IDs, values, rank);
  - on the FlashInfer path, the generator state afterwards.
- **Result:** all 409 recorded outputs bitwise equal. The test also checks that it has compared every recorded output.
- **Cross-check:** without the reference's seed, the Gumbel cases without a seed deviate (21 deviations in 5 cases).

**Deviations, deliberate and documented:**
- **Requests without a seed:** The port draws the Gumbel seeds with SplitMix64 from the engine seed, not with numpy `randint`. It keeps the Philox state for FlashInfer (seed, offset) itself. The golden test therefore takes over the reference's seed and generator state (decision 1). The offset grows as in the reference by 32 per step with one request.
- **Prompt logprobs:** The computation paths are ported and checked. Integration into the runner needs the hidden states of all prompt positions and follows in Phase 5.
- **Stop strings:** follow in Phase 5.

**Observation, reference behavior adopted:** `_bad_words_kernel` searches for the prefix of a multi-token bad word only in the output (from `prompt_len` on), not in the prompt. A prompt that ends with the first token of the word therefore does not block the second token. That is why the golden case generates the first token in the first step.

**Stopping criteria (building block 7):** unit tests following `v1/core/sched/utils.py` cover:
- the order eos, `stop_token_ids`, length, `min_tokens`, repetition;
- `ignore_eos`;
- the pattern lengths of the repetition detection.

### Result of building block 8

**Setup.** The set `rust/parity/sampling_set.py` has 1 870 requests in three parts, in this order:
- **forced:** 20 short prompts without a seed, each with one of the nine configurations (route default, temperature 0.7 with top-p 0.9, top-k 40, `min_p` 0.05, penalties, temperature 1.3, logit bias, `min_tokens` 48, thinking budget 32). The port takes over the reference's tokens (teacher forcing) and still samples itself at every position.
- **distribution:** the raw prompt "Fruits: apple, banana," 600 times each for three configurations, one token, without a seed:
  - default (top-k 20, top-p 0.95; FlashInfer path);
  - top-p 0.9 (FlashInfer path);
  - temperature 0.8 with `min_p` 0.02 (Gumbel path).
- **exact:** the 50 prompts of Phase 2 with seed 1000 + i, the configurations in turn.

On the choice of the prompt:
- The first prompt of the distribution part ("raw-story", run `p3-smoke`) was almost deterministic: the kept set had only one token in all three configurations.
- The replacement was measured with the port from eight candidates; up to 2 048 tokens it is bitwise equal to the reference.
- The top 20 cover 0.915 of the mass, top-p 0.9 keeps 18 tokens and `min_p` 10. This makes it possible to compute the expected distribution of all three configurations from the top-20 logprobs.

**Reference.** Run `p3-sampling` (2026-12-20, ki-rig, both GPUs at 260 W) in the reference image, route and mode as in Phase 2 (A2):
- Server a with two passes, then server b after a fresh start with one pass (`rust/parity/run_sampling.sh`).
- The probe `rust/parity/sampling_probe/sitecustomize.py` records for every call of the sampler position, token, path (FlashInfer or Gumbel) and the SHA-256 of the processed logits.

**Port.** `rustport-parity --record` over the same requests, TP2, one process per rank:
- The parameters are created as in the server: `SamplingDefaults::completion_params`, then `generation_config.json`, engine seed 0, FlashInfer sampler on, thinking budget with the markers of Qwen4.
- Per step the port records path, its own token and the SHA-256 of the processed logits.

The evaluation was done by `rust/parity/sampling_compare.py`.

**Result: passed.**

| Part | Check | Result |
|---|---|---|
| exact, up to 2 048 tokens of context | tokens, logprobs and finish reason bitwise equal to all three reference runs; processed logits equal at every position | 32/32, 32/32 |
| exact, above 2 048 tokens | as in A6 (`spread.py`): top-1 at position 0 equal, port not further away than reference against reference | 18/18; furthest away 11/18 (P(≥ 11) = 0.240), parts first 3/18 (P(≥ 3) = 0.999) |
| forced | length and finish reason, top-20 logprobs bitwise equal, processed logits and path equal at every position | 20/20 |
| distribution | processed logits and path equal, no token outside the kept set, homogeneity of port against reference | 3/3; see below |

**Determinism of the reference:**
- **With a seed:** The 32 requests up to 2 048 tokens are bitwise equal across both passes and the restart. The 18 above that already deviate in the prefill logits (position 0), as in Phase 2.
- **Without a seed:** The freshly started server b gives the same tokens as a in the first pass, 20/20 for forced and 1 800/1 800 for distribution. The second pass on the same server is at chance level (0/20 and 408/1 800).
- This confirms section 2: the seeds and the Philox state depend only on the sequence of requests since the start. The trial run at startup does not shift them, because `gpu_worker.py` sets the seed anew afterwards.

**Distribution without a seed** (600 requests each):

| Configuration | Path | kept set | fit reference (p) | fit port (p) | homogeneity (p) | port equal when shifted by k requests |
|---|---|---|---|---|---|---|
| Default | FlashInfer | 14 tokens | 0.765 | 0.769 | 1.000 | k = 8: 592/592 |
| Top-p 0.9 | FlashInfer | 18 tokens | 0.444 | 0.436 | 1.000 | k = 8: 592/592 |
| Temperature 0.8, `min_p` 0.02 | Gumbel | 10 tokens | 0.920 | 0.908 | 0.913 | chance level (192/592) |

**Finding: the FlashInfer path matches the reference token for token even without a seed.**
- Port and reference sample from the same Philox stream: seed 0, offset 32 per step.
- After every request that ends on a stop token, the reference computes one more step; this comes from asynchronous scheduling. It discards that step's token, but its call of the sampler still advances the offset.
- Before the distribution part there were eight such calls on the FlashInfer path. Shifted by exactly these eight requests, the port's tokens are equal to the reference's, 592/592.
- The forced part fits this: up to the first such step (after "sheep"), the port itself samples the same token as the reference at all 2 211 positions of the first six FlashInfer requests. After that the offset is shifted.
- On the FlashInfer path the homogeneity test therefore compares two slices of the same stream, not independent samples. What is meaningful there are the shift and the goodness-of-fit tests per side.
- The Gumbel path without a seed draws different seeds in the port (SplitMix64 instead of numpy, decision 1). There the distribution is sampled independently and is equal (p = 0.913).

**Deviations, deliberate and documented:**
- **Extra step after the stop:** The port's runner stops synchronously and does not compute it. Whether the port replicates it is decided with the scheduler in Phase 5. Nothing changes for decision 1.
- **`bad_words`:** The parity runner rejects requests with `bad_words`, because converting them into tokens needs the server's tokenizer (Phase 5). The stage itself is checked in the golden test.

**Checks on ki-rig:** `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings` and `cargo test --workspace` are green: 116 tests. Among them are the greedy parity tests of Phase 2, which now run through the runner with the sampler.

### Finding building block 9: the launcher blocks NVFP4 KV outside of `fast` with DFlash2

Checked on 2026-12-20 on ki-rig with `launcher.sh --print-config` of the reference copy (v0.3.5-post8). Profile `2xT10/qwen4-35b-a3b/nvfp4/dflash2-nvfp4kv-1x208K-text-image.env`, TP2:

| Mode | Spec decode | Result |
|---|---|---|
| `safe` | off | rejected: "NVFP4 KV requires Qwen4 NVFP4, SM75 TP2 x PP1, fast mode and DFlash2 n=7." |
| `safe` | DFlash2 n = 7 | rejected, same message |
| `fast` | off | rejected, same message |
| `fast` | DFlash2 n = 7 (`Qwen4-35B-A3B-Dflash2`) | accepted: CUDA graphs `FULL_DECODE_ONLY`, `--kv-cache-dtype fp8` plus `VLLM_QWEN4_NVFP4_KV=1`, chunks of 2 048 tokens |

- **Where the block comes from:** It is only in the launcher (`launcher.sh`, check before the start). The Python code in the image requires neither `fast` nor spec decode:
  - `qsa.py` switches the QSA layers to `nvfp4` when `VLLM_QWEN4_NVFP4_KV=1`.
  - `kv_cache_planning.py` requires for the compact pools SM75, PP1, the V2 runner, the BLNHC layout, no expandable KV and no fixed block budget.
- **How the reference checked the route:** The route's README names tests on 2 × T10 with DFlash2 n = 7 and FULL-decode graphs, nothing else.
- **INT4 (building block 10) is not affected:** Its profile starts in `safe` mode without spec decode (`--enforce-eager`, graphs off).
- **Consequence for the build plan:** The parity reference according to A2 (same route, `safe`, without spec decode) cannot be started with the launcher for NVFP4 KV. The acceptance criterion of building block 9 cannot be reached this way; the procedure needs a decision.

**Decision (2026-12-20): bypass the block, only in the parity copy.**
- `rust/parity/allow_nvfp4kv_safe.sh` adds the switch `RUSTPORT_ALLOW_NVFP4_KV_SAFE=1` to the copy `~/rustport/ref-fork`. With it, `launcher.sh` skips this one check. The production checkout stays untouched.
- `rust/parity/routes.sh` selects the route via `RUSTPORT_ROUTE` (`fp8kv` as before, `nvfp4kv` new). `server.sh` and `kernels-aot/capture/capture.sh` read it there.
- With the switch, the launcher accepts the route in `safe` mode without spec decode: eager, `--kv-cache-dtype fp8` plus `VLLM_QWEN4_NVFP4_KV=1`, `VLLM_QWEN_AUDIT_COMPACT_KV=1`, V2 runner, FlashInfer sampler off, chunks of 2 048 tokens, `max_model_len` 208 896.
- Status of the results: "parity measured in `safe` without spec decode; the reference's launcher does not allow this setting". The comparison with the approved setting (`fast`, DFlash2, graphs) follows in Phase 6.

**What NVFP4 KV changes in the reference's code** (image, `models/qwen4_exp/nvidia/`, `v1/core/kv_cache_planning.py`):
- **Main layer of the QSA:** `qsa.py` sets the KV type of the QSA main layer to `nvfp4`. One row per head has 2 × (128 + 16) bytes: K and V as E2M1, one E4M3 scale per 16 values.
- **Writing:** `_store_nvfp4` (Triton) instead of `reshape_and_cache_flash`.
- **Reading:** the same `_qsa_sparse_paged_gqa_splitk_kernel` with `NVFP4=True`, without K/V scales. The softmax scale is `head_dim^-0.5`, the output scale 1.
- **Only in `fast`:** the short prefill (`qsa_short_prefill`, `unpack_nvfp4_rows`) and the WMMA path (`VLLM_SM75_QSA_ATTN_CUDA`). Neither runs in `safe`.
- **KV partitioning:** With `VLLM_QWEN_AUDIT_COMPACT_KV=1`, `_get_compact_qsa_configs` plans every KV group as a pool of its own:
  - its own page size and its own block count `1 + max_num_seqs · cdiv(max_memory_usage, page_size)`;
  - the pools lie one after another in one buffer, the QSA history last;
  - each group has its own `BlockPool` and its own zeroer.
  - With NVFP4 the history gets no leftover memory, so the block counts depend only on the configuration.
  - Server log of the recording: block size 2 112 tokens, eight groups, page sizes [6 488 064 × 5, 1 081 344, 11 200, 7 434 240] bytes, block counts (2, 2, 2, 2, 2, 2, 2, 100), together 810 489 728 bytes.

**Plan:**
1. Recording `c5-nvfp4kv` in `parity` mode, from it the AOT recipe of the route `routes/2xT10/qwen4-35b-a3b/nvfp4/dflash2-nvfp4kv-1x208K-text-image`.
2. Tape run of the route for the module tests.
3. Port:
   - KV type of the QSA main layer in `vllm-model` (writing, reading, row width);
   - compact layout, pools and zeroer per group in `vllm-runner`;
   - route parameters (`max_model_len`, chunk size, KV type) in the parity runner.
4. Module tests against the tape, then the 50 prompts as in Phase 2. Prompts above 208 896 tokens are dropped.

### Result of building block 9

Status: "parity measured in `safe` without spec decode; the reference's launcher
does not allow this setting", measured on 2 × 2080 Ti, not validated on
2 × T10.

**Recording and kernel recipe** (run `c5-nvfp4kv`, `parity` mode):
- 110 requests, none with an error. The long-context phase leaves out prompts
  above 208 896 tokens; the longest ran with 208 832 + 32 tokens.
- Recipe `kernels-aot/routes/2xT10/qwen4-35b-a3b/nvfp4/dflash2-nvfp4kv-1x208K-text-image`:
  114 Triton specializations in 61 kernels, all byte-identical to the
  reference cache.
  - The only new kernel is `_store_nvfp4`.
  - 19 specializations of known kernels are added because of different page
    strides, among them 6 of the split-K kernel with `NVFP4=True`.
- Humming: the same 25 kernels as the FP8 KV route. The MoE tables from the
  tape are also the same.
- `kernels-aot/build.sh` builds 136 Triton variants (22 of them added) and
  the 25 Humming cubins to `target/aot-nvfp4kv`. The 114 captured variants
  and the 25 cubins are byte-identical to the reference.

**Tape run** `p3-tape-nvfp4kv`, with chunks of 2 048 tokens:
- short-sky-blue: 4 steps, with module dumps.
- medium-04: 2 689 tokens, 2 chunks and 3 decodes. The first run had recorded
  only 4 steps, as in the FP8 KV route with chunks of 4 096. The replay test
  found this ("the forward selects more often than the tape recorded"), so the
  tape was run again with 5 steps.
- raw-repeat-9k: 9 280 tokens, 5 chunks and 2 decodes.
- very-long-64k: recorded from chunk 31 of 32.

**Port:**
- `vllm-model`:
  - `KvCacheDtype` (`Fp8`, `Nvfp4`) determines the row width of the QSA main
    layer: 512 or 288 bytes per token and head.
  - Writing via `_store_nvfp4`, reading via the split-K kernel with
    `NVFP4=True`, scales `head_dim^-0.5` and 1.
  - `Pages` describes a pool of pages in a byte buffer. The state views of
    GDN, PLE and QSA take their pool instead of the whole buffer.
- `vllm-runner`:
  - `route.rs` holds the parameters of the two parity routes.
  - `KvPlan::Compact` places one pool per group one after another, the QSA
    history last. Each pool has `1 + max_num_seqs · cdiv(demand, page)`
    blocks: 2 per state group, 100 for the history.
  - `BlockPools` hands out the block IDs per pool, and one zeroer per group
    zeroes only attention layers. The port never zeroes the ring, like the
    reference in `safe` (finding below).
  - The test `compact_layout_matches_the_nvfp4_server_log` checks the layout
    against the server log: page sizes, block counts and 810 489 728 bytes.
  - `rustport-parity --route nvfp4kv` selects the route.
- The reference client leaves out prompts above the route's `MAX_MODEL_LEN`
  (`reference.py --max-model-len`). This drops very-long-256k, and the set
  has 49 prompts.

**Finding in the first test run: no zeroing of block 0 during warmup.**
- After creating the KV buffer, the port zeroed block 0 of every group, like
  `KVBlockZeroer.warmup`. On the NVFP4 route this required for the ring a
  variant with `BLOCK_SIZE` 512 that is missing from the recipe.
- The reference calls `warmup` only from `warmup_kernels`. That does not run
  with `enforce_eager`: the server log reports "disabling … JIT kernel
  warmup". So in `safe` the reference starts without this zeroing. The buffer
  is zeroed anyway (`torch.zeros`).
- The port therefore zeroes nothing at startup any more. It creates the ring
  zeroer like the reference but never starts it: ring blocks are not in
  `new_block_ids_to_zero`. For the FP8 KV route the zeroing was a numerically
  neutral call of the same variant.
- The warmup of the modes with graphs comes in Phase 6.

**Module test** `runner_modules_match_the_nvfp4_tape`
(`vllm-runner/tests/modules.rs`):
- The runner generates short-sky-blue on the compact pools. Per step the test
  compares every module output with the dumps of the tape.
- Result on both ranks: all outputs bitwise equal, 748 modules in the prefill
  and 718 each in the three decodes, logits included. The tokens are the
  served ones.

**Runner and replay against the tape** (`tests/runner.rs`, `tests/replay.rs`):
- `runner_reproduces_the_nvfp4_tape_run`: the four prompts give the served
  tokens. Up to 2 048 tokens the logprobs are also bitwise equal, above that
  A6 applies.
- `runner_reproduces_the_nvfp4_tape_run_with_its_block_selections`: with the
  recorded selections (40, 50 and 70), short-sky-blue, medium-04 and
  raw-repeat-9k are bitwise equal on both ranks, tokens and logprobs.
- GPU tests of one test file now run one after another (`support::gpus()`).
  In parallel the memory was not enough: one rank aborted with CUDA OOM, the
  other hung in the all-reduce.
- Full workspace check: fmt, clippy with `-D warnings`, 122 tests, all
  green. The tests of the FP8 KV route run unchanged.

**Parity set** (2026-12-20/21, `~/rustport/p3-nvfp4kv-runs.sh`): 49
prompts, without very-long-256k.
- Reference A (`p3-nvfp4kv-ref-a`, two passes on one server) and B
  (`p3-nvfp4kv-ref-b`, after a restart):
  - A1 against A2 and A1 against B: up to 2 048 tokens of context all 32
    prompts bitwise equal;
  - above that all 17 spread against themselves, as on the FP8 KV route
    (A6). Equal tokens: 9 398 and 9 539 of 11 096, respectively.
- Port (`rustport-parity --route nvfp4kv`) over the requests of A1, check
  with `spread.py` against A1, A2 and B:
  - up to 2 048 tokens: 32/32 bitwise equal to every reference run;
  - above that: 17/17 within the spread range. The top-1 token at position 0
    equals every reference run in all 17. By `dlogp0` the port is the
    furthest run in 7 of 17 prompts; for one further sample 8.5 would be
    expected (P(≥ 7) = 0.83). It parts first in 1 of 17 prompts.
  - `result=PASS`.
- Results on ki-rig: `~/rustport/parity/p3-nvfp4kv-ref-{a,b}/`,
  `~/rustport/src/rust/target/parity/p3-nvfp4kv-port.jsonl`, comparison in
  `~/rustport/logs/p3-nvfp4kv-compare.txt`. Not checked in.

**This completes building block 9.** Status: "parity measured in `safe`
without spec decode; the reference's launcher does not allow this setting",
on 2 × 2080 Ti; not validated on 2 × T10. Still open for Phase 6:
- the comparison with the approved setting (`fast`, DFlash2 n = 7,
  FULL-decode graphs);
- the short prefill and the WMMA path of the NVFP4 QSA, which run only in
  `fast`;
- the zeroing of block 0 during JIT warmup.

### Result of building block 10

**Reference:**
- The reference's model folder (`~/rustport/models/Qwen4-35B-A3B-W4A16-AutoRound-parity`) contains hard links to weights and configuration of the INT4 download. In addition there are the four `.py` files of the NVFP4 checkpoint, byte-equal to those of the download. No code from the download runs.
- **Deviation `GPU_UTIL=0.95` instead of 0.9685** (`parity/routes.sh`, `PARITY_SETS`):
  - With the profile value the recording aborted with CUDA OOM at the first prefill over about 3 000 tokens:
    - run `c6-int4-oom`, standard allocator, at len-3000;
    - run `c6-int4-oom-expandable`, `expandable_segments`, at len-4063 in `ple_gate`.
    - At the abort PyTorch held 20.64 GiB.
  - A diagnosis without a tape with repeating token IDs ran through at 2 047, 3 000 and 4 096 tokens (21 656 to 21 952 MiB). The PLE probably occupies less memory with repeating n-grams.
  - All profiles of this model for 2 × 2080 Ti use 0.95 with chunks of 4 096. The profile value is set for 2 × T10.
  - The value only changes the size of the KV cache. At 0.95 the reference reports 9.28 GiB of KV memory, 1 686 176 tokens (4.01 ×) and 819 blocks.
  - The decision was made during the autonomous work; it is pending confirmation.

**Recording and kernel recipe** (run `c6-int4`, `parity` mode):
- 111 requests, none with an error. The longest prompt had 419 936 tokens.
- Recipe `kernels-aot/routes/2xT10/qwen4-35b-a3b/int4/dflash2-fp8kv-1x420K-text-image`:
  - 114 Triton specializations in 60 kernels, all byte-identical to the reference cache.
  - Compared with the FP8 KV route, 10 specializations have different constants:
    - `moe_fused_mul_sum` with `already_weighted=False`;
    - three QSA kernels with 200 instead of 498 history blocks, from the smaller `max_model_len`.
  - 59 Humming kernels. In addition there are the dispatch tables from the tape run (6 800 MoE calls from 34 tapes):
    - MoE w13 with 10 rows, w2 with 12 and process_input with 4;
    - new `dense-tables.json` for the INT4 linear layers: 2048 × 2048 with 16 rows (GDN `out_proj`, QSA `o_proj`), 4608 × 2048 with 31 (QSA `qkv_proj`) and 6144 × 2048 with 39 (GDN `in_proj_qkvz`).
  - The dense tables have more than 64 values. The tape hook therefore records the `configs` of the Humming calls in full (`parity/tape/sitecustomize.py`). `moe_tables.py --dense-out` writes them.
- `kernels-aot/build.sh` builds 136 Triton variants (22 added) and 59 Humming cubins to `target/aot-int4`. The 114 captured variants and the 59 cubins are byte-identical to the reference.

**Tape run** `p3-tape-int4`, with chunks of 4 096 tokens:
- short-sky-blue: 4 steps, with module dumps. Compared with NVFP4, 10 dumps of `self_attn.indexer.index_qk_proj` are added.
- medium-04 (2 689 tokens) with 4 steps, raw-repeat-9k (9 280 tokens) with 5 steps, very-long-64k from step 15 (the first 14 steps not recorded).

**Port:**
- `quant.rs`: reads `quantization_config`. `compressed-tensors` is accepted only in the form of this checkpoint: exactly one group for `Linear` (int4, symmetric, groups of 128, `pack-quantized`, without activation quantization); further groups only for `mtp.`. Plus the `ignore` list.
- `linear.rs`: `Linear` is either fp16 (`ops::linear`) or INT4 via `humming::launch_kernel` with the dense table of the layer shape, like `apply_humming_linear`.
- Loader (`weights.rs`):
  - Conversion like `convert_linear_layer_to_humming_standard`: uint4 words via `WeightRepack` (4 bit), group scales via `permute_group_scales`.
  - Column and row sharding of the packed words and the scales.
  - The INT4 experts have no second scale.
  - It is checked layer by layer that `config.json` and the tensors say the same. Every INT4 layer must contain the code 0 (−8). Without it the reference would convert to float4e0m3; the port then aborts.
  - The scale of the n-gram table is stored as bf16 in the INT4 checkpoint. The reference copies it into its float32 parameter, and so does the port.
- QSA: q/k/v in INT4 means `qkv_proj` without the indexer. `index_qk_proj` stays a separate fp16 layer.
- MoE: The INT4 experts apply the router weights only in the sum. The w2 GEMM gets no row scale, and `moe_fused_mul_sum` runs with `already_weighted=False`. Only the NVFP4 oracle requires `use_routed_output_scale`.
- `HummingDispatch` holds the MoE and the dense tables of a route.
- `Route::INT4` (819 blocks, 420 000 tokens, chunks of 4 096); `rustport-parity --route int4 --model-dir …`.

**Finding: the INT4 reference is not deterministic.**
- A second tape run (`p3-tape-int4-b`), module by module against the first:
  - In the prefill of short-sky-blue, `layers.1.mlp.experts` deviates first: 7 324 of 57 344 elements, at most 1.2e-4. From there on almost all modules deviate, 813 of 888 tensors.
  - In the decodes the GDN state carries the deviation on.
  - The greedy tokens of both runs are equal for all four prompts. The top-20 logprobs are up to 1.33 apart.
- Cause according to Humming's code: the w13 GEMM of the experts splits K across several CTAs (stream-K, `use_stream_k`). The first part of a tile writes its partial sum into the fp16 output, the others add theirs to it. The result of a row therefore depends on where its tile is split.
- Which tile a row falls into follows the order of an expert's rows from `moe_align_block_size`. That this order changes between runs is the most likely cause; it has not been measured on its own.
- Port against tape shows the same picture: first `layers.1.mlp.experts`, 6 879 elements, at most 1.2e-4.

**Check in the port:**
- `int4_weights_match_reference`: 976 tensors per rank against the weights manifest of the tape, bitwise equal. This includes the repacked INT4 weights and the permuted scales.
- `runner_modules_match_the_int4_tape` feeds every module with the inputs of the tape: every output is compared and then replaced by the dump.
  - Result: all outputs are bitwise equal, except the experts in the prefill. There 36 of the 40 layers deviate, at most 8.3e-4 relative to the maximum magnitude. The bound in the test is 2^-8.
  - The experts of the decodes are bitwise equal.
- `runner_reproduces_the_int4_tape_run`: the four prompts give the served tokens. The logprobs are not compared, only reported: at most 0.27 to 1.29 per token, in the range of the two reference runs.
- There is no replay test for INT4: the recorded block selections do not remove the spread of the experts.

**Parity set** (2026-12-21, `p3-int4-runs.sh`, 50 prompts, `parity` mode with the parameters of the route):
- Reference A with two passes on one server, B after a restart with one pass, then the port over the requests of A1.
- The reference does not reproduce itself even below 2 048 tokens:

  | Pair | equal tokens | largest Δlogprob |
  |---|---|---|
  | A1 – A2 | 2 975 / 11 417 | 6.74 |
  | A1 – B | 3 115 / 11 417 | 5.65 |
  | A2 – B | 2 749 / 11 533 | 9.10 |
  | A1 – Port | 3 086 / 11 417 | 6.45 |

  - Only raw-single is equal in all runs.
  - In short-arithmetic, short-translate-fr and short-no-thinking the reference runs already differ in the first output token.
- The criterion from Phase 2, bitwise equal up to 2 048 tokens, therefore cannot be reached on this route. `spread.py` with budget 2 048 finds 1 of 32 prompts bitwise equal, raw-single.
- With `--budget 0` every prompt is checked the way A6 checks the prompts above 2 048 tokens. Result: **PASS**.
  - The top-1 token at position 0 equals all reference runs in 47 of 50 prompts. The three others are the ones above, in which the reference runs already differ.
  - By Δlogprob at position 0 the port is furthest from the references in 25 of 50 prompts. For one further sample of the reference, 25 would be expected.
  - In 5 of 50 prompts the port is the first to part from the other runs.

**Status building block 10:** "parity measured on 2 × 2080 Ti, not validated on 2 × T10". Measured: the port lies within the spread of the reference, at every context length. It cannot be bitwise equal, because the reference itself is already not deterministic. Two points still need confirmation:
1. The deviation `GPU_UTIL=0.95` (see above).
2. For INT4 the criterion "within the spread" also applies below 2 048 tokens. A6 provides for this only above 2 048 tokens.

### Result of building block 11

**Status: not validated.** There is no FP8 checkpoint on the test machine. Checked is the kernel path of the experts against golden data of the reference on synthetic weights.

**What the FP8 checkpoint quantizes:**
- The source is its `config.json`. It was read on the public model page; nothing was downloaded.
  - `quant_method: fp8`, `activation_scheme: dynamic`, `weight_block_size: [128, 128]`.
  - `modules_to_not_convert` has 809 entries and names all linear layers of the text model except the routed experts: `lm_head`, embedding, the projections of GDN, QSA and indexer, router, shared expert, HC, PLE, vision and MTP.
- So only the routed experts are FP8. Everything else stays BF16.
- Routes with this checkpoint exist only for 4 × T10 (`profiles/4xT10/qwen4-35b-a3b/fp8`): TP4 with DCP2, chunks of 4 096. A rank has 128 of the 512 intermediate channels.

**Path of the reference on SM75** (according to the code of v0.3.5-post8):
- `Fp8Config` takes `ignored_layers`, otherwise `modules_to_not_convert`. Block quantization requires dynamic activations. The minimum capability is 75.
- Backend: Triton FP8 needs `supports_fp8()`, so SM89. `prioritize_humming` puts Humming ahead of Marlin; the launcher sets `VLLM_SM75_PREFER_HUMMING=1` for this. The golden run has confirmed `Fp8MoeBackend.HUMMING` with `HummingIndexedExperts`.
- `VLLM_HUMMING_INPUT_QUANT_CONFIG` is empty, so the activations stay FP16 (W8A16).
- Conversion (`Fp8WeightSchema._convert_humming`, `transform_humming_tensors`):
  - The weights are read as int32, four codes per word, and repacked with `weight_repack_nk<8, 16, …>`.
  - The float32 block scales are repeated over the 128 rows of their block and converted to FP16. This turns them into group scales over 128 inputs, transposed and permuted per 64 channels as with INT4.
- `use_routed_output_scale` exists only for float4e2m1. The w2 GEMM therefore applies no router weights, `moe_fused_mul_sum` runs with `already_weighted=False`, and stream-K stays on, as with INT4.
- This checkpoint has no dense FP8 layers (`Fp8LinearMethod`, Marlin on SM75).

**Port** (commit a13cf5c331):
- `quant.rs`: `WeightQuant::Fp8Block` with the exception list like `Fp8Config`. `ExpertFormat` distinguishes NVFP4, INT4 and FP8.
- `humming.rs`: `WeightRepack` for 4 and 8 bit. The bit width follows from the checkpoint.
- `weights.rs`:
  - `load_fp8_experts` loads like `FusedMoE` with TP: w13 as gate rows, then up rows of the rank's share, w2 as columns of the rank's share, the block scales in whole blocks.
  - `fp8_experts` converts like the reference.
  - A dense FP8 layer aborts the loading.
- `moe.rs`: router weights in the w2 GEMM only for NVFP4.

**Golden test** (`kernels-aot/golden/`, run `fp8-experts-tp4`):
- `fp8_moe.py` builds, in the reference image, `FusedMoEFactory` with `Fp8Config` in the shapes of a TP4 rank: 256 experts, H = 2048, I = 128, top-8, `max_num_batched_tokens` 4 096.
  - Weights: synthetic, block scales down to below the smallest normal FP16 number.
  - Then the conversion of the reference and `forward_modular` for 13 cases from 1 to 4 096 tokens, twice each.
- The reference does not reproduce itself in 5 of the 13 cases (37, 512, 1 024, 2 048 and 4 096 tokens). The largest deviation of the second run is 1.2e-4 to 3.7e-4, stream-K as with INT4.
- Recipe `kernels-aot/golden/fp8-experts-tp4/humming`: 25 kernels, all byte-identical to the reference, plus the dispatch tables. The tables apply to 68 SMs, so to the 2080 Ti, not to the T10.
- `tests/fp8_experts.rs`:
  - The converted weights and scales are bitwise equal to the reference.
  - The outputs are bitwise equal in 8 of 13 cases, namely in the 8 cases in which the reference also reproduces itself.
  - In the other 5 the largest deviation is exactly that of the second reference run. Relative to the maximum magnitude this is at most 1.3e-3; the bound is 2^-8 as in building block 10.

**Assumptions, not checked:**
- ~~The tensor names in the checkpoint are `…mlp.experts.<e>.{gate,up,down}_proj.weight` and `.weight_scale_inv`.~~ Confirmed on 2026-12-21, see addendum below.
- Data types and shapes: `weight` as F8_E4M3, `weight_scale_inv` as F32 `[N/128, K/128]`. The index names only names and files; data type and shape are only in the headers of the weight files.
- The loader as a whole has not run for lack of a checkpoint. Checked are conversion and kernel path from the loaded parameters on.

**Addendum 2026-12-21: tensor names from the index** (after completion of Phase 3, approval with the Phase 4 plan):
- Source: `model.safetensors.index.json` of `Qwen/Qwen4-35B-A3B-FP8`, revision `96ea0a8503ca`, 7 340 981 bytes, SHA-256 `2b2c439ee212…`. Nothing else of the checkpoint was downloaded. The file is on ki-rig under `~/rustport/models/Qwen4-35B-A3B-FP8-index/`, not in the repository.
- According to the index, the checkpoint has 64 361 tensors in 33 files, together 60.2 GB.
- **Routed experts:** `model.language_model.layers.<0–39>.mlp.experts.<0–255>.{gate,up,down}_proj.{weight,weight_scale_inv}`, 10 240 names each. These are exactly the names that `load_fp8_experts` reads.
- **Everything except experts and MTP:** The 1 356 names are exactly those of the NVFP4 checkpoint of Phase 2, including the 128 parts of the n-gram embedding and their `weight_scale`. Against the INT4 checkpoint only its quantized dense layers differ (`weight_packed`, `weight_scale`, `weight_shape`).
- **FP8 scales** (`weight_scale_inv`) are carried only by the routed experts and the MTP experts. There is no dense FP8 layer, so the block in `int4_layer` does not take effect. This agrees with the `config.json`.
- **MTP:** Here the experts are stored individually (`mtp.layers.0.mlp.experts.<e>.…`), in the NVFP4 checkpoint, by contrast, combined (`experts.gate_up_proj`, `experts.down_proj`). The port does not load MTP yet; this concerns Phase 6.
- TP4 itself belongs to Phase 4. The golden test computes one rank without communication.

### Order

1. ~~Building block 1 (needs GPU time).~~ Done on 2026-12-20.
2. ~~Building blocks 2 to 7, each with a golden test.~~ Done on 2026-12-20.
3. ~~Building block 8.~~ Done on 2026-12-20.
4. ~~Building block 9.~~ Done on 2026-12-21.
5. ~~Building block 10.~~ Done on 2026-12-21. The two confirmations above are still pending.
6. ~~Building block 11.~~ Done on 2026-12-21, status "not validated".

The INT4 checkpoint (revision `4ffea364`, 37 files, 42.3 GB) has been complete in `~/rustport/models/` on ki-rig since 2026-12-20, not in the production directory.

## 8. Completion of Phase 3

The user completed Phase 3 on 2026-12-21. The basis is the state of commit 918259d3b9; only documents came after that. The user did not decide three points at completion. They remain open (see below).

### Criteria from the phase plan

| Criterion | Result | Evidence |
|---|---|---|
| Sampling parameters as in the reference, with the kernel path for Gumbel, top-k and top-p | met: all 409 outputs of the golden test are bitwise equal. In the parity set the runs with a seed are bitwise equal up to 2 048 tokens (32/32), above that they lie within the spread (18/18). forced 20/20, distribution 3/3 | `vllm-model/tests/sampling.rs`, building blocks 2 to 8 |
| Stopping criteria as in the reference | met for the engine's criteria (`check_stop`). According to decision 2, stop strings come in Phase 5 | `vllm-runner/src/stop.rs`, building block 7 |
| FP8 KV (this route) | met: Phase 2 and the parity set of building block 8 run on this route | building block 8 |
| NVFP4 KV (2 × T10) | parity measured in `safe` without spec decode, on 2 × 2080 Ti: up to 2 048 tokens 32/32 bitwise equal, above that 17/17 within the spread. The reference's launcher does not allow this setting (block bypassed only in the parity copy). Not validated on 2 × T10 | building block 9 |
| INT4 W4A16 (2 × T10) | parity on 2 × 2080 Ti: the port lies within the spread of the reference at every context length (`spread.py --budget 0`: PASS). Bitwise equality is not possible because the reference itself is not deterministic. Measured with `GPU_UTIL=0.95`; this value and the criterion have been confirmed since 2026-12-23 (points 1 and 2 below). Not validated on 2 × T10 | building block 10 |
| FP8 weights (4 × T10) | not validated. Conversion and kernel path of the experts are checked against golden data of the reference: conversion bitwise equal, outputs as far as reference against reference | building block 11 |
| Routes without target hardware keep "not validated" | met: NVFP4 KV, INT4 and FP8 carry the status | building blocks 9 to 11 |
| `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test` | green over the whole workspace: 135 tests, on ki-rig in the reference container (2026-12-21) | `~/rustport/logs/p3-fp8-ws.log` |
| No `todo!`, `unimplemented!` or stub | met: no hits in `rust/` | search on 2026-12-21 |
| Proof with the same scripts as the reference | The requests come from the reference runs. Port and reference are evaluated with the same `compare.py` and `spread.py`. Phase 5 brings the HTTP server | building blocks 8 to 10 |

### Open at completion

These points were open at completion. Addendum of 2026-12-23: The user confirmed points 1 and 2 with the plan for Phase 6 ([PLAN-PHASE6](PLAN-PHASE6.md) §9, question 6). This removes the reservation for INT4.

1. **`GPU_UTIL=0.95` instead of 0.9685 for the INT4 parity route** (building block 10). With the profile value the recording aborted with OOM. The value only changes the size of the KV cache.
2. **Criterion for INT4.** "Within the spread of the reference" is to apply here below 2 048 tokens too; A6 provides for it only above that. Reason: the INT4 reference reproduces itself at no length, A1 and A2 share only 2 975 of 11 417 tokens.
3. ~~**Tensor names of the FP8 checkpoint.**~~ Done on 2026-12-21: The user approved the index with the Phase 4 plan. The names are correct (addendum to building block 11). Data types and shapes remain assumed.

### Carried over into later phases

- **Phase 4:** FP8 weights with TP4. The loader as a whole is unchecked for lack of a checkpoint (building block 11).
- **Phase 5:**
  - stop strings with tokenizer and detokenizer;
  - prompt logprobs in the runner;
  - `bad_words` from text;
  - the reference's extra step after a stop token (asynchronous scheduling).
- **Phase 6:**
  - NVFP4 KV with `fast`, DFlash2 and graphs, plus the NVFP4 short prefill and the WMMA path only for `fast`;
  - the zeroing during warmup;
  - Humming tables of the other modes.
- **Hardware:** Validation on 2 × T10 and 4 × T10 needs the target machines.
- The branch `rust-port/phase3-sampling` is not pushed.
