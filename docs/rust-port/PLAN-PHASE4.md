<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

# Phase 4 – TP4 / DCP2: plan

As of: 2026-12-21. The user approved the plan on 2026-12-21 with all proposals (section 7). Phase 4 was completed on the same day ([FINDINGS-PHASE4.md](FINDINGS-PHASE4.md), section 10). It was written without GPU runs. It is based on:
- the code of the reference v0.3.5-post8 (image `vllm-2080ti:0.3.5-post8-vllm0.34.0`): `vllm/models/qwen4_exp/`, `vllm/config/parallel.py`, `vllm/v1/attention/ops/dcp.py`;
- `launcher.sh`;
- the profiles under `profiles/4xT10/qwen4-35b-a3b/`.

What this draft says about the reference has been read from the code and not measured. It can only be measured on four GPUs.

## 1. Scope

Phase 4 concerns the six 4×T10 profiles of Qwen4-35B-A3B. All run with TP4, `DECODE_CONTEXT_PARALLEL_SIZE=2`, FP8 KV, DFlash2 and chunks of 4 096 tokens:

| Weights | Profiles | `MAX_NUM_SEQS` | `GPU_UTIL` |
|---|---|---|---|
| NVFP4 (`modelopt_mixed`) | 1×1M, 2×524K, 4×262K | 1 / 2 / 4 | 0.95 / 0.95 / 0.96 |
| FP8 (`fp8`) | 1×850K, 2×360K, 3×200K | 1 / 2 / 3 | 0.96 |

According to the profile README, the measured values of the profiles come from v0.3.5-post4. Our reference is post8.

According to [PHASE-PLAN.md](PHASE-PLAN.md): without access to 4 × T10 the phase is built and listed as "not validated".

## 2. What TP4 and DCP2 change in the reference

### 2.1 Launcher

- DCP2 presupposes TP4, PP1, FP8 KV and the KV layout `BLNHC`, plus DFlash2 or the looped Qwen4 with AR. Otherwise the launcher aborts: "This context-parallel route requires Qwen4, FP8 KV, TP4 × PP1, DCP2, BLNHC, and DFlash2 or Looped Qwen4 AR."
- ~~The 4×T10 DCP2 profiles run with static KV (`--no-enable-extensible-kv-cache`).~~ Corrected by the inventory ([FINDINGS-PHASE4.md](FINDINGS-PHASE4.md), 1.2): static KV exists only in mode `fast`. In `safe` the extensible KV cache is on.
- Only in mode `fast` does the launcher set `QWEN4_SM75_TUNING=1` and `--enable-hc-sp` at TP4. In mode `safe`, the parity reference after A2, both are off.

### 2.2 Split at TP4

- **GDN:** 16 key heads and 32 value heads, 4 and 8 per rank.
- **QSA:**
  - 16 query heads, 4 per rank.
  - There are only 2 KV heads. Each therefore lies on two ranks (replication factor 2).
  - DCP2 splits the tokens of one KV head across these two ranks. According to `parallel.py`, `tp_size` must be divisible by `dcp_size`.
  - With 2 KV heads, DCP2 makes sense only from TP4: at TP2 every rank holds exactly one head, and there is no replica to split.
- **MoE:**
  - `moe_intermediate_size` 512, 128 per rank. The shared expert is split likewise.
  - FP8 blocks 128 × 128 still divide 128 evenly, so `resolve_fp8_moe_weight_block_shape` refines nothing.
- **Vocabulary:** embedding and LM head are split four ways.
- **Collectives:**
  - Custom all-reduce with world size 4 (in `_SUPPORTED_WORLD_SIZES`).
  - New are NCCL subgroups for DCP: two ranks each with the same KV head.

### 2.3 DCP2 in the QSA, path in mode `safe` (`nvidia/qsa.py`)

1. The KV tokens are distributed round-robin over the ranks of the DCP group: token *t* lands on rank *t* mod 2. This follows from `cp_kv_cache_interleave_size`, default 1.
2. `qsa_localize_dcp_indices` (Triton, `ops/qsa_dcp.py`) converts the selected logical blocks into local indices.
3. The query is gathered over the DCP group: `all_gather(query, dim=1)`, that is, 4 → 8 heads.
4. `qsa_sparse_paged_attention` computes with `return_lse=True` on the local half of the tokens.
5. `cp_lse_ag_out_rs` (`v1/attention/ops/dcp.py`) gathers the LSE, corrects the partial outputs and distributes them by reduce-scatter onto the 4 heads of the rank. The default backend is `ag_rs`.
6. Then follows the output gate (`sigmoid(output_gate)`).

### 2.4 Indexer with DCP (`common/qsa_indexer.py`)

The indexer cache works with the block size × `dcp_size` and with `dcp_sharded=False`. According to the inventory ([FINDINGS-PHASE4.md](FINDINGS-PHASE4.md), 1.6), every rank stores all rows and computes the selection itself. Nothing forces both ranks of a pair to make the same selection.

### 2.5 Only in mode `fast` (belongs to Phase 6)

- `qsa_short_prefill_rows`, `grouped_qsa_prefill` (`qwen4_sm75_qsa_wmma.so`) and `qsa_short_prefill` for DCP2 prefill.
- The direct DCP2 merge over symmetric memory (`qwen4_sm75_dcp_direct_fp32.so`). It needs `has_usable_symm_mem`. On SM 7.5, according to our finding from Phase 2, symmetric memory is off, so the merge is presumably dropped there. This is to be confirmed on T10.
- The split of the indexer decode queries across the DCP ranks (`ops/qsa_indexer.py`, only with `tune_sm75`).
- HC sequence parallelism (`sp_all_gather`/`sp_reduce_scatter` in model, PLE and n-gram embedding, `--enable-hc-sp`).

## 3. The problem of the parity reference

A2 defines the same route in mode `safe` without spec decode as the reference for Phase 2–5. For DCP2 this reference does not exist in the launcher, because it rejects DCP2 without DFlash2 (2.1). Whether the DCP path of the reference computes correctly with one decode query per step is open. The check of the launcher suggests that the combination was never validated.

There are three possibilities:

- **(a) Bypass the block**, only in the parity copy and as in building block 9. The reference is then mode `safe` with DCP2 without DFlash2. If it deviates noticeably against itself or against TP4 with DCP1, this is documented as a finding, and the reference does not count.
- **(b) Reference with DFlash2** in mode `safe`. For this the port needs the spec decode from Phase 6, so Phase 4 would be accepted after Phase 6.
- **(c) TP4 without DCP (DCP1)** as an intermediate reference. The DCP1 profiles lie under `profiles/experimental/` and are listed there as experimental. We take over this status, and we repair nothing on the side.

**Proposal:** (a) first, as soon as there are four GPUs. If (a) fails, then (b).

## 4. What works on ki-rig (2 × 2080 Ti) and what does not

- **Not:**
  - No reference run with TP4. The reference starts one worker per GPU, and NCCL rejects two ranks of one communicator on the same GPU.
  - So there is neither a recording nor a kernel recipe nor a tape for TP4/DCP2 from a real run.
- **Works:**
  1. **Loader for TP4**:
     - The weight loaders of the reference (`weight_loader` of the parameters) run on the CPU with a faked TP rank.
     - The slices of the port are checked byte by byte against these slices, for all four ranks.
     - This applies to NVFP4 and INT4. For FP8 only on synthetic weights, because there is no checkpoint.
  2. **Goldens per kernel** on one GPU with synthetic inputs in the shapes of TP4/DCP2:
     - `qsa_localize_dcp_indices`;
     - `qsa_sparse_paged_attention` with 8 heads and LSE;
     - the LSE correction from `cp_lse_ag_out_rs`, whose collectives are emulated in the test harness;
     - the Humming GEMMs in the TP4 shapes (w13 n = 256, w2 k = 128; dense by layer shape).
     The specializations then come from the test harness instead of from a server run. The recipe gets the status "from test harness, not validated".
  3. **Humming tables for TP4 shapes**: `get_heuristics_config` can be called without a run. As seen in building block 10, the model sets Stream-K afterwards depending on the route. The tables are therefore to be checked against the code of `fused_humming_moe.py`.
  4. **Simulated TP4 on two GPUs** (question for approval 3):
     - Four rank instances of the port run, two per GPU, with a communicator for tests only. It emulates the collectives with device copies, without NCCL.
     - This checks the wiring of TP4/DCP2 end to end against the TP2 run of the port and against the TP2 reference.
     - It checks nothing against a TP4 reference. Because of different reduction orders, the comparison is only with tolerance. Greedy tokens need not be equal, the agreement is reported.

## 5. Building blocks

1. **Inventory**: all places that depend on `tp_size`, `dcp_size` and the interleaving.
   - In the model: QSA, indexer, GDN, MoE, PLE, n-gram.
   - In the core: DCP group in `parallel_state`, slot mapping and block tables with DCP in `v1/worker/block_table.py`, `dcp_local_seq_lens` in the attention metadata, `cp_lse_ag_out_rs`.
   - The result is a table like [INVENTORY.md](INVENTORY.md).
2. **Loader TP4**: slices for `tp_size` 4 and KV heads with replication. Goldens against the reference loaders after 4.1.
3. **Collectives**:
   - DCP subgroups via NCCL;
   - `all_gather` along the head axis, `reduce_scatter`;
   - custom all-reduce with 4 ranks (PCIe P2P under one switch).
   The communicator for tests only after 4.4 is added if it is approved.
4. **QSA with DCP2 in mode `safe`**: localization, attention with LSE, correction and reduce-scatter. Goldens after 4.2.
5. **Indexer with DCP**: cache size, pages and selection.
6. **KV and slot mapping with DCP** in the runner, with static KV. The block manager itself comes in Phase 5.
7. **Humming tables and kernels** for the TP4 shapes: NVFP4 experts, FP8 experts, dense fp16 layers via cuBLAS.
   - The golden test from building block 11 already computes the FP8 experts in the shapes of a TP4 rank (I = 128), against the reference on ki-rig. Its dispatch tables, however, apply to 68 SMs (2080 Ti). Humming's tuner reads SM count and L2 size from the device, so the tables of the T10 only arise in building block 9.
   - *Correction (building block 7):* this previously said "T10 (40 SMs)". That was not supported by evidence. Public statements on the SM count of the T10 contradict each other (48, 56 or 72). The value the hardware reports is authoritative (FINDINGS-PHASE4 §7).
8. **Simulated TP4** on ki-rig, smoke test over the prompts of the parity set up to 2 048 tokens.
   - *Decision (building block 8):* deviating from 4.4, the reference also runs as simulated TP4/DCP2 (four workers on two GPUs, TP collectives via the host). The smoke test thus compares port and reference exactly (FINDINGS-PHASE4 §8).
9. **With access to 4 × T10**:
   - recording, recipe and tape for TP4/DCP2;
   - parity set after A6 with the reference from section 3;
   - after that throughput at 260 W or according to the power limit of the T10, only after approval.
10. **Documentation and status** per profile: "built, not validated" or "parity measured on 4 × T10".

## 6. Acceptance

- **Without four GPUs (building blocks 1–8 and 10):**
  - `cargo clippy -- -D warnings`, `cargo fmt --check` and `cargo test` are green.
  - The loader slices are byte-equal to the reference loaders, for all four ranks.
  - The goldens per kernel are bitwise equal. Where the reference itself is not deterministic, a documented bound applies as in building block 10.
  - The smoke test with simulated TP4 is reported.
  - Status: "built, not validated".
- **With four GPUs:** the criteria of Phase 2/3 after A6 apply. Logits are within dtype tolerance, greedy tokens are exact up to 2 048 tokens of context, above that replay and spread apply.

## 7. Questions for approval and decisions

On 2026-12-21 the user decided all five questions as proposed:

- **On 1:** there is no access to four SM75 GPUs. Phase 4 ends on ki-rig with "built, not validated".
- **On 2:** (a), bypass the block only in the parity copy. If this reference does not reproduce, this is documented, and (b) follows.
- **On 3:** yes, the test communicator goes only into the test build.
- **On 4:** no download of the FP8 checkpoint. Only its `model.safetensors.index.json` is approved, to check the tensor names (open item 3 from [FINDINGS-PHASE3.md](FINDINGS-PHASE3.md), section 8).
- **On 5:** building blocks 1 to 8 and 10 are built on ki-rig, after that Phase 5 begins. Building block 9 follows as soon as there is hardware.

The questions as worded:

1. **Hardware**: is there access to 4 × T10 or to four SM75 GPUs with at least 16 GB? Without it, Phase 4 ends with "built, not validated".
2. **Parity reference for DCP2**: (a) bypass the block in the parity copy (proposal), (b) reference with DFlash2 after Phase 6, or (c) DCP1 as an experimental intermediate reference.
3. **Simulated TP4 on two GPUs**: a test communicator without NCCL with two ranks per GPU. Proposal: yes, and only in the test build.
4. **FP8 profiles**: their parity depends on the FP8 checkpoint. According to its `config.json`, the routed experts alone are about 32 GB in FP8, the rest is in BF16. The download needs an approval. Without it the FP8 profiles stay at the state of building block 11 (kernel by kernel, "not validated").
5. **Order**: the proposal is to build Phase 4 only up to building block 8 on ki-rig, then to begin Phase 5 (scheduler and HTTP) and to catch up on building block 9 as soon as there is hardware.
