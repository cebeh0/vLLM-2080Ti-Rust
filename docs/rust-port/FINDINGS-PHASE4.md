# Findings Phase 4 – TP4 / DCP2

Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
based on upstream vLLM. License: Apache-2.0.

As of: 2026-12-21. **Phase 4 is closed** (§10), with the status "built, not validated". Building blocks 1 to 8 and 10 are done; building block 9 waits for four GPUs. Plan and decisions are in [PLAN-PHASE4.md](PLAN-PHASE4.md). The report first records the inventory (building block 1). Building block 2 (loader TP4) is in §2, building block 3 (collectives) in §3, building block 4 (QSA with DCP2) in §4, building block 5 (indexer with DCP2) in §5, building block 6 (KV and slot mapping with DCP in the runner) in §6, building block 7 (Humming tables and kernels for TP4) in §7, building block 8 (simulated TP4 on ki-rig) in §8, building block 10 (documentation and status per profile) in §9.

Nothing is measured on four GPUs. The inventory (§1) is read from the reference's code. Building blocks 2 to 8 compare with golden runs of the reference on ki-rig (2 × 2080 Ti).

## 1. Inventory (building block 1)

### 1.1 Method

- **Sources of the reference:**
  - the Python sources of vLLM from the image `vllm-2080ti:0.3.5-post8-vllm0.34.0` (`/usr/local/lib/python3.12/dist-packages/vllm`, 3 673 files). Unpacked, they are on ki-rig under `~/rustport/ref-vllm/`, not in the repository;
  - `launcher.sh` and `tools/docker_runtime.sh` at the tag `v0.3.5-post8`. The working state of the repository is newer; for Qwen4 with TP4 the rules are the same, though.
  - Line numbers refer to these states. Paths without a prefix are under `vllm/`.
- **Procedure:**
  - Two helper agents read core and model.
  - I reread the load-bearing places myself: start rules, DCP groups, slot mapping, custom allreduce, QSA DCP path, `tune_sm75`, GQA limits and indexer specification.
  - What is only inferred and not read is marked as "inferred".
- **Route:** the 4×T10 profiles of Qwen4-35B-A3B in mode `safe` without spec decode. A2 requires this for the parity reference, after decision (a) with the block bypassed in the parity copy.

### 1.2 Start rules: TP2 parity route against TP4/DCP2 in `safe`

| Setting | TP2 route (Phases 2 and 3) | TP4/DCP2 in `safe` | Source (tag `v0.3.5-post8`) |
|---|---|---|---|
| `QWEN4_SM75_TUNING`, `--enable-hc-sp` | off | off. Both exist only in mode `fast` | `launcher.sh:5309-5332` |
| `--no-enable-extensible-kv-cache` | set (Qwen4 with TP2) | **not set.** With DCP2 there is static KV only with tuning, that is in `fast` (`is_qwen4_t10_dcp2_static_kv_profile`) | `launcher.sh:1487-1498, 5365-5369` |
| Extensible KV cache | off | **on**: `_resolve_extensible_kv_cache` switches it on if nothing speaks against it | `config/vllm.py:3195-3299` |
| `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` | 32 (only Qwen4 with TP2 or with tuning) | default **512** | `docker_runtime.sh:152-177`, `envs.py:1153` |
| `VLLM_SM75_QSA_INDEXER_CUBLAS`, `VLLM_SM75_QSA_ATTN_CUDA` | off | off. They are set only for FP8 profiles with static KV, that is in `fast` | `docker_runtime.sh:165-171` |
| `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC` | off | off. Default 0; it is set only with tuning or for flash-next | `docker_runtime.sh:114-155`, `envs.py:2081` |
| `VLLM_KV_CACHE_LAYOUT` | `BLNHC` | `BLNHC` | `docker_runtime.sh:56-68` |
| `VLLM_SM75_PREFER_HUMMING` | 1 | 1 | `launcher.sh:5259-5266` |
| `--decode-context-parallel-size` | – | 2 | profile |
| Chunks (`MAX_BATCHED_TOKENS`) | per TP2 profile | 4 096 | profile |

**Correction of the plan:** Section 2.1 of PLAN-PHASE4 says that the DCP2 profiles run with static KV. That holds only in mode `fast`. The parity reference in `safe` has the extensible KV cache. According to the code, it changes only the storage location and the number of blocks, not the computation per token (inferred, `v1/worker/extensible_kv_cache.py`). The reference measures the number of blocks after warm-up; the port gets it passed in as before.

### 1.3 Core: groups and collectives

- **DCP groups** (`distributed/parallel_state.py:2254-2273`, reread): The groups are **{0, 1} and {2, 3}**. The ranks are transposed, reshaped into pairs and sorted; the DCP rank is `tp_rank % 2`.
- **KV heads** (`model_executor/layers/linear.py:1114-1116, 1356`): With 2 KV heads and TP4, each rank holds one head, with `tp_rank // 2`. Ranks 0 and 1 hold head 0, ranks 2 and 3 head 1. So a DCP group is exactly one replica pair, and DCP splits its tokens instead of storing them twice.
- **GQA limits** (`config/model.py:1606-1634`, reread):
  - TP must be greater than the number of KV heads;
  - DCP may be at most TP / KV heads;
  - the query heads per KV head (here 8) must be divisible by DCP.
- **DCP backend:** `ag_rs` (`config/parallel.py:686-699`, `config/vllm.py:1506`). Only other models choose the second backend `a2a`.
- **Custom allreduce with TP4** (`distributed/device_communicators/custom_all_reduce.py:254-274`, `platforms/cuda.py:858-879`, reread):
  - If there are more than two GPUs and not all of them are connected pairwise over NVLink, the reference switches the custom AR off.
  - The T10s have no NVLink. **All TP all-reduces run over NCCL (pynccl) there.**
  - Symm-mem and FlashInfer AR are also off on SM 7.5; PCIe IPC is not set (1.2).
  - The port already reproduces this rule (`vllm-sys/src/dist.rs`, `world_size > 2 && !fully_connected`).
- **Which communicator** (`cuda_communicator.py:57-88`): Only the group `tp` may use custom AR and the like. The DCP group uses only pynccl.
- **Shapes of the collectives** (`cuda_communicator.py:498-598`):
  - `all_gather(x, dim)`: pynccl over dim 0, then `movedim` and `reshape`.
  - `reduce_scatter(x, dim)`: `movedim(0, dim)`, `contiguous`, pynccl SUM over dim 0, then back.
- **Logits:** The all-gather over TP stays as with TP2 (`model_executor/layers/logits_processor.py:122-134`).

### 1.4 Core: KV cache, block tables and slot mapping with DCP

Notation: B is the block size per rank in tokens (`cache_config.block_size`), I is the interleave `cp_kv_cache_interleave_size`. Here it is 1, the default (`config/parallel.py:461`).

- **Scheduler against worker:**
  - For DCP-sharded specifications, scheduler and KV manager compute with virtual blocks of B · 2 tokens (`v1/core/single_type_kv_cache_manager.py:108-110`, `v1/core/kv_cache_utils.py:736-755`).
  - Page, `spec.block_size` and kernel block in the worker remain B.
  - The width of the block table is `cdiv(max_len, 2B)` (`v1/kv_cache_interface.py:626-631`).
- **What is sharded:**
  - The main KV of the QSA is DCP-sharded (`AttentionSpec.dcp_sharded=True`, `kv_cache_interface.py:565`).
  - The GDN states are the same on both DCP ranks (replicated, `kv_cache_interface.py:1181-1191`).
  - For the indexer see 1.6.
- **Slot mapping** (`v1/worker/gpu/block_table.py:385-412`, reread). The Triton kernel `_compute_slot_mappings_kernel` computes for a position p:
  - virtual block `p // 2B`, offset `o = p % 2B`;
  - local if `(o // I) % 2 == dcp_rank`;
  - local offset `(o // 2I) · I + o % I`, with I = 1 therefore `o // 2`;
  - slot `block_table[p // 2B] · B + local offset`;
  - tokens of other ranks get −1 (PAD).

  With I = 1, rank 0 writes the even positions, rank 1 the odd ones. Both use the same block ID, each in its own page. For replicated groups the global position applies.
- **`dcp_local_seq_lens`** (`v1/worker/gpu/cp_utils.py:8-63`): The Triton kernel `_dcp_local_seq_lens_kernel` computes the local length, with I = 1 therefore `ceil(L/2)` on rank 0 and `floor(L/2)` on rank 1. It goes into the attention metadata, but no Qwen4 module reads it (inferred; the QSA localizes its indices itself, 1.5).
- **Number of blocks:** `num_blocks = available // bytes per block`, without a DCP factor (`v1/core/kv_cache_planning.py:797-798`). Per request the attention needs half as many blocks; capacity and parallelism increase.
- **Compact QSA KV** (`VLLM_QWEN_AUDIT_COMPACT_KV`): is off. With the extensible KV cache it would be inadmissible anyway (`kv_cache_planning.py:1693-1730`).

### 1.5 Model: QSA with DCP2 in `safe` (reread: `models/qwen4_exp/nvidia/qsa.py:306-321, 426-519, 672-700`)

1. **Q, K, V and gate:** as with TP2 with `fused_qk_rmsnorm_rope_gate`. Per rank there are 4 query heads of 256 and 1 KV head.
2. **Writing KV:** `reshape_and_cache_flash` (FP8) with the slot mapping from 1.4. That the op skips slots < 0 is inferred; the C++ source is not in the image.
3. **Selection:** The indexer fills `topk_indices_buffer` with global token indices of the request and a count column (1.6).
4. **`qsa_localize_dcp_indices`** (Triton `_qsa_localize_dcp_kernel`, `ops/qsa_dcp.py`):
   - keeps the indices g of this rank (`(g // I) % 2 == dcp_rank`);
   - writes `(g // 2I) · I + g % I`, compacted to the front, the rest −1;
   - sets a new count column.
5. **Gathering the query over the DCP group:** `all_gather(query, dim=1)`, that is [T, 4, 256] → [T, 8, 256] fp16, in rank order.
6. **Attention:** `qsa_sparse_paged_attention(..., return_lse=True)` on its own half of the tokens:
   - kernel `_qsa_sparse_paged_gqa_splitk_kernel` with `RETURN_LSE`, with several splits additionally `_qsa_merge_splitk_kernel` without gate;
   - output fp32 [T, 8, 256] without gate, LSE to base 2 [T, 8];
   - an empty half gives 0 and −∞.
7. **Merging:** `cp_lse_ag_out_rs` (`v1/attention/ops/dcp.py:471-500`):
   - gather the LSE over DCP (dim 0);
   - Triton `CorrectAttnCPOutKernel` (`dcp.py:120-218`) scales in fp32 by `2^(lse_local − lse_total)`, in place;
   - reduce-scatter fp32 over DCP on dim 1 gives each rank its 4 heads back.
   - Without `seq_lens` there is no mask for empty halves.
8. **Gate:** `output.copy_(merged * sigmoid(gate.float()))`, computed in fp32, converted to fp16 once. After that `o_proj` with all-reduce over TP.

All branches with `VLLM_QWEN4_SM75_TUNING` are off in `safe`. These include the grouped prefill attention (`qsa.py:435-485`) and the direct DCP2 merge over symmetric memory (`qsa.py:676-700`).

**Difference from TP2 beyond the shapes** (according to the helper agent, `ops/qsa.py:252, 337`): With TP2 the attention kernel applies the gate itself and rounds to fp16 before that. With DCP2, merging and gating happen in fp32. So TP4 is not bitwise equal to TP2 numerically either. The simulated TP4 (building block 8) therefore compares with a tolerance.

### 1.6 Model: indexer with DCP2

- **Caches** (`common/qsa_indexer.py:850-890`, reread):
  - The raw key ring is a `CircularBufferSpec` without DCP sharding.
  - The compressed cache (`_QSACompressedKeySpec`) has the block size **B · dcp_size** and `dcp_sharded = (dcp_size == 1)`, so with DCP2 it is not sharded. Each of the four ranks stores all rows, and a page holds 2B/c rows instead of B/c (c = `compress_ratio`).
  - This changes the constants `PAGE_SIZE` and `PAGE_TABLE_WIDTH` of the indexer and metadata kernels, so new specializations.
- **Slots of the indexer:** Its own `_build_qsa_metadata_kernel` computes them from global positions. It does not use the runner's DCP slot mapping.
- **Selection:** Each rank computes it itself, with the same kernels as with TP2, `persistent_topk` included. In `safe` there is no broadcast and no all-gather for it.
- **Splitting of the prefill rows** (`ops/qsa_indexer.py:742-759`, reread):
  - `tune_sm75` does not depend on the environment variable but on SM 7.5 with fp16 and the architecture `Qwen4MoeForConditionalGeneration` (`nvidia/qsa_indexer.py:120-124`). So it is active in `safe` too.
  - From 1 024 rows (divisible by 64) and `max_seq_len` ≥ 16 384, the TP ranks split the rows among themselves, four ways with TP4. After that the block indices are gathered over TP.
  - The port already has this split for 2 and 4 ranks (`vllm-model/src/qsa.rs`, `TUNE_SM75`).
- **Decode splitting over DCP** (`ops/qsa_indexer.py:620-641`): exists only with decode length 8, that is with spec decode (Phase 6).

**Consequence for parity:** According to Phase 2, `persistent_topk` is not deterministic above the budget of 2 048 tokens (FINDINGS-PHASE2, section 1). With DCP2 the selection runs independently on both ranks of a pair. Nothing in the code forces both to choose the same blocks. Above 2 048 tokens, the two halves of an attention can therefore merge different selections.
- This is behavior of the reference; the port adopts it and repairs nothing.
- For the replay test according to A6 this means: The tape must record and play back the selection **per rank**, not per pair.

### 1.7 Remaining modules with TP4 (according to the helper agent, without DCP relation)

| Module | Per rank with TP4 | Collective | Location |
|---|---|---|---|
| Token embedding | vocabulary split, [62 080, 2 048] | all-reduce (TP) | `nvidia/model.py:593`, `vocab_parallel_embedding.py:563-567` |
| HC | replicated, computed on every rank | – | `nvidia/hyperconnection.py:103-138` |
| HC sequence parallelism | off (`--enable-hc-sp` is missing) | – | `common/hyperconnection.py:41-46` |
| QSA QKV with indexer projection | Q+gate 4 × (256 + 256), K 256, V 256, indexer replicated | – | `nvidia/qsa.py:77-127` |
| QSA `o_proj` | [2 048, 1 024] | all-reduce (TP) | `nvidia/qsa.py:613-620` |
| GDN | 4 key and 8 value heads, `in_proj_qkvz` [3 072, 2 048], state [8, 128, 128], `out_proj` [2 048, 1 024]; no DCP | all-reduce (TP) | `model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` |
| Router, `shared_expert_gate` | replicated | – | `model_executor/models/qwen3_next.py:202-214` |
| Routed experts | all 256 on every rank, I = 128 | one all-reduce together with the shared expert | `qwen3_next.py:234-257`, `fused_moe/runner/moe_runner.py:504-525` |
| Shared expert | I = 128, `reduce_results=False` | (see above) | `qwen3_next.py:166-186` |
| PLE and n-gram | replicated; every rank reads the rows itself from disk | – | `nvidia/ple_layer.py`, `nvidia/ngram_embedding.py:556-574` |
| LM head | vocabulary split, [62 080, 2 048] | all-gather (TP) | `logits_processor.py:122-134` |

### 1.8 New kernels and collectives for TP4/DCP2 in `safe`

- **Triton:**
  - `_qsa_localize_dcp_kernel`;
  - `_qsa_sparse_paged_gqa_splitk_kernel` with `RETURN_LSE`, `_qsa_merge_splitk_kernel` without gate;
  - `CorrectAttnCPOutKernel.kernel`;
  - new specializations of the indexer and metadata kernels for 2B/c rows per page;
  - Humming kernels and tables for the TP4 shapes (building block 7).
- **Triton in the reference's runner, on the host in the port** (as in Phase 2): the DCP branch of `_compute_slot_mappings_kernel`. The port does not need `_dcp_local_seq_lens_kernel` as long as no module reads the values.
- **NCCL on the DCP group:**
  - all-gather fp16 (query, dim 1);
  - all-gather fp32 (LSE, dim 0);
  - reduce-scatter fp32 (output, dim 1).
- **NCCL on the TP group:** all all-reduces and the all-gather of the logits; in addition the all-gather of the block indices with split indexer prefill.
- **Not needed in `safe`:** short prefill, WMMA, the direct DCP merge, cuBLAS indexer, the CUDA attention of the FP8 profiles and the backend `a2a`.

### 1.9 State of the port against this inventory

| Area | State | Building block |
|---|---|---|
| Rank start | `run_ranks(n)` starts n processes, one per device. Two ranks per GPU (simulated TP4) need the test communicator, because NCCL rejects that. The communicator is there (§3.3) and wired into the runner, only with feature `sim-tp` (§8) | 3, 8 |
| Weight slices | general over `tp.world`. KV replication `tp.rank / (world / kv_heads)` as in `linear.py:1356`. Confirmed byte by byte for NVFP4 and INT4 in all four ranks (§2) | 2 |
| Custom AR rule for more than 2 GPUs | present | – |
| Subgroups (DCP) | present: `dcp_group_ranks`, `GroupCommunicator` (§3.1) | 3 |
| `all_gather` on dim 1, `reduce_scatter` | present, bitwise equal to the reference's DCP group (§3.1) | 3 |
| QSA with DCP | present: `forward_qsa_dcp` and `dcp.rs`, bitwise equal to the reference on synthetic data (§4). `QsaLayer` dispatches there with DCP (§6). With model weights in the simulated TP4 bitwise equal to the simulated reference, with the context of the correction as in the server (§8) | 4, 6, 8 |
| Indexer | present: compressed cache with 2B/c rows per block, slots, logits budget per TP size (32 MB with TP2, 512 MB with TP4), selection with `tune_sm75` split for 2 and 4 ranks; bitwise equal to the reference except for the ties of `persistent_topk` (§5). Wired into the runner: compressed page and slots with DCP from the KV layout (§6), in kernel pages of B/c rows like the server (§8.2) | 5, 6, 8 |
| Slot mapping with DCP, block table with 2B | present: KV layout, block table and slot mapping equal to the planner and the slot kernel of the reference for TP4/DCP2 (§6). The number of blocks remains given (static KV) | 6 |
| Humming tables TP4 | NVFP4 experts in TP4 shape: recipe, 25 kernels and tables from a golden run, bitwise equal to the reference (§7); FP8 experts from Phase 3, building block 11. Both for 68 SMs (2080 Ti); the tables of the T10 follow in building block 9 | 7, 9 |
| DCP in the code | groups and collectives (§3), QSA attention (§4), indexer (§5), KV layout, slot mapping, DCP group in rank and runner (§6) | 3–6 |

### 1.10 Open questions

1. **Block size B and group split of the hybrid KV:** B (QSA kernel block `MultipleOf(16)`) and the scheduler block size (least common multiple over GDN, QSA and indexer) result at runtime. ~~Building block 6 recomputes them on the CPU with the reference's planner~~ resolved in §6: The reference's planner gives B = 1 088 for a TP4/DCP2 rank and a scheduler block of 2 176 tokens for the main group. It ran on a GPU because it builds the model.
2. **Prefix caching** on the TP4 route: It concerns the hash block and the GDN mode `align`. That belongs to Phase 5.
3. **VMM on the T10:** whether the extensible KV cache stays on there at runtime (`v1/engine/core.py:308-313`). That can only be checked on the hardware.
4. **NCCL algorithm** for the fp16 all-reduce over 4 PCIe GPUs: It determines the reduction order and thus the bits. The port calls the same NCCL version with the same operation. The same choice with the same topology is inferred and can only be checked on 4 × T10.
5. **`reshape_and_cache_flash` and slot −1:** ~~inferred~~ resolved in §4.3: The reference skips slot −1.
6. **Architecture of the FP8 checkpoint:** `tune_sm75` requires `Qwen4MoeForConditionalGeneration`. The NVFP4 and the INT4 checkpoint carry exactly this entry in `architectures` (read on ki-rig). It is not checked for the FP8 checkpoint.

## 2. Loader TP4 (building block 2)

### 2.1 Method

- **Deviation from the plan:** Section 4 of the plan provides for the reference's loaders on the CPU. Here they run on a GPU. The reference repacks the Humming weights on the GPU after loading (`process_weights_after_loading`). With a GPU, the golden covers this step too, like the manifest from Phase 2.
- **Script:** `rust/kernels-aot/golden/tp_weights.py` builds the reference's model in one process on one GPU the way rank r of a group of 4 with DCP 2 would. It runs in the reference's image, without recording hooks, one container per rank (`tp_weights.sh`).
- **How the rank is faked:**
  - The engine configuration is that of the parity reference (the "non-default args" of the TP2 recording), with `tensor_parallel_size` 4 and `decode_context_parallel_size` 2.
  - torch.distributed runs with one process, the groups with one rank each (`initialize_model_parallel(1, 1)`). For this call, TP and DCP of the configuration are briefly set to 1, because the call sizes the Engram group from them. The Engram TP group is then the TP group itself.
  - After that the TP group reports 4 ranks with rank r, the DCP group the pairs {0, 1} and {2, 3}.
  - Every collective of both groups raises an exception. None of the runs called one.
  - Then the worker's loader (`get_model`) loads: build the model, load the checkpoint, `process_weights_after_loading`.
- **Output:** the manifest in the format of the recording (`_dump_model`): every parameter and buffer with shape, strides, dtype, alias identifier and SHA-256 of the bytes. It is on ki-rig under `~/rustport/golden/<run>/out/weights/rank<r>.jsonl`, not in the repository. `compare_manifests.py` compares two manifests.
- **Routes:**
  - NVFP4: `modelopt_mixed`, `max_model_len` 1 048 576 like the profile `4xT10/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-1x1M-text-image`.
  - INT4: `compressed-tensors`, `max_model_len` 420 000 like the 2×T10 profile. **For INT4 the reference has no 4×T10 profile.** The INT4 golden checks only the loader, in the shape of the NVFP4 TP4 profiles (TP4, DCP2). It does not claim a route INT4 with TP4.

### 2.2 Checking the method on real TP2 runs

With `--world 2 --dcp 1` the method must deliver exactly the manifest that the reference wrote with two processes on two GPUs:

| Checkpoint | Real run | Ranks | Entries per rank | Differences |
|---|---|---|---|---|
| NVFP4 | `p2-tape` | 0, 1 | 1 601 | 0 |
| INT4 W4A16 | `p3-tape-int4` | 0, 1 | 1 851 | 0 |

All entries are compared, vision tower and buffers included: name, kind, shape, strides, dtype, alias identifier and SHA-256. That this carries over to TP4 is inferred. There is no real TP4 run without four GPUs.

### 2.3 Goldens TP4/DCP2

| Run | Checkpoint | Entries per rank | equal on all ranks | different on all | Peak per rank |
|---|---|---|---|---|---|
| `tp4-nvfp4` | NVFP4 | 1 601 | 914 | 687 | 6.6 GiB |
| `tp4-int4` | INT4 W4A16 | 1 851 | 924 | 927 | 5.8 GiB |

- All four ranks have the same names.
- No tensor is equal only in pairs. K and V are inside `qkv_proj`, whose Q rows differ per rank. The KV replication therefore shows only in the comparison with the port (§2.4).
- SHA-256 of the manifests, for provenance:

| File | SHA-256 |
|---|---|
| `tp4-nvfp4/out/weights/rank0.jsonl` | `020461e3fbfe48450f24d29acd073b668d24498adce616ad9b044094f1e0ea09` |
| `tp4-nvfp4/out/weights/rank1.jsonl` | `320eba8685e26231a3031a157bb73d81c35ab53b85183b8620ec565b9f7c43cd` |
| `tp4-nvfp4/out/weights/rank2.jsonl` | `e006bd7cddef56d26cde67be08fe1d3e86636656ce13434d28fc3057ed5d39fc` |
| `tp4-nvfp4/out/weights/rank3.jsonl` | `ef65e8721726e340edb5cac9b4d084f90e0cd274d2e1984c1fd4e490beb52f87` |
| `tp4-int4/out/weights/rank0.jsonl` | `1a0e98c58594c7245f12bb8795e12dfecf40bb10de1de2b34e2d383c994a9bac` |
| `tp4-int4/out/weights/rank1.jsonl` | `121e9ca8e14d38c4ee3208fb8cd213b0b48267089861fe90e8476c1d44abadca` |
| `tp4-int4/out/weights/rank2.jsonl` | `d175b2fee4a6ba7c20ed429938c54381c7da45c5f736e7d72f052829a9f640d4` |
| `tp4-int4/out/weights/rank3.jsonl` | `cd0d81641e5349f148e027cf0c12556af3e015607ac57ae7fd4922c9376b5ae2` |

### 2.4 Port against the goldens

- **Tests:** `tp4_weights_match_reference` and `tp4_int4_weights_match_reference` in `rust/crates/vllm-model/tests/weights.rs`.
  - Rank r loads on GPU r % 2: first ranks 0 and 1, then 2 and 3.
  - The comparison is the same as with TP2. Not compared are aliases, `visual.*`, the retired input scales of the routed experts and the `weight_shape` buffers.
- **Result** (ki-rig, `--release`, one test after the other):

| Test | Ranks | Tensors per rank | Problems |
|---|---|---|---|
| `tp4_weights_match_reference` (NVFP4) | 0–3 | 966 | 0 |
| `tp4_int4_weights_match_reference` (INT4) | 0–3 | 976 | 0 |
| `weights_match_reference` (NVFP4, TP2) | 0, 1 | 966 | 0 |
| `int4_weights_match_reference` (INT4, TP2) | 0, 1 | 976 | 0 |

- **The port's loader:** unchanged for NVFP4 and INT4. The slices over `tp.world` and the KV replication (`weights.rs:773-790`) are already correct for TP4. Only the test, the helper functions of the tests and the mounting of the golden runs in `scripts/cargo-in-reference.sh` (`RUSTPORT_GOLDEN_DIR`) are changed.
- **FP8:** §2.5. The golden from Phase 3 (building block 11) checks the experts only in the shape of a TP4 rank, not the slice from the full tensors.

### 2.5 FP8 experts on synthetic weights

An FP8 checkpoint is missing (decision 4). In the FP8 checkpoint only the routed and the MTP experts carry FP8 scales. The other 1 356 names without experts and MTP are the same as in the NVFP4 checkpoint, whose slices §2.4 checks. dtypes and shapes of these tensors are not in the index; equal slices are therefore inferred. What was open was mainly the slice of the FP8 experts.

- **Golden:** `rust/kernels-aot/golden/fp8_slices.py` (via `run.sh`, GPU 0). Run `fp8-slices`:
  - Synthetic checkpoint with the names and full shapes of the FP8 checkpoint: 4 experts, H 2 048, I 512 (the dimensions of the model). Per expert `gate_proj`, `up_proj`, `down_proj` as `float8_e4m3fn` with `weight_scale_inv` in 128×128 blocks, generated as in Phase 3 (`synthetic_fp8`).
  - Per rank of TP2 and TP4: TP group faked as in §2.1, `FusedMoEFactory` with `Fp8Config` (blocks 128×128), then `RoutedExperts.load_weights` with the checkpoint names, the way `AutoWeightsLoader` calls it. All 24 tensors (4 experts × 6) are loaded per rank.
  - Recorded are the four parameters after loading, before `process_weights_after_loading`. Phase 3 checks the conversion after that.
  - Shapes per rank in TP4: `w13` [4, 256, 2 048], `w13_weight_scale_inv` [4, 2, 16], `w2` [4, 2 048, 128], `w2_weight_scale_inv` [4, 16, 1]. Each rank thus holds exactly one scale block of the intermediate dimension.
- **Port:** The slice from `load_fp8_experts` is now the public function `fp8_expert_slices` (`vllm-model/src/weights.rs`), without a change of behavior. The check of the quantization configuration stays in `load_fp8_experts` and now runs for all experts before reading.
- **Test:** `fp8_expert_slices_match_the_reference_loader` in `rust/crates/vllm-model/tests/fp8_experts.rs`, without GPU computation: TP2 (2 ranks) and TP4 (4 ranks), four parameters each, **equal byte for byte**. The test from Phase 3 in the same binary stays green, 8 of 13 cases bitwise equal as before.
- **Not checked:** the path through `ModelWeights::load` with FP8. That would need the checkpoint. The MTP experts (per expert in FP8) belong to Phase 6.
- SHA-256 on ki-rig under `~/rustport/golden/fp8-slices/out`: `ckpt/model.safetensors` `e7a683e06f02d65ae0d570db7824237eae45686d544351a8ed1134f44d04e1c8`, `slices.safetensors` `f50ce8ef7ab5aae378d52d902fc18562d76356d8742a6cf6c980e725b7e7cb71`.

### 2.6 Result of building block 2

- The port's slices for TP4 with DCP 2 match the reference's loaders byte for byte in all four ranks:
  - NVFP4 and INT4 with the real checkpoints;
  - FP8 experts on synthetic weights.
- The loader needed no change. The KV replication (`tp.rank / 2`) was already correct.
- The method is checked on two real TP2 runs. A real TP4 run of the reference remains absent until the hardware (decision 1).

## 3. Collectives (building block 3)

### 3.1 DCP groups and collectives over NCCL

- **Groups:** `dcp_group_ranks` (`vllm-sys/src/dist.rs`) reproduces `parallel_state.py:2254-2273`.
  - Without DP, PP and PCP the transposition changes no order. The groups are therefore consecutive runs of `dcp_size` ranks.
  - TP4 with DCP2 gives {0, 1} and {2, 3}, TP8 with DCP2 four pairs.
  - A unit test checks this. It can only be confirmed from a run of the reference with four GPUs.
- **Communicator:** `GroupCommunicator` is the `CudaCommunicator` of a group other than `tp`. In the reference such groups get only PyNccl (`cuda_communicator.py:57-63, 106-111`).
  - `all_gather(x, dim)` takes the same path as with TP (`cuda_communicator.py:498-535`). The code for it is now the same for both communicators.
  - `reduce_scatter(x, dim)` follows `cuda_communicator.py:563-598`: `movedim(0, dim).contiguous()`, then `ncclReduceScatter` with sum, then again `movedim(0, dim).contiguous()`. The reference reverses the axes with the same call. That is the inverse only for dim 0 and 1; the port adopts it literally.
  - `PyNccl::new_in` builds the communicator of a subgroup. The ID is created by the first rank of the group; it goes across the whole world, the reference sends it only within the group. The result is the same.
  - The shim now has `ncclReduceScatter`.
- **Golden:** `vllm-sys/tests/golden/dcp_comm_reference.py`.
  - The reference runs with TP2 and DCP2 on two GPUs, so with one DCP group {0, 1}.
  - The run confirms: The group has PyNccl and no custom AR.
  - 12 cases in the shapes of the QSA DCP path:
    - query `[T, 4, 256]` fp16, all-gather on dim 1, T = 1, 37 and 4 096;
    - LSE `[T, 8]` fp32, all-gather on dim 0;
    - output `[T, 8, 256]` fp32, reduce-scatter on dim 1, T = 1, 37 and 4 096;
    - in addition fp16 on dim 1, dim 0 and negative axes.
- **Test:** `vllm-sys/tests/dcp_comm.rs`. Four rank processes run on two GPUs, rank r on GPU r % 2, so that each DCP pair occupies both GPUs. Each pair gets the reference's inputs.
- **Result:** In all 12 cases all four ranks are **byte-equal** to the reference, in shape, dtype and bytes. The TP2 test `tp_comm` stays green.
- **Limit:** With two ranks the sum `a + b` does not depend on the order. The reduce-scatter of the DCP pairs is therefore expected to be bitwise equal against a real TP4 run too. That is not checked.

### 3.2 Custom allreduce with four ranks

- For building block 3 the plan names the custom allreduce with 4 ranks (PCIe P2P under one switch).
- According to the inventory (§1.3), the reference switches it off with more than two GPUs without NVLink throughout. The T10s have no NVLink, so all TP4 all-reduces run over NCCL.
- The port has the same rule (`CustomAllReduce::new`). There was nothing to build.
- The FlashInfer PCIe IPC all-reduce is also off on the route in `safe` (§1.2).
- This cannot be checked on ki-rig. In building block 9 it must be recorded which backends the reference reports for the TP group on 4 × T10.

### 3.3 Simulated TP communicator (tests only)

- **Decision 3:** two ranks per GPU, without NCCL, only in the test build.
- **Implementation:** feature `sim-tp` of `vllm-sys`. It is off by default, and no runtime crate switches it on. `TpCommunicator::new_simulated` (`vllm-sys/src/sim_tp.rs`):
  - Each rank copies its tensor to the host. The ranks exchange the bytes over their `ProcessGroup` connections, then each rank copies all parts to its device.
  - All-gather: parts in rank order, then the same code as on the NCCL path (`reshape`, `movedim`).
  - All-reduce: sum in rank order with `aten::add`.
- **Deviation from the plan:** Section 4.4 speaks of device copies. Host copies keep the tool small and need no peer mappings between processes. For the smoke test of building block 8, speed does not matter.
- **Test** `vllm-sys/tests/sim_tp.rs` (with `--features sim-tp`):
  - TP2 on two GPUs against the reference's TP group (`tp_comm_reference.py`): all 15 cases **bitwise equal**, also those that run over the custom AR in the reference. With two ranks all three paths round the exact sum once.
  - TP4 with two ranks per GPU:
    - all-reduce fp16 `[T, 2048]` for T = 1, 7 and 2 048 as well as fp32: exactly the sum in rank order, equal on all ranks;
    - all-gather on the last axis exact;
    - the DCP pairs over NCCL run alongside.
- **Addendum building block 5:** Since `vllm-model` switches the feature on for its tests (§5.4), `sim_tp` runs along in the workspace suite in the release profile. There the fp32 case of the TP4 test failed; in the debug profile it passed. The inputs of the other ranks, recomputed in the test, differed in the last bit from the ones sent; presumably the compiler constant-folded `sin` with fixed arguments in advance. Since then the test computes the expectation from the exchanged bytes and passes in both profiles. The communicator itself is unchanged.
- **Limit:** With four ranks NCCL sums in a different order. The simulated run can therefore be compared against a real TP4 run only with a tolerance, as section 4.4 of the plan says.

### 3.4 Result of building block 3

- The DCP groups and their collectives are built and bitwise equal to the reference's DCP group.
- The custom AR stays off with TP4 on the T10, as in the reference.
- The test communicator for simulated TP4 is there. The runner uses it from building block 8 on.
- Open until the hardware (building block 9): DCP groups and backends from a real TP4 run of the reference.

## 4. QSA with DCP2 in mode `safe` (building block 4)

### 4.1 Port

- **`vllm-model/src/dcp.rs`:**
  - `localize_dcp_indices` (`_qsa_localize_dcp_kernel`);
  - `correct_attn_out` (`CorrectAttnCPOutKernel.kernel`);
  - `cp_lse_ag_out_rs`: gather the LSE over DCP (dim 0), correct, reduce-scatter on dim 1.
- **`vllm-model/src/qsa.rs`:**
  - `forward_qsa_dcp` reproduces the branch of `_forward_qsa_dcp` that mode `safe` takes: localization, `all_gather(query, dim=1)`, attention with LSE, merging, then `output.copy_(merged * sigmoid(gate.float()))`.
  - The attention is now a free function like `qsa_sparse_paged_attention`, with two outputs: gated (TP path, unchanged) and with LSE (`RETURN_LSE`, fp32 without gate, merge without gate).
  - The FP8 KV writing is factored out as `reshape_and_cache_flash`.
- **Not reproduced**, because off in mode `safe`:
  - the branches of `VLLM_QWEN4_SM75_TUNING`;
  - the direct DCP2 merge (`direct_sm75_dcp_workspace` is `None` in `safe`);
  - the mask of empty halves (the QSA passes no `seq_lens`).
- **Not yet wired:** `QsaLayer::forward` still calls the TP attention. Building block 6 enables the DCP branch, together with the slot mapping and block table of the rank (done, §6).

### 4.2 Golden run

- **Script:** `kernels-aot/golden/qsa_dcp.py`, started with `golden/run.sh` (now also on two GPUs, `RUSTPORT_GOLDEN_GPUS=0,1`).
  - Two processes initialize TP2/DCP2 as in §3.1, so a real DCP group {0, 1} over NCCL.
  - Each calls the real `Qwen4ExpQSAImpl.do_kv_cache_update` and `_forward_qsa_dcp`, with its own impl per case (its own `CPTritonContext`, as per layer).
  - Wrappers around `qsa_localize_dcp_indices`, `qsa_sparse_paged_attention`, `correct_attn_out` and `cp_lse_ag_out_rs` capture the intermediate states.
- **Data:** synthetic in the shapes of a TP4 rank:
  - 4 query heads of 256 per rank, 1 KV head, FP8 KV with host scales k 0.0731 and v 0.0457 (fp32);
  - selection width 2 051 (`indexer_budget` 2 048 + 3);
  - page size B = 1 088. This is `_align_hybrid_block_size` with the GDN state of a TP4 rank, recomputed with the port's formula (`kv_cache.rs`): 64 · cdiv(536 576, 64 · 512). Only building block 6 checks this against the reference's planner (confirmed, §6).
  - The slot mapping follows §1.4: Rank r keeps the positions p with p mod 2 = r, at `block_table[p // 2B] · B + (p mod 2B) // 2`. All others get −1.
- **Cases:**

| Case | Requests (computed + new) | Configuration | Splits |
|---|---|---|---|
| `decode_t1` | 4 999 + 1 | Decode | 64 |
| `decode_batch` | 699 + 1, 2 999 + 1, 0 + 1, 3 999 + 1 (only even positions selected) | Decode | 64 |
| `prefill_t37` | 100 + 20, 0 + 17 | Prefill | 8 |
| `prefill_t2100` | 0 + 2 100 | Prefill, more than 2 048 programs | 1 |

  Rank 1 has empty halves: 16 LSE entries −∞ in `decode_batch`, 8 each in the prefill cases.
- **Triton:** `golden/triton.sh` builds the 12 captured variants. All 12 are **byte-equal** to the reference's cubins:
  - `_qsa_localize_dcp_kernel`: 2, for RANK 0 and 1;
  - `_qsa_sparse_paged_gqa_splitk_kernel` with `RETURN_LSE`: 4, by splits and width of the block table;
  - `_qsa_merge_splitk_kernel` without gate: 2, for 64 and 8 splits;
  - `CorrectAttnCPOutKernel.kernel`: 4, by `lse_idx` and by whether the rank stride of the LSE is divisible by 16.
  - The list is in `kernels-aot/golden/qsa-dcp/triton/specs.jsonl`. Their status is "from test scaffold, not validated" (plan 4.2).

### 4.3 Result

- **Test** `vllm-model/tests/qsa_dcp.rs`: four rank processes on two GPUs, rank r on GPU r mod 2. Both DCP pairs {0, 1} and {2, 3} get the inputs of the golden pair.
- In all 4 cases all 4 ranks are **bitwise equal** to the reference, in all stages:
  - KV pages after writing;
  - local indices;
  - attention output fp32 and LSE;
  - gathered LSE;
  - corrected output and LSE;
  - output after the reduce-scatter;
  - gated fp16 output.
- The whole workspace suite stays green: 141 tests, among them the model tests of the TP2 path, which uses the rebuilt attention.
- **Slot −1 (open question 5):** In the reference's pages, every row that no slot of the rank names is zero. The number of written rows equals the number of valid slots. So `reshape_and_cache_flash` skips −1.
- **`CPTritonContext`:** The reference runs `CorrectAttnCPOutKernel` per layer with the variant of the first call; the port chose per call.
  - The golden run repeated `decode_t1` with the context of `prefill_t2100`, whose LSE stride was divisible by 16. The result was bitwise equal to the fresh context on both ranks.
  - The test checks this finding too.
  - *Addendum (building block 8):* Since then the port keeps the context like the reference, and the test replays the repetition (§8.2).
- **Limits:**
  - Synthetic data, no model weights and no TP4 run of the reference.
  - The reference's DCP group has two ranks, like every pair with TP4/DCP2. That a real TP4 run forms the same groups is inferred (§3.1).
  - B, the width of the block table and the specializations of the real route come only with building blocks 6 and 9.

## 5. Indexer with DCP2 in mode `safe` (building block 5)

### 5.1 What DCP changes in the indexer

Reread in `common/qsa_indexer.py` and `nvidia/ops/qsa_indexer.py`; the golden run (§5.3) measured the spec values.

- **Compressed cache:** `QSACompressedKeyCache.get_kv_cache_spec` gives the block size B · dcp_size and `dcp_sharded` only without DCP. So a block holds the compressed keys of all 2B tokens that it spans, on every rank.

| DCP | Block size of the spec | `dcp_sharded` | Rows per block (`num_states`) | Bytes per page |
|---|---|---|---|---|
| 1 | 1 088 | yes | 272 | 69 632 |
| 2 | 2 176 | no | 544 | 139 264 |

- **Slots:** `QSAIndexerMetadataBuilder` passes `num_states` as `storage_block_size` to `_build_qsa_metadata_kernel`. A token that closes a group writes to `block_table[g // S] · S + g mod S` with g = p // c and S = 544; block 0 and columns beyond the table give −1.
- **Raw-key ring:** `CircularBufferSpec` without DCP sharding, unchanged.
- **Selection:** the same kernels as with TP2, with new specializations for the page size. Each rank selects itself. The splitting of the decode rows over the DCP pair exists only with decode length 8 (Phase 6).
- **Logits budget:** `docker_runtime.sh` sets `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=32` only for `qwen4_moe` with TP2, with `QWEN4_SM75_TUNING` (mode `fast`) and for the Flash-Next routes. So TP4 in `safe` computes with the default 512 MB from `envs.py`.
- **Inferred, confirmed in §6:** With DCP the compressed cache shares the block table of the main KV group. Both span 2B tokens per block, and `is_uniform_type` allows mixed sharding for full-attention specs with their own slot mapping. Building block 6 checks this against the reference's planner.

### 5.2 Port

- **`vllm-model/src/qsa.rs`:**
  - `QsaCacheLayout::dcp_size` and `QsaDims::compressed_rows(block_size, dcp_size)` give the rows per block; `QsaCache` sees the compressed cache with this page size.
  - `compressed_slot` computes the rule of the metadata kernel on the host, as before in `QsaMetadata`.
  - `sparse_indexer_max_logits_bytes` gives the budget per TP size; `QsaDims::max_logits_bytes` replaces the fixed constant of 32 MB.
  - The selection is broken down into free functions after the functions of the reference: `decode_logits`, `select_paged_decode`, `prefill_logits`, `prefill_shard`, `select_paged_prefill`, `expand_block_indices`; `store_rows` is public. `QsaLayer` calls them with the same arguments as before.
  - `QsaMetadata::new` rejects `dcp_size` ≠ 1 with an error: The slot mapping of the main KV with DCP comes with building block 6.
- **`vllm-runner/src/kv_cache.rs`:** computes the page of the compressed cache via `compressed_rows`, with `DCP_SIZE = 1` until building block 6.

### 5.3 Golden run

- **Script:** `kernels-aot/golden/qsa_indexer_dcp.py`, started with `golden/run.sh` on GPU 0.
  - It builds the spec via the real `QSACompressedKeyCache` with DCP 1 and 2 and then calls the functions of the reference: `build_qsa_metadata_triton` with `storage_block_size` = `num_states`, `qsa_store_cache_rows`, `qsa_select_paged_decode` or `qsa_select_paged_prefill` with `tune_sm75` and `expand_qsa_block_indices`.
  - A wrapper around `_topk` captures scores and selection of every call.
  - The selection runs twice. The manifest records whether the reference chooses the same blocks, as a set and in order.
- **Data:** synthetic in the shapes of a TP4 rank: indexer 4 × 128, budget 2 048, compression 4, so 512 blocks; B = 1 088 as in §4.2.
- **Cases:**

| Case | Requests (computed + new) | Rows | Reference twice: same order / same sets |
|---|---|---|---|
| `decode_batch` | 4 999 + 1, 699 + 1, 0 + 1, 2 175 + 1, 8 703 + 1 | 5 | no / yes |
| `prefill_short` | 100 + 20, 0 + 17 | 37 | yes / yes |
| `prefill_over_budget` | 2 100 + 300 | 300 | no / **no** |
| `prefill_long` | 15 360 + 1 024 | 1 024 | no / yes |

  `decode_batch` covers block boundaries (positions 2 175 and 8 703 close the last group of a block). `prefill_long` is the case that TP4 splits over its ranks (at least 1 024 rows, context from 16 384). The reference computes it with a TP group of one rank, so all rows; that is what the four ranks together must produce.
- **Triton:** `golden/triton.sh` builds 9 variants, all 9 **byte-equal** to the reference:
  - `_store_qsa_rows_kernel` 2, `_qsa_mqa_paged_uniform_kernel` 1, `_qsa_mqa_paged_prefill_kernel` 1, `_expand_qsa_indices_kernel` 1;
  - `_build_qsa_metadata_kernel` 4; the port computes the metadata on the host and does not load them.
  - The list is in `kernels-aot/golden/qsa-indexer-dcp/triton/specs.jsonl`, status "from test scaffold, not validated".

### 5.4 Result

- **Test** `vllm-model/tests/qsa_indexer_dcp.rs`: four rank processes on two GPUs with the simulated TP4 communicator (§3.3), `QsaDims` from the configuration of the checkpoint for TP4. For this `vllm-model` switches the feature `sim-tp` on only as a dev dependency; runtime builds remain without it.
- **Bitwise equal on all four ranks:**
  - rows and page bytes of the compressed cache with DCP 1 and 2 against the reference's spec;
  - the compressed slots of all cases;
  - the pages after storing the keys;
  - the decode scores completely, the prefill scores in the visible columns (see below);
  - the prefill scores of each rank's TP4 share (`prefill_long`, 256 rows each);
  - the expansion of the reference's blocks to token indices.
- **Finding scores:** `_qsa_mqa_paged_prefill_kernel` writes only the columns below the visible blocks, into a workspace that is never cleared (`new_empty`). Behind them is whatever was in memory before, in the reference as in the port. `persistent_topk` reads only the visible columns.
- **Selection:** In every row the port's selection, like the reference's, is a valid top-512 of the same scores: no chosen column is worse than one left out.
  - The port chooses other blocks than the reference only in `prefill_over_budget`: 39 to 46 of 300 rows per rank. In this case 79 rows have a tie at the threshold (scores exactly 0, from the sum of the ReLU over the heads). The reference itself chooses other sets there in the second run.
  - In the other cases the sets are equal; the order changes as in the reference.
  - With equal blocks the token indices are equal too; the count column is equal in all rows.
  - The TP4 split (4 × 256 rows, then all-gather over the simulated communicator) gives the same selection as the unsplit reference.
- **Consequence for §1.6:** The run shows the mechanism that the inventory inferred. The same selection on the same inputs gives different sets with ties. So the two ranks of a DCP pair can choose different blocks for the same row. That is not measured on a real DCP pair.
- **Limits:**
  - synthetic data, no model weights;
  - B = 1 088 and the shared block table are inferred (building block 6; confirmed in §6);
  - the budget of 32 MB in mode `fast` with TP4 comes with the modes (Phase 6);
  - the indexer does not yet run in the DCP path of the model in the port; the slot mapping of the main KV with DCP is still missing (building block 6; both caught up in §6, with model weights only in building block 8).
  - *Addendum (building block 8):* The server addresses the compressed cache in kernel pages of 272 rows, not 544, with a table of 244 columns (§8.2). The goldens here check the kernels with the page size of the spec; they remain valid as kernel tests.

## 6. KV and slot mapping with DCP in the runner (building block 6)

### 6.1 What the reference's planner does

The paths are described in §1.4; here only what the golden run executes.

- **Worker:** After loading it calls `update_block_size_for_backend`. `_align_hybrid_block_size` (`platforms/interface.py:950-1060`) aligns B to the page of a GDN state. A DCP factor does not enter there, only the KV heads and the GDN state per rank. After that `get_kv_cache_spec` (`v1/worker/gpu/attn_utils.py:140`) collects the specs of the layers.
- **Engine core** (`v1/engine/core.py:273-362`): `resolve_kv_cache_layout`, `get_global_kv_cache_groups` and `get_kv_cache_configs`.
  - `is_uniform_type` admits specs with and without DCP sharding in one group if all are full-attention specs and each is sharded or has its own slot mapping. The compressed cache (`block_size` 2B, unsharded, own slot mapping) thus fits the main KV (B, sharded).
  - `adjust_dcp_kv_cache_interleave_size` only takes effect with KV transfer. The interleave stays 1.
- **Worker after the plan:** width of the block table `get_block_table_width(max_num_blocks_per_req, B)`, with `max_num_blocks_per_req = cdiv(max_len, 2B)` and the alignment `128 / ggT(128, B)`. The slot mapping is computed by `BlockTables.compute_slot_mappings` with `_compute_slot_mappings_kernel`.

### 6.2 Golden run

- **Script:** `kernels-aot/golden/kv_dcp.py`, started with `kv_dcp.sh` on GPU 0, one container per rank.
  - It builds the reference's model like `tp_weights.py` (§2.1) as rank r of a group, with faked TP and DCP groups. The weights are `load_format="dummy"`, because the specs do not depend on them.
  - After that it calls the functions from §6.1 in the order of worker and engine core, with `VLLM_KV_CACHE_LAYOUT=BLNHC` like the route.
  - For the slots it builds the real `BlockTables` per DCP rank of the pair and calls `compute_slot_mappings` for seven steps of a request.
- **Runs:** route fp8-KV with `max_model_len` 1 048 576, available memory 8 131 300 160 B (a nominal value, not a measurement).
  - TP2 without DCP, rank 0: the method probe; the plan must equal that of the TP2 tape run.
  - TP4 with DCP2, ranks 0 and 3: one rank of each DCP pair, with the slots of both ranks of the pair.
- **Steps (computed + new):** 0 + 300, 2 100 + 200, 2 175 + 1, 2 176 + 1, 4 351 + 1, 4 352 + 1, 6 000 + 1 000. They cover the boundaries of the 2B blocks with TP4. The request holds blocks 7, 3, 12, 5 of the main group.
- **Result of the reference:**

| | TP2, DCP 1 | TP4, DCP 2 |
|---|---|---|
| B before / after alignment | 64 / 2 112 | 64 / 1 088 |
| padded GDN page (bytes) | 1 081 344 | 557 056 |
| Groups | 3 × GDN, PLE, ring, main | same |
| Main group | 10 × main KV and 10 × compressed keys | same |
| Main group sharded / own slot mapping | yes / yes | yes / yes |
| Scheduler block of the main group (tokens) | 2 112 | 2 176 |
| Blocks of the main group for 1 M tokens | 497 | 482 |
| Width of the block table | 498 | 482 |
| compressed keys per layer and block (bytes) | 135 168 | 139 264 |
| Page of all groups in one block (bytes) | 12 165 120 | 6 963 200 |
| Number of blocks at the nominal value | 668 | 1 167 |

  - The TP2 column equals the tape run, including the 668 blocks of the route.
  - Ranks 0 and 3 give the same plan, except for the DCP rank.
  - The 1 167 blocks with TP4 follow from the nominal value. The real number depends on the free memory of the T10 (building block 9).
- **Checksums (SHA-256):**

| File | SHA-256 |
|---|---|
| `kv-dcp/out/w2d1r0/plan.json` | `0b2fc4317b14d6e22543bf48445661d4c7b44bd53ec807b9739d9b4846989f86` |
| `kv-dcp/out/w4d2r0/plan.json` | `d9d505e8edb5573a6ca3ec8b1bc8af8ab635cd8d24ce1670a9420470b46c3fc9` |
| `kv-dcp/out/w4d2r3/plan.json` | `7aeafb2c2dd39b32ae33c0536382935483c22159c80b42781b14995bf32ddf46` |

### 6.3 Port

- **`vllm-runner/src/kv_cache.rs`:**
  - `KvLayout::new(config, tp, dcp_size, max_model_len, kv_dtype)` with the checks of the reference: TP divisible by DCP; for GQA TP above the number of KV heads, DCP at most TP / KV heads, query heads per KV head divisible by DCP; NVFP4 KV only with DCP 1.
  - New fields `dcp_size` and `dcp_rank` (`tp_rank % dcp_size`).
  - `group_kind(g)`: The main group grows in blocks of B · DCP tokens, as the scheduler assigns them. `blocks_per_request` and the block pool compute with that.
  - Width of the block table `cdiv(max_len, B · DCP)`, aligned with B.
  - Page of the compressed keys via `compressed_rows(B, DCP)`.
  - The compact plan rejects DCP; only the NVFP4-KV route uses it.
  - `qsa_dims` and `qsa_layout` are now on the layout, so that tests without a GPU read them.
- **`vllm-model/src/qsa.rs`:**
  - `main_slot` computes the DCP branch of `_compute_slot_mappings_kernel` on the host. Without DCP it gives the previous rule.
  - `QsaCacheLayout::dcp_rank`; the checks of `Qwen4ExpQSAImpl` (fp8-KV with DCP, B divisible by the interleave).
  - `QsaMetadata::new` accepts DCP and holds size and rank, with accessors for tests.
  - `QsaLayer::forward` gets the DCP group. If the metadata say DCP > 1, it calls `forward_qsa_dcp` after zeroing the output, like `Qwen4ExpQSAImpl.forward`. If group and metadata do not fit together, there is an error.
- **`vllm-model/src/dcp.rs`:** `CP_KV_CACHE_INTERLEAVE_SIZE = 1`, the default. Neither the launcher nor `docker_runtime.sh` set it.
- **`decoder.rs`, `model.rs`:** `MixerStep::Qsa` and `ModelStep` carry the DCP group.
- **`vllm-runner`:**
  - `Route::dcp_size`, 1 for the three previous routes. The TP4 route comes with building block 8.
  - `RankSetup::with_runner` builds the DCP group after the TP group, like `initialize_model_parallel`. A group of one rank gets no communicator.
  - `Runner::new` checks that DCP group and KV layout fit together, and passes the group to every step.

### 6.4 Result

- **Test** `vllm-runner/tests/kv_dcp.rs`, without GPU, green on ki-rig:
  - `layout_matches_the_reference_planner`: B, DCP rank, GDN page, role and page of each group, blocks per request, scheduler block, width of the block table, page of the pool and the number of blocks at the nominal value. In addition, group and offset of each of the 61 caches (30 GDN, 1 PLE, 10 each of ring, compressed and main KV). All equal for TP2 and both TP4 ranks.
  - `slot_mappings_match_the_reference_kernel`: all 35 slot mappings (7 with TP2, 14 each for the two TP4 runs) equal to the reference's kernel. In addition the block table of the rank.
  - `dcp_is_refused_where_the_reference_refuses_it`: the rejections from §6.3.
- **Confirmed:** B = 1 088 (§4.2) and the shared block table of the compressed keys (§5.1).
- **Limits:**
  - Static KV: The port gets the number of blocks given. It does not reproduce how the reference measures it from free memory. For TP4 the measured value is missing (building block 9).
  - The sections of `KVBlockZeroer` with DCP are not checked against the reference. The golden run does not capture them. With TP2 the tape run continues to check them.
  - The DCP path of `QsaLayer` and the runner with DCP group do not yet run with model weights. The simulated TP4 in building block 8 does that.
  - The interleave is fixed at 1, as in the reference without KV transfer.

## 7. Humming tables and kernels for TP4 (building block 7)

### 7.1 How the reference builds the tables

- `HummingExpertsBase.init_humming_moe` calls `humming.tune.get_heuristics_config` for w13 and w2 when the experts are created (`model_executor/layers/fused_moe/experts/fused_humming_moe.py:159-200`). The result is rows `(lo, hi, config)` over `valid_shape_m`. If w2 applies the router weights, the reference switches Stream-K off in all rows.
- The tuner reads the device properties of the GPU it runs on: number of SMs (`humming/tune/base.py:148, 503`) and for process_input number of SMs and L2 size (`tune/process_input.py:200-332`). Tables for another device therefore cannot be produced on ki-rig.
- **Correction to the plan:** PLAN-PHASE4 named 40 SMs for the T10, and so did the FP8 recipe README from Phase 3. That was not substantiated. Public data sheets contradict each other: TechPowerUp lists the Tesla T10 16 GB with 3 072 shaders, HMC-tech with 48 SMs, fpsbench with 3 584 shaders (56 SMs), sysrqmts the GRID RTX T10-16 with 4 608 shaders (72 SMs). Both places are corrected. Building block 9 reads off the number of SMs on the hardware.
- Dense fp16 layers (attention, GDN and shared expert projections) run in the reference over `F.linear`, that is cuBLAS. The port calls the same operation of the same libtorch. There are no Humming tables for that. Only the INT4 route has dense Humming tables, and there is no 4 × T10 profile for it.

### 7.2 Golden run

- **Script** `kernels-aot/golden/nvfp4_moe.py`:
  - builds the model from the NVFP4 checkpoint (mounted read-only) with the arguments of the parity reference as one rank with faked TP and DCP groups, like `tp_weights.py`;
  - computes `RoutedExperts.forward_modular` (Humming, `HummingIndexedExperts`) in layer 0 on fixed inputs and routings. Each case runs twice;
  - also computes the shared expert (fp16 over cuBLAS, `reduce_results` off).
- **Cases:** 1, 2, 3, 8, 16, 37, 64, 128, 256, 512, 1 024, 2 048 and 4 096 tokens, as in the FP8 golden from Phase 3.
- **Hooks:** `golden/run.sh` loads recording and op tape. New is `RUSTPORT_GOLDEN_MODEL`: It mounts the checkpoint read-only and sets the KV layout of the routes.
- **Method probe:** The same script also ran as rank 0 of TP2 (`nvfp4-moe-tp2`). From it `recipe.sh` delivers exactly the tables of the route `2x2080Ti/…/nvfp4/dflash2-fp8kv-1x1M-text-image` (w13 10, w2 12, process_input 4 rows, kernels and `num_sms` equal). The route had them from 4 080 calls of the parity run. The 25 kernels and their `expected.jsonl` are equal too. So the golden run sees the same tables as the server.
- **Runs on GPU 0 of ki-rig**, rank 0, layer 0:

| | TP2 (`nvfp4-moe-tp2`) | TP4/DCP2 (`nvfp4-moe-tp4`) |
|---|---|---|
| I per rank | 256 | 128 |
| Second pass bitwise equal | 13 of 13 | 13 of 13 |
| Kernels (all byte-equal after `build.py`) | 25 | 25 |
| Cubin bytes | 7 573 080 | 7 507 160 |
| w13 bounds below 1 840 | 8, 16, 32 | 16, 32, 64 |
| w2 rows, `num_sms` | 12; 32, 64 and 68 | 12; same bounds and SM numbers |

- **Recipe** `kernels-aot/golden/nvfp4-experts-tp4/humming` (checked in): 20 GEMM kernels with float4e2m1 weights, all without Stream-K, plus 4 `process_input` kernels and `weight_repack_nk<4, 16, …>`. `moe-tables.json` comes from 39 calls and has the SHA-256 `aec7c611ba020b0e186e0de472f3ccdd3730a5f111d52b060f1a3fd530a2ccbd`.
- **Golden data** on ki-rig under `~/rustport/golden/<run>/out`, 97 MB each, not checked in:

| File | SHA-256 |
|---|---|
| `nvfp4-moe-tp2/out/golden.safetensors` | `3235af3d66006da6d13b13e9eb302e6b85a6abb411a85081cb6d0a8f8f33025c` |
| `nvfp4-moe-tp2/out/golden.json` | `bb2ece008d6aad34e8584947d53948829d6f734078c3e550b58cb1436d4291ff` |
| `nvfp4-moe-tp4/out/golden.safetensors` | `b130f67e77e56423f66317fc6492c72cec146cc1f9059cd8f8736384b0d5207d` |
| `nvfp4-moe-tp4/out/golden.json` | `b7b0aa6bac3c974c17557a72b511c66a371828f77d4231c8009769af3cac9ed0` |

### 7.3 Port

- Nothing changes in the code of the experts. `MoeBlock` takes kernels and tables from the `humming/` directory passed to it. For TP4 that is `target/aot-nvfp4-tp4/humming`, built from the recipe, with `RUSTPORT_AOT_NVFP4_TP4` in the test wrapper.
- `MoeBlock::shared_expert` is now public, so that the test can check it separately.
- **Test** `vllm-model/tests/nvfp4_experts_tp4.rs`:
  - loads layer 0 with the port's own loader as rank 0 of TP2 or TP4;
  - computes routed experts and shared expert on the inputs of the golden run;
  - requires bitwise equality, because the reference reproduces itself bitwise;
  - checks TP2 with kernels and tables of the route, TP4 with those of the recipe.

### 7.4 Result

- **TP2 and TP4:** Routed experts and shared expert are bitwise equal to the reference in 13 of 13 cases each.
- **Workspace** on ki-rig: 148 tests green, `clippy -D warnings` and `fmt --check` clean.
- **Confirmed:**
  - The loader slices the NVFP4 experts correctly for TP4. According to §2 this already held byte for byte, now it also holds for the output.
  - `routed_experts` and the repacking work with I = 128.
  - In TP4 shape the shared expert gives the same bits over cuBLAS as the reference.
- **Limits:**
  - The tables apply to 68 SMs. For the T10, building block 9 builds recipe and tables on the hardware.
  - Rank 0 is checked. The other ranks have the same shapes and therefore the same kernels and tables. Their weight slices are confirmed byte by byte (§2).
  - The FP8 experts in TP4 shape are covered by the golden test from Phase 3, building block 11, also for 68 SMs. An FP8 checkpoint is still missing (decision 4).
  - The remaining dense layers in TP4 shape (QSA, GDN, hyper-connection, LM head) run against the reference only in the simulated TP4 (building block 8).

## 8. Simulated TP4 on ki-rig (building block 8)

### 8.1 Decision and setup

- **Deviation from the plan:** PLAN-PHASE4 §4.4 provided only for the port with a simulated communicator, compared with a tolerance against TP2. Decision in this building block ("reference simulated"): The reference also runs as TP4/DCP2 with four workers, two per GPU. This way the smoke test compares port and reference exactly in the same computation and delivers the Triton variants of all four ranks.
- **Reference** (`parity/run_sim_tp4.sh`, only in the parity copy `~/rustport/ref-fork`):
  - `parity/allow_sim_tp4.sh`, active only with `RUSTPORT_SIM_TP4=1`:
    - The launcher accepts two GPUs for TP4 (2 × GPUs = TP × PP).
    - It bypasses the DCP block (decision 2, variant a) and sets `--distributed-executor-backend mp`.
    - `tools/docker_runtime.sh` checks the peers with TP / 2. Otherwise the `RuntimeError` of the check lands in the server log, and `wait_for_ready` aborts the start.
  - `parity/sim_tp4/sitecustomize.py` (`rp_simtp`):
    - Rank r runs on GPU r mod 2 (`get_local_gpu_index`).
    - Groups whose ranks share a GPU get a host communicator. These are the TP and the EP group. All-gather runs over the CPU group in rank order, all-reduce as a sum in rank order. The log reports "group tp:0 on devices [0, 1, 0, 1]: host collectives", and likewise for ep:0.
    - The DCP groups {0, 1} and {2, 3} span both GPUs and stay with NCCL.
  - **Memory:**
    - Two processes per GPU distort the reference's memory measurement. It reports "Available KV cache memory: -6.63 GiB", and the start aborts.
    - The route `simtp4` (`parity/routes.sh`) therefore sets a fixed KV with `--kv-cache-memory-bytes` 1 GiB per rank, which skips the measurement.
    - In addition there are `MAX_MODEL_LEN` 262 144 instead of 1 048 576 (3.4 GiB KV per rank do not fit twice on 22 GiB) and `GPU_UTIL` 0.47.
  - Profile `4xT10/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-1x1M-text-image.env`, mode `safe` without spec decode (A2), NVFP4 checkpoint, 260 W.
  - **Start:**
    - The model occupies 6.51 GiB per rank.
    - 154 blocks of 6 963 200 B (1 073 741 824 // 6 963 200); vLLM reports "GPU KV cache size: 320,398 tokens".
    - The groups have 262 144 (four times), 4 and 2 176 tokens per block.
- **Port:**
  - Route `simtp4` (`vllm-runner/src/route.rs`): fp8-KV, a shared pool with the reference's 154 blocks, `max_model_len` 262 144, budget 4 096 tokens, DCP 2.
  - `rank.rs`: If ranks share a GPU, the rank takes the simulated TP communicator from §3.3. That exists only with the feature `sim-tp` of the test build; without the feature it is an error. `vllm-runner` passes the feature through to `vllm-sys`.
  - Invocation: `rustport-parity --route simtp4 --devices 0,1,0,1`.
- **Kernels:**
  - `golden/triton.sh` builds 103 variants of 55 kernels from the recording of the reference run. All 103 are byte-equal to the reference's Triton cache.
  - The list is in `kernels-aot/golden/simtp4-parity/triton/specs.jsonl`, status "from simulated TP4, not validated".
  - Humming: `humming/collect.py` gives on the run the same 25 kernels and the same `expected.jsonl` as the recipe from building block 7. The port therefore takes `target/aot-nvfp4-tp4`.

### 8.2 What the goldens of building blocks 4 to 6 did not show

Both findings surfaced only in the run with model weights. The port aborts as soon as a kernel variant is missing, and found both this way.

1. **Kernel pages of the compressed keys:**
   - The first port run aborted in the first step: `_store_qsa_rows_kernel` had no variant for pages of 544 rows. The server uses 272.
   - **Cause** (`v1/worker/utils.py`):
     - `prepare_kernel_block_sizes` does not split a packed group (BLNHC, block outermost). The main group keeps B = 1 088 as the kernel block.
     - `AttentionGroup.create_metadata_builders` also gives the compressed cache 1 088 tokens with `select_common_block_size(1088, [QSAIndexerBackend], …)`, so 272 rows per page. Its spec, however, spans 2 176 tokens (544 rows).
     - `map_kv_cache_to_kernel_blocks` therefore sees the cache in pages of 272 rows. `kernel_block_stride` is 6 963 200 / (272 · 128 · 2) = 100.
     - `map_to_kernel_block_table` turns block b into the pages 100 b and 100 b + 1. The indexer's table is 244 wide (2 × 122).
   - **Substantiated** by the server's variants:
     - `_build_qsa_metadata_kernel` with `storage_block_size` 272 and 244 columns;
     - `_store_qsa_rows_kernel`, `_qsa_mqa_paged_prefill_kernel` and `_qsa_mqa_paged_uniform_kernel` with `PAGE_SIZE` 272, the last one with `PAGE_TABLE_WIDTH` 244.
   - **Why the goldens did not show it:**
     - The golden run of building block 5 called the reference's functions directly with the page size of the spec (544).
     - That of building block 6 called only the planner.
     - The split into kernel pages happens only when the runner builds its attention groups.
     - The kernels read the same rows, only addressed differently. Page size and table width are, however, constants of the kernels.
     - Without DCP both sizes are equal (TP2: 528 rows), and nothing is mapped.
   - **Port:**
     - `QsaCacheLayout::compressed_pages` gives rows per page, pages per block and the stride, with the check of `packed_kernel_blocks_are_mappable`.
     - `QsaCache` sees the compressed cache in these pages.
     - `QsaMetadata` builds the page table from it (`compressed_table`) and computes the compressed slots with it. The indexer reads this table.
   - **Test** `kv_dcp.rs::compressed_pages_match_the_simulated_server`: 272 rows, 2 pages per block, stride 100 and width 244 for all four ranks. With TP2 it stays 528 rows without mapping.
2. **`CPTritonContext` and the warm-up:**
   - The second port run computed the first prompt and aborted in the second. `CorrectAttnCPOutKernel` had no variant for an LSE rank stride (tokens × heads) that is divisible by 16. The reference never compiled this variant.
   - **Cause:**
     - `CPTritonContext` keeps, per layer, the variant of the first call (§4.3).
     - In the server the first call is during startup. `compile_or_warm_up_model` has no warm-up run of its own without compile sizes and CUDA graphs.
     - The sampler's warm-up, `_dummy_run(num_tokens=min(max_num_seqs, max_num_batched_tokens))` with 1 token, does compute the attention, though.
     - In the startup phase the recording shows first the indexer's decode kernel, then `CorrectAttnCPOutKernel`. In the parity run the reference compiles no further variant of the correction.
   - **Port:**
     - `dcp::CpTritonContext` reproduces the context: It keeps the variant of the first call and afterwards launches it with `TritonCache::launch_variant`.
     - Each `QsaLayer` has its own context.
     - `Runner::new` fills it with the variant that the reference's warm-up call chooses (`TextModel::prime_dcp_contexts`). No kernel is launched in doing so.
   - **Test** `qsa_dcp.rs`: now also replays the last check of the golden run, `decode_t1` with the context of `prefill_t2100`. The result is bitwise equal to the reference on all four ranks.

### 8.3 Result

- **Runs** over the 32 prompts of the parity set up to 2 048 tokens (A6), with `compare.py` without tolerance:

| Comparison | Tokens until the first deviation | max\|Δlogp\| | Result |
|---|---|---|---|
| Reference simulated, pass 1 against 2 (`p4-simtp4-ref`) | 8 446 / 8 446 | 0 | PASS |
| Port against reference, pass 1 | 8 446 / 8 446 | 0 | PASS |
| Port against reference, pass 2 | 8 446 / 8 446 | 0 | PASS |
| Reference simulates TP4 against TP2 reference `p2-ref-a` | 1 787 / 8 446 | 4.37 | different |

  - Port and simulated reference give the same tokens, the same length and the same top-20 logprobs in all 32 prompts, bit for bit.
  - TP4 computes differently from TP2: sums over four instead of two ranks, the attention in two DCP parts with LSE correction. Against TP2, 3 of 32 prompts are token-identical (`short-arithmetic`, `short-system`, `medium-07`). In the others the first token deviates at position 0 to 161. The TP2 port is bitwise equal to the TP2 reference up to 2 048 tokens (Phase 2), so the comparison with the port's TP2 run from plan §4.4 gives the same.
- **Run time** (no throughput statement: two processes per GPU, TP collectives over the host, 260 W):
  - port 1 319 s for 8 446 tokens, about 6.4 tokens/s;
  - reference 2 182 s measured in the client, about 3.9 tokens/s, with HTTP server.
- **Workspace** on ki-rig: 149 tests green, among them `kv_dcp.rs` with the new test and `qsa_dcp.rs` with the repetition. `clippy -D warnings` with and without feature `sim-tp` and `fmt --check` are clean.
- **Limits:**
  - TP and EP group sum in reference and port over the host in rank order. NCCL on four GPUs sums in its ring order, so the bits can deviate. Parity on 4 × T10 is outstanding (building block 9).
  - Fixed KV of 1 GiB per rank (154 blocks) and `max_model_len` 262 144 instead of 1 048 576. The prompts stay below 2 048 tokens of context, the indexer budget is not exceeded.
  - Kernels and Humming tables apply to 68 SMs (2080 Ti).
  - Of the reference's warm-up, the port reproduces only what remains after startup: the variant of the DCP correction. Other effects of the dummy run are not reproduced; the run shows none.
  - Status of the route `4xT10/…/nvfp4/dflash2-fp8kv-1x1M-text-image`: "built, not validated".

## 9. Documentation and status per profile (building block 10)

- **[STATUS.md](STATUS.md)** tracks the state of the port for all 12 validated profiles of Qwen4-35B-A3B of the reference (tag `v0.3.5-post8`), not only for the six 4×T10 profiles of this phase. Phases 2 and 3 so far appeared only in their findings.
- **Terms:** "parity measured" (with hardware and setting), "built, not validated" and "not yet built" (with the phase that brings the parts). What all profiles lack is stated once up front: server and scheduler (Phase 5), DFlash2 and the modes (Phase 6), launcher (Phase 7).
- **4 × T10:**
  - All six profiles stand at "built, not validated", as PLAN-PHASE4 §6 provides without four GPUs.
  - For the NVFP4 profile 1×1M the simulated run from §8 is noted, with its deviations (`max_model_len` 262 144, 1 GiB KV per rank).
  - The FP8 profiles are checked only kernel by kernel without a checkpoint (decision 4).
  - Profiles with several requests additionally need Phase 5.
- **Experimental profiles** (DCP1, Looped Qwen4) keep the status of the reference; the port does not build them separately.
- **Brought up to date:**
  - the state table in §1.9;
  - the link in [PHASE-PLAN.md](PHASE-PLAN.md) under Phase 4;
  - `rust/README.md`: link to STATUS.md and the crate table with all four crates (so far only `vllm-sys` was in it).
- **Profiles of the reference** under `profiles/` remain unchanged. Their READMEs describe the reference and its measured values, not the port.

## 10. Closing Phase 4

The user closed Phase 4 on 2026-12-21, with the status "built, not validated" (decision 1).
- The basis for the code is commit 98b15a567c; only documents came after it.
- The code tree on ki-rig on which the tests ran matches this state file for file: 858 files under `rust/` (all except `rust/README.md`, which is only documentation), compared by MD5.
- Building block 9 is not built. It needs four GPUs.

### Criteria from PLAN-PHASE4 §6, without four GPUs

| Criterion | Result | Evidence |
|---|---|---|
| `cargo clippy -- -D warnings`, `cargo fmt --check`, `cargo test` | green. 149 tests across the whole workspace, none failed, on ki-rig in the reference container. `clippy -D warnings` with and without feature `sim-tp` as well as `fmt --check` ran clean again at closing | `~/rustport/logs/p4-b8-workspace.log`, `~/rustport/logs/p4-close-lint.log` |
| Loader slices byte-equal to the reference's loaders, all four ranks | met for NVFP4 and INT4 with the real checkpoints. The FP8 experts are checked on synthetic weights. Without a checkpoint the path through `ModelWeights::load` with FP8 remains unchecked | §2 |
| Goldens per kernel bitwise equal, otherwise a documented bound | **bitwise equal:** DCP collectives (§3); QSA with DCP2 in all stages and all four ranks (§4); scores, slots and pages of the indexer (§5); KV layout and 35 slot mappings (§6); NVFP4 experts and shared expert in TP4 shape, 13 of 13 cases (§7). **Bounds:** With ties the indexer's selection is a valid top-512; the reference itself chooses different sets there (§5.4). The FP8 experts are as far from the reference as the reference is from itself (Phase 3, building block 11) | §3–§7 |
| Smoke test with simulated TP4 reported | reported. The whole parity set up to 2 048 tokens ran: 32 prompts, 8 446 tokens, in two passes bitwise equal to the likewise simulated reference. The reference reproduces itself there | §8.3 |
| Status "built, not validated" | met for all six 4×T10 profiles. [STATUS.md](STATUS.md) names evidence and gaps per profile | §9 |
| No `todo!`, `unimplemented!` or stub | met: no hits in `rust/` | search on 2026-12-21 |

The criteria "with four GPUs" (A6 as in Phases 2 and 3) are not reached. They belong to building block 9.

### Open at closing

1. **Building block 9, parity on 4 × T10.** It needs the hardware. Only there can the following be checked:
   - recording, recipe and tape of a real TP4 reference;
   - the Humming tables for the SM number of the T10;
   - the order of the fp16 all-reduce over NCCL on four PCIe GPUs (§1.10, question 4);
   - the number of blocks of the KV cache and whether the extensible KV cache stays on (§1.10, question 3);
   - the DCP groups and backends of a real TP4 run (§3.4);
   - whether the two ranks of a DCP pair choose different blocks with ties (§5.4).
2. **FP8 checkpoint** (decision 4). The loader as a whole, data types and shapes as well as the entry `architectures` remain unchecked (§1.10, question 6).
3. **Not checked against the reference:**
   - the sections of `KVBlockZeroer` with DCP (§6.4);
   - effects of the warm-up beyond the variant of the DCP correction (§8.3).
4. **Still undecided from Phase 3:** `GPU_UTIL=0.95` and the spread criterion below 2 048 tokens for INT4 ([FINDINGS-PHASE3](FINDINGS-PHASE3.md) §8, items 1 and 2). Decided on 2026-12-23: confirmed ([PLAN-PHASE6](PLAN-PHASE6.md) §9, question 6).

### Carried over into later phases

- **Phase 5:**
  - several requests per step for the profiles 2×524K, 4×262K, 2×360K and 3×200K, with `LONG_PREFILL_TOKEN_THRESHOLD`;
  - prefix caching on the TP4 route (§1.10, question 2);
  - the number of blocks of the KV cache from free memory, as the reference measures it. So far it is given (§6.4).
- **Phase 6:**
  - DFlash2 with DCP, plus the decode splitting of the indexer over the DCP pair with decode length 8 (§1.6);
  - the MTP experts in FP8 (§2.5);
  - the settings that §1.2 assigns only to mode `fast`: tuning, static KV with DCP2, indexer budget 32 MB, cuBLAS indexer and CUDA attention of the FP8 profiles;
  - CUDA graphs.
- **Phase 7:** the launcher that reads the profiles.
- The branch `rust-port/phase4-tp4` is not pushed.
