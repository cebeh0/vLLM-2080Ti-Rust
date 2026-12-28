<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

# Findings phase 8 – Muse Glimmer 1.5 30B, basic version

As of: 2026-12-28, work in progress. The plan is [PLAN-MUSE.md](PLAN-MUSE.md). Building block 1 (reference) is in §1 to §4, building block 2 (text front end) in §5, building block 3 (configuration, weights, second model family) in §6 and §8, building block 4 (kernels) in §7, building block 5 (text model) in §9.

Everything here was run on 2 × RTX 2080 Ti 22 GB with NVLink, with the checkpoint "Uncensored", an edited version of the NVFP4 release, and its NVFP4 draft. The original checkpoint is not tried.

## 1. The reference

The image of the fork's `v0.3.8` was built from its Dockerfile. The route is the port's own profile, `rust/profiles/muse15-30b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-1x1M-text-image.env`: NVFP4 weights, FP8 KV, DFlash2 with 7 drafts, one request, 1,048,576 tokens, 94 % of the GPU memory.

| First start, mode `fast`, with drafts | |
|---|---|
| Time until ready | 359 s, later starts 94 to 96 s |
| Weights per card | 10.68 GiB |
| KV cache per card | 8.16 GiB, 2,512,916 tokens, 2.40 requests of full length |
| CUDA graphs | 60 s, 0.09 GiB |
| GPU memory per card while serving | 21,411 to 21,517 MiB |

- **It starts with drafts and answers.** The error of [weicj/vLLM-2080Ti-Definitive#344](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/344) did not occur with this profile.
- **`fast`, `normal` and `aggressive` are the same** for Muse: the launcher gives the server the same command line. All three run decode steps in CUDA graphs. `safe` runs without graphs.
- **A step that checks 7 drafts runs in a decode graph, too:** the largest graph has 8 rows.
- **The launcher's tool parser is `qwen3_xml`** for Muse unless `TOOL_CALL_PARSER` says otherwise. The model has its own format, so the parity route sets `muse_glimmer`.
- **The chat template writes today's date into the prompt**, in UTC. Comparisons fix it with the template argument `current_date`.
- **The threshold for long prefills has no effect** with one request at a time; it needs a second one that waits.
- **Without drafts** (`safe`) the KV cache has 9.5 GiB per card: 47,900 blocks, 3,012,101 tokens, 2.87 requests of full length. The cards then hold 20,391 MiB.
- A prompt of 262,144 tokens was served in `safe` without drafts. One close to the limit of 1,048,576 is not tried yet.

## 2. The reference does not repeat itself

Two starts of the same image with the same prompts (greedy, or with a seed, up to 2,048 tokens):

| Compared | Bitwise equal |
|---|---|
| second start, prompts without prefix cache | 2 of 50 |
| second start, prompts repeated | 2 of 29 |
| second start, with a seed | 1 of 20 |
| one start, repeated prompt against its first run | 17 of 29 |

The top-20 log probabilities differ from the first token on, the tokens part after 20 to 260 tokens. `safe` does not agree with `fast` either (1 of 20 with a seed).

`rust/parity/salted.py` narrows it down. It sends the same prefill five times to one server, each past the prefix cache. Up to 48 tokens and with 512 tokens all five are the same. With 64, 96, 128, 192, 256, 1,024, 2,048 and 4,096 tokens all five are different.

**Cause.** Humming splits the work of a matrix product between the blocks of the GPU (stream-K). If more than three blocks share a tile, each adds its FP16 partial sum with an atomic operation, in the order in which they happen to finish. FP16 sums depend on the order. The Qwen4 images have the same code; this is why the INT4 route of Qwen4 is not reproducible ([FINDINGS-PHASE3.md](FINDINGS-PHASE3.md)).

**The fork has a patch for it**, `docker/sm75/patches/nemo/humming-stream-k-order.patch`, but `v0.3.8` applies it to its Nemo image only.

## 3. The reference that is used for parity

`rust/parity/ordered/` builds a second image: `v0.3.8` with that patch and nothing else. With it

- all 17 prefill lengths of `salted.py` give the same bits five times in one start, and ten times across two starts;
- 29 of 29 repeated prompts are bitwise equal across two starts, with drafts, in `fast`.

**What still changes an answer** is the shape of a step, because it decides how the work is split:

- *Prefix cache.* In one start without drafts, 18 of 29 prompts give the same bits when they are sent again. The other 11 differ from the first token on: the second time their beginning comes from the prefix cache, so the prefill is shorter.
- *Drafts.* None of 29 prompts gives the same log probabilities with and without drafts, 5 have the same tokens. A step that checks 7 drafts has 8 rows, one without drafts has one.

A comparison therefore needs the same prompts in the same order with the same settings.

So the bitwise comparison of the plan runs against this image. The unchanged image stays the reference for speed, and the port has to lie within its spread when it uses the unchanged kernels. Both cases are what section 5 of the plan names.

## 4. The kernels of the route

Recorded with the ordered image, `fast` with drafts and `safe` without:

| Library | Kernels |
|---|---|
| Humming | 78, for 8 shapes of dense layers |
| Triton | 97 variants of 42 kernels: sampler, input preparation, the draft's attention, KV writes and rotary embedding |
| FlashInfer | two attention modules (window and full) |
| `vllm_sm75_muse` | norm and packed embedding |

The linear layers get FP16 inputs, also those of the MLP, whose checkpoint entries would allow 4-bit inputs.

The recipe builds ahead of time as for Qwen4: all 78 Humming kernels and the 96 Triton variants of the first recording are byte by byte those of the reference.

## 5. Text front end

`crates/vllm-text/src/muse/`: tokenizer, chat template, reasoning and tool parser. Compared with goldens of the reference's own code, complete and streamed.

- **`v0.3.5-post8` and `v0.3.8` do not differ** in the text and server part this route uses.
- **Chat template** as Rust code. The port checks the SHA-256 of the checkpoint's template (`ea996e9c9830…`) and refuses another one.
- **The detokenizer holds bytes back** until they form whole characters. If a prompt ends inside a character, the first text of the answer has the whole prompt in front. Left as it is.
- **Tool choice needs no grammar:** `required`, a named function, strict and single calls are all served by parsing.

Three deviations:

1. **Lone surrogates in tool arguments.** The reference fails when it writes the answer (HTTP 500, or an error in the stream). The port writes U+FFFD.
2. **Deeply nested JSON.** The reference follows 9,997 levels, the port stops at 1,000 and returns the text unparsed.
3. **`\w` in names.** The port knows the letters of Unicode 16, the reference's `regex` module those of a newer version. It matters only directly next to a tag or attribute name.

## 6. Configuration and weights

`crates/vllm-model/src/muse/{config,weights}.rs`. The loader brings the dense NVFP4 layers into Humming's layout with the reference's own repack kernel.

- **The global scale changes on the way.** The reference stores `1 / max` and inverts it again in FP32. For some layers that changes the last bit. The port does the same.
- **`lm_head` is padded** from 101,024 to 101,120 rows per card, because Humming needs multiples of 256.
- **The embedding uses the original scale**, not the inverted one.
- `abliteration_edit_nvfp4.safetensors` lies next to the checkpoint, but its index does not name it. It is ignored, as in the reference.

## 7. Kernels

- **`vllm_sm75_muse`:** `norm.cu` and `embed.cu` are taken over unchanged (`docker/sm75/runtime/muse/`) and built into `libvllm_sm75_muse.so`.
- **FlashInfer's attention** is compiled at run time in the reference. The port builds the two modules of the route ahead of time from the same templates, with the fork's patch for the tile size (`docker/sm75/patches/muse/`).
- **Same results.** 4 norms, the embedding and 14 attention calls (prefill, prefill behind a prefix, decode, 7 drafts, two requests, each with and without window) give the reference's bits.
- **Modules stay loaded.** The CUDA runtime finds a kernel by the address of its host function. When a FlashInfer module was unloaded and another one took its addresses, the call hung or crashed. The port now keeps every module mapped for the life of the process. The reference never unloads one either.
- **Same machine code.** The test `muse_ops` compares the code, the constants and the attributes of every kernel with the reference's libraries: 3 kernels of `vllm_sm75_muse` and 76 of each attention module are equal. Whole libraries cannot be compared, because the compiler writes process numbers into internal names.
- **One Triton kernel less.** The reference copies the page numbers of a step from a table on the GPU with `_copy_page_indices_kernel`. In the port the host has these numbers and writes them itself. The attention gets the same input.

## 8. Second model family in the runner

A checkpoint names its family (`model_type`): `qwen4_moe` or `muse_glimmer`. The runner chooses at one place, in `rank.rs`. What differs lies behind two types: `KvLayout` with the layout of each family, and `Target` with the inputs and the call of the target model. Scheduler, sampler, graphs and the exchange between the cards are shared.

**KV cache of Muse** (block size 64 tokens, 212,992 bytes per block):

| | Groups | Blocks for a request of full length |
|---|---|---|
| without drafts | 3 window groups and 1 full group, 13 layers each | 16,675 |
| with drafts | 3 window groups of 13, 5 of the draft with 1 layer each, 1 full group of 13 | 17,160 |

- The layers of the window groups are dealt in turns, so layer `l` is in group `l % 4`.
- A window group needs 97 blocks per request: 2,047 tokens of the window and 4,096 tokens of two steps in flight.
- New blocks are zeroed only with drafts, because the draft's FP16 keys then share blocks with the target's FP8 keys.
- Blocks behind the window count as block 0 in the tables the attention reads.
- The reference finds no reasoning tokens for Muse and turns the thinking budget off. The port does the same.

## 9. Text model

`crates/vllm-model/src/muse/{model,attention}.rs`, without drafts, against the recorded run of the ordered reference on both cards:

- 996 tensors per card after loading: equal.
- One prompt of 158 tokens, one prefill and three decode steps: the output of every module is bitwise equal, 876 outputs per step and card.
- Three prompts of 158, 2,107 and 9,281 tokens: the greedy tokens are equal. The second begins behind a cached prefix, the third runs in five chunks across the window.
