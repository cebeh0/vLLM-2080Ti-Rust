<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

# Findings phase 8 – Muse Glimmer 1.5 30B, basic version

As of: 2026-12-29. The plan is [PLAN-MUSE.md](PLAN-MUSE.md). The reference is in §1 to §4, the parts of the port in §5 to §14, the comparison of the answers in §15 to §17, the long run in §18, the speed in §19, the counter-check of Qwen4 in §20, the spread of the unchanged reference in §21, the acceptance criteria in §22, Meta's own checkpoint in §23.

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
- A prompt of 262,144 tokens was served in `safe` without drafts, one of 1,047,237 tokens in `fast` with drafts (section 15).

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
- all 50 texts of the parity set, 27 of them once more from the prefix cache and 20 with a seed are bitwise equal across two starts, with drafts, in `fast` as in `safe`.

**What still changes an answer** is the shape of a step, because it decides how the work is split:

- *Prefix cache.* In one start without drafts, 18 of 29 prompts give the same bits when they are sent again. The other 11 differ from the first token on: the second time their beginning comes from the prefix cache, so the prefill is shorter.
- *Drafts.* None of 29 prompts gives the same log probabilities with and without drafts, 5 have the same tokens. A step that checks 7 drafts has 8 rows, one without drafts has one.

A comparison therefore needs the same prompts in the same order with the same settings.

So the bitwise comparison of the plan runs against this image. The unchanged image stays the reference for speed, and the port has to lie within its spread when it uses the unchanged kernels. Both cases are what section 5 of the plan names; the second one is in section 21.

## 4. The kernels of the route

Recorded with the ordered image, `fast` with drafts and `safe` with and without:

| Library | Kernels |
|---|---|
| Humming | 78, for 8 shapes of dense layers |
| Triton | 97 variants of 42 kernels: sampler, input preparation, the draft's attention, KV writes and rotary embedding |
| FlashInfer | two attention modules (window and full) |
| `vllm_sm75_muse` | norm and packed embedding |

The linear layers get FP16 inputs, also those of the MLP, whose checkpoint entries would allow 4-bit inputs.

The recipe builds ahead of time as for Qwen4: all 78 Humming kernels and all 97 Triton variants are byte by byte those of the reference. It is checked in under `rust/kernels-aot/routes/muse15-30b/`.

From the same recipe the unchanged image builds the kernels of the unchanged reference: all 78 Humming cubins are byte by byte those of a recording with that image, in `fast` with drafts. That recording needs no other Triton variant either.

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

## 10. Draft model

`crates/vllm-model/src/dflash/`, with the shared embedding and head in `muse/model.rs`. The checkpoint is a DFlash2 model of 5 layers, like Qwen4's, but in the second style of the reference: residuals in FP32, no transport between the cards for SM75, dense NVFP4 layers.

- **Embedding and head are the target's**, the head with its quantized weights. The embedding's norm is applied twice, once by the embedding and once by the draft.
- **Each layer has its own KV cache group.**
- **The candidates' scores are bounded** (`nan_to_num`), as in `v0.3.8`.
- **Scales the checkpoint does not list** stay at −1.0 in FP16 in the reference. No kernel reads them. The port loads them the same way, so that the weights can be compared completely.
- **Checked** against a recorded run on both cards: 110 tensors per card after loading, and 1,448 outputs per card in 14 steps, all bitwise equal.

The scheduler limits long prefills to 128 tokens next to other requests, with and without drafts. Qwen4 has such a limit (2,560) only with drafts and several sequences. The route of Muse has one sequence, so the limit acts only while a second request waits.

## 11. Whole runs through runner and scheduler

`parity/run_engine.sh` records the reference's engine, `parity/run_engine_port.sh` sends the same 81 requests through the port's scheduler and runner: 37 with a context above 2,048 tokens, 42 within it, 2 sampled without a seed. The longest prompt has 256,155 tokens. Both sides with the ordered kernels, one request at a time, prefix caching on.

| Run | Steps | Result |
|---|---|---|
| `safe` with drafts | 10,335 | schedule and drafts equal in every step, 79 of 79 requests bitwise equal, the 2 unseeded ones equal up to where the tokens part |
| `fast` with drafts | 10,340 | the same: schedule and drafts equal in every step, 79 of 79 requests bitwise equal, the 2 unseeded ones equal up to where the tokens part |
| `safe` without drafts | 22,081 | schedule equal in every step, 79 of 79 requests bitwise equal, the 2 unseeded ones equal up to where the tokens part |

Two errors showed up on the way:

- **End of a text.** The port took the end token from the configuration. The reference takes it from the tokenizer (`<|end_of_text|>`) and adds the ones of `generation_config.json`.
- **Limit of long prefills.** See section 10.

The reference's first run in `fast` did not end: after 26 of 81 requests the driver reported Xid 119 on both cards, that is, their GSP processor no longer answered, and only a restart of the machine brought them back. The repetition with the same requests ran through, and so did the port's run. It is the only such error since the start of the project; the cause is unknown.

## 12. Image processor

`crates/vllm-media/`: the patches of 14 × 14 pixels in raster order, two frames, merged 2 × 2, at most 4,096 tokens per image. The resize is Lanczos with antialiasing.

Checked against the reference's processor with generated pictures: the resized sizes for 20,000 combinations of picture size and token limit, the patches for 4,741 of them, and all 256 values of a byte after the normalization, in FP32 and FP16. The reference gives a picture the same patches in one call with others as by itself (9 pictures of equal and different sizes), so the port takes them one by one.

**Whole runs with images.** Run `p8-b9-tape`, in `safe` without drafts: 17 chats with one to five pictures, from 40 × 40 to 6000 × 40 and 3000 × 2000 pixels, two equal pictures in one chat, and prompts of up to 7,014 tokens whose pictures do not fit into one step of the encoder. The port plans every step like the reference and gives the same bits on both ranks: for one chat all 561 recorded outputs of its first step, for the others the stages of the encoder and the end of the text model (`engine_answers_the_chats_with_images_of_muse`).

**Vision encoder.** On the same 17 chats every compared output is bitwise equal on both ranks, for `image-full` all 559 of them (`vision_encoder_of_muse_matches_reference_on_both_ranks`). Five pictures of 1024 × 1024 in one chat run in three passes of two, two and one, two equal pictures are computed once.

## 13. Launcher

The port's launcher reads the checkpoint's `model_type` and chooses the route. The profile of Muse lies in `rust/profiles/`, because v0.3.8 ships none for this card. `kernels-aot/golden/launcher.sh` ran weicj's launcher of v0.3.8 on 483 inputs. The port gives the server the same settings in 301 cases, both refuse 139, and the port alone refuses 40, for settings it does not have. Three it starts on the route's settings all the same.

What differs on purpose, or was not expected:

- **Tool parser.** v0.3.8 falls back to `qwen3_xml` for Muse. The port takes `muse_glimmer`, the format of the checkpoint's chat template.
- **`QUANTIZATION` missing.** v0.3.8 then starts Muse without the kernels of the route. The port knows only the route and starts it.
- **Allowed origins.** v0.3.8 allows no other origin for a server on this machine and all of them in the LAN. The port does the same for Muse. For Qwen4 it keeps the behavior of v0.3.5-post8.
- **Page layout of the KV cache.** v0.3.8 asks for `BLHNC` only with drafts. Without them it uses `LBNHC`. The port has `BLHNC` in both cases. The layout decides where a value lies, not what it is.

## 14. KV cache and scheduler

`kernels-aot/golden/kv_manager.sh` and `scheduler.sh` drive the reference's KV manager and scheduler of v0.3.8 through prepared and random loads, without the model. The port repeats every call.

| Recording | Settings | Loads | Extent | Result |
|---|---|---:|---|---|
| KV manager | with DFlash2 | 27 | 50,117 calls, 76 prefix hits | equal |
| | without a draft | 13 | 39,865 calls, 60 prefix hits | equal |
| | without prefix caching | 27 | 53,358 calls | equal |
| Scheduler | with DFlash2 | 80 | 12,909 steps | equal |
| | without a draft | 41 | 9,179 steps | equal |
| | without prefix caching | 80 | 14,082 steps | equal |
| Scheduler with images | with DFlash2 | 36 | 3,529 steps, 331 images | equal |
| | without a draft | 34 | 6,342 steps, 307 images | equal |

Compared are the results of every call, the free blocks and their order, and the state of every group and request (`kv_manager.rs` and `scheduler.rs` in `vllm-core/tests/`). The plan of the buffer is equal too: groups, block counts, and size, stride and place of every layer, for a context of 1,048,576 tokens and the block counts the reference chooses itself, 41,124 with DFlash2 and 47,919 without (`layout_of_muse_matches_the_reference_planner`).

What Muse brings along:

- **Three of four layers have a window.** Their groups give blocks back while a request runs: a block behind the last 2,048 tokens is free as soon as no step in flight reads it. A prefix hit needs only the blocks the window still reads.
- **Page sizes.** Without a draft every layer has the same page, and the reference counts a group's page per layer. With the draft, whose pages are eight times as large, it counts all layers of a group together. The memory is laid out alike in both cases.
- **Without prefix caching a request gets no block hashes.** The recording script hashed them all the same at first, which the engine of the reference does not do (`v1/engine/core.py`). The script was corrected and the recording repeated.

## 15. Full context

Run `p8-eng-long`: `fast` with drafts and the ordered kernels, one request at a time, prefix caching on. Two prompts nearly fill the context of 1,048,576 tokens, and four short ones come before, between and after them.

| Request | Prompt | Output | Result |
|---|---:|---:|---|
| Question about the whole document | 1,047,237 | 256 | bitwise equal |
| Second question about the same document | 1,047,239 | 64 | bitwise equal |
| Another document | 30,160 | 256 | bitwise equal |
| Three chats | 258 to 261 | 160 each | bitwise equal |

The schedule is equal in all 9,202 steps and the drafts are equal in all 9,198 steps that have any. No request was preempted. Tokens and top-20 log probabilities are compared.

**The second question reads the whole document again**, in the reference and in the port: only 128 of its 1,047,239 tokens come from the prefix cache. Each of the two prompts took 37 to 40 minutes on either side. The runs record every step, so this is no measurement of speed. Why the reference keeps so little of the document was not looked into; the port plans the same.

## 16. Over HTTP

Whole servers with drafts, images and prefix caching on, the same requests to both sides, the reference with the ordered kernels (section 3), 41,000 KV blocks on both sides. The reference runs once in `fast`, which stands for `normal` and `aggressive` too (section 1), and once in `safe`.

| Step | `fast` and `safe`, each | `normal` and `aggressive`, each |
|---|---:|---:|
| Texts | 50 prompts, 13,248 tokens | 29, 9,856 |
| The same texts again, from the prefix cache | 48 prompts, 12,864 tokens | – |
| Sampling with a seed | 20 prompts, 6,565 tokens | 20, 6,565 |
| Chats with images | 57 chats, 3,088 tokens | 35, 1,768 |
| The same chats again | 57 chats, 3,088 tokens | – |
| Single requests: streams, tools, reasoning, errors | 61 | 61 |
| Single requests with images | 27 | 27 |

**All of it is bitwise equal:** every token, every top-20 log probability and every accepted draft (9,723 of 25,256 in the texts of `fast`, 9,736 of 25,200 in `safe`). In `safe`, where the servers count, the 20 counters of the engine are equal after every step, too. The longest text has 256,155 tokens. In `fast` and `safe` the requests of the original's launcher after a start (smoke request, 4,096/128 and 32,768/512) go through on both sides.

A first round found two differences outside the tokens. Both are corrected, each with a test:

- **Usage of images.** The reference counts an image with the two tokens that frame it, the port counted the embeddings only.
- **`thinking_token_budget`.** The reference refuses it for Muse with status 400, because its reasoning parser names no start and end of the reasoning. The port accepted it.

## 17. Launcher and runtime image

The same requests to the server as a user starts it: `rustport-launcher` with the profile in `fast`, the runtime image without Python, the KV cache as large as the server measures it. Compared with the recording of section 16. The last run, `p8-http-fast-image3`, is with the image after all changes of this phase (41,853 blocks, 2,557,462 tokens).

- **Everything is equal bit for bit:** 50 texts, the same texts from the cache, sampling, both passes with images and all 61 and 27 single requests.
- **An earlier run differed in the first text, and had to.** After a start the launcher sends a short test chat. The run was on the day whose date the recorded prompts carry, so the first 149 tokens of chat and first text were the same. 128 of them came from the prefix cache, while the recorded server computed the whole prompt. A prompt that comes from the cache is computed in other pieces, which changes the last bits. The answer is bit for bit the one the reference gives to this prompt when it comes from the cache.
- **The image has all libraries that Muse needs.** Both processes together load 46 files of the image, 3 of the driver and 77 kernels, and nothing that is not on the list (`image/check.py`). The list is that of Qwen4, unchanged.
- **The guided start** offers the profile of Muse for its checkpoint and refuses the draft model of Qwen4. Server, a chat, `--status` and `--stop` work, and the status page shows model, route and values of both cards.

## 18. Long run

Run `p8-soak-fast`: launcher and runtime image in `fast` with drafts, the KV cache of the profile. For 95 minutes the same round again and again, 84 requests with 14,920 answered tokens: the texts of the parity set up to 50,000 tokens, chats with images, and at the end of each round a request whose client leaves in the middle of the answer. Every round has a cache salt of its own, so it computes everything anew. Then the prompt that nearly fills the context, 1,047,239 tokens (`rust/parity/run_soak.sh`).

- **19 rounds, 1,596 requests: from the second round on every answer is the same**, in tokens and top-20 log probabilities.
- **The first round differs in one answer**, a chat with one gray image. In the reference the same answer changes in the same way: its first three rounds (`p8-soak-ref`, ordered kernels) are bit for bit those of the port. The cause is the cache of image embeddings. In the first round the image is computed alone. A later chat of the round has it next to three others and computes the four together, which changes the last bits, and that result stays in the cache.
- **The answer to the full context is that of the reference**, bit for bit. For this the ordered reference got the same prompt under the same conditions, alone and with nothing in the cache (`p8-soak-ref-full`).
- **GPU memory** stays at 21,238 MiB per card from the second round to the end, with the full context, too.
- **Open files and threads** do not grow: 151 or 152 files, 38 to 86 threads.
- **Host memory grows and then stops.** In this run the highest value of a round went from 3,996 to 4,413 MiB, in steps that came with the images. A second run settles whether that ends: `p8-soak-images`, with nothing but the 37 short chats with images, 72 rounds and 2,664 requests in 45 minutes. All processes together have 3,825 MiB in the first round, about 4,500 after 18 and 4,590 after 40; from there to the end it is the same value, with peaks of 60 MiB. It is no leak. The reference has 9,966 MiB in the benchmark. The answers are the same from the second round on here, too.

## 19. Speed

Measured on 2026-12-29 at 260 W with `rust/parity/run_bench.sh`: the launcher's benchmark, single requests, images and long answers, prefix caching and DFlash2 as in the profile, each side with its own number of KV blocks. The reference is the unchanged `v0.3.8`. In `fast` six rounds with three starts each, in changing order: the reference, the port with the ordered kernels (section 3), the port with the kernels of the unchanged reference. In `safe` three rounds with two starts each.

Median in tokens/s, smallest and largest value in brackets:

| Mode | Side | Prefill 4,096 | Decode 4,096/128 | Prefill 32,768 | Decode 32,768/512 |
|---|---|---:|---:|---:|---:|
| `fast` | Reference | 1,598 (1,594–1,609) | 254.6 (251.8–255.2) | 1,498 (1,496–1,498) | 262.5 (262.3–263.3) |
| | Port, ordered kernels | 1,593 (1,590–1,603) | 265.2 (264.7–265.5) | 1,492 (1,491–1,494) | 273.0 (272.8–273.0) |
| | Port, unchanged kernels | 1,593 (1,587–1,605) | 264.3 (264.1–264.7) | 1,489 (1,488–1,491) | 272.2 (272.0–272.2) |
| `safe` | Reference | 1,599 (1,596–1,611) | 133.6 (130.0–135.4) | 1,498 (1,498–1,499) | 135.9 (135.2–138.8) |
| | Port, ordered kernels | 1,596 (1,589–1,602) | 262.9 (262.5–263.6) | 1,493 (1,492–1,493) | 270.5 (270.4–270.6) |

**These decode rates need a text that repeats itself.** In the benchmark the target model accepts nearly every draft: 512 tokens take 66 steps, 7.8 tokens each. In the 50 texts of the parity set (section 16, `safe`) it accepts 39 % of the drafts, which makes 3.7 tokens per step. Decode in real chats is lower on both sides accordingly; it was not measured here.

**The port ships the ordered kernels.** They repeat their answers bit for bit and are not slower than the unchanged ones: prefill the same, decode 0.3 % faster.

### 19.1 Host targets

Port divided by reference, medians, ordered kernels:

| Target of [PHASE-PLAN](PHASE-PLAN.md) | `fast` | `safe` |
|---|---:|---:|
| Prefill 4,096 and 32,768 (≥ 0.99, in `fast`) | 0.997, 0.996 | 0.998, 0.996 |
| Decode 4,096/128 and 32,768/512 (≥ 0.99, in `fast`) | 1.041, 1.040 | 1.969, 1.991 |
| First token, 4,096 tokens (≤ 1.0) | 0.999 (2,539 / 2,542 ms) | 1.000 (2,539 / 2,539 ms) |
| First token, image 448 × 224 (≤ 1.0 for the time being, was ≤ 0.8, see 19.2) | 0.946 (348 / 368 ms) | 0.867 (348 / 401 ms) |
| Server CPU per token, 128/2,048 (≤ 0.5) | 0.052 (0.6 / 10.9 ms) | 0.160 (3.6 / 22.2 ms) |
| Start with warm caches (≤ 0.8) | 0.290 (27.3 / 94.0 s) | 0.304 (27.3 / 89.9 s) |
| Start with all files read from disk | 56.6 / 141.0 s, one start each | – |
| Host memory, all processes (≤ 1.0) | 0.357 (3,558 / 9,966 MiB) | 0.353 (3,466 / 9,820 MiB) |
| GPU memory per card, highest value (≤ 1.0) | 0.979 (20,642 / 21,092 MiB) | 0.979 (20,646 / 21,080 MiB) |
| KV cache in tokens (≥ 1.0), after the change in 19.3 | 1.018 (2,557,462 / 2,512,916) | 1.015 (2,579,888 / 2,541,819) |

### 19.2 The first token after an image

The target of 0.8 comes from Qwen4, where the reference spends much time on the host. With Muse Glimmer it does not, and the rest is the same GPU work on both sides. A probe on 2026-12-29 (`fast`, 646 prompt tokens, 128 of them cached, 12 requests of each kind, median in ms):

| Request | Port | Reference |
|---|---:|---:|
| Tokenizing the prompt with an image, which prepares the image (`/tokenize`) | 1.3 | 6.0 |
| First token, new image | 426 | 437 |
| First token, image whose embeddings are in the cache | 406 | 405 |
| First token, text of the same length | 415 | 416 |

- **The prefill decides.** In the port the step with the 518 new tokens takes 355 ms when the embeddings are there. The host has launched all of it after 90 ms, the rest is waiting for the GPU. The first text follows one or two steps later, because the answer begins with tokens of its format.
- **What an image adds** is 20 ms in the port and 33 ms in the reference. Even if it cost nothing, the port would be at 406 of 437 ms, 0.93.
- With the same kernels the target cannot be reached. On 2026-12-29 the user set "not slower than the reference" for Muse Glimmer for the time being, which is met. The 0.8 becomes a goal of the phase with new kernels.

### 19.3 The size of the KV cache

In the measurement above the port's cache was 0.1 % smaller than the reference's: 41,093 instead of 41,124 blocks per card, 6 MiB. Both sides embed the largest image once at the start and give the KV cache what the peak of that leaves.

- **Cause:** In the port's image encoder intermediate results lived until the end of their function. The trial run peaked 1,009 MiB above what stays in memory, and it was the image that set the peak: without one it is 287 MiB lower.
- **Change:** They go as soon as nothing needs them. The peak is 855 MiB, the cache has 41,853 blocks, 2,557,462 tokens, in `safe` 42,220 blocks, 2,579,888 tokens. The GPU memory in the table is from before the change; the larger cache adds about 150 MiB, which leaves it below the reference. The computation is the same: the encoder's test against the reference is bit for bit equal, image sizes, budgets and repeats included.
- **Not taken:** Multiplying the interpolated position embeddings in place would have given another 73 MiB. The product is then rounded to the table's float16, and the test fails from the first layer on.

## 20. Qwen4 is unchanged

Checked on 2026-12-29 with the code and the image of this phase, in `fast` with DFlash2.

**Answers.** All six routes start through launcher and runtime image. They got the requests of [FINDINGS-PHASE6](FINDINGS-PHASE6.md) §15 and §21, 1×1M the whole set, the others the short one, and are compared with the reference's recordings from there:

| Route | Texts | Sampling with seed | Image chats | Single requests |
|---|---|---|---|---|
| FP8-KV 1×1M | 50, within the criterion | 25/25 equal | 57, within the criterion | 61 and 27 equal |
| FP8-KV 2×524K | 32/32 equal | 25/25 equal | 37/37 equal | 61 and 27 equal |
| FP8-KV 3×300K | 32/32 equal | no recording | 37/37 equal | 61 equal, with images no recording |
| FP8-KV 4×262K | 32/32 equal | 25/25 equal | 37/37 equal | 61 and 27 equal |
| NVFP4-KV 1×208K | 32/32 equal | 25/25 equal | 40/40 equal | 61 and 27 equal |
| INT4 1×420K | 32, within the spread | 25, within the spread | 37, within the spread | 37 of 61 and 17 of 27 equal |

"Equal" is bit for bit, drafts included. The criterion for 1×1M is that of Phase 6: equal up to 2 048 tokens, above that within the reference's own spread. INT4 has only the spread, because the reference does not repeat itself there: the port is the farthest from the others in 10 of 32 texts (16 expected), 15 of 25 with sampling (12.5) and 18 of 37 with images (18.5). Of its single requests 30 vary between the reference's runs, too, and four differ from all of them; in Phase 6, §21.2, there were four without images and one with. The launcher starts 4×262K only with the check for its tight KV cache turned off, as before.

**Speed.** 1×1M, six runs per side at 260 W, port / reference: prefill 6,208 / 6,206 and decode 413.8 / 412.1 tokens/s at 4,096/128, 5,652 / 5,624 and 402.1 / 402.0 at 32,768/512. All host targets are met: first token 0.992, after an image 0.669, server CPU 0.068, start 0.253, KV cache 1.019, GPU memory 0.977, host memory 0.400.

## 21. Within the spread of the unchanged reference

Sections 11 and 15 to 18 compare with the ordered reference. The unchanged v0.3.8 does not repeat itself (section 2), so here only its spread counts, as for INT4 with Qwen4. On 2026-12-29 it was started three times in `fast` and three times in `safe`, each time with the short set of `run_http.sh`: everything up to 2,048 tokens (`p8-stock-*`). The port ran with the same requests, once with the kernels of the unchanged reference and once with the ordered ones it ships.

If the port is one more sample like the others, it is the farthest from the rest in half of the prompts. The distance is the largest difference of the log probabilities at the first token (`spread.py`):

| Set | Prompts | Port, unchanged kernels | Port as shipped | Expected |
|---|---:|---:|---:|---:|
| Texts, `fast` | 29 | 15 | 15 | 14.5 |
| Sampling with a seed, `fast` | 20 | 11 | 10 | 10 |
| Chats with images, `fast` | 35 | 15 | 17 | 17.5 |
| Texts, `safe` | 29 | 11 | 11 | 14.5 |
| Sampling with a seed, `safe` | 20 | 8 | 6 | 10 |
| Chats with images, `safe` | 35 | 18 | 18 | 17.5 |
| **All** | **168** | **78** | **77** | **84** |

- **The port lies within the spread**, with both sets of kernels. The first token is the same in all 168 prompts, and the accepted share of the drafts lies between those of the reference's starts or, with the unchanged kernels, at most 0.24 points beside them.
- **Above 2,048 tokens** there are two older starts in `fast` with all 50 texts (`p8-b1-fast-a`, `-b`). The shipped port is the farthest in 32 of 50, expected are 33.3.
- **Single requests** (61 and 27): 69 to 73 of the 88 answers are those of one of the starts. In 13 to 17 the reference's own starts disagree, too. At most one answer per run is another one although the three starts agree, always about a picture, and only its wording: "K with box X?" instead of "K with a box X". In `safe` the ordered reference words it like the port. Measured in the same way, the reference's third start differs from its first two in 5 answers in `fast` and in 8 in `safe`.
- As shipped in `fast` is the run `p8-http-normal-port`: the server does the same work in `normal` (section 1).

## 22. Acceptance

The user accepted Phase 8 on 2026-12-29, knowing the values below and what remains open. The criteria from [PLAN-MUSE](PLAN-MUSE.md) §5 against the evidence:

| Criterion | Result | Evidence |
|---|---|---|
| `cargo clippy -- -D warnings`, `cargo fmt --check`, `cargo test` | met: clean; all 571 tests of the workspace passed in one run on the final state, those on the cards one at a time, none ignored | run of 2026-12-29, 56 minutes |
| No `todo!`, `unimplemented!` or stub | met: no hits in `rust/crates` | search on 2026-12-29 |
| Up to 2,048 tokens bitwise equal to v0.3.8 where it repeats itself | met with the ordered v0.3.8 in all four modes: texts, sampling with a seed, images, single requests. Beyond the criterion also above 2,048 tokens, up to nearly the full context | §3, §11, §15 to §17 |
| Within its spread where it does not repeat itself | met with the unchanged v0.3.8 in `fast` and `safe` | §21 |
| Prefill and decode in `fast` at most 1 % below the reference | met: prefill 0.997 and 0.996, decode 1.041 and 1.040 | §19 |
| Host targets | met. One of them is weaker than planned: the first token after an image takes 0.946 of the reference's time in `fast`, 0.867 in `safe`. The plan said 0.8; on 2026-12-29 the user set "not slower than the reference" for the time being | §19.1, §19.2 |
| No Python at run time, start and stop through launcher and image | met: the image holds neither Python nor a shell | §17 |
| Qwen4: all six routes start, the parity set on 1×1M is unchanged | met | §20 |
| Qwen4: the speed is not lower | met: 1.000 to 1.005 of the reference, measured side by side. Compared with Phase 6 three of the four values are higher and the decode at 32,768 tokens is 0.4 % lower; the reference's is 0.8 % lower than on that day, too | §20, [FINDINGS-PHASE6](FINDINGS-PHASE6.md) §24.3 |

**What remains open:**

- **Only one checkpoint is measured,** the edited version "Uncensored". Meta's original was tried briefly after the acceptance (§23).
- **Only one route.** INT4 weights with their faster prefill are the natural next step, and need a download of about 17 GB.
- **The driver error** (Xid 119, §11) occurred once, in the reference, and not again since. Its cause is unknown.
- **Decode in real chats** is lower than in the benchmark on both sides and was not measured (§19).
- **0.8 for the first token after an image** is a goal of the phase with new kernels ([PHASE-PLAN](PHASE-PLAN.md)).
- **Agreed for afterwards:** the check of the foreign packages, directly after the acceptance.

## 23. Meta's own checkpoint

After the acceptance, on 2026-12-29, the user asked to load Meta's original, too, and to test that it starts, without a benchmark: [meta-models/Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4), revision `10be8b0a`, 17.4 GB. All files have the checksums of the repository. Configuration and chat template are byte for byte those of the version "Uncensored", so only the weights differ.

- **It starts** with the launcher and the runtime image like the other one, in `fast`, in 27 s with a warm page cache. It has the same KV cache of 2,557,462 tokens, ends with exit code 0, and there was no driver error.
- **It answers** text, code, one and two images, a tool call, a streamed request and a prompt of 17,354 tokens.
- **The answers are those of the reference.** Eight requests, greedy and one with a seed, went to the port as shipped and to the ordered v0.3.8 with the same checkpoint, both in `fast`: the thinking, the answers, the tool call and the token counts are equal in all eight. Two of them end at the limit of 2,500 tokens.
- **The model thinks at length,** on both sides. For a simple question in German it takes about 1,700 tokens, and for a question about a long list it first copies the list. A small `max_tokens` therefore often ends before the answer begins; `reasoning_effort` in `chat_template_kwargs` shortens the thinking.

Speed, `safe` and the whole parity set were not run with this checkpoint.
