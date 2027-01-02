<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- markdownlint-disable MD013 MD033 MD041 -->

<p align="center">
  <img src="assets/hero.svg" width="100%" alt="vLLM 2080 Ti Rust: large language models on two RTX 2080 Ti">
</p>

A server for large language models in Rust, made for one kind of machine: **two RTX 2080 Ti with 22 GB each, connected with NVLink**. It runs **Qwen4-35B-A3B** and **Muse Glimmer 1.5 30B** with text and images, up to 1 048 576 tokens of context and an OpenAI-compatible API, and needs no Python at run time.

<p align="center">
  <a href="#what-it-adds">What it adds</a> ·
  <a href="#speed">Speed</a> ·
  <a href="#status-page">Status page</a> ·
  <a href="#models">Models</a> ·
  <a href="#how-it-is-built">How it is built</a> ·
  <a href="#getting-started">Getting started</a> ·
  <a href="#what-it-does-not-do">Limits</a> ·
  <a href="#documents">Documents</a> ·
  <a href="https://github.com/cebeh0/vLLM-2080Ti-Rust/wiki">Wiki</a>
</p>

It is a port of **[vLLM 2080 Ti Definitive Edition](https://github.com/weicj/vLLM-2080Ti-Definitive)** by [weicj](https://github.com/weicj), "the original" below, which is based on [vLLM](https://github.com/vllm-project/vllm). New are the server, scheduler, model code, tokenizer, image processing and launcher, and the GPU kernels that write the answers. All other kernels are the original's. This is an independent project: neither weicj nor the vLLM project maintains or supports it.

## What it adds

What the port has over the original, and what each model gains from it on two RTX 2080 Ti with 22 GB and NVLink. Numbers read original → **port**, both as shipped: mode `fast`, with the draft model.

| Feature | What it changes | Qwen4&#8209;35B&#8209;A3B | Muse Glimmer, NVFP4 weights | Muse Glimmer, INT4 weights |
|---|---|---|---|---|
| **New GPU kernels** | Answers, tokens/s | 422 → **526** (1.25&nbsp;×) | 259 → **321** (1.24&nbsp;×) | 273 → **321** (1.17&nbsp;×)&nbsp;⁶ |
| **Server in Rust, no Python** | First token, short prompt | 93 → **35 ms** | 92 → **88 ms** | 50 → **41 ms** |
| | First token after an image | 121 → **83 ms** | 368 → **346 ms** | 223 → **190 ms** |
| | CPU time per token | 6.9 → **0.4 ms** | 10.8 → **0.5 ms** | 10.4 → **0.6 ms** |
| | RAM ¹ | 9.2 → **3.6 GiB** | 9.8 → **3.4 GiB** | 9.6 → **3.5 GiB** |
| | Start ² | 80 → **20 s** | 96 → **27 s** | 76 → **21 s** |
| **Both together, in the other modes** ² | Answers in `safe`, tokens/s | 92 → **516** | 134 → **319** | 165 → **317** |
| | Answers in `normal`, tokens/s | 296 → **484** | the same as `fast` | the same as `fast` |
| **Both together, several requests at a time** | Three short chats on 3&nbsp;×&nbsp;300K, tokens/s of all | 332 → **408** (1.23&nbsp;×) | one request only | one request only |
| **More room on the cards** | KV cache, tokens | 1.12M&nbsp;→&nbsp;**1.15M** | 2.51M → **2.56M** | 2.32M → **2.39M** |
| | In how many of the four modes a profile for several requests starts ³ | 2&nbsp;×&nbsp;524K: 0&nbsp;→&nbsp;**2**<br>3&nbsp;×&nbsp;300K: 2&nbsp;→&nbsp;**4** | one request only | one request only |
| **Profile for these cards** | 1M tokens on 2 × 22 GB, FP8 KV cache | both have one | **only the port** ⁴ | **only the port** ⁴ |
| **Sums in FP16**, an&nbsp;option&nbsp;⁵ | Reading a prompt, tokens/s | not for this model | 1 600 → **2 219** (1.39&nbsp;×) | not for these weights |
| | First token after an image | | 369 → **264 ms** | |
| **[Status page](#status-page)** | Speed and sensors in the browser | **yes** | **yes** | **yes** |

**Which weights for Muse Glimmer?** With Meta's INT4 weights a prompt is read 2.2 to 2.4 times as fast as with NVFP4 weights, on both sides: 3 785 instead of 1 601 tokens per second in the port. There its answers are written about as quickly, long ones up to 4 % slower, and as many of the [math questions](#same-quality) come out right.

**What stays the same:** long prompts are read as quickly as by the original with the same weights, and the [quality of the answers](#same-quality) is the same. What the original can do and the port cannot is under [limits](#what-it-does-not-do).

<sub>¹ With Qwen4's table of n-grams on disk, from an earlier measurement. In RAM, which the launcher prefers if there is room, it takes 19 GiB more on both sides.</sub><br>
<sub>² From earlier measurements than the rest, see [all numbers](#all-numbers).</sub><br>
<sub>³ With the draft model and an FP8 KV cache, on the test machine. 4 × 262K does not start on either side. With an NVFP4 KV cache 2 × 524K starts on both, in `fast`, the only mode it has.</sub><br>
<sub>⁴ The original has one profile for this model on 22 GB, with INT4 weights and an INT4 KV cache. Its others are for cards with 16 GB.</sub><br>
<sub>⁵ `FP16_SUMS=1`, for NVFP4 weights, off by default because it computes a little less exactly. Measured against v0.3.8.</sub><br>
<sub>⁶ Here the new kernels are those of the draft model only. The rest comes from the server and from computing two products of every layer in one call of the original's kernel.</sub>

## Speed

In `fast`, the mode the launcher starts, the port writes answers 1.17 to 1.25 times as fast as the original, here its release v0.3.10. It reads prompts as quickly.

<!-- "scheme:dark" of the narrow pictures has no space on purpose: GitHub's script for a fixed theme would else show them on wide pages, too. -->
<p><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme:dark)" srcset="assets/speed-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="assets/speed-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="assets/speed-dark.svg">
  <img src="assets/speed-light.svg" width="100%" alt="Bar chart of port and original in the mode fast. Decode in tokens per second: Qwen4-35B-A3B after a prompt of 4K 526 and 422, after 32K 507 and 410. Muse Glimmer 1.5 30B with NVFP4 weights after 4K 321 and 259, after 32K 332 and 267, with INT4 weights 321 and 273, then 324 and 276. Prefill is the same on both sides: for Qwen4 about 6 500 and 5 650, for Muse about 1 600 and 1 500 with NVFP4 weights, 3 800 and 3 250 with INT4 weights.">
</picture></p>

**Real chats are slower than this chart, on the original too.** The draft model guesses the next seven tokens, and every right guess saves a step. The benchmark's prompts repeat a short text, so nearly every guess is right. In the chats on the [status page](#status-page) below it was about one in four, and the server wrote 100 to 200 tokens per second, then still with the original's kernels.

Less work for the CPU also shows around the kernels, here with Qwen4 in `fast`:

<p><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme:dark)" srcset="assets/around-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="assets/around-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="assets/around-dark.svg">
  <img src="assets/around-light.svg" width="100%" alt="Port and original: start 20 and 80 seconds, first token after a prompt of 128 tokens 35 and 93 milliseconds, CPU time per token 0.4 and 6.9 milliseconds, RAM 3.6 and 9.2 GiB.">
</picture></p>

### Same quality

The new kernels round less often than the original's, so their answers are not the same bit for bit. That they are no worse was tested against limits fixed beforehand:

| | Original's kernels | New kernels |
|---|---:|---:|
| Qwen4: 1 319 math questions of GSM8K, right | 1 275 (96.7 %) | 1 275 (96.7 %) |
| Muse Glimmer, NVFP4 weights: the same questions, right | 1 277 (96.8 %) | 1 280 (97.0 %) |
| Muse Glimmer, INT4 weights: the same questions, right | 1 274 (96.6 %) | 1 274 (96.6 %) |

Every kernel was also compared with the same computation in FP64, and the probabilities of recorded texts with those of the original's kernels ([`FINDINGS-KERNELS.md`](../docs/rust-port/FINDINGS-KERNELS.md)).

**`NEW_KERNELS=none` gives the original's answers.** The port then gives the same tokens as the original's v0.3.10, bit for bit, with greedy sampling or a seed. That was compared on all eight profiles, with text up to 256 155 tokens, with pictures, and with several requests at a time ([`FINDINGS-V039.md`](../docs/rust-port/FINDINGS-V039.md) §7).

<a name="all-numbers"></a>
<details>
<summary><b>All numbers, and how they were measured</b></summary>

<br>

Tokens per second, one request at a time, in `fast`, both sides measured in turns in one night:

| | | Original v0.3.10 | Port |
|---|---|---:|---:|
| **Qwen4-35B-A3B** | Prefill 4 096 tokens | 6 514 | 6 551 |
| | Decode 128 tokens | 421.6 | **526.2** |
| | Prefill 32 768 tokens | 5 652 | 5 673 |
| | Decode 512 tokens | 409.6 | **507.1** |
| **Muse Glimmer 1.5 30B, NVFP4 weights** | Prefill 4 096 tokens | 1 606 | 1 601 |
| | Decode 128 tokens | 258.7 | **320.7** |
| | Prefill 32 768 tokens | 1 490 | 1 487 |
| | Decode 512 tokens | 266.7 | **331.7** |
| **Muse Glimmer 1.5 30B, INT4 weights** | Prefill 4 096 tokens | 3 759 | 3 785 |
| | Decode 128 tokens | 273.3 | **321.0** |
| | Prefill 32 768 tokens | 3 242 | 3 250 |
| | Decode 512 tokens | 275.5 | **323.7** |

With the original's kernels (`NEW_KERNELS=none`) the port was as fast as the original with Qwen4, within 1.5 % on 1 × 1M, and wrote the answers of Muse Glimmer with NVFP4 weights 4 % faster. That was measured on 2026-12-30 against the releases before.

The other profiles of Qwen4 in `fast`, decode after 4 096 / 32 768 tokens, one request at a time, from the same night:

| | Original v0.3.10 | Port | |
|---|---:|---:|---:|
| 2 × 524K | 424.8 / 415.8 ⁷ | 531.9 / 517.2 | **1.25&nbsp;×** |
| 3 × 300K | 426.8 / 420.0 | 534.1 / 522.7 | **1.25&nbsp;×** |
| 4 × 262K ⁸ | does not start | 535.9 / 526.8 | |
| NVFP4 KV cache, 1 × 1M | 402.9 / 386.8 | 453.1 / 432.8 | **1.12&nbsp;×** |
| NVFP4 KV cache, 2 × 524K | 407.4 / 392.7 | 456.3 / 438.9 | **1.12&nbsp;×** |

All of them read prompts about as quickly as 1 × 1M, and with an NVFP4 KV cache long ones a little quicker: 6 000 instead of 5 650 tokens per second.

Several requests at a time, Qwen4 in `fast`, tokens per second of all together, from the same night:

| | | Original v0.3.10 | Port | |
|---|---|---:|---:|---:|
| 2 × 524K | two short chats | 282.8 ⁷ | **328.5** | 1.16&nbsp;× |
| | two prompts of 4 096 tokens | 93.0 ⁷ ⁹ | **158.6** | 1.71&nbsp;× |
| 2 × 524K, NVFP4 KV cache | two short chats | 253.4 | **309.7** | 1.22&nbsp;× |
| | two prompts of 4 096 tokens | 93.9 | **124.5** | 1.33&nbsp;× |
| 3 × 300K | three short chats | 332.1 | **407.8** | 1.23&nbsp;× |
| | three prompts of 4 096 tokens | 102.7 ⁹ | **159.1** | 1.55&nbsp;× |
| 4 × 262K ⁸ | four short chats | does not start | **440.3** | |
| | four prompts of 4 096 tokens | does not start | **163.5** | |

<sub>⁷ As a benchmark only: as shipped the original does not start this profile with the draft model on the test machine, because its KV cache is 1.5 % too small for two requests of full length. The port starts.</sub><br>
<sub>⁸ As a benchmark only, from 2026-12-30: the port was told to start although four requests of full length do not fit into the memory. As shipped it does not start with the draft model, on either side.</sub><br>
<sub>⁹ Not the kernels alone: since v0.3.8 the original reads a long prompt in small pieces while others are answered. That makes the running answers steadier and gives less output in all; v0.3.5-post8 gave 153.6 tokens per second here on 3 × 300K. The port reads in large pieces. At the original's pace, which can be set, it gave 124.9 and 129.1 ([`FINDINGS-V038.md`](../docs/rust-port/FINDINGS-V038.md) §5).</sub>

The other modes, decode after 4 096 / 32 768 tokens. They are from earlier measurements, Qwen4 against v0.3.5-post8 and Muse Glimmer against v0.3.8. For Qwen4 the original's were made with the table of n-grams on disk and not in RAM. The port with the original's kernels was up to 3 % slower there, in Qwen4's `safe` 8 %, so the first column is not quite comparable. With INT4 weights both were measured in turns:

| | Original, earlier | Port, original's kernels | Port, new kernels |
|---|---:|---:|---:|
| Qwen4 `aggressive` | 407.3 / 396.4 | 414.9 / 403.6 | 519.9 / 501.2 |
| Qwen4 `normal` | 296.3 / 301.6 | 417.1 / 405.1 | 484.4 / 469.4 |
| Qwen4 `safe` | 91.8 / 91.8 | 335.9 / 333.1 | 515.7 / 495.3 |
| Muse Glimmer `safe`, NVFP4 weights | 133.6 / 135.9 | 263.1 / 270.7 | 318.5 / 328.7 |
| Muse Glimmer `safe`, INT4 weights | 164.9 / 169.9 | – | 317.1 / 320.3 |

For Muse Glimmer `normal` and `aggressive` are the same as `fast`.

Muse Glimmer with NVFP4 weights and sums in FP16 (`FP16_SUMS=1`), `fast`, new kernels, measured on 2026-12-30:

| | Original v0.3.8 | Port | Port, sums in FP16 |
|---|---:|---:|---:|
| Prefill 4 096 / 32 768 tokens | 1 600 / 1 496 | 1 601 / 1 493 | **2 219 / 2 014** |
| Decode after them | 254.9 / 262.7 | 321.1 / 331.9 | 328.0 / 334.4 |
| First token, prompt of 4 096 tokens | 2 544 ms | 2 540 ms | **1 837 ms** |
| First token after an image of 448 × 224 | 369 ms | 344 ms | **264 ms** |

Around the kernels, `fast`, original / port:

| | Qwen4-35B-A3B | Muse Glimmer, NVFP4 weights | Muse Glimmer, INT4 weights |
|---|---:|---:|---:|
| Start with a warm page cache, earlier | 80 / 20 s | 96 / 27 s | 76 / 21 s |
| Start in these runs, files partly read from disk | 204 / 67 s | 121 / 34 s | 95 / 36 s |
| First token, prompt of 128 tokens | 93 / 35 ms | 92 / 88 ms | 50 / 41 ms |
| First token, prompt of 4 096 tokens | 616 / 611 ms | 2 552 / 2 551 ms | 1 067 / 1 060 ms |
| First token after an image of 448 × 224 | 121 / 83 ms | 368 / 346 ms | 223 / 190 ms |
| CPU time per token (128 tokens in, 2 048 out) | 6.9 / 0.4 ms | 10.8 / 0.5 ms | 10.4 / 0.6 ms |
| RAM of all processes, for Qwen4 with the table of n-grams on disk, earlier | 9.2 / 3.6 GiB | 9.8 / 3.4 GiB | 9.6 / 3.5 GiB |
| RAM and swap taken from the system, for Qwen4 with the table in RAM | 28.1 / 22.5 GiB | 7.8 / 2.9 GiB | 7.8 / 3.0 GiB |
| KV cache, tokens | 1 124 224 / 1 149 441 | 2 514 138 / 2 559 539 | 2 317 194 / 2 394 676 |

- **Models:** the checkpoints [Qwen4-35B-A3B-UNCENSORED-NVFP4](https://huggingface.co/dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4) by DealignAI, with its table of n-grams in RAM where nothing else is said, and [Muse-Glimmer-1.5-30B-NVFP4-Uncensored](https://huggingface.co/Bzzimmy/Muse-Glimmer-1.5-30B-NVFP4-Uncensored) by Bzzimmy, and for INT4 [Muse-Glimmer-1.5-30B-INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) by Meta, each with its DFlash2 draft model, 7 draft tokens, FP8 KV cache, 1 × 1M profile.
- **Machine:** two RTX 2080 Ti with 22 GB and an NVLink bridge, 260 W per card, Ryzen 5 5600X, 64 GB RAM.
- **Original:** its release v0.3.10, unchanged, on the same machine with the same prompts, in turns with the port. What is marked as earlier was measured against v0.3.5-post8 (Qwen4) or v0.3.8 (Muse Glimmer).
- **Text:** the launcher's benchmark, whose short text repeats. It shows what the cards can do and compares both sides; it does not predict the speed of a chat.
- **Values:** the median of four runs per side. In the earlier measurements three to six, and two for the port's other modes.

Method and details: [`FINDINGS-V039.md`](../docs/rust-port/FINDINGS-V039.md) §8, for the other modes, the original's kernels and sums in FP16 [`FINDINGS-KERNELS.md`](../docs/rust-port/FINDINGS-KERNELS.md) §10, §11 and §13, for `safe` with INT4 weights [`FINDINGS-MUSE-INT4.md`](../docs/rust-port/FINDINGS-MUSE-INT4.md) §15, for the original's other modes and Qwen4's start and RAM [`FINDINGS-PHASE6.md`](../docs/rust-port/FINDINGS-PHASE6.md) §24 and [`FINDINGS-MUSE.md`](../docs/rust-port/FINDINGS-MUSE.md) §19.

</details>

## Status page

The server brings its own page at `/dashboard`: speed, requests, KV cache, and temperature, power, clock and memory of both cards. It loads nothing from elsewhere, shows no text of requests or answers, and an open page costs no measurable speed. `DASHBOARD=0` turns it off.

<p><picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/dashboard-dark.png">
  <img src="assets/dashboard-light.png" width="100%" alt="The status page while the server answers chats: tiles with speed, requests and KV cache, one box per card with its sensors, and charts of the last minute.">
</picture></p>

## Models

Every model takes the same way into the port. It is released when it gives the original's output at the original's speed. Kernels of its own come after that.

<p><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme:dark)" srcset="assets/models-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="assets/models-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="assets/models-dark.svg">
  <img src="assets/models-light.svg" width="100%" alt="Seven stations: record, text, match, full speed, images, measure, release. Qwen4-35B-A3B and Muse Glimmer 1.5 30B have passed all of them and are ready to use. The next model is planned.">
</picture></p>

| | Station | What happens there |
|---:|---|---|
| 1 | **Record** | The original runs the model on the test machine. Its tokens, tensors and kernel calls are recorded |
| 2 | **Text** | Tokenizer, chat template, and the parsers for reasoning and tool calls |
| 3 | **Match** | The model code gives the recorded values, kernel by kernel and then token by token |
| 4 | **Full speed** | GPU graphs, draft model and the launcher's fast modes |
| 5 | **Images** | Image processing and the vision tower |
| 6 | **Measure** | Speed, memory and start against the original on the same cards |
| 7 | **Release** | Profile, kernels, launcher and documents |

**Muse Glimmer 1.5 30B** has two profiles, both with an FP8 KV cache for one request of up to 1M tokens: one for NVFP4 weights, the setup's choice, and one for Meta's INT4 weights. It is set up in the same steps as Qwen4, [with other files](../rust/README.md#muse-glimmer-15-30b).

**New models** are meant to follow as they come out. The port checks itself against the original, so a model has to run there first.

## How it is built

<p><picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/parts-dark.svg">
  <img src="assets/parts-light.svg" width="100%" alt="A request goes from your app through the server, which is new and in Rust, to the GPU kernels, new ones of the port for the answers and those of the original for all the rest, and on to two RTX 2080 Ti connected with NVLink.">
</picture></p>

One process per card, no Python, no compiler: all kernels are built once, ahead of time.

- **The new kernels** are written in CUDA C++ and made for this one task: a model that writes a few tokens per step on a card whose memory is the limit. They do the work of up to 17 of the original's kernels in one, read every weight once and add up in FP32. They serve up to four requests at a time.
- **The original's kernels** read the prompts and do all the rest. The port builds them from the original's sources.

More in [`ARCHITECTURE.md`](../docs/rust-port/ARCHITECTURE.md) and, about the new kernels, in [`FINDINGS-KERNELS.md`](../docs/rust-port/FINDINGS-KERNELS.md).

## Getting started

| You need | |
|---|---|
| Cards | **2 × RTX 2080 Ti with 22 GB** (modified cards) **and an NVLink bridge** between them. Nothing else is supported |
| System | Linux on x86_64 with the NVIDIA driver, Docker and its NVIDIA runtime. On Ubuntu the setup installs what is missing of them, if you want it to. Tested on one machine: Ubuntu 26.04, driver 580.196.07, 64 GB RAM |
| Disk | about 100 GB for Qwen4: 49 GB for the models, the rest for the original's image, the port's image, kernels and build. About 70 GB for Muse Glimmer, which has 18 to 19 GB of models |
| Model | Qwen4-35B-A3B in NVFP4, or Muse Glimmer 1.5 30B in NVFP4 or INT4, with the DFlash2 draft model that belongs to it |

```bash
curl -fsSL https://raw.githubusercontent.com/cebeh0/vLLM-2080Ti-Rust/main/rust/setup.sh | bash
```

This one line checks the machine, asks for the model, downloads what is missing, builds the port and starts the server. If the system lacks something, from git to the driver, it shows the commands and asks whether it may run them with sudo (on Ubuntu). It says before the downloads how large they are, and goes on where it was if it is stopped. A new Ubuntu Desktop may not even have `curl`: `sudo apt install curl`. To only check the machine, put `-s -- --check` after `bash`. What it does in detail, and the same steps by hand: **[setup](../rust/README.md#setup-in-one-line)** and **[quick start](../rust/README.md#quick-start)**. **There is no ready-made image:** it would contain NVIDIA's CUDA libraries, so you build it on your own machine, and it must not be published.

By default only your own machine reaches the server. If you open it with `SERVICE_SCOPE=lan`, set `VLLM_API_KEY`, and only do so in a network you trust: like the original, the server loads images from any address a request names, also from your own network, and the launcher has no setting to limit this ([settings](../docs/rust-port/LAUNCHER.md)).

## What it does not do

The port is for two RTX 2080 Ti with 22 GB and NVLink, and everything in it is made and measured for them. The original supports many more cards and models: if you have other cards or want another model, use the original.

- **Other cards, or another number of them:** not supported, and the code for it is not there. So the original's profiles for T10 cards and for four cards do not run, among them the only one it has for Qwen4 with INT4 weights.
- **Other models of the original:** Qwen3.8-27B, Qwen3.6-35B-A3B, Inkling and the rest are not ported, nor are MTP and TurboQuant.
- **Newer releases of the original:** its v0.3.10 of 2027-01-01 is merged here, with its own launcher and profiles, and every profile that runs here [was compared with it](../docs/rust-port/FINDINGS-V039.md). One default stays that of v0.3.5-post8: with an FP8 KV cache the port reads long prompts in large pieces beside other answers. The port does not have activation steering.
- **Several requests at full length:** with DFlash2, 4 × 262K does not fit into the memory and does not start in any mode. 2 × 524K starts in `fast` and `safe`, with an NVFP4 KV cache in `fast`, and 3 × 300K in all four modes.
- **Muse Glimmer:** two profiles, 1 × 1M with NVFP4 or INT4 weights and FP8 KV cache, and not the original's own, nor INT8 or FP8 weights or an INT4 or NVFP4 KV cache. The new kernels for its decode layers are for NVFP4 weights only. With NVFP4 weights the edited checkpoint by Bzzimmy is measured; Meta's own one starts and gave the same answers as the original in a short test. With INT4 weights it is Meta's own.
- **API:** beam search, enforced grammars (JSON schema, regex) and video are refused with an error.

## Documents

The **[wiki](https://github.com/cebeh0/vLLM-2080Ti-Rust/wiki)** is the manual: installing, first steps, profiles, settings, the API, and what to do if something does not work. The documents behind it:

| | |
|---|---|
| [`rust/README.md`](../rust/README.md) | building, starting, testing, the crates |
| [`LAUNCHER.md`](../docs/rust-port/LAUNCHER.md) | every setting |
| [`STATUS.md`](../docs/rust-port/STATUS.md) | what is measured for which profile, and what is not |
| [`CHANGELOG.md`](../rust/CHANGELOG.md) | the versions of the port |
| [`ARCHITECTURE.md`](../docs/rust-port/ARCHITECTURE.md), [`PHASE-PLAN.md`](../docs/rust-port/PHASE-PLAN.md) | how it is built, and what comes next |
| `FINDINGS-*.md` in [`docs/rust-port/`](../docs/rust-port/) | every measurement and every bug found, in order. `ki-rig` there is the test machine |
| [`README.md`](../README.md) of the original | this repository is a fork: the original is all here, the port is in [`rust/`](../rust/) |

## Questions and bugs

Please report problems of the port here and not to weicj or vLLM. For security problems see [`SECURITY.md`](SECURITY.md), for changes [`CONTRIBUTING.md`](CONTRIBUTING.md). Include the output of `rustport-launcher --print-config` and the server's log. This is a spare-time project on one machine: other hardware cannot be tested here.

The port was written with [Claude Code](https://claude.com/claude-code). The numbers above were all measured on the test machine. The graphics are drawn by [`make.py`](assets/make.py) from these numbers.

## Credits and license

- **[weicj](https://github.com/weicj)** and the contributors of vLLM 2080 Ti Definitive Edition: most of the kernels and the patches for these cards, the profiles and the launcher that this port follows.
- **[vLLM](https://github.com/vllm-project/vllm)**: the engine whose behavior the port reproduces, and its kernels.
- The Qwen team at Alibaba Cloud for Qwen4, RadixArk for its DFlash2 draft model, DealignAI for its checkpoint of the measurements.
- Meta for Muse Glimmer and its draft model, Bzzimmy for its checkpoint of the measurements.

Apache License 2.0, see [`LICENSE`](../LICENSE). Files that derive from other projects name their origin; further license texts are in [`licenses/`](../licenses/).
