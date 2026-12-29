<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- markdownlint-disable MD013 MD033 MD041 -->

<p align="center">
  <img src="assets/hero.svg" width="100%" alt="vLLM 2080 Ti Rust: large language models on two RTX 2080 Ti">
</p>

A server for large language models in Rust, for two RTX 2080 Ti with 22 GB each. It runs **Qwen4-35B-A3B** and **Muse Glimmer 1.5 30B** with text and images, up to 1 048 576 tokens of context and an OpenAI-compatible API, and needs no Python at run time.

<p align="center">
  <a href="#speed">Speed</a> ·
  <a href="#status-page">Status page</a> ·
  <a href="#models">Models</a> ·
  <a href="#how-it-is-built">How it is built</a> ·
  <a href="#getting-started">Getting started</a> ·
  <a href="#what-it-does-not-do">Limits</a> ·
  <a href="#documents">Documents</a>
</p>

It is a port of **[vLLM 2080 Ti Definitive Edition](https://github.com/weicj/vLLM-2080Ti-Definitive)** by [weicj](https://github.com/weicj), "the original" below, which is based on [vLLM](https://github.com/vllm-project/vllm). The GPU kernels are theirs. New is everything around them: server, scheduler, model code, tokenizer, image processing and launcher. This is an independent project: neither weicj nor the vLLM project maintains or supports it.

## Speed

In `fast`, the quickest mode, the port is as quick as the original. `normal` records only parts of the work as GPU graphs and `safe` nothing. There the original starts the kernels one by one from Python and the cards wait for it, so the port is ahead. For Muse Glimmer `normal` and `aggressive` are the same as `fast`.

<p><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="assets/speed-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="assets/speed-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="assets/speed-dark.svg">
  <img src="assets/speed-light.svg" width="100%" alt="Bar chart of port and original. Decode of Qwen4-35B-A3B in tokens per second: fast 412 and 412, aggressive 404 and 407, normal 406 and 296, safe 308 and 92. Decode of Muse Glimmer 1.5 30B: fast 265 and 255, safe 263 and 134. Prefill is the same on both sides: for Qwen4 about 6 190 in fast and 3 430 in the other modes, for Muse about 1 600.">
</picture></p>

**Real chats are slower than this chart, on the original too.** The draft model guesses the next seven tokens, and every right guess saves a step. The benchmark's prompts repeat a short text, so nearly every guess is right. In the chats on the [status page](#status-page) below it was about one in four, and the server wrote 100 to 200 tokens per second.

Less work for the CPU also shows around the kernels, here with Qwen4 in `fast`:

<p><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="assets/around-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="assets/around-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="assets/around-dark.svg">
  <img src="assets/around-light.svg" width="100%" alt="Port and original: start 20 and 80 seconds, first token after a prompt of 128 tokens 36 and 97 milliseconds, CPU time per token 0.5 and 7.1 milliseconds, RAM 3.6 and 9.2 GiB.">
</picture></p>

**The output stays the same.** Up to 2 048 tokens of context the port gives the same tokens as the original, bit for bit, with NVFP4 weights and greedy sampling or a seed. Above that, and with INT4, the original does not repeat itself exactly; there the port stays within the original's own spread. With Muse Glimmer the original does not repeat itself at any length. The port uses kernels with one more of the original's patches, which fixes that, and gives the same tokens as the original with this patch, up to the full context. Compared with the unpatched original it stays within that one's own spread.

<details>
<summary><b>All numbers, and how they were measured</b></summary>

<br>

Tokens per second, port / original, one request at a time.

**Qwen4-35B-A3B:**

| Mode | Prefill 4 096 tokens | Decode 128 tokens | Prefill 32 768 tokens | Decode 512 tokens |
|---|---:|---:|---:|---:|
| `fast` | 6 185 / 6 198 | 411.5 / 412.1 | 5 638 / 5 600 | 403.8 / 405.3 |
| `aggressive` | 3 435 / 3 440 | 404.3 / 407.3 | 3 348 / 3 360 | 397.0 / 396.4 |
| `normal` | 3 426 / 3 437 | 405.6 / 296.3 | 3 347 / 3 364 | 397.8 / 301.6 |
| `safe` | 3 420 / 3 439 | 307.9 / 91.8 | 3 357 / 3 360 | 314.1 / 91.8 |

**Muse Glimmer 1.5 30B:**

| Mode | Prefill 4 096 tokens | Decode 128 tokens | Prefill 32 768 tokens | Decode 512 tokens |
|---|---:|---:|---:|---:|
| `fast` | 1 593 / 1 598 | 265.2 / 254.6 | 1 492 / 1 498 | 273.0 / 262.5 |
| `safe` | 1 596 / 1 599 | 262.9 / 133.6 | 1 493 / 1 498 | 270.5 / 135.9 |

Around the kernels, `fast`, port / original:

| | Qwen4-35B-A3B | Muse Glimmer 1.5 30B |
|---|---:|---:|
| Start with a warm page cache | 20 / 80 s | 27 / 94 s |
| First token, prompt of 128 tokens | 36 / 97 ms | 87 / 92 ms |
| First token, prompt of 4 096 tokens | 618 / 622 ms | 2 539 / 2 542 ms |
| First token after an image of 448 × 224 | 85 / 126 ms | 348 / 368 ms |
| CPU time per token (128 tokens in, 2 048 out) | 0.5 / 7.1 ms | 0.6 / 10.9 ms |
| RAM of all processes | 3.6 / 9.2 GiB | 3.5 / 9.7 GiB |

- **Models:** the checkpoints [Qwen4-35B-A3B-UNCENSORED-NVFP4](https://huggingface.co/dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4) by DealignAI, with the N-gram table on disk, and [Muse-Glimmer-1.5-30B-NVFP4-Uncensored](https://huggingface.co/Bzzimmy/Muse-Glimmer-1.5-30B-NVFP4-Uncensored) by Bzzimmy, each with its DFlash2 draft model, 7 draft tokens, FP8 KV cache, 1 × 1M profile.
- **Machine:** two RTX 2080 Ti with 22 GB and an NVLink bridge, 260 W per card, Ryzen 5 5600X, 64 GB RAM.
- **Original:** release v0.3.5-post8 for Qwen4 and v0.3.8 for Muse Glimmer, on the same machine with the same prompts, in turns with the port.
- **Text:** the launcher's benchmark, whose short text repeats. It shows what the cards can do and compares both sides; it does not predict the speed of a chat.
- **Values:** the median of six runs per side for the speed of Qwen4 and all of Muse in `fast`, of three for the rest.

Method and all other profiles: [`STATUS.md`](../docs/rust-port/STATUS.md), [`FINDINGS-PHASE6.md`](../docs/rust-port/FINDINGS-PHASE6.md) §24 and [`FINDINGS-MUSE.md`](../docs/rust-port/FINDINGS-MUSE.md) §19.

</details>

## Status page

The server brings its own page at `/dashboard`: speed, requests, KV cache, and temperature, power, clock and memory of both cards. It loads nothing from elsewhere, shows no text of requests or answers, and an open page costs no measurable speed. `DASHBOARD=0` turns it off.

<p><picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/dashboard-dark.png">
  <img src="assets/dashboard-light.png" width="100%" alt="The status page while the server answers chats: tiles with speed, requests and KV cache, one box per card with its sensors, and charts of the last minute.">
</picture></p>

## Models

Every model takes the same way into the port. It is released when it gives the original's output at the original's speed.

<p><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="assets/models-narrow-dark.svg">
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

**Muse Glimmer 1.5 30B** has one profile: NVFP4 weights, FP8 KV cache, one request of up to 1M tokens. Its kernels are built from a newer release of the original, so it needs [a few steps more](../rust/README.md#muse-glimmer-15-30b).

**New models** are meant to follow as they come out. The port checks itself against the original, so a model has to run there first.

## How it is built

<p><picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/parts-dark.svg">
  <img src="assets/parts-light.svg" width="100%" alt="A request goes from your app through the server, which is new and in Rust, to the GPU kernels of the original and on to two RTX 2080 Ti connected with NVLink.">
</picture></p>

One process per card, no Python, no compiler: the kernels are built once, ahead of time, from the original's sources. More in [`ARCHITECTURE.md`](../docs/rust-port/ARCHITECTURE.md).

## Getting started

| You need | |
|---|---|
| Cards | **2 × RTX 2080 Ti with 22 GB** (modified cards). Nothing else is supported |
| System | Linux with Docker and the NVIDIA runtime. Tested on one machine: Ubuntu 26.04, driver 580.196.07, NVLink bridge, 64 GB RAM |
| Disk | about 100 GB for Qwen4: 46 GB for the models, the rest for the original's image, the port's image, kernels and build. Muse Glimmer has 19 GB of models and needs a newer image of the original on top, 36 GB |
| Model | Qwen4-35B-A3B in NVFP4 or INT4, or Muse Glimmer 1.5 30B in NVFP4, with the DFlash2 draft model that belongs to it |

```bash
curl -fsSL https://raw.githubusercontent.com/cebeh0/vLLM-2080Ti-Rust/main/rust/setup.sh | bash
```

This one line checks the machine, asks for the model, downloads what is missing, builds the port and starts the server. It uses no sudo, says before the downloads how large they are, and goes on where it was if it is stopped. To only check the machine, put `-s -- --check` after `bash`. What it does in detail, and the same steps by hand: **[setup](../rust/README.md#setup-in-one-line)** and **[quick start](../rust/README.md#quick-start)**. **There is no ready-made image:** it would contain NVIDIA's CUDA libraries, so you build it on your own machine, and it must not be published.

By default only your own machine reaches the server. If you open it with `SERVICE_SCOPE=lan`, set `VLLM_API_KEY`, and only do so in a network you trust: like the original, the server loads images from any address a request names, also from your own network, and the launcher has no setting to limit this ([settings](../docs/rust-port/LAUNCHER.md)).

## What it does not do

The original supports many more cards and models. If you have other cards or want another model, use the original.

- **Other models of the original:** Qwen3.8-27B, Qwen3.6-35B-A3B, Inkling and the rest are not ported, nor are MTP and TurboQuant.
- **Newer releases of the original:** the counterpart for Qwen4 is v0.3.5-post8, for Muse Glimmer v0.3.8.
- **Four cards:** parts are built, but nothing has run on four cards and the server cannot start there.
- **T10 cards:** two of the six profiles of Qwen4 are the original's T10 profiles. They were measured on 2080 Ti only.
- **Several requests at full length:** with DFlash2, 4 × 262K does not fit into the memory and does not start in any mode. 2 × 524K starts in `fast` and `safe`, 3 × 300K in all four modes.
- **Muse Glimmer:** only the one profile above, not the original's 18 with INT4, INT8 or FP8 weights and INT4 or NVFP4 KV cache. Measured is the edited checkpoint named above; Meta's own one starts and gave the same answers as the original in a short test.
- **API:** beam search, enforced grammars (JSON schema, regex) and video are refused with an error.

## Documents

| | |
|---|---|
| [`rust/README.md`](../rust/README.md) | building, starting, testing, the crates |
| [`LAUNCHER.md`](../docs/rust-port/LAUNCHER.md) | every setting |
| [`STATUS.md`](../docs/rust-port/STATUS.md) | what is measured for which profile, and what is not |
| [`ARCHITECTURE.md`](../docs/rust-port/ARCHITECTURE.md), [`PHASE-PLAN.md`](../docs/rust-port/PHASE-PLAN.md) | how it is built, and what comes next |
| `FINDINGS-*.md` in [`docs/rust-port/`](../docs/rust-port/) | every measurement and every bug found, in order. `ki-rig` there is the test machine |
| [`README.md`](../README.md) of the original | this repository is a fork: the original is all here, the port is in [`rust/`](../rust/) |

## Questions and bugs

Please report problems of the port here and not to weicj or vLLM. For security problems see [`SECURITY.md`](SECURITY.md). Include the output of `rustport-launcher --print-config` and the server's log. This is a spare-time project on one machine: other hardware cannot be tested here.

The port was written with [Claude Code](https://claude.com/claude-code). The numbers above were all measured on the test machine. The graphics are drawn by [`make.py`](assets/make.py) from these numbers.

## Credits and license

- **[weicj](https://github.com/weicj)** and the contributors of vLLM 2080 Ti Definitive Edition: the kernels and patches for these cards, the profiles and the launcher that this port follows.
- **[vLLM](https://github.com/vllm-project/vllm)**: the engine whose behavior the port reproduces, and its kernels.
- The Qwen team at Alibaba Cloud for Qwen4, RadixArk for its DFlash2 draft model, DealignAI for its checkpoint of the measurements.
- Meta for Muse Glimmer and its draft model, Bzzimmy for its checkpoint of the measurements.

Apache License 2.0, see [`LICENSE`](../LICENSE). Files that derive from other projects name their origin; further license texts are in [`licenses/`](../licenses/).
