<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- markdownlint-disable MD013 -->

# vLLM 2080 Ti Rust

A server for large language models in Rust, for two RTX 2080 Ti with 22 GB each. It runs **Qwen4-35B-A3B** with images, up to 1 048 576 tokens of context and an OpenAI-compatible API, and needs no Python at run time.

It is a port of **[vLLM 2080 Ti Definitive Edition](https://github.com/weicj/vLLM-2080Ti-Definitive)** by [weicj](https://github.com/weicj), which is based on [vLLM](https://github.com/vllm-project/vllm). The GPU kernels are theirs. New is everything around them: server, scheduler, model code, tokenizer, image processing and launcher. This repository is a fork: the original is all here, its README is [`README.md`](../README.md), and the port is in [`rust/`](../rust/).

This is an independent project. Neither weicj nor the vLLM project maintains or supports it.

## What it runs on

| | |
|---|---|
| Cards | **2 × RTX 2080 Ti with 22 GB** (modified cards). Nothing else is supported |
| Tested on | one machine: two such cards with an NVLink bridge, Ryzen 5 5600X, 64 GB RAM, Ubuntu 26.04, driver 580.196.07, Docker with the NVIDIA runtime |
| Disk | about 100 GB: 46 GB for the models, the rest for the original's image, the port's image, kernels and build |
| Model | Qwen4-35B-A3B in NVFP4 or INT4, with the DFlash2 draft model |
| Counterpart | release v0.3.5-post8 of the original ("reference" below). Newer releases are not ported |

The original supports many more cards and models. If you have other cards or want another model, use the original.

## How it compares

The port computes with the same kernels, so the goal was the same output at the same speed, with less work for the CPU.

**Output:** up to 2 048 tokens of context the same tokens, bit for bit, with NVFP4 weights and greedy sampling or a seed. Above that, and with INT4, the reference does not repeat itself exactly; there the port stays within the reference's own spread.

**Speed** in tokens/s, one request at a time, NVFP4 weights, FP8 KV, 1 × 1M profile, DFlash2 with 7 draft tokens, 260 W per card, median of six runs per side:

| Mode | Prefill 4 096 tokens, port / reference | Decode 128 tokens | Prefill 32 768 tokens | Decode 512 tokens |
|---|---:|---:|---:|---:|
| `fast` | 6 185 / 6 198 | 411.5 / 412.1 | 5 638 / 5 600 | 403.8 / 405.3 |
| `normal` | 3 426 / 3 437 | 405.6 / 296.3 | 3 347 / 3 364 | 397.8 / 301.6 |
| `aggressive` | 3 435 / 3 440 | 404.3 / 407.3 | 3 348 / 3 360 | 397.0 / 396.4 |
| `safe` | 3 420 / 3 439 | 307.9 / 91.8 | 3 357 / 3 360 | 314.1 / 91.8 |

**Around the kernels**, same profile, `fast`:

| | Port | Reference |
|---|---:|---:|
| Start with a warm page cache | 20 s | 80 s |
| CPU time per token (128 tokens in, 2 048 out) | 0.5 ms | 7.1 ms |
| RAM of all processes, N-gram table on disk | 3.6 GiB | 9.2 GiB |
| First token after an image of 448 × 224 | 85 ms | 126 ms |

Both tables were measured with the checkpoint [Qwen4-35B-A3B-UNCENSORED-NVFP4](https://huggingface.co/dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4) by DealignAI. Method and all other profiles: [`STATUS.md`](../docs/rust-port/STATUS.md) and [`FINDINGS-PHASE6.md`](../docs/rust-port/FINDINGS-PHASE6.md) §24.

## What it does not do

- **Other models of the original:** Qwen3.8-27B, Qwen3.6-35B-A3B, Inkling and the rest are not ported, nor are MTP and TurboQuant.
- **Four cards:** parts are built, but nothing has run on four cards and the server cannot start there.
- **T10 cards:** two of the six profiles are the original's T10 profiles. They were measured on 2080 Ti only.
- **Several requests at full length:** with DFlash2, 4 × 262K does not fit into the memory and does not start in any mode. 2 × 524K starts in `fast` and `safe`, 3 × 300K in all four modes.
- **API:** beam search, enforced grammars (JSON schema, regex) and video are refused with an error.

## Getting started

The way from the checkout to the first chat is the [quick start](../rust/README.md#quick-start). It takes about 40 minutes plus downloads, most of it for compiling the kernels once. **There is no ready-made image:** it would contain NVIDIA's CUDA libraries, so you build it on your own machine, and it must not be published.

By default only your own machine reaches the server. If you open it with `SERVICE_SCOPE=lan`, set `VLLM_API_KEY`, and only do so in a network you trust: like the original, the server loads images from any address a request names, also from your own network, and the launcher has no setting to limit this ([settings](../docs/rust-port/LAUNCHER.md)).

A status page at `/dashboard` shows speed, requests, KV cache and the sensors of the cards. `DASHBOARD=0` turns it off.

## Documents

| | |
|---|---|
| [`rust/README.md`](../rust/README.md) | building, starting, testing, the crates |
| [`LAUNCHER.md`](../docs/rust-port/LAUNCHER.md) | every setting |
| [`STATUS.md`](../docs/rust-port/STATUS.md) | what is measured for which profile, and what is not |
| [`ARCHITECTURE.md`](../docs/rust-port/ARCHITECTURE.md), [`PHASE-PLAN.md`](../docs/rust-port/PHASE-PLAN.md) | how it is built, and what comes next |
| `FINDINGS-*.md` in [`docs/rust-port/`](../docs/rust-port/) | every measurement and every bug found, in order. `ki-rig` there is the test machine |

## Questions and bugs

Please report problems of the port here and not to weicj or vLLM. For security problems see [`SECURITY.md`](SECURITY.md). Include the output of `rustport-launcher --print-config` and the server's log. This is a spare-time project on one machine: other hardware cannot be tested here.

The port was written with [Claude Code](https://claude.com/claude-code). The numbers above were all measured on the test machine.

## Credits and license

- **[weicj](https://github.com/weicj)** and the contributors of vLLM 2080 Ti Definitive Edition: the kernels and patches for these cards, the profiles and the launcher that this port follows.
- **[vLLM](https://github.com/vllm-project/vllm)**: the engine whose behavior the port reproduces, and its kernels.
- The Qwen team at Alibaba Cloud for the model, RadixArk for the DFlash2 draft model, DealignAI for the checkpoint of the measurements.

Apache License 2.0, see [`LICENSE`](../LICENSE). Files that derive from other projects name their origin; further license texts are in [`licenses/`](../licenses/).
