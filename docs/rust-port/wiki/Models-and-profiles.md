<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

## Models

| | Qwen4-35B-A3B | Muse Glimmer 1.5 30B |
|---|---|---|
| Weights | NVFP4, or INT4 (W4A16) | NVFP4, or INT4 (W4A8) |
| Input | text and images | text and images |
| Context | up to 1 048 576 tokens | up to 1 048 576 tokens |
| Requests at the same time | up to 3 at full length | 1 |
| Measured checkpoint | [Qwen4-35B-A3B-UNCENSORED-NVFP4](https://huggingface.co/dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4) by DealignAI, 48 GB | [Muse-Glimmer-1.5-30B-NVFP4-Uncensored](https://huggingface.co/Bzzimmy/Muse-Glimmer-1.5-30B-NVFP4-Uncensored) by Bzzimmy, 17 GB. INT4: [Muse-Glimmer-1.5-30B-INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) by Meta, 16 GB |
| Draft model | [Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) by RadixArk, 0.8 GB | [Muse-Glimmer-1.5-30B-NVFP4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) by Meta, 1.8 GB. INT4: [Muse-Glimmer-1.5-30B-INT4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant) by Meta, 1.8 GB |

Other models do not run, and other checkpoints of these two only if they have the same format. New models are meant to follow as they come out: how one gets into the port is under [How it works](How-it-works.md#the-way-of-a-model-into-the-port).

## Which profile

A profile says how many requests of which length share the memory of the cards. The names are long; these are the parts that differ:

| Profile | Requests × tokens | Starts on 2 × 2080 Ti with 22 GB |
|---|---|---|
| Qwen4 NVFP4, `dflash2-fp8kv-1x1M-text-image` | 1 × 1 048 576 | in all modes. **The setup takes this one** |
| Qwen4 NVFP4, `dflash2-fp8kv-2x524K-text-image` | 2 × 524 288 | in `fast` and `safe` |
| Qwen4 NVFP4, `dflash2-fp8kv-3x300K-text-image` | 3 × 300 000 | in all modes |
| Qwen4 NVFP4, `dflash2-fp8kv-4x262K-text-image` | 4 × 262 144 | in none: the memory does not hold four requests of full length |
| Qwen4 NVFP4, `dflash2-nvfp4kv-1x1M-text-image` | 1 × 1 048 576 | in `fast`, the only mode the original allows with an NVFP4 KV cache |
| Qwen4 NVFP4, `dflash2-nvfp4kv-2x524K-text-image` | 2 × 524 288 | in `fast`, likewise |
| Qwen4 INT4, `dflash2-fp8kv-1x420K-text-image` | 1 × 420 000 | in all modes. A profile of the original for T10 cards |
| Qwen4 NVFP4, `dflash2-nvfp4kv-1x208K-text-image` | 1 × 208 896 | in `fast`. A profile of the original for T10 cards |
| Muse Glimmer NVFP4, `dflash2-fp8kv-1x1M-text-image` | 1 × 1 048 576 | in all modes. The setup takes this one with `--model muse` |
| Muse Glimmer INT4, `dflash2-fp8kv-1x1M-text-image` | 1 × 1 048 576 | in all modes. The setup takes it with `--model muse --route museint4` |

**One person, one chat at a time:** `1x1M`. **Several programs or people at once:** `3x300K`, or `2x524K` for longer texts. A request more than the profile allows is not refused, it waits.

**Muse Glimmer, NVFP4 or INT4 weights?** With INT4 weights prompts are read 2.2 to 2.4 times as fast and answers written 1 to 3 % slower, and as many of the math questions of GSM8K come out right. The INT4 checkpoint is Meta's own, the measured NVFP4 one the edited version "Uncensored".

## Modes

`--mode` says how the work is given to the cards. The model and its weights are the same in all of them.

| Mode | When |
|---|---|
| `fast` | the default, and the fastest one |
| `aggressive`, `normal` | other ways to use CUDA graphs, as the original has them. For Muse Glimmer both are the same as `fast` |
| `safe` | without CUDA graphs. The only one that also runs without a draft model |

How fast each of them is, is under [Performance](Performance.md#same-quality) in the table of all numbers.

## The full names

<!-- include ../LAUNCHER.md "The profiles it accepts" -->

## What differs between the models

<!-- include ../LAUNCHER.md "The two models" -->

## What is measured

Which profile was compared with the original, how, and with which result is in [`STATUS.md`](../STATUS.md).
