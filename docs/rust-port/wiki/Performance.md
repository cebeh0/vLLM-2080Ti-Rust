<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

## What it adds

<!-- include ../../../.github/README.md "What it adds" -->

## Speed

<!-- include ../../../.github/README.md "Speed" -->

## Measure it yourself

- **What you get in your chats** is on the [status page](Status-page.md): tokens per second, and the share of the draft tokens that were right.
- **The benchmark** of these tables is `rust/parity/run_bench.sh`. It needs the original's image, both cards for itself and a limit of 260 W per card: [parity and benchmarks](../../../rust/README.md#parity-and-benchmarks-over-http).
