<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

The port is in [`rust/`](../../../rust/), its documents in [`docs/rust-port/`](../). Everything else in the repository is the original and stays unchanged, so that its new releases can be merged.

## Crates

<!-- include ../../../rust/README.md "Crates" -->

## Building and checking

<!-- include ../../../rust/README.md "Building and checking" -->

## Rules

- **The original decides.** The port does what the original does, also where that is odd. Where it differs on purpose, a document says so.
- **Nothing is claimed that is not measured.** A number belongs to a model, a KV precision, a mode, a context and a method.
- **`unsafe` only in `vllm-sys`** and with a `SAFETY` comment, no `todo!`, no stubs.
- **Origin and license** stay in every file that comes from somewhere else.

More are in [`AGENTS.md`](../../../AGENTS.md).

## Taking part

Please report problems of the port as an [issue](https://github.com/cebeh0/vLLM-2080Ti-Rust/issues), and open one before you write a change. This is a spare-time project on one machine, and nearly every change has to be tested on its cards. How a change gets in is in [`CONTRIBUTING.md`](../../../.github/CONTRIBUTING.md).

## This wiki

It is written from [`docs/rust-port/wiki/`](README.md) by [`rust/scripts/wiki.py`](../../../rust/scripts/wiki.py) and published with every push to `main`.
