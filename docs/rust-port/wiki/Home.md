<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

A server for large language models in Rust, made for one kind of machine: **two RTX 2080 Ti with 22 GB each, connected with NVLink**. It runs Qwen4-35B-A3B and Muse Glimmer 1.5 30B with text and images, up to 1 048 576 tokens of context and an OpenAI-compatible API, and needs no Python at run time.

It is a port of [vLLM 2080 Ti Definitive Edition](https://github.com/weicj/vLLM-2080Ti-Definitive) by [weicj](https://github.com/weicj), "the original" in this wiki, which is based on [vLLM](https://github.com/vllm-project/vllm). It is an independent project: neither weicj nor the vLLM project maintains or supports it.

## Where to start

| You want to | Page |
|---|---|
| know whether it runs on your machine, and install it | [Installation](Installation.md) |
| start and stop the server, ask it something, connect a program | [First steps](First-steps.md) |
| choose a model, a profile or a mode | [Models and profiles](Models-and-profiles.md) |
| look up a setting | [Settings](Settings.md) |
| write a program that uses the server | [API](API.md) |
| see what the server and the cards are doing | [Status page](Status-page.md) |
| know what it gains over the original | [Performance](Performance.md) |
| mend something | [Troubleshooting](Troubleshooting.md) |
| know what it cannot do | [Limits](Limits.md) |
| understand or change the code | [How it works](How-it-works.md), [Development](Development.md) |

## In short

```bash
curl -fsSL https://raw.githubusercontent.com/cebeh0/vLLM-2080Ti-Rust/main/rust/setup.sh | bash
```

This one line checks the machine, asks for the model, downloads what is missing, builds the port and starts the server. On Ubuntu it also [installs the driver and Docker](Installation.md#a-new-ubuntu), if they are missing and you say yes. Then it answers on this machine at `http://127.0.0.1:8000/v1`, and its status page is at `http://127.0.0.1:8000/dashboard`.

## About this wiki

It is written from the files in [`docs/rust-port/wiki/`](README.md) and brought up to date with every push to `main`, so it describes the newest state of the repository. Changes made here on the web are lost with the next push: please propose them in an issue.
