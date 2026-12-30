<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

## What you need

| | |
|---|---|
| **Cards** | 2 × RTX 2080 Ti with 22 GB (modified cards), connected with an NVLink bridge. Nothing else is supported: a 2080 Ti with 11 GB is too small |
| **System** | Linux on x86_64 with Docker, the NVIDIA runtime for Docker, and driver 580 or later. Tested on one machine: Ubuntu 26.04, driver 580.196.07, 64 GB RAM |
| **Disk** | about 100 GB for Qwen4-35B-A3B, about 70 GB for Muse Glimmer 1.5 30B |
| **Rights** | none beyond those to use Docker. The setup uses no sudo |

To only check a machine, without any change to it:

```bash
curl -fsSL https://raw.githubusercontent.com/cebeh0/vLLM-2080Ti-Rust/main/rust/setup.sh | bash -s -- --check
```

## The setup

<!-- include ../../../rust/README.md "Setup in one line" -->

The build takes about 15 minutes on the test machine, which has a Ryzen 5 5600X. The downloads come on top.

**There is no ready-made image.** It would contain NVIDIA's CUDA libraries, so it is built on your own machine, and it must not be published.

## By hand

The same steps one by one, for your own directories or a checkout you already have, are in the [quick start](../../../rust/README.md#quick-start), for Muse Glimmer with a [few steps more](../../../rust/README.md#muse-glimmer-15-30b).

## Updating

The setup keeps its checkout in `~/rustport/vLLM-2080Ti-Rust`. Stop the server, fetch the news and run the setup again:

```bash
cd ~/rustport/vLLM-2080Ti-Rust
rust/target/release/rustport-launcher --stop
git pull
rust/setup.sh
```

It builds again what has changed and starts the server. The models stay as they are.

That is the newest state. The versions, and how to install a certain one, are in the [changelog](../../../rust/CHANGELOG.md).

## Removing it

Everything lies in `~/rustport` and in Docker. **Look first whether `~/rustport/models` holds models you want to keep.**

```bash
~/rustport/vLLM-2080Ti-Rust/rust/target/release/rustport-launcher --stop
docker image ls | grep -E 'rustport|vllm-2080ti'    # the images: remove them with docker image rm NAME
```

After that the directory `~/rustport` can be deleted. If you use the original, too, keep the images `vllm-2080ti…`.
