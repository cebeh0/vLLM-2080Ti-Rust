<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

# Changelog of the Rust port

The versions of the port, newest first. [`CHANGELOG.md`](../CHANGELOG.md) in the root is that of the original, whose tags are `v…`; the tags of the port are `rust-v…`. The branch `main` can be ahead of the newest version.

To install a certain version instead of the newest state, name its tag in the first line:

```bash
TAG=rust-v0.1.0
curl -fsSL https://raw.githubusercontent.com/cebeh0/vLLM-2080Ti-Rust/$TAG/rust/setup.sh | RUSTPORT_BRANCH=$TAG bash
```

An installation that is there already changes to another version like this, with the tag in the first line again:

```bash
TAG=rust-v0.1.0
cd ~/rustport/vLLM-2080Ti-Rust
rust/target/release/rustport-launcher --stop
git fetch --depth 1 origin tag $TAG && git checkout $TAG
rust/setup.sh
```

There is no ready-made image to download: it would contain NVIDIA's CUDA libraries.

## Not released yet

- **Only two RTX 2080 Ti with 22 GB and NVLink.** The port leaves out what other cards would need: the code for four cards, which never ran there, and the original's two profiles for T10 cards. With them go the INT4 weights of Qwen4, `int4_w4a16/2x16G/tp2/dflash2-fp8kv-1x420K-text-image`, and the profile `nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x208K-text-image`. Who uses one of the two stays on `rust-v0.1.0`, or takes `2x22G/tp2/dflash2-fp8kv-1x1M-text-image` with NVFP4 weights, which has more context. The INT4 weights of Muse Glimmer are not touched ([state per profile](../docs/rust-port/STATUS.md#what-is-no-longer-in-the-port)).
- **Qwen4 repeats its answers at every length.** The same requests in the same order now give the same answers above 2 048 tokens as well, thanks to a kernel from the original's v0.3.9 ([details](../docs/rust-port/FINDINGS-V039.md)).
- **Scales for the FP8 KV cache of Qwen4** from a file, through the original's `VLLM_SM75_KV_SCALE_FILE` and `VLLM_SM75_KV_SCALE_EXPECT_LAYERS`. There is no file with the port.
- **The launcher understands the fields v0.3.9 has in the place of the modes:** `GRAPH_POLICY`, `QWEN4_SM75_TUNING`, `QWEN4_HC_SP` and `LIVE_METRICS`, in the combinations the port has modes for. `MODE` works as before ([details](../docs/rust-port/LAUNCHER.md#the-fields-of-v039)).
- **The original's v0.3.10 is merged,** with everything v0.3.9 brought, and every profile for these cards is compared with it: with the original's kernels all answers are the same bit for bit, now at every length up to 256 155 tokens and with several requests at a time. With the port's own kernels, the default, answers are written 1.24 to 1.25 times as fast as by v0.3.10 with Qwen4, 1.12 times with its NVFP4 KV cache, 1.24 times with Muse Glimmer and 1.17 times with its INT4 weights ([details](../docs/rust-port/FINDINGS-V039.md)).
- **One image for both models:** the port is built from the original's image v0.3.10. The second one, which Muse Glimmer needed until now, is gone. An installation that is there gets the new image (36 GB) and new kernels with the next `rust/setup.sh`.
- **The checkpoint says what the weights are,** as in v0.3.10. If a profile is for other weights than the checkpoint has, the launcher says so and starts nothing. It also finds the original's files with scales for the FP8 KV cache of three checkpoints of Qwen4 by itself ([details](../docs/rust-port/LAUNCHER.md)).
- **Qwen4 compared with v0.3.8 of the original** on all eight profiles it then had, six of them until now only with v0.3.5-post8: the same answers with the original's kernels, and answers 1.12 to 1.26 times as fast with the port's ([details](../docs/rust-port/FINDINGS-V038.md)). Nothing in the program changes with it.
- **Muse Glimmer 1.5 30B with INT4 weights,** Meta's own checkpoint with its draft model: a second profile, `int4_w4a8/2x22G/tp2/dflash2-fp8kv-1x1M-text-image`. The setup installs it with `--model muse --route museint4`. The answers are those of the original bit for bit with its kernels. Prompts are read as quickly as by the original, 2.2 to 2.4 times as fast as with NVFP4 weights. The profile leaves 10 % of the cards free, because the original ran out of memory at the first large image with 6 % ([details](../docs/rust-port/FINDINGS-MUSE-INT4.md)).
- **A single request could end the server:** one with more than 1,024 `allowed_token_ids` or `logit_bias` entries, more than 128 stop tokens together with `min_tokens`, or `bad_words` of more than 1,024 tokens. Such requests are now refused with HTTP 400. Found with random and damaged input for everything that reads foreign data, which also brought eight small corrections, mostly of error texts ([details](../docs/rust-port/FINDINGS-CODE-CHECK.md)).
- **Correction:** README and wiki said that Muse Glimmer answers the same request the same way every time. That holds for the same requests in the same order. The second answer to a prompt can be another one than the first, because the prompt then comes from the prefix cache; the original does the same.
- The scripts under `rust/parity/` take the release to compare with as `RUSTPORT_REF_RELEASE`.

## 0.1.0

The first version of a port of [vLLM 2080 Ti Definitive Edition](https://github.com/weicj/vLLM-2080Ti-Definitive) by [weicj](https://github.com/weicj), "the original" below, which is based on [vLLM](https://github.com/vllm-project/vllm). Like both it is under the Apache License 2.0. It is an independent project: neither weicj nor the vLLM project maintains or supports it.

It runs on two RTX 2080 Ti with 22 GB and an NVLink bridge, and on nothing else. The numbers are from the test machine at 260 W per card, both sides in `fast` with the draft model; conditions and all values are in the [README](../.github/README.md#speed).

### Models

- **Qwen4-35B-A3B,** text and images, with DFlash2. Eight profiles: NVFP4 weights with FP8 KV cache (1 × 1M, 2 × 524K, 3 × 300K, 4 × 262K) or NVFP4 KV cache (1 × 1M, 2 × 524K), and the original's two T10 profiles (INT4 weights 1 × 420K, NVFP4 KV cache 1 × 208K), tried on 2080 Ti only. 4 × 262K does not start with drafts, on either side.
- **Muse Glimmer 1.5 30B,** text and images, with DFlash2. One profile for these cards: NVFP4 weights, FP8 KV cache, 1 × 1M.

### Against the original

The counterpart is release v0.3.5-post8 for Qwen4, and v0.3.8 for Muse Glimmer and the two Qwen4 profiles with NVFP4 KV cache on 2 × 22 GB.

- **The same answers with the original's kernels** (`NEW_KERNELS=none`): with Qwen4 and NVFP4 weights bit for bit up to 2 048 tokens of context; above that, and with INT4 weights, within the original's own spread. With Muse Glimmer the original does not repeat itself; the port does, and gives the same tokens as the original with one more of its own patches ([status of every profile](../docs/rust-port/STATUS.md)).
- **Kernels of its own,** on by default: answers come 1.25 times as fast with Qwen4, 1.12 times with its NVFP4 KV cache, and 1.26 times with Muse Glimmer. They round differently; the quality is the same in the [tests](../docs/rust-port/FINDINGS-KERNELS.md).
- **Several requests at a time:** three short chats on 3 × 300K come 1.23 times as fast, all together.
- **Sums in FP16, an option for Muse Glimmer** (`FP16_SUMS=1`): prompts are read 1.39 times as fast. It is off by default, because it computes a little less exactly.
- **No Python at run time:** 0.4 to 0.5 ms of CPU time per token instead of 7 to 11, about 3.5 GiB of RAM instead of 9 to 10 (with the n-gram table of Qwen4 on disk), a start in 20 to 27 seconds instead of 80 to 96, with a warm page cache.

### Around it

- A launcher that reads the original's profiles, with the modes `normal`, `fast`, `aggressive` and `safe`.
- A status page with speed and sensors at `/dashboard`.
- The setup in one line, which on Ubuntu also installs the driver, Docker and its NVIDIA runtime if they are missing and you say yes, and a [wiki](https://github.com/cebeh0/vLLM-2080Ti-Rust/wiki).

### Not in it

- Four cards, MTP, TurboQuant, other models, enforced formats, video. More is under [limits](../.github/README.md#what-it-does-not-do).
