<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

# Changelog of the Rust port

The versions of the port, newest first. [`CHANGELOG.md`](../CHANGELOG.md) in the root is that of the original, whose tags are `v…`; the tags of the port are `rust-v…`. The branch `main` can be ahead of the newest version.

To install a certain version instead of the newest state, put its tag into both places:

```bash
TAG=rust-v0.1.0
curl -fsSL https://raw.githubusercontent.com/cebeh0/vLLM-2080Ti-Rust/$TAG/rust/setup.sh | RUSTPORT_BRANCH=$TAG bash
```

There is no ready-made image to download: it would contain NVIDIA's CUDA libraries.

## 0.1.0

The first version. It runs on two RTX 2080 Ti with 22 GB and an NVLink bridge, and on nothing else. The numbers are from the test machine at 260 W per card, both sides in `fast` with the draft model; conditions and all values are in the [README](../.github/README.md#speed).

### Models

- **Qwen4-35B-A3B,** text and images, with DFlash2. Eight profiles: NVFP4 weights with FP8 KV cache (1 × 1M, 2 × 524K, 3 × 300K, 4 × 262K) or NVFP4 KV cache (1 × 1M, 2 × 524K), and the original's two T10 profiles (INT4 weights 1 × 420K, NVFP4 KV cache 1 × 208K), tried on 2080 Ti only. 4 × 262K does not start with drafts, on either side.
- **Muse Glimmer 1.5 30B,** text and images, with DFlash2. One profile for these cards: NVFP4 weights, FP8 KV cache, 1 × 1M.

### Against the original

The counterpart is release v0.3.5-post8 for Qwen4, and v0.3.8 for Muse Glimmer and the two Qwen4 profiles with NVFP4 KV cache on 2 × 22 GB.

- **The same answers:** with the original's kernels (`--new-kernels none`) bit for bit up to 2 048 tokens of context, above that within the original's own spread ([status of every profile](../docs/rust-port/STATUS.md)).
- **Kernels of its own,** on by default: answers come 1.25 times as fast with Qwen4 and 1.26 times with Muse Glimmer. They round differently; the quality is the same in the [tests](../docs/rust-port/FINDINGS-KERNELS.md).
- **No Python at run time:** 0.4 to 0.5 ms of CPU time per token instead of 7 to 11, about 3.5 GiB of RAM instead of 9 to 10 (with the n-gram table of Qwen4 on disk), a start in 20 to 27 seconds instead of 80 to 96.

### Around it

- A launcher that reads the original's profiles, with the modes `normal`, `fast`, `aggressive` and `safe`.
- A status page with speed and sensors at `/dashboard`.
- The setup in one line, which on Ubuntu also installs the driver, Docker and its NVIDIA runtime if they are missing and you say yes, and a [wiki](https://github.com/cebeh0/vLLM-2080Ti-Rust/wiki).

### Not in it

- A measured speed of the two Qwen4 profiles with NVFP4 KV cache on 2 × 22 GB.
- Four cards, MTP, TurboQuant, other models, enforced formats, video. More is under [limits](../.github/README.md#what-it-does-not-do).
