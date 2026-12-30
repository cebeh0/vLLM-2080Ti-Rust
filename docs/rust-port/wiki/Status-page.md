<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

<!-- include ../LAUNCHER.md "The status page" -->

<p><picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../../.github/assets/dashboard-dark.png">
  <img src="../../../.github/assets/dashboard-light.png" width="100%" alt="The status page while the server answers chats: tiles with speed, requests and KV cache, one box per card with its sensors, and charts of the last minute.">
</picture></p>

## For other programs

- `GET /health` answers 200 as long as the server works, and 503 if its engine has ended.
- `GET /metrics` has the counters of vLLM in the format of Prometheus. They are only filled if the server starts with `--disable-log-stats 0`; except in `safe`, the default leaves the page empty.
