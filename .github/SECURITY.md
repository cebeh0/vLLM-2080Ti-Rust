<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- markdownlint-disable MD013 -->

# Security

This page is about the Rust port in [`rust/`](../rust/). It is a spare-time project of one person: problems are looked at, but there is no promised response time, and only the newest state of the branch `main` gets fixes.

## Reporting a problem

- **In the port:** if the "Security" tab of this repository offers "Report a vulnerability", use that, it is private. If not, open an issue that only says that you have found a security problem, without any details, and we agree on a private way there.
- **In the original,** also if it affects the port: report it to [weicj/vLLM-2080Ti-Definitive](https://github.com/weicj/vLLM-2080Ti-Definitive).
- **In vLLM itself:** follow [vLLM's security policy](../SECURITY.md).

Please do not report problems of the port to weicj or to the vLLM project.

## What to know when you run it

- By default only your own machine reaches the server. With `SERVICE_SCOPE=lan` the network does; then set `VLLM_API_KEY`.
- The server loads images from any address a request names, also from your own network. The launcher has no setting to limit this. Do not make the server reachable from the internet.
- The key protects the paths under `/v1` and the data of the status page. `/metrics`, `/tokenize`, `/detokenize`, `/health`, `/ping`, `/load` and `/version` answer without it, as in vLLM.

Details are in [`LAUNCHER.md`](../docs/rust-port/LAUNCHER.md).
