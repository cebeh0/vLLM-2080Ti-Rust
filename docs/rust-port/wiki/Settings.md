<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

Settings have the names of the original's `launcher.sh`. Most starts need only the checkpoint, the draft model and the [profile](Models-and-profiles.md). To see what a start would use, add `--print-config`.

Those that are asked for most:

| To | Setting |
|---|---|
| use another port | `--port 8001` |
| let other machines in | `--service-scope lan`, with `VLLM_API_KEY` in the environment ([more](First-steps.md#reach-it-from-other-machines)) |
| let the model call tools | `--enable-auto-tool-choice` |
| turn off thinking for all requests (Qwen4) | `--default-chat-template-kwargs '{"enable_thinking":false}'` |
| leave out the status page | `--dashboard 0` |
| fill `/metrics` | `--disable-log-stats 0` |
| get the original's answers, bit for bit | `--new-kernels none` ([what that means](Performance.md#same-quality)) |
| read prompts faster with Muse Glimmer and NVFP4 weights, a little less exactly | `--fp16-sums` |

## How settings are given

<!-- include ../LAUNCHER.md "How settings are given" -->

## All settings

<!-- include ../LAUNCHER.md "Settings" -->
