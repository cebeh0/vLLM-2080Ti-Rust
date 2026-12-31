<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

The launcher and the setup say what is wrong and mostly what to do about it, all problems at once. This page has what lies behind the messages.

**The log of a start** is in `run-logs/` of the checkout, that of the setup in `~/rustport/log/`. `rustport-launcher --status` shows which log belongs to the running server.

## The setup stops

| It says | What to do |
|---|---|
| Two RTX 2080 Ti with 22 GB each are needed | The port runs on nothing else, see [Installation](Installation.md#what-you-need) |
| The cards cannot reach each other's memory | The NVLink bridge is missing or not seated. `nvidia-smi nvlink --status` shows its links |
| What is missing: … | On Ubuntu, answer `y` and the setup installs it ([what that is](Installation.md#a-new-ubuntu)). Elsewhere it names what to do |
| The driver does not reach the cards | `sudo reboot`: a driver works only after one, whether it is new or updated |
| You are in the group docker, but this session is not yet | Log out and in again |
| The NVIDIA driver … FAILED | The lines below it say why. Ubuntu's tool refuses, for example, while the kernel is out of date: `sudo apt upgrade`, reboot, and the same line again |
| Docker … FAILED, with `Packages need to be removed` | Packages like Ubuntu's own `docker.io` or `containerd` are in the way. [Docker's page](https://docs.docker.com/engine/install/ubuntu/#uninstall-old-versions) says which and how to remove them |
| Docker has no NVIDIA runtime, and this Docker is a snap | The setup does not change a snap. Use [Docker's own packages](https://docs.docker.com/engine/install/ubuntu/) instead |
| … GB free, needed are … GB | Make room, or give another place with `--home DIR` |
| the checksum is wrong, so the file was removed | Run the setup again, it loads only this file again |

After any stop, run the same line again: it goes on where it was.

## The server does not start

| It says | What to do |
|---|---|
| a server is running already | `rustport-launcher --stop` ends it |
| PORT=8000: … another program may use it | `--port 8001`, or stop the other program |
| the image rustport:… is not there | `rust/image/build.sh` builds it, or run the setup again |
| Note: other programs hold … MiB of card … | Stop them: the profiles need nearly the whole memory. A desktop on one of the cards counts, too. `nvidia-smi` shows who it is |
| the KV cache holds … tokens in requests of full length, … are needed | The memory is not enough for all requests of this profile at full length. Take [another profile or mode](Models-and-profiles.md#which-profile). The option `--allow-tight-kv` in the message is one of the server, the launcher does not have it |
| the port has no kernels for this | The profile or a changed setting is none of the [seven the port has](Models-and-profiles.md#the-full-names). `MAX_MODEL_LEN` and its like cannot be changed, because the kernels are built for them |
| no answer after START_TIMEOUT=900 s | A slow disk needs longer: `--start-timeout 1800` |

## It is slower than in the tables

- **The benchmark is not a chat.** Its text repeats, so nearly every guess of the draft model is right. In real chats 100 to 200 tokens per second are normal ([Performance](Performance.md#speed)).
- **The power limit.** The tables are measured at 260 W per card. `nvidia-smi --query-gpu=power.limit --format=csv` shows yours. The [status page](Status-page.md) says what holds a card back: power, temperature or the hardware.
- **The mode and the kernels.** `rustport-launcher --status` shows the mode; `fast` is the fastest one. `NEW_KERNELS=none` is slower, too.
- **Several requests at a time** share the cards. Each of them is slower, all together are faster.
- **Long prompts** take their time: at about 6 000 tokens per second for Qwen4, 1 600 for Muse Glimmer with NVFP4 weights and 3 300 with INT4 weights, 100 000 tokens need about 17, 63 or 30 seconds. The next question in the same chat is quick, because the prefix cache has kept them. Only the T10 profile with the NVFP4 KV cache (1 × 208K) has none.
- **A long prompt beside other answers** waits longer, because the server goes on with those. This happens above all when a coding tool compacts a chat: it sends the whole chat once more under another system prompt, so the prefix cache does not help. With three such chats on 2 × 524K with the NVFP4 KV cache, prompts of 60 000 to 118 000 tokens had their first token after up to 78 seconds. Give the tool a timeout of several minutes.

## The answers

| | |
|---|---|
| The answer is empty or ends early | `max_tokens` counts the thinking, too. Raise it, or think less ([API](API.md#thinking)) |
| Status 400: `"auto" tool choice requires …` | Start with `--enable-auto-tool-choice` |
| Status 404: The model … does not exist | The name in the request is not the served one; `/v1/models` shows it |
| Status 400: … needs guided decoding | The port cannot enforce a format ([API](API.md#what-it-refuses)) |
| They differ from the original's | They do in some words, because the new kernels round differently. `--new-kernels none` gives the original's |
| `/metrics` is empty | Start with `--disable-log-stats 0` |

## Asking for help

Please open an [issue](https://github.com/cebeh0/vLLM-2080Ti-Rust/issues) here and do not ask weicj or vLLM, who have nothing to do with this port. Add

- the output of `rustport-launcher --print-config` with your options,
- the log of the server,
- what you did, and what you expected.

Look through both before: they show directories and names of your machine. Security problems go another way, see [`SECURITY.md`](../../../.github/SECURITY.md).
