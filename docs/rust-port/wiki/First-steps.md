<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

The commands on this page run in the checkout of the repository. After the [setup](Installation.md) that is `~/rustport/vLLM-2080Ti-Rust`.

## Start

The setup starts the server at its end. Later the launcher does it:

```bash
rust/target/release/rustport-launcher
```

**Without options it asks** for the checkpoint, the draft model, the profile and the mode, shows the settings and asks whether to start. With options it asks nothing:

```bash
rust/target/release/rustport-launcher --model-dir "$MODEL" --speculative-model "$DRAFT" \
    --profile qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-1x1M-text-image \
    --served-name qwen4 --enable-auto-tool-choice
```

- `MODEL` and `DRAFT` are the directories of the checkpoint and of the DFlash2 draft model that belongs to it.
- `--served-name` is the model's name in the API. Without it that is the name of the directory.
- `--enable-auto-tool-choice` lets the model call tools.
- `--print-config` shows what would be started, and starts nothing.

The launcher returns when the server answers, and the server goes on in the background. On the test machine a start takes between 20 seconds and two minutes, depending on how much of the checkpoint has to come from the disk. **After a restart of the machine the server does not come back by itself.**

## Look and stop

```bash
rust/target/release/rustport-launcher --status
rust/target/release/rustport-launcher --stop
```

What the server and the cards are doing is on the [status page](Status-page.md) at `http://127.0.0.1:8000/dashboard`.

## The first question

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model":"qwen4","messages":[{"role":"user","content":"What is the capital of France?"}]}'
```

The answer is in `choices[0].message.content`, what the model thought before it in `choices[0].message.reasoning`.

## Connect a program

Programs that speak OpenAI's API need three things:

| | |
|---|---|
| Address (base URL) | `http://127.0.0.1:8000/v1` |
| Model | the served name, above `qwen4`. `http://127.0.0.1:8000/v1/models` shows it |
| API key | anything, unless you have set one |

More examples, with streaming, images and tools, are on the page [API](API.md).

## Reach it from other machines

By default only your own machine reaches the server. This opens it for the network:

```bash
VLLM_API_KEY='a long random text' rust/target/release/rustport-launcher --service-scope lan …
```

- **Set a key.** Programs then have to send it. It protects the paths below `/v1` and the data of the status page, but not `/metrics`, `/tokenize`, `/detokenize`, `/health`, `/ping`, `/load` and `/version`, as in vLLM.
- **Only in a network you trust, never on the internet.** The server loads images from any address a request names, also from your own network, and the launcher has no setting to limit this.

More on this in [`SECURITY.md`](../../../.github/SECURITY.md).
