<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

The server answers like vLLM's: the same paths, fields, defaults and error texts, compared with the original in more than 40 000 recorded requests. What works with vLLM's OpenAI-compatible API works here, apart from [what it refuses](#what-it-refuses).

The examples take the served name `qwen4` and the port 8000.

## Paths

| Path | Method | |
|---|---|---|
| `/v1/chat/completions` | POST | chats, with images and tools, whole or as a stream |
| `/v1/completions` | POST | continues a text |
| `/v1/models` | GET | the model's name and its context |
| `/tokenize`, `/detokenize` | POST | text to tokens and back |
| `/health`, `/ping` | GET | 200 if the server works |
| `/metrics` | GET | counters for Prometheus, [empty by default](Status-page.md#for-other-programs) |
| `/version`, `/load` | GET | as in vLLM; `/load` is always 0 |
| `/dashboard` | GET | the [status page](Status-page.md) |

With a key, set as `VLLM_API_KEY`, everything below `/v1` needs the header `Authorization: Bearer KEY`.

## A chat

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
    "model": "qwen4",
    "messages": [{"role": "user", "content": "What is the capital of France?"}],
    "temperature": 0.7,
    "max_tokens": 1000
}'
```

- `choices[0].message.content` is the answer, `choices[0].message.reasoning` what the model thought before it.
- `max_tokens` counts both. If it is small, the answer may end before it has begun.
- `"stream": true` sends the answer piece by piece, `"stream_options": {"include_usage": true}` the token counts at the end.
- The usual parameters of vLLM are there, for example `top_p`, `top_k`, `repetition_penalty`, `stop`, `seed`, `n`, `logprobs`. With the draft model `min_p` and `logit_bias` are refused, as in vLLM.
- With `temperature` 0 or a `seed`, the same requests in the same order give the same answers: with Muse Glimmer at any length, with Qwen4 up to 2 048 tokens. With Muse Glimmer the second answer to a prompt can still be another one than the first, because the prompt then comes from the prefix cache and the model rounds differently.

## Thinking

| | Qwen4 | Muse Glimmer |
|---|---|---|
| Turn it off | `"chat_template_kwargs": {"enable_thinking": false}` | not possible, the model has no such switch |
| How much | `"reasoning_effort"`: `low`, `high` (default) or `xhigh` | `"reasoning_effort"`: `low`, `medium`, `high` or `xhigh` (default) |
| At most so many tokens | `"thinking_token_budget": 500` | refused, as in the original |

For all requests at once there is the setting `DEFAULT_CHAT_TEMPLATE_KWARGS`.

## Images

PNG, JPEG, WebP, GIF and BMP, as a `data:` URL or over `http` and `https`:

```bash
IMAGE=$(base64 -w 0 picture.jpg)
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d @- <<END
{"model": "qwen4", "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,$IMAGE"}},
    {"type": "text", "text": "What is in this picture?"}]}]}
END
```

A request may have up to 64 images, with the NVFP4 KV cache 4 (`MM_IMAGE_LIMIT`).

## Tools

Tools need the server to be started with `--enable-auto-tool-choice`, which the setup does.

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
    "model": "qwen4",
    "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
    "tools": [{"type": "function", "function": {
        "name": "get_weather", "description": "The weather of a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
}'
```

The call is in `choices[0].message.tool_calls`, and `finish_reason` is `tool_calls`. Your program runs the tool and sends the result back in a message with the role `tool`.

## What it refuses

These requests get status 400, and the message names what is not supported:

- **Enforced formats:** `response_format` with `json_object` or `json_schema`, `structured_outputs`, and with Qwen4 `tool_choice` with `required` or the name of a function. Ask for JSON in the text instead, and check it.
- **Beam search**
- **Videos and audio,** and other image formats
- **Very long lists:** more than 1,024 `allowed_token_ids` or `logit_bias` entries, more than 128 stop tokens together with `min_tokens`, more than 128 `bad_words` or more than 1,024 tokens in them

With Muse `tool_choice` is taken as in the original, but not enforced either: the model may still answer without a call.

The other paths of vLLM, like `/v1/responses`, `/v1/messages` and `/v1/embeddings`, answer 404.
