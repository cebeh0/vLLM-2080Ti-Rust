# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Tokenizer and chat-template goldens of Muse Glimmer 1.5 (Phase 8, building
block 2), the counterpart of text.py for Qwen4.

Everything comes from the reference's own classes on the CPU: the Hugging Face
tokenizer as vLLM loads it from the checkpoint, the `HfRenderer`, and
`OnlineRenderer.render_chat`, the function the chat route calls. The parts run
on their own, so `text.sh` starts them side by side:

  tokens   OUT/tokenizer.json   vocabulary, special tokens, code point sweep
           OUT/decode.jsonl     random ids -> text, token strings
  encode   OUT/encode.jsonl     texts (chosen and random) -> ids
           OUT/long.jsonl       long runs and long texts -> hash of the ids
  chat     OUT/render.jsonl     requests -> the prompt's text and ids, or the
                                error; the text only where it is short
           OUT/prompt.jsonl     `TokenizeParams` on text and id prompts

The template writes the day of the run into a prompt that names none, so
every case of `render.jsonl` holds that day.

Test-time only; the Rust runtime does not use Python.
"""
import argparse
import asyncio
import hashlib
import json
import random
import struct
import sys
from array import array
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from text import (  # noqa: E402
    BARE, SEED, STRICT, WEATHER, Out, call, chosen_requests, dump, error, ids_hash, load_renderer,
    png, random_requests, random_text, sweep_text,
)


def load_tokenizer(model):
    from vllm.tokenizers import get_tokenizer

    return get_tokenizer(model)


def names_of(tok):
    """The special tokens, the ones with a name of their own first."""
    names = [t.content for _, t in sorted(tok.added_tokens_decoder.items())]
    return [n for n in names if "reserved" not in n] * 8 + names[:64]


# ---------------------------------------------------------------- tokens


def part_tokens(args):
    tok = load_tokenizer(args.model)
    inner = tok._tokenizer
    rng = random.Random(SEED + 7)

    surfaces = tok.convert_ids_to_tokens(list(range(len(tok))))
    sweep = []
    for start in range(0, 0x110000, 0x400):
        h = hashlib.sha256()
        texts = [sweep_text(chr(cp)) for cp in range(start, start + 0x400) if not 0xD800 <= cp <= 0xDFFF]
        for encoding in inner.encode_batch(texts, add_special_tokens=False):
            h.update(struct.pack("<I", len(encoding.ids)))
            h.update(array("I", encoding.ids).tobytes())
        sweep.append(h.hexdigest())
    (args.out / "tokenizer.json").write_text(
        dump(
            {
                "class": type(tok).__mro__[1].__name__,
                "len": len(tok),
                "vocab_size": tok.vocab_size,
                "eos_token_id": tok.eos_token_id,
                "pad_token_id": tok.pad_token_id,
                "bos_token_id": tok.bos_token_id,
                "max_chars_per_token": tok.max_chars_per_token,
                "max_token_id": tok.max_token_id,
                "truncation_side": tok.truncation_side,
                "padding_side": tok.padding_side,
                "is_fast": tok.is_fast,
                "clean_up_tokenization_spaces": tok.clean_up_tokenization_spaces,
                "split_special_tokens": tok.split_special_tokens,
                "added_tokens": {
                    str(k): [v.content, v.special] for k, v in tok.added_tokens_decoder.items()
                },
                "all_special_ids": tok.all_special_ids,
                "surfaces_sha256": hashlib.sha256("\n".join(surfaces).encode("utf-8")).hexdigest(),
                "surfaces_distinct": len(set(surfaces)),
                "sweep_sha256": sweep,
            }
        )
    )
    print("tokenizer.json written")

    out = Out(args.out / "decode.jsonl")
    single = byte_tokens(tok)
    n = len(tok)
    for case in range(6000):
        kind = case % 5
        length = rng.randrange(1, 24)
        if kind == 0:  # any token
            ids = [rng.randrange(n) for _ in range(length)]
        elif kind == 1:  # raw bytes, mostly invalid UTF-8
            ids = [single[rng.randrange(256)] for _ in range(length)]
        elif kind == 2:  # raw bytes of valid text with one byte lost
            raw = list("".join(rng.choice("é中😀\u0301aZ \n") for _ in range(length)).encode())
            del raw[rng.randrange(len(raw))]
            ids = [single[b] for b in raw]
        elif kind == 3:  # special tokens
            ids = [rng.randrange(200000, 200100) for _ in range(length)]
        else:  # ids behind the vocabulary among others
            ids = [rng.choice((rng.randrange(n), n + rng.randrange(1000))) for _ in range(length)]
        out.write(
            {
                "ids": ids,
                "text": tok.decode(ids),
                "tokens": tok.convert_ids_to_tokens(ids),
                "skip_special": tok.decode(ids, skip_special_tokens=True),
            }
        )
    out.close()


def byte_tokens(tok):
    """The token of every single byte."""
    from transformers.convert_slow_tokenizer import bytes_to_unicode

    vocab = tok.get_vocab()
    return [vocab[c] for _, c in sorted(bytes_to_unicode().items())]


# ---------------------------------------------------------------- encode

CHOSEN = [
    "", " ", "\n", "a", "Hello, world!", "<|start|>user<|message|>Hi<|eot|>",
    "<|begin_of_text|>", "<|begin_of_text|>a", "<<|eot|>>", "<|eot|", "<|eo<|eot|>", "|eot|>",
    "<|reserved_special_token_2|>x<|reserved_special_token_2047|>", "<|reserved_special_token_2048|>",
    " <|eom|> ", "a <|patch|> b", "\n<|eot|>\n", "<|image|><|video|>", "<image> < |eot|>",
    "1234567890", "12 123 1234 12345", "it's IT'S iT'ſ don'T'S", "HELLOworld HELLOWorld helloWORLD",
    "ÄÖÜäöü Straße ẞ", "ǅungla ǈ", "   x", "x   ", " \n \n x", "\r\n\r\n", "!!!\r\n\n?", "a/b//c/\n/",
    "://\n\n", " ...\n", "\u0301\u0301", "a\u0301b", "ªº", "ʰʲ", "中文字符", "한국어", "<atem:function_calls>\n",
]


def part_encode(args):
    tok = load_tokenizer(args.model)
    rng = random.Random(SEED + 11)
    names = names_of(tok)
    out = Out(args.out / "encode.jsonl")
    for text in CHOSEN + [random_text(rng, names) for _ in range(20000)]:
        ids = tok.encode(text, add_special_tokens=False)
        # What the renderer calls for a text prompt.
        assert tok(text, truncation=False, max_length=None, add_special_tokens=True)["input_ids"] == [tok.bos_token_id] + ids
        out.write({"text": text, "ids": ids})
    out.close()

    letters = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(30000))
    cjk = "".join(chr(rng.randrange(0x4E00, 0x9FA5)) for _ in range(20000))
    mixed = "".join(random_text(rng, names) for _ in range(20000))
    longs = [
        [["a", 30000]], [["A", 30000]], [["=", 30000]], [["ab", 15000]], [["-=", 15000]], [["é", 15000]],
        [[" ", 30000]], [[" ", 30000], ["x", 1]], [["\n", 30000]], [[" \n", 15000], ["x", 1]],
        [["\t", 30000], ["\n", 1]], [["😀", 10000]], [["1", 30000]], [["\u0301", 20000]],
        [["<", 30000]], [["<|eot|>", 5000]], [[letters, 1]], [[letters.upper(), 1]], [[cjk, 1]], [[mixed, 1]],
        [["aB", 15000]], [["Ab", 15000]], [["中", 30000]],
        # Where tiktoken's regex engine reaches its backtracking limit.
        [[" ", 400000], ["x", 1]], [[" ", 1100000], ["x", 1]], [["!", 1100000]],
        [["a", 1100000]], [["A", 1100000]], [["\n", 1100000], ["x", 1]],
    ]
    out = Out(args.out / "long.jsonl")
    for runs in longs:
        text = "".join(s * n for s, n in runs)
        case = {"runs": runs}
        try:
            ids = tok.encode(text, add_special_tokens=False)
            case |= {"count": len(ids), "sha256": ids_hash(ids)}
        except BaseException as e:  # noqa: BLE001  pyo3's PanicException is no Exception
            case["error"] = {"type": type(e).__name__, "message": str(e)[:200]}
            print(f"long run {[(s[:4], n) for s, n in runs]}: {case['error']}")
        out.write(case)
    out.close()


# ---------------------------------------------------------------- chat

DEFERRED = {"type": "function", "function": {
    "name": "later", "description": "Kommt \"später\" <|eot|>", "parameters": {"type": "object"}, "defer_loading": True}}
CLOSED = {"type": "function", "function": {
    "name": "closed", "description": None, "parameters": {"additionalProperties": True, "properties": {}}}}


def namespace(name, tools, **more):
    return {"type": "namespace", "name": name, "tools": tools, **more}


def muse_requests():
    """What Muse's template has and Qwen4's encoder has not."""
    u = {"role": "user", "content": "Hallo"}
    s = {"role": "system", "content": "Du bist hilfreich."}
    for value in (None, "low", "medium", "high", "xhigh", "none", "minimal", "max", "", "LOW", 3, True, ["low"], {"a": 1}):
        yield {"messages": [u], "chat_template_kwargs": {"reasoning_effort": value}}
        yield {"messages": [s, u], "reasoning_effort": "low", "chat_template_kwargs": {"reasoning_effort": value}}
    for name in ("current_date", "cutoff_date"):
        for value in ("2026-01-02", "", None, 7, 2.5, True, False, "a\nb <|eot|>", ["x"], {"k": "v"}):
            yield {"messages": [u], "chat_template_kwargs": {name: value}}
    for mode in ("tool_name_only", "tool_name_and_description", "other", None):
        for tools in ([DEFERRED, WEATHER], [namespace("ns", [DEFERRED, BARE], defer_loading=True)]):
            yield {"messages": [u], "chat_template_kwargs": {"deferred_render_mode": mode, "tools": tools}}
    eager = {"function": {"name": "now", "defer_loading": False, "parameters": {"a": 1}}}
    plain = {"name": "raw", "description": "ohne Hülle"}
    for more in ({}, {"defer_loading": True}, {"defer_loading": False}, {"description": "Räume & <mehr>"},
                 {"description": "D", "defer_loading": True}):
        for members in ([], None, [plain], [eager], [eager, plain], [DEFERRED, eager, plain], [WEATHER, BARE]):
            yield {"messages": [u], "chat_template_kwargs": {"tools": [namespace("räume", members, **more)]}}
    yield {"messages": [u], "chat_template_kwargs": {"tools": [
        namespace("b", [plain]), WEATHER, namespace("B", [plain]), namespace("ä", [plain]), BARE, namespace("b", [eager]),
        namespace("[a", [plain]), namespace('q"\n', [plain])]}}
    for fmt in (
        {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object", "é": [1.0, None, "<|eot|>"]}}},
        {"type": "json_schema", "json_schema": {"name": "x"}}, {"type": "json_object"}, {"type": "text"}, "json", None,
    ):
        yield {"messages": [u], "chat_template_kwargs": {"response_format": fmt}}
        if isinstance(fmt, dict) and "schema" in fmt.get("json_schema", {"schema": 1}):
            yield {"messages": [u], "response_format": fmt}
    for text in ("Reasoning effort: high.", "REASONING EFFORT: x", "Reasoning Effort", "reasoning strength: 7",
                 "Reasoning Strength:", "reasoning  strength:", "Nutze reasoning effort sparsam", "reasoning Effort: 3"):
        for role in ("system", "developer", "user"):
            yield {"messages": [{"role": role, "content": text}, u]}
    for content in ("<image><video><|patch|><|", "<|<|eot|>|>", "a<|start|>b"):
        yield {"messages": [{"role": "system", "content": content}, {"role": "user", "content": content},
                            {"role": "assistant", "content": content, "reasoning": content},
                            {"role": "tool", "name": content, "content": content}]}
    # Several messages of one role in a row, and what ends a message.
    a = {"role": "assistant", "content": "Eins"}
    calls = {"role": "assistant", "content": None, "tool_calls": [call("a", "f", "{}"), call("b", "g", "{}")]}
    for messages in ([u, u], [u, a, a], [u, calls, calls], [u, calls, a], [u, a, calls], [u, s, s, u], [s, s, u], [a], [calls],
                     [u, {"role": "assistant", "content": ""}], [u, {"role": "assistant", "content": "", "reasoning": "r"}],
                     [u, {"role": "assistant", "content": "c", "reasoning": ""}], [u, calls | {"content": "Moment", "reasoning": "r"}]):
        yield {"messages": messages}
        yield {"messages": messages, "add_generation_prompt": False}
    # Tool results: by name, by id, by the last call of that id, by neither.
    for message in (
        {"name": "f"}, {"name": "f\r\n&\"'<>"}, {"tool_call_id": "a"}, {"tool_call_id": "zz"}, {"tool_call_id": ""},
        {"name": "", "tool_call_id": "b"}, {}, {"name": "x", "tool_call_id": "a"},
    ):
        yield {"messages": [u, calls, {"role": "tool", "content": "R"} | message]}
    again = {"role": "assistant", "content": None, "tool_calls": [call("a", "später", "{}")]}
    yield {"messages": [u, calls, {"role": "tool", "content": "R", "tool_call_id": "a"}, again]}
    for arguments in (
        '{"a": 1, "b": 2.0, "c": 1e-7, "d": 1e22, "e": -0.0, "f": 123456789012345678901234567890}',
        '{"t": true, "f": false, "n": null, "s": " x\\n<|eot|> ", "l": [1, "é", {"k": null}], "o": {"a": {"b": 1.50}}, "e": [], "d": {}}',
        '{"<k>&\\"\'\\n": "v"}', '{"nan": NaN, "inf": Infinity, "ninf": -Infinity, "l": [NaN]}',
    ):
        yield {"messages": [u, {"role": "assistant", "content": "", "tool_calls": [call("a", "f&g", arguments)]}]}
    for tools in ([DEFERRED], [CLOSED], [DEFERRED, CLOSED, WEATHER, BARE, STRICT]):
        yield {"messages": [s, u], "tools": tools, "tool_choice": "auto"}
    for kwargs in ({"bos_token": "x"}, {"eos_token": "x"}, {"messages": []}, {"conversation": []}, {"raise_exception": 1},
                   {"strftime_now": 1}, {"thinking": True}, {"namespace": 1}, {"documents": [{"a": 1}]}, {"tokenize": True},
                   {"padding": True}, {"return_tensors": "pt"}, {"continue_final_message": False}):
        yield {"messages": [u], "chat_template_kwargs": kwargs}


def text_of(value):
    """`value` as JSON; lone surrogates cannot reach the port."""
    if value is None:
        return None
    text = json.dumps(value, ensure_ascii=False)
    return text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")


def plain(value):
    """`value` with Pydantic's lazy iterators as lists."""
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if value is None or isinstance(value, (str, int, float)):
        return value
    return [plain(v) for v in value]


def part_chat(args):
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.serve.engine.protocol import ErrorResponse
    from vllm.entrypoints.serve.tokenize.protocol import TokenizeChatRequest
    from vllm.renderers import TokenizeParams
    from vllm.renderers.online_renderer import OnlineRenderer

    renderer = load_renderer(args.model, args.max_model_len)
    tok = renderer.tokenizer
    online = OnlineRenderer(
        renderer.model_config, renderer, request_logger=None, chat_template=None,
        chat_template_content_format="auto", enable_auto_tools=True,
        tool_parser="muse_glimmer", reasoning_parser="muse_glimmer",
    )
    rng = random.Random(SEED + 13)

    # The prompt's text as the template made it, and what it was made with.
    prompts = []
    inner = renderer._apply_chat_template_async

    async def recorded(*a, **kwargs):
        text = await inner(*a, **kwargs)
        assert isinstance(text, str), type(text)
        prompts.append(text)
        return text

    renderer._apply_chat_template_async = recorded

    uuids = []
    render = renderer.render_messages_async

    async def rendered(messages, params):
        conversation, prompt = await render(messages, params)
        uuids.append(prompt.get("multi_modal_uuids"))
        return conversation, prompt

    renderer.render_messages_async = rendered

    async def run(out, raw, tokenize_route):
        case = {"route": "tokenize" if tokenize_route else "chat", "day": datetime.now().strftime("%Y-%m-%d")}
        try:
            cls = TokenizeChatRequest if tokenize_route else ChatCompletionRequest
            # Validated twice: reading the iterators of `seen` uses them up.
            seen, request = (cls.model_validate(json.loads(json.dumps(raw))) for _ in range(2))
            tools = None if request.tools is None else [t.model_dump() for t in request.tools]
            case |= {
                "messages": text_of(plain(seen.messages)),
                "tools": text_of(tools),
                "chat_template_kwargs": text_of(request.chat_template_kwargs),
                "reasoning_effort": getattr(request, "reasoning_effort", None),
                "response_format": text_of(raw.get("response_format")),
                "add_generation_prompt": request.add_generation_prompt,
                "continue_final_message": request.continue_final_message,
                "chat_template": request.chat_template,
            }
        except Exception as e:
            case |= {"request": json.dumps(raw), "invalid": f"{type(e).__name__}: {e}"[:300]}
            out.write(case)
            return
        prompts.clear()
        uuids.clear()
        try:
            if tokenize_route:
                refused = online.validate_chat_template(request.chat_template, request.chat_template_kwargs, False)
                result = refused or await online.preprocess_chat(
                    request, request.messages, default_template=None, default_template_content_format="auto",
                    default_template_kwargs=None, tool_dicts=tools, skip_mm_cache=True)
            else:
                result = await online.render_chat(request)
            if isinstance(result, ErrorResponse):
                case["refused"] = result.error.message
            else:
                (engine_input,) = result[1]
                ids = tok.encode(prompts[0], add_special_tokens=False)
                case["ids"] = ids
                if len(prompts[0]) < 6000:
                    case["text"] = prompts[0]
                if uuids[0]:
                    case["uuids"] = uuids[0]
                if engine_input["prompt_token_ids"] != ids:
                    assert "<|patch|>" in prompts[0] or "<|video|>" in prompts[0], "engine ids differ without media"
                    case["expanded"] = len(engine_input["prompt_token_ids"])
        except Exception as e:
            case["error"] = error(e)
        out.write(case)

    async def requests():
        out = Out(args.out / "render.jsonl")
        for raw in [*chosen_requests(), *muse_requests()]:
            await run(out, raw, False)
            if "reasoning_effort" not in raw and "response_format" not in raw:
                await run(out, raw, True)
        for raw in random_requests(rng, names_of(tok), args.random):
            await run(out, raw, False)
        out.close()

    asyncio.run(requests())

    out = Out(args.out / "prompt.jsonl")
    for text in ("", "Hallo Welt, wie geht es dir heute? <|eot|> 1 2 3", "x" * 400, "x" * 1000 + " y"):
        ids = tok.encode(text)
        for total in (None, 0, 4, 20, 128):
            for output in (None, 0, 3, 21):
                for truncate in (None, -1, 0, 1, 5, 19, 21):
                    for side in (None, "left", "right"):
                        for pad in (None, 8, -1):
                            if pad is not None and (output is not None or truncate == 19):
                                continue
                            case = {"text": text, "max_total_tokens": total, "max_output_tokens": output,
                                    "truncate_prompt_tokens": truncate, "truncation_side": side, "pad_prompt_tokens": pad}
                            for name, prompt in (("text_ids", {"prompt": text}), ("id_ids", {"prompt_token_ids": list(ids)})):
                                try:
                                    params = TokenizeParams(
                                        max_total_tokens=total, max_output_tokens=output, truncate_prompt_tokens=truncate,
                                        truncation_side=side, pad_prompt_tokens=pad, max_total_tokens_param="max_model_len",
                                        max_output_tokens_param="max_tokens")
                                    case[name] = renderer._tokenize_singleton_prompt(prompt, params)["prompt_token_ids"]
                                except Exception as e:
                                    case[name] = error(e) | {"value": getattr(e, "value", None)}
                            out.write(case)
    out.close()


def main():
    parts = {"tokens": part_tokens, "encode": part_encode, "chat": part_chat}
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=tuple(parts))
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--max-model-len", type=int, default=1048576)
    ap.add_argument("--random", type=int, default=600, help="random chat requests")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    parts[args.part](args)


if __name__ == "__main__":
    main()
