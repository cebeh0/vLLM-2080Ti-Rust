# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Tokenizer and chat-encoding goldens (Phase 5, building block 7).

Everything comes from the reference's own classes on the CPU: the tokenizer
as `vllm.renderers.renderer_from_config` loads it from the checkpoint, the
`Qwen4Renderer` it returns, and `OnlineRenderer.render_chat`, the function
the chat route calls. The parts run on their own, so `text.sh` starts them
side by side:

  tokens   OUT/tokenizer.json   vocabulary, special tokens, code point sweep
           OUT/decode.jsonl     random ids -> text, token strings
  encode   OUT/encode.jsonl     texts (chosen and random) -> ids
           OUT/long.jsonl       long runs and long texts -> hash of the ids
  chat     OUT/render.jsonl     requests -> ids of the prompt, or the error
           OUT/encoder.jsonl    `Qwen4ChatEncoder.encode` -> segments
           OUT/prompt.jsonl     `TokenizeParams` on text and id prompts
  json     OUT/json.jsonl       `json.loads` / `json.dumps` as the encoder uses

A request is validated by the reference's Pydantic model first; the golden
holds the validated messages and tools, which is what the renderer sees (the
validation itself belongs to the HTTP server, building block 10).

Test-time only; the Rust runtime does not use Python.
"""
import argparse
import asyncio
import base64
import hashlib
import io
import json
import os
import random
import struct
import sys
import unicodedata
from array import array
from pathlib import Path


def dump(obj):
    return json.dumps(obj, ensure_ascii=True)


def ids_hash(ids):
    return hashlib.sha256(array("I", ids).tobytes()).hexdigest()


def error(e):
    return {
        "type": type(e).__name__,
        "message": str(e.args[0]) if e.args else str(e),
        "parameter": getattr(e, "parameter", None),
    }


class Out:
    def __init__(self, path):
        self.path, self.file, self.n = path, open(path, "w", encoding="ascii"), 0

    def write(self, obj):
        self.file.write(dump(obj) + "\n")
        self.n += 1

    def close(self):
        self.file.close()
        print(f"{self.path.name}: {self.n} cases")


def load_renderer(model, max_model_len):
    from vllm.config import DeviceConfig, ModelConfig, VllmConfig
    from vllm.renderers import renderer_from_config

    mc = ModelConfig(
        model=model, tokenizer=model, trust_remote_code=True, max_model_len=max_model_len
    )
    return renderer_from_config(
        VllmConfig(model_config=mc, device_config=DeviceConfig(device="cpu"))
    )


def load_tokenizer(model):
    from vllm.tokenizers import get_tokenizer

    return get_tokenizer(model, tokenizer_mode="qwen4", trust_remote_code=True)


# ---------------------------------------------------------------- tokens


def sweep_text(c):
    """The text of code point `c`: alone in a word, after a space, doubled,
    before a line break, between digits and after an apostrophe."""
    return f"a{c}b {c}{c} {c}\n{c}1{c}2'{c} {c}"


def part_tokens(args):
    tok = load_tokenizer(args.model)
    rng = random.Random(SEED + 7)

    surfaces = tok.convert_ids_to_tokens(list(range(len(tok))))
    sweep = []
    for start in range(0, 0x110000, 0x400):
        h = hashlib.sha256()
        for cp in range(start, start + 0x400):
            if 0xD800 <= cp <= 0xDFFF:
                continue
            ids = tok.tokenize_segment(sweep_text(chr(cp)), allow_special=False)
            h.update(struct.pack("<I", len(ids)))
            h.update(array("I", ids).tobytes())
        sweep.append(h.hexdigest())
    space = [cp for cp in range(0x110000) if chr(cp).isspace()]
    unprintable = hashlib.sha256()
    for cp in range(0x110000):
        unprintable.update(b"1" if chr(cp).isprintable() else b"0")

    (args.out / "tokenizer.json").write_text(
        dump(
            {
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
                "special_tokens": tok.special_tokens,
                "added_tokens": {
                    str(k): [v.content, v.special] for k, v in tok.added_tokens_decoder.items()
                },
                "all_special_ids": tok.all_special_ids,
                "surfaces_sha256": hashlib.sha256(
                    "\n".join(surfaces).encode("utf-8")
                ).hexdigest(),
                "surfaces_distinct": len(set(surfaces)),
                "sweep_sha256": sweep,
                "isspace": space,
                "isprintable_sha256": unprintable.hexdigest(),
                "unicodedata": unicodedata.unidata_version,
            }
        )
    )
    print("tokenizer.json written")

    out = Out(args.out / "decode.jsonl")
    single = [tok.model.encode_single_token(bytes([b])) for b in range(256)]
    n = len(tok)
    for case in range(6000):
        kind = case % 4
        length = rng.randrange(1, 24)
        if kind == 0:  # any token
            ids = [rng.randrange(n) for _ in range(length)]
        elif kind == 1:  # raw bytes, mostly invalid UTF-8
            ids = [single[rng.randrange(256)] for _ in range(length)]
        elif kind == 2:  # raw bytes of valid text with one byte lost
            text = "".join(rng.choice("é中😀\u0301aZ \n") for _ in range(length))
            raw = list(text.encode())
            del raw[rng.randrange(len(raw))]
            ids = [single[b] for b in raw]
        else:  # the special range
            ids = [rng.randrange(n - 290, n) for _ in range(length)]
        tokens = tok.convert_ids_to_tokens(ids)
        text = tok.decode(ids)
        assert tok.convert_tokens_to_string(tokens) == text
        assert tok.decode(ids, skip_special_tokens=False) == text
        out.write(
            {
                "ids": ids,
                "text": text,
                "tokens": tokens,
                "skip_special": tok.decode(ids, skip_special_tokens=True),
            }
        )
    out.close()


# ---------------------------------------------------------------- encode

# Another number makes other random cases than those of the tests.
SEED = int(os.environ.get("GOLDEN_SEED", 0))

WORDS = (
    "the quick brown Fox jumps OVER lazy dogs don't I'm we'LL they'VE it'S he'd you'Re "
    "fn main() { let x = 3; } def f(x): return x**2 // 0x1F3A 3.14159 1,234,567 e-mail@x.org "
    "https://example.com/a?b=c&d=%20 naïve façade Straße ÅNGSTRÖM İstanbul ǅungla ﬁne "
    "привет мир Ελληνικά שלום עולם مرحبا بالعالم नमस्ते दुनिया สวัสดี 你好世界 こんにちは 안녕하세요 "
    "e\u0301 a\u0308\u0323 \u1e9b\u0323 𝒜𝓁𝓅𝒽𝒶 𐐀𐐨 １２３ ٣٤٥ Ⅳ ½ ² ₃ 😀 👩‍👩‍👧‍👦 🇩🇪 ❤️ 👍🏽 "
    "'ſ 'K ſ K ’s ‘t"
).split(" ")
SPACES = [
    " ", "  ", "   ", "\n", "\n\n", "\r\n", "\r", "\t", " \n", "\n ", "\t\t", "\x0b", "\x0c",
    "\x1c", "\x1d", "\x1e", "\x1f", "\x85", "\xa0", "\u1680", "\u2003", "\u200b", "\u2028",
    "\u2029", "\u202f", "\u205f", "\u3000", "\ufeff", " \t \n  \r\n ",
]
PUNCT = list("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~") + ["...", "—", "«", "»", "。", "，", "|>", "<|", "/>"]
CONTROL = ["\x00", "\x01", "\x07", "\x1b", "\x7f", "\ue000", "\U000f0000", "\uffff", "\ufffd", "\U0010ffff"]


def random_text(rng, specials):
    parts = []
    for _ in range(rng.randrange(1, 28)):
        k = rng.random()
        if k < 0.38:
            parts.append(rng.choice(WORDS))
        elif k < 0.62:
            parts.append(rng.choice(SPACES))
        elif k < 0.76:
            parts.append(rng.choice(PUNCT) * rng.choice((1, 1, 1, 2, 5)))
        elif k < 0.82:
            parts.append(str(rng.randrange(10 ** rng.randrange(1, 12))))
        elif k < 0.88:
            s = rng.choice(specials)
            if rng.random() < 0.3:  # a broken special token
                cut = rng.randrange(1, len(s))
                s = s[:cut] if rng.random() < 0.5 else s[cut:]
            parts.append(s)
        elif k < 0.91:
            parts.append(rng.choice(CONTROL))
        else:  # any code point
            while True:
                cp = rng.randrange(rng.choice((0x250, 0x3000, 0x10000, 0x110000)))
                if not 0xD800 <= cp <= 0xDFFF:
                    break
            parts.append(chr(cp) * rng.choice((1, 1, 2)))
    return "".join(parts)


CHOSEN = [
    "", " ", "\n", "a", "Hello, world!", "<|im_start|>user\nHi<|im_end|>\n",
    "<think>\n\n</think>\n\n", "<<think>>", "<|im_<|im_end|>", "<|im_end|", "<think",
    "<|reserved_token_248077|>x<|reserved_token_248319|>", "<|reserved_token_248320|>",
    "<|reserved_token_248044|>", "<|fim_prefix|>def f():<|fim_suffix|><|fim_middle|>",
    " <think> ", "a <tool_call> b", "\n<|im_end|>\n", "<tts_text_bos><tts_text_bos_single>",
    "1234567890", "it's IT'S iT'ſ don'T'S", "   x", "x   ", " \n \n x", "\r\n\r\n", "!!!\r\n\n?",
]


def part_encode(args):
    tok = load_tokenizer(args.model)
    rng = random.Random(SEED + 11)
    specials = list(tok.special_tokens)[:33] * 4 + list(tok.special_tokens)
    out = Out(args.out / "encode.jsonl")
    differ = 0
    for text in CHOSEN + [random_text(rng, specials) for _ in range(20000)]:
        special = tok.tokenize_segment(text, allow_special=True)
        plain = tok.tokenize_segment(text, allow_special=False)
        # What the renderer calls for a text prompt.
        hf = tok(text, truncation=False, max_length=None, add_special_tokens=True)["input_ids"]
        assert tok.encode(text) == special
        differ += hf != special
        case = {"text": text, "special": special}
        if plain != special:
            case["plain"] = plain
        if hf != special:
            case["hf"] = hf
        out.write(case)
    out.close()
    print("texts whose HF ids differ from tiktoken's:", differ)

    letters = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(30000))
    cjk = "".join(chr(rng.randrange(0x4E00, 0x9FA5)) for _ in range(20000))
    mixed = "".join(random_text(rng, specials) for _ in range(20000))
    longs = [
        [["a", 30000]], [["=", 30000]], [["ab", 15000]], [["-=", 15000]], [["é", 15000]],
        [[" ", 30000]], [[" ", 30000], ["x", 1]], [["\n", 30000]], [[" \n", 15000], ["x", 1]],
        [["\t", 30000], ["\n", 1]], [["😀", 10000]], [["1", 30000]], [["\u0301", 20000]],
        [["<", 30000]], [["<|im_end|>", 5000]], [[letters, 1]], [[cjk, 1]], [[mixed, 1]],
        # The regex engine's backtracking limit (1 000 000 steps).
        [[" ", 400000], ["x", 1]], [[" ", 1100000], ["x", 1]], [["!", 1100000]],
        [["a", 1100000]], [["\n", 1100000], ["x", 1]],
    ]
    out = Out(args.out / "long.jsonl")
    for runs in longs:
        text = "".join(s * n for s, n in runs)
        case = {"runs": runs}
        try:
            ids = tok.tokenize_segment(text, allow_special=True)
            case |= {"count": len(ids), "sha256": ids_hash(ids)}
        except BaseException as e:  # noqa: BLE001  pyo3's PanicException is no Exception
            case["error"] = {"type": type(e).__name__, "message": str(e)[:200]}
            print(f"long run {[(s[:4], n) for s, n in runs]}: {case['error']}")
        out.write(case)
    out.close()


# ---------------------------------------------------------------- chat


def png():
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), (200, 30, 30)).save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Wetter für einen Ort – mit \"Einheit\" </tool_call>",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "Ort, z. B. 北京"},
                "days": {"type": "integer", "minimum": 1, "maximum": 1e2, "default": 1.0},
                "unit": {"enum": ["c", "f", None], "x": [True, False, -0.0, 1e-7, 1e22, 123456789012345678901234567890]},
            },
            "required": ["city"],
        },
    },
}
BARE = {"type": "function", "function": {"name": "noop"}}
STRICT = {
    "type": "function",
    "function": {"parameters": {}, "strict": False, "name": "s", "description": "d", "extra": 1},
    "defer_loading": True,
    "other": 2,
}


def call(id_, name, arguments):
    return {"id": id_, "type": "function", "function": {"name": name, "arguments": arguments}}


def chosen_requests():
    u = {"role": "user", "content": "Hallo"}
    s = {"role": "system", "content": "Du bist hilfreich."}
    img = {"type": "image_url", "image_url": {"url": png()}}
    text = {"type": "text", "text": "Was ist das? <think>"}
    turn = [
        {"role": "assistant", "content": " Moment. ", "reasoning_content": "\n erst A \n",
         "tool_calls": [call("a", "get_weather", '{"city": "Köln", "days": 2}'),
                        call("b", "noop", "{}"), call("c", "noop", "")]},
        {"role": "tool", "tool_call_id": "c", "content": "C"},
        {"role": "tool", "tool_call_id": "a", "content": [{"type": "text", "text": "A1"}, {"type": "text", "text": "A2"}]},
        {"role": "tool", "tool_call_id": "b", "content": "B <|im_end|>"},
    ]
    yield {"messages": [u]}
    yield {"messages": [{"role": "user", "content": "Write a Python function to merge two sorted linked lists. <think>"}],
           "reasoning_effort": "high"}
    for effort in ("none", "minimal", "low", "medium", "high", "xhigh", "max"):
        yield {"messages": [s, u], "reasoning_effort": effort}
    for kwargs in (
        {"enable_thinking": False}, {"enable_thinking": True}, {"enable_thinking": None},
        {"thinking": False}, {"thinking": True}, {"thinking": False, "enable_thinking": True},
        {"reasoning_effort": "off"}, {"reasoning_effort": "low"}, {"reasoning_effort": "none"},
        {"reasoning_effort": "auto"}, {"reasoning_effort": "HIGH"}, {"reasoning_effort": 3},
        {"enable_thinking": False, "reasoning_effort": "high"},
        {"enable_thinking": True, "reasoning_effort": "off"},
        {"enable_thinking": "false"}, {"enable_thinking": 1}, {"enable_thinking": 0.5},
        {"preserve_thinking": False}, {"preserve_thinking": "x'y"}, {"preserve_thinking": None},
        {"preserve_thinking": [1, "a", None, {"k": 1.5}]},
        {"unknown": 1, "documents": []}, {"add_generation_prompt": False},
        {"tokenize": False, "return_dict": True}, {"truncation": True, "max_length": 7},
        {"truncation": True, "max_length": -3}, {"truncation": True}, {"max_length": 5},
        {"tools": [WEATHER["function"]]}, {"tools": [{"function": {"name": "x"}, "y": 1}]},
        {"tools": []}, {"tools": {"a": 1}}, {"tools": ["a'\"\n"]}, {"tools": "auto"},
        {"chat_template": "x"}, {"continue_final_message": True},
    ):
        yield {"messages": [s, u], "chat_template_kwargs": kwargs}
    yield {"messages": [u], "reasoning_effort": "low", "chat_template_kwargs": {"enable_thinking": False}}
    yield {"messages": [u], "reasoning_effort": "low", "chat_template_kwargs": {"thinking": False}}
    yield {"messages": [u], "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": True}}
    yield {"messages": [u], "reasoning_effort": "low", "chat_template_kwargs": {"reasoning_effort": "xhigh"}}
    yield {"messages": [u, {"role": "assistant", "content": "Hi"}], "add_generation_prompt": False}
    yield {"messages": [u, {"role": "assistant", "content": "Hi"}], "add_generation_prompt": False,
           "continue_final_message": True}
    yield {"messages": [u], "chat_template": "{{ messages }}"}
    # Tools.
    for tools in ([WEATHER], [BARE], [STRICT], [WEATHER, BARE, STRICT]):
        for messages in ([u], [s, u], [s, u] + turn, [{"role": "system", "content": ""}, u]):
            yield {"messages": messages, "tools": tools, "tool_choice": "auto"}
    yield {"messages": [u], "tools": [WEATHER], "tool_choice": "none"}
    yield {"messages": [u], "tools": [BARE], "chat_template_kwargs": {"tools": [WEATHER]}}
    yield {"messages": [u], "tools": []}
    # History: reasoning kept or dropped, order of tool results.
    history = [s, u] + turn + [{"role": "assistant", "content": "Fertig.", "reasoning": "dann B"}, u]
    yield {"messages": history}
    yield {"messages": history, "chat_template_kwargs": {"preserve_thinking": False}}
    yield {"messages": history[:-1], "chat_template_kwargs": {"preserve_thinking": False}}
    yield {"messages": history, "chat_template_kwargs": {"enable_thinking": False}}
    yield {"messages": turn, "chat_template_kwargs": {"preserve_thinking": False}}
    for ids in (("c", "a", "x"), ("c", "c", "a"), ("b",), ("c", None, "a")):
        yield {"messages": [u, turn[0]] + [
            {"role": "tool", "content": f"r{i}"} | ({} if t is None else {"tool_call_id": t})
            for i, t in enumerate(ids)]}
    yield {"messages": [u, turn[0], turn[1], u, turn[2], turn[3]]}
    yield {"messages": [u, turn[0], {"role": "assistant", "content": "x"}, turn[1], turn[2], turn[3]]}
    dup = {"role": "assistant", "content": None, "tool_calls": [
        call("a", "p", "{}"), call("a", "q", "{}"), call("b", "r", "{}")]}
    yield {"messages": [u, dup, turn[3], turn[2]]}
    # Arguments of tool calls.
    for arguments in (
        "", "null", "[]", "42", "{", "{'a': 1}", '{"a": "x\\ny", "a": 2, "b": [1, 2.50, {"c": null}]}',
        '{"t": true, "n": -0, "f": 1E5, "g": 1e400, "h": NaN, "i": "\\ud83d\\ude00 \\u00e9"}',
        ' {"s": "  x  ", "</parameter>": "<think>"} ', '{"a":\t"\\t\\"\\\\/"}', '{"a": "\t"}', '{"": ""}',
        "\u00a0{}", '{"lone": "\\ud800"}',
    ):
        yield {"messages": [u, {"role": "assistant", "tool_calls": [call("a", "f", arguments)]}]}
    yield {"messages": [u, {"role": "assistant", "content": "", "tool_calls": []}, u]}
    # Content forms.
    for content in (
        "", None, [], [text], [text, text], ["a", "b"], [{"type": "text", "text": ""}],
        [{"type": "input_text", "text": "it"}], [{"type": "output_text", "text": "ot"}],
        [{"type": "refusal", "refusal": "nein"}], [{"type": "thinking", "thinking": "hm"}],
        [{"type": "tool_reference", "name": "noop"}], [{"type": "bogus", "x": 1}],
        [{"text": "kein Typ"}], [{"type": "text"}],
        [{"type": "text", "text": "x", "cache_control": {"type": "ephemeral"}}],
        [text, img], [img, text, img], [img], [{"image_url": png()}],
        [{"type": "image_url", "image_url": {"url": png()}, "uuid": "u1"}],
        [{"type": "input_image", "image_url": png(), "detail": "auto"}],
    ):
        for role in ("user", "system", "assistant", "tool", "developer"):
            message = {"role": role, "content": content}
            if role == "tool":
                message["tool_call_id"] = "z"
            yield {"messages": [message, u]}
    yield {"messages": [{"role": "function", "name": "f", "content": "x"}]}
    yield {"messages": [{"role": "it's \"x\"\n\u00e9\u200b", "content": "x"}]}
    yield {"messages": []}
    header = "x-anthropic-billing-header: cch=1;"
    for content in (header, header + "\nRest", header + "\n", [{"type": "text", "text": header + "\nR"}, header, text],
                    "a\n" + header):
        for role in ("system", "user", "developer"):
            yield {"messages": [{"role": role, "content": content}, u]}
    # White space of assistant turns, Python's idea of it.
    ws = "\x1c\x1f\x85\u3000 \n"
    for content, reasoning in (
        (ws + "a b" + ws, ws + "r" + ws), (ws, ws), ([{"type": "text", "text": ws}, {"type": "text", "text": ws + "x" + ws},
        {"type": "text", "text": "\n"}], None), ([{"type": "text", "text": " a "}, img, {"type": "text", "text": " b "}], "r"),
        ([{"type": "text", "text": "\u200b x \u200b"}], "\ufeff"),
    ):
        message = {"role": "assistant", "content": content}
        if reasoning is not None:
            message["reasoning"] = reasoning
        yield {"messages": [u, message, u]}
    # A uuid makes the keys of a part count instead of its type; images of
    # tool results move with their messages.
    yield {"messages": [{"role": "user", "content": [text | {"uuid": "t"}]}]}
    yield {"messages": [u, turn[0]] + [
        {"role": "tool", "tool_call_id": t, "content": [img | {"uuid": f"{t}{i}"} for i in range(2)]}
        for t in "cab"]}


def random_requests(rng, specials, n):
    def text():
        return random_text(rng, specials)

    def content():
        k = rng.random()
        if k < 0.6:
            return text()
        if k < 0.65:
            return ""
        return [{"type": rng.choice(("text", "text", "input_text")), "text": text()} for _ in range(rng.randrange(4))]

    def value(depth=0):
        k = rng.randrange(8 if depth < 3 else 6)
        if k == 0:
            return rng.choice((None, True, False))
        if k == 1:
            return rng.randrange(-(10 ** 20), 10 ** 20)
        if k == 2:
            return rng.uniform(-1, 1) * 10.0 ** rng.randrange(-30, 30)
        if k < 6:
            return text()
        if k == 6:
            return [value(depth + 1) for _ in range(rng.randrange(4))]
        return {text(): value(depth + 1) for _ in range(rng.randrange(4))}

    def names():
        return rng.choice(("bash", "get_weather", "str_replace", "a-b.c", "Übung"))

    for _ in range(n):
        messages, ids = [], []
        if rng.random() < 0.5:
            messages.append({"role": rng.choice(("system", "developer")), "content": content()})
        for _ in range(rng.randrange(1, 7)):
            k = rng.random()
            if k < 0.4:
                messages.append({"role": "user", "content": content()})
            elif k < 0.75:
                m = {"role": "assistant", "content": rng.choice((None, content()))}
                if rng.random() < 0.6:
                    m[rng.choice(("reasoning", "reasoning_content"))] = text()
                if rng.random() < 0.6:
                    ids = [f"call_{rng.randrange(5)}" for _ in range(rng.randrange(1, 4))]
                    m["tool_calls"] = [
                        call(i, names(), json.dumps({text(): value() for _ in range(rng.randrange(4))},
                                                    ensure_ascii=rng.random() < 0.5))
                        for i in ids]
                messages.append(m)
            elif ids:
                order = ids if rng.random() < 0.2 else rng.sample(ids, len(ids))
                messages.extend({"role": "tool", "tool_call_id": i, "content": content()} for i in order)
        request = {"messages": messages}
        if rng.random() < 0.4:
            request["tools"] = [
                {"type": "function", "function": {"name": names(), "description": text(), "parameters": {text(): value()}}}
                for _ in range(rng.randrange(1, 4))]
        if rng.random() < 0.5:
            request["chat_template_kwargs"] = {
                k: rng.choice(v) for k, v in (("enable_thinking", (True, False)), ("preserve_thinking", (True, False)))
                if rng.random() < 0.5}
        if rng.random() < 0.2:
            request["add_generation_prompt"] = False
        yield request


def encoder_cases():
    """What only a direct caller of the encoder can pass."""
    u = {"role": "user", "content": "Hallo"}
    yield [u], None, {}
    yield [u], None, {"reasoning_effort": "off", "add_generation_prompt": True}
    yield [u], None, {"preserve_thinking": None}
    for arguments in (
        None, "", "  ", '{"a": 1}', ' {"a": "b"} ', "{", "[]", '[{"a": 1}, {"a": 2, "b": "c"}]', "[1]", '["it\'s"]',
        "42", "null", "1.5", '"x"', "true", {"a": {"b": [1.0, "x"]}}, [{"k": 1}, {"k": 2}], [[1.5, None]], 7, True, 2.5,
    ):
        yield [u, {"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": arguments}}]}], None, {}
        yield [u, {"role": "assistant", "tool_calls": [{"name": "g", "arguments": arguments}]}], None, {}
    for reasoning in (None, "x", ["a", "b"], [{"type": "text", "text": "t"}, {"text": "u"}, {"type": "text"}, {"type": "image", "n": 1.0}, 3], {"a": [1]}, 5):
        yield [u, {"role": "assistant", "content": "c", "reasoning_content": reasoning}], None, {}
        yield [u, {"role": "assistant", "content": "c", "reasoning": reasoning}], None, {}
    for content in (5, {"a": 1}, True, ["x", {"type": "text"}], [{"type": "image"}, {"type": "video_url"}, {"type": "audio"}],
                    [{"type": "tool_reference"}], [{}]):
        yield [{"role": "user", "content": content}], None, {}
        yield [{"role": "system", "content": content}, u], [WEATHER], {}
    yield [{"role": "robot", "content": "x"}], None, {}
    for tools in ([WEATHER, BARE["function"], {"function": {"name": "z"}, "strict": 1}], [], [3], [None], [[1, "a"]]):
        yield [u], tools, {}
    yield [u, {"role": "assistant", "tool_calls": [{"id": 1, "name": "p"}, {"id": 2, "name": "q"}]},
           {"role": "tool", "id": 2, "content": "2"}, {"role": "tool", "tool_call_id": "1", "content": "1"}], None, {}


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
        tool_parser="qwen4", reasoning_parser="qwen4",
    )
    specials = list(tok.special_tokens)[:33] * 4 + list(tok.special_tokens)
    rng = random.Random(SEED + 13)

    # The ids before the multi-modal processor expands the placeholders.
    prompts = []
    inner = renderer._apply_chat_template_async

    async def recorded(conversation, params):
        ids = await inner(conversation, params)
        prompts.append(ids)
        return ids

    renderer._apply_chat_template_async = recorded

    # The uuids of the media, in the order the renderer collects them.
    uuids = []
    render = renderer.render_messages_async

    async def rendered(messages, params):
        conversation, prompt = await render(messages, params)
        uuids.append(prompt.get("multi_modal_uuids"))
        return conversation, prompt

    renderer.render_messages_async = rendered

    def has_media(request):
        return any(
            isinstance(m.get("content"), list)
            and any(isinstance(p, dict) and ("image_url" in p) for p in m["content"])
            for m in request["messages"]
        )

    def plain(value):
        """`value` with Pydantic's lazy iterators as lists."""
        if isinstance(value, dict):
            return {k: plain(v) for k, v in value.items()}
        if value is None or isinstance(value, (str, int, float)):
            return value
        return [plain(v) for v in value]

    def text_of(value):
        """`value` as JSON; tiktoken replaces lone surrogates the same way."""
        if value is None:
            return None
        text = json.dumps(value, ensure_ascii=False)
        return text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")

    async def run(out, raw, tokenize_route):
        case = {"route": "tokenize" if tokenize_route else "chat"}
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
                case["ids"] = prompts[0]
                if uuids[0]:
                    case["uuids"] = uuids[0]
                if engine_input["prompt_token_ids"] != prompts[0]:
                    assert has_media(raw), "engine ids differ without media"
                    case["expanded"] = len(engine_input["prompt_token_ids"])
        except Exception as e:
            case["error"] = error(e)
        out.write(case)

    async def requests():
        out = Out(args.out / "render.jsonl")
        for raw in chosen_requests():
            await run(out, raw, False)
            if "reasoning_effort" not in raw:
                await run(out, raw, True)
        for raw in random_requests(rng, specials, args.random):
            await run(out, raw, False)
        out.close()

    asyncio.run(requests())

    module = sys.modules[type(tok).__mro__[1].__module__]
    encoder = module.Qwen4ChatEncoder(tok)
    out = Out(args.out / "encoder.jsonl")
    for messages, tools, kwargs in encoder_cases():
        case = {"messages": json.dumps(messages), "tools": None if tools is None else json.dumps(tools),
                "kwargs": json.dumps(kwargs)}
        try:
            segments = encoder.encode(messages, tools=tools, **kwargs)
            case["segments"] = [[s.text, s.allow_special] for s in segments]
        except Exception as e:
            case["error"] = error(e)
        out.write(case)
    out.close()

    out = Out(args.out / "prompt.jsonl")
    texts = ["", "Hallo Welt, wie geht es dir heute? <think> 1 2 3", "x" * 400, "x" * 1000 + " y"]
    for text in texts:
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


# ---------------------------------------------------------------- json


def part_json(args):
    rng = random.Random(SEED + 17)
    out = Out(args.out / "json.jsonl")
    texts = [
        "", " ", "null", "true", "false", "nul", "0", "-0", "-0.0", "0.0", "01", "-", "+1", "1.", ".5", "1e5", "1E+5",
        "1e-5", "1.0e", "1e400", "-1e400", "NaN", "Infinity", "-Infinity", "-NaN", "nan", "1e16", "1e15", "123456789.0",
        "0.0001", "0.00001", "5e-324", "1.7976931348623157e308", "9" * 60, "-" + "9" * 60, "1" * 4300, "1" * 4301,
        '""', '"a', '"\t"', '"\\t\\n\\r\\b\\f\\/\\\\\\""', '"\\x"', '"\\u00e9"', '"\\u12"', '"\\ud83d\\ude00"', '"\\ud800"',
        '"\\ude00\\ud83d"', '"\\ud83dx"', '"\\ud83d\\u0041"', '"\\u0000\\u001f\\u007f\\u2028"', '"\x7f\u2028\u0085"', '"\x1f"',
        "[]", "[1,2 , 3]", "[1,]", "[,1]", "[1 2]", "[", "{}", '{"a":1}', '{"a":1,"b":2,"a":3}', '{"a":1,}', "{a:1}", '{"a"}',
        '{"a" : [ {} , [] ] }', "{1:2}", '{"a":1} x', "\ufeff{}", "\u00a0{}", " \t\n\r[ ]\n", "[1]\x0b", "[" * 50 + "]" * 50, "'a'",
    ]
    for _ in range(4000):
        bits = struct.unpack("<d", struct.pack("<Q", rng.getrandbits(64)))[0]
        texts.append(repr(bits).replace("nan", "NaN").replace("inf", "Infinity"))
        texts.append(f"{rng.uniform(-1, 1) * 10.0 ** rng.randrange(-20, 25):.{rng.randrange(20)}{rng.choice('efg')}}")
    for text in texts:
        case = {"text": text}
        try:
            case["dumps"] = json.dumps(json.loads(text), ensure_ascii=False).encode("utf-16", "surrogatepass").decode("utf-16", "replace")
        except ValueError as e:
            case["error"] = type(e).__name__
        out.write(case)
    out.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=("tokens", "encode", "chat", "json"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--max-model-len", type=int, default=262144)
    ap.add_argument("--random", type=int, default=600, help="random chat requests")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    {"tokens": part_tokens, "encode": part_encode, "chat": part_chat, "json": part_json}[args.part](args)


if __name__ == "__main__":
    main()
