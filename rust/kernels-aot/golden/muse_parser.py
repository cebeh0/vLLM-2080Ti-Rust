# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Goldens of Muse Glimmer 1.5's reasoning and tool-call parser (Phase 8,
building block 2): the parts full, stream, lag and request of chat_parser.py
with `--reasoning-parser muse_glimmer`, `--tool-call-parser muse_glimmer` and
answers in Muse's format, well-formed, damaged and noise.

Test-time only; the Rust runtime does not use Python.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chat_parser as base  # noqa: E402
import text  # noqa: E402
from chat_parser import CONFIGS, KEYS, NAMES, STRINGS  # noqa: E402
from muse_text import byte_tokens, load_tokenizer, names_of  # noqa: E402

START, MESSAGE, EOM, EOT = ("<|start|>",), ("<|message|>",), ("<|eom|>",), ("<|eot|>",)
TOOL_ID = re.compile("chatcmpl-tool-[0-9a-f]{16}")


class Out(text.Out):
    """Numbers the random ids of tool calls, per case."""

    def write(self, obj):
        numbers = {}
        line = TOOL_ID.sub(lambda m: f"call-{numbers.setdefault(m[0], len(numbers))}", text.dump(obj))
        self.file.write(line + "\n")
        self.n += 1


def request_of(rng, tools):
    raw = {"messages": [{"role": "user", "content": "x"}], "model": "m"}
    if tools:
        raw["tools"] = tools
        named = {"type": "function", "function": {"name": rng.choice(tools)["function"]["name"]}}
        raw["tool_choice"] = rng.choice(("auto",) * 7 + ("none", None, "required", "required", named, named))
    elif rng.random() < 0.3:
        raw["tool_choice"] = rng.choice(("none", None))
    if rng.random() < 0.15:
        raw["include_reasoning"] = False
    if rng.random() < 0.15:
        raw["parallel_tool_calls"] = rng.choice((False, False, None))
    return raw


# What `json.loads` takes, and what it does not. Without half a surrogate
# pair: the reference cannot write its answer then, and the request fails.
VALUES = [
    "\"\\ud83d\\ude00\"", "[" * 900 + "]" * 900,
    "9" * 4300, "9" * 4301, "[" + "1" * 4301 + "]", "{\"b\": 1, \"a\": [1.50, -0.0, 1E5]}", "\"</atem:parameter>\"",
    "<atem:parameter name=\"innen\">1", "zwei\nZeilen\n", "\n{\"x\": 1}\n", "a > b", "\"é中😀\"", "[NaN, Infinity]", "[1,]",
]
TAILS = [
    "<", "<|", "<|e", "<|eo", "<|eom", "<|eom|", "<|eot|", "<|start", "<|start|", "<|message|", "<|m", " t", " to", " to=", " to=f",
    " to=self", "\nto=user", "\tto=größe", " to=a b", "to=self", "to=", "t", " to=f\n", " t\n", "\n", "\n\n", " \n", " to=f ", "\xa0to=x",
    "\x1cto=y", "\u200bto=z", " to=a<", " to=self<|mess",
]
SPELLED = [
    "<|eom|>", "<|eot|>", "<|start|>", "<|message|>", "<|start|>assistant", "to=self<|message|>", "to=user<|message|>",
    " to=f<|message|>", "<atem:function_calls>", "</atem:function_calls>", "<atem:invoke", "<atem:invoke name=\"f\">",
    "</atem:invoke>", "<atem:parameter name=\"a\">", "</atem:parameter>",
    "<atem:invoke name=\"f\"><atem:parameter name=\"a\">1</atem:parameter></atem:invoke>",
]


class Speech:
    """Token sequences a Muse model could give, and ones it should not.

    An answer is a list of pieces: a text, the name of a special token in a
    tuple, or bytes, which become one token each.
    """

    def __init__(self, tok, rng):
        self.tok, self.rng = tok, rng
        self.names = names_of(tok)
        self.special = {t.content: i for i, t in tok.added_tokens_decoder.items()}
        self.single = byte_tokens(tok)

    def prose(self, most=3):
        rng = self.rng
        parts = []
        for _ in range(rng.randrange(0, most + 1)):
            k = rng.random()
            if k < 0.55:
                parts.append(rng.choice(("Ich denke nach. ", "Also ", "3 < 4 und 5 > 2 ", "\n", "\n\n", " ", "Fertig.",
                                         "Größe 中文 😀 ", "a<b", "von A to B", " to go", "x>", "name=\"x\"")))
            elif k < 0.75:
                parts.append(text.random_text(rng, self.names)[: rng.choice((4, 12, 40))])
            elif k < 0.88:
                parts.append(rng.choice(TAILS))
            elif k < 0.94:
                parts.append(rng.choice(SPELLED))
            else:
                parts.append(rng.choice(STRINGS))
        return "".join(parts)

    def value(self):
        rng = self.rng
        k = rng.random()
        if k < 0.6:
            return rng.choice(STRINGS)
        if k < 0.85:
            return rng.choice(VALUES)
        return self.prose()

    def attribute(self, name):
        """`name="..."` behind a tag's name, mostly as the template asks for it."""
        rng = self.rng
        if rng.random() < 0.88:
            return f" name=\"{name}\""
        return rng.choice((
            f"  name=\"{name}\" ", f"\nname=\"{name}\"", f" id=\"1\" name=\"{name}\" type=\"x\"", f" xname=\"{name}\"", f"name=\"{name}\"",
            f"é name=\"{name}\"", f"_x name=\"{name}\"", f"-name=\"{name}\"", f" name=\"\" name=\"{name}\"", f" name='{name}'",
            f" name=\"{name}", f" ename=\"x\" name=\"{name}\"", f" name = \"{name}\"", f"\u200dname=\"{name}\"", f" \u0345name=\"{name}\"",
            f"> name=\"{name}\"", f" name=\"{name}>\"", " ", "", f"/name=\"{name}\"", f" nname=\"x\"name=\"{name}\"",
        ))

    def called(self, request):
        """The name of a tool as the model writes it."""
        rng = self.rng
        # A recipient has ASCII letters only.
        others = NAMES if rng.random() < 0.15 else NAMES[:4]
        name = rng.choice([t.function.name for t in request.tools or []] * 3 + others)
        k = rng.random()
        if k < 0.25:
            return f"{name}.{name}"
        return f"{name}.x" if k < 0.3 else name

    def call(self, request):
        rng = self.rng
        parts = ["<atem:invoke", self.attribute(self.called(request)), ">", "\n"]
        for _ in range(rng.choice((0, 1, 1, 2, 2, 3, 5))):
            parts += ["<atem:parameter", self.attribute(rng.choice(KEYS)), ">", self.value(), "</atem:parameter>", "\n"]
        return self.damaged([*parts, "</atem:invoke>", "\n"])

    def calls(self, request):
        pieces = ["<atem:function_calls>", "\n"]
        for _ in range(self.rng.choice((1, 1, 1, 2, 2, 3))):
            pieces += self.call(request)
        return [*pieces, "</atem:function_calls>"]

    def damaged(self, pieces):
        rng = self.rng
        for _ in range(rng.choice((0,) * 12 + (1, 1, 2, 3))):
            if not pieces:
                break
            at = rng.randrange(len(pieces))
            k = rng.random()
            if k < 0.45:
                del pieces[at]
            elif k < 0.6:
                pieces.insert(at, pieces[rng.randrange(len(pieces))])
            elif k < 0.75:
                pieces.insert(at, rng.choice((START, MESSAGE, EOM, EOT, (rng.choice(self.names),))))
            elif k < 0.9:
                pieces.insert(at, self.prose())
            else:
                pieces = pieces[:at]
        return pieces

    def header(self, recipient, first):
        rng = self.rng
        to = "" if recipient is None else f"to={recipient}"
        if rng.random() < 0.05:
            to = rng.choice(("to=", f"to={recipient} ", f"to=to={recipient}", f"xto={recipient}", f"to ={recipient}", f"-to={recipient}"))
        if first:
            return [rng.choice((" ",) * 12 + ("", "\n", "  ", " assistant ")) + to, MESSAGE]
        return [START, rng.choice(("assistant ",) * 20 + ("assistant", "\nassistant\t", " assistant  ", "assistant\n", "", "user ")) + to,
                MESSAGE]

    def answer(self, request):
        rng = self.rng
        messages = []
        for _ in range(rng.choice((0, 1, 1, 1, 1, 2, 3))):
            messages.append(("self", [self.prose(5)]))
        if rng.random() < 0.65:
            for _ in range(rng.choice((1, 1, 1, 2, 3))):
                messages.append((self.called(request), self.calls(request)))
                if rng.random() < 0.15:
                    messages.append((rng.choice(("self", "commentary", "user", None)), [self.prose()]))
        if rng.random() < 0.5:
            messages.append((rng.choice(("user",) * 8 + (None, "commentary", "developer", "größe", "a b")), [self.prose(5)]))
        if rng.random() < 0.08:  # markup where it is no call
            messages.insert(rng.randrange(len(messages) + 1), (rng.choice(("self", "user", None, "commentary")), self.calls(request)))
        pieces = []
        for i, (recipient, body) in enumerate(messages):
            pieces += self.header(recipient, i == 0)
            pieces += body
            pieces += rng.choice(([EOM],) * 16 + ([], [EOT], ["\n", EOM], [EOM, "\n"], [EOM, EOM]))
        if pieces and pieces[-1] == EOM and rng.random() < 0.8:
            pieces.pop()
        if rng.random() < 0.06:  # no messages
            pieces = [self.prose(5)] + (self.calls(request) if rng.random() < 0.5 else [])
        return self.damaged(pieces)

    def encode(self, pieces):
        """Token ids of the pieces; texts side by side share their tokens, or not."""
        rng = self.rng
        joined = []
        apart = rng.random() < 0.3
        for piece in pieces:
            if isinstance(piece, str) and joined and isinstance(joined[-1], str) and not (apart and rng.random() < 0.5):
                joined[-1] += piece
            else:
                joined.append(piece)
        ids = []
        for piece in joined:
            if isinstance(piece, tuple):
                ids.append(self.special[piece[0]])
            elif isinstance(piece, bytes) or rng.random() < 0.06:
                ids += [self.single[b] for b in (piece if isinstance(piece, bytes) else piece.encode())]
            else:
                ids += self.tok.encode(piece, add_special_tokens=False, split_special_tokens=rng.random() < 0.9)
        return ids

    def chaos(self):
        rng = self.rng
        pool = [START, MESSAGE, MESSAGE, EOM, EOT, "assistant", " to=self", " to=user", " to=f", "to=", "f", " ", "\n", "x", "中",
                "<atem:function_calls>", "<atem:invoke", " name=\"f\"", ">", "</atem:invoke>", "<atem:parameter", " name=\"a\"",
                "1", "</atem:parameter>", "\"", b"\xf0\x9f", b"\xe4", b"\xff", "\ufffd", (rng.choice(self.names),), "commentary", "<"]
        return [rng.choice(pool) for _ in range(rng.randrange(1, 30))]

    def output(self, request):
        rng = self.rng
        ids = self.encode(self.chaos() if rng.random() < 0.15 else self.answer(request))
        if ids and rng.random() < 0.08:
            ids = ids[: rng.randrange(1, len(ids) + 1)]
        return ids

    def prompt(self, request):
        """What the template makes, or a turn that has begun already."""
        rng = self.rng
        pieces = [("<|begin_of_text|>",)]
        for _ in range(rng.randrange(0, 3)):
            pieces += [START, "user", MESSAGE, self.prose(), EOT]
            if rng.random() < 0.4:
                pieces += [START, "assistant to=f", MESSAGE, *self.calls(request), EOM, START, "tool to=f", MESSAGE, "1", EOM]
        k = rng.random()
        if k < 0.03:
            return self.encode(pieces)
        pieces += [START, "assistant"]
        if k < 0.12:
            pieces += self.answer(request)
        elif k < 0.15:  # longer than what the port looks at first
            pieces += [" to=self", MESSAGE, "wort " * rng.choice((40, 70, 1200)), *rng.choice(([], [EOM, *self.answer(request)]))]
        elif k < 0.18:
            pieces += [" to=f", MESSAGE, "<atem:function_calls>"]
        return self.encode(pieces)


def make_case(rng, speech, tok, classes, restart, tools=None, config=None):
    """A request, its parser class and an output."""
    config = config or rng.choice(("both",) * 5 + ("reasoning",) * 2 + ("tools",) * 2 + ("none",))
    request = base.validated(request_of(rng, tools if tools is not None else base.tools_of(rng)))
    prompt = speech.prompt(request)
    cls = classes[config]
    parser = None
    adjusted = False
    if cls is not None:
        parser = cls(tok, request.tools, chat_template_kwargs={})
        # `OnlineRenderer.preprocess_chat`; no request gets a grammar.
        if CONFIGS[config][0] or request.tool_choice != "none":
            for part in (parser.reasoning_parser, parser.tool_parser):
                if part is not None:
                    part.adjust_request(request)
            adjusted = True
            assert request.skip_special_tokens is False and request.structured_outputs is None
    case = {"config": config, "thinking": False, "prompt": prompt, **base.request_fields(request)}
    return case, request, cls, parser, speech.output(request), adjusted


if __name__ == "__main__":
    base.EOS, base.PARSER = 200008, "muse_glimmer"
    base.Out, base.Speech, base.make_case = Out, Speech, make_case
    base.count_ids = lambda: None
    base.load_tokenizer = load_tokenizer
    base.main()
