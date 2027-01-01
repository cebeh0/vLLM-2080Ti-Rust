# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Goldens of the reasoning and tool-call parser (Phase 5, building block 9).

Runs the parser class the chat route composes for `--reasoning-parser qwen4`
and `--tool-call-parser qwen4 --enable-auto-tool-choice`, alone and together,
on token sequences made up here: well-formed answers of the Qwen4 protocol,
damaged ones and noise. The parts run on their own, so `chat_parser.sh` starts
them side by side:

  full      OUT/full.jsonl       a whole output -> message, finish reason and
                                 reasoning tokens, as the route assembles them
  stream    OUT/stream.jsonl     the chunks the reference's detokenizer makes of
                                 the tokens -> the deltas of the stream
  lag       OUT/lag.jsonl        the same with text that arrives any number of
                                 characters behind its tokens
  args      OUT/args.jsonl       tool arguments against parameter schemas
  request   OUT/request-1.jsonl  requests -> the refusal, or what the parser
            OUT/request-0.jsonl  changes in them; with and without
                                 VLLM_ENFORCE_STRICT_TOOL_CALLING

Tool call ids are random in the reference; here they count up per case.

Test-time only; the Rust runtime does not use Python.
"""
import argparse
import asyncio
import json
import os
import random
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from output import Processor, spec_of, steps_of  # noqa: E402
from text import SEED, Out, load_renderer, load_tokenizer, random_text  # noqa: E402

EOS = 248046
PARSER = "qwen4"
CONFIGS = {
    # reasoning parser, tool parser
    "both": (True, True),
    "reasoning": (True, False),
    "tools": (False, True),
    "none": (False, False),
}


def parser_class(config, tok):
    from vllm.parser.parser_manager import ParserManager

    reasoning, tools = CONFIGS[config]
    return ParserManager.get_parser(
        tool_parser_name=PARSER if tools else None,
        reasoning_parser_name=PARSER if reasoning else "",
        enable_auto_tools=tools, tokenizer=tok,
    )


def count_ids():
    """Replaces the random tool call ids; returns the function that restarts the count."""
    from vllm.parser.engine import parser_engine

    state = [0]

    def make(id_type="random", func_name=None, idx=None):
        assert id_type == "random"
        state[0] += 1
        return f"call-{state[0]}"

    def restart():
        state[0] = 0

    parser_engine.make_tool_call_id = make
    return restart


# ----------------------------------------------------------------- tools

STRINGS = [
    "", "x", "Berlin", "New York", "ein Text\nmit zwei Zeilen", "\n", "\n\n", "\nfoo\n", "\n\nfoo\n\n",
    " x ", "a\"b\\c", "\t", "\x00\x1f", "é中😀", "null", "NULL", " null", "None", "true", "True", " TRUE ",
    "false", "1", "0", "-1", "+5", " 42 ", "007", "1_000", "1__0", "_1", "1_", "٣٤", "１２", "𝟗𝟘", "-٣",
    "9" * 30, "1.0", "1.5", "-0.0", "-0", "1e5", "1E+3", "1e-7", ".5", "5.", "1_0.5_1", "1._5", "1e1_0", "1e400",
    "-1e400", "inf", "-Infinity", "nan", "0x10", "1,5", "1e22", "123456789012345678901234567890.0", "٣.٥",
    "{}", "[]", "[1, 2.0, \"3\"]", "{\"a\": 1, \"a\": 2}", "{\"b\": {\"c\": [null, true]}}", "[1e999]", "{\"a\": NaN}",
    "{a: 1}", "[1,", "\"quoted\"", "\"\\u00e9\\n\"", " {\"x\":1} ", "[[[[]]]]", "<", ">", "a < b > c", "</", "</para",
    "< / parameter", "</parameter", "</parameters>", "<parameter", "<b>fett</b>", "<parameter>", "x</function", "if a<b:\n  c",
    "\xa01\xa0", "\x1c2\x1d", "\x1c\u0663", "\x1ctrue\x1f", "\U00010d43", "\u0663_\uff11", "\u200a-7.50\x0b", "+.5", "1.e3", "3_.5", "\x7f1", "\u20093", "\u200b4", "&lt;x&gt;", "Kelvin K", "ſ", "tRuE", "FALSE", "0.1", "100000000000000000000",
]
SCHEMAS = [
    {"type": "string"}, {"type": "string"}, {"type": "string"}, {"type": "integer"}, {"type": "number"},
    {"type": "boolean"}, {"type": "object"}, {"type": "array"}, {"type": "null"}, {}, {"description": "frei"},
    {"type": ["string", "null"]}, {"type": ["integer", "null"]}, {"type": ["number", "boolean"]},
    {"type": ["object", "array"]}, {"type": ["integer", 5, None]}, {"type": []}, {"type": 7}, {"type": "any"},
    {"type": " INT "}, {"type": "str"}, {"type": "Float64"}, {"type": "bool"}, {"type": "dict"}, {"type": "list"},
    {"type": "varchar"}, {"type": "file"},
    {"enum": ["a", "b"]}, {"enum": ["a", None]}, {"enum": [1, 2]}, {"enum": [True, 1.5]}, {"enum": [[1], {"a": 1}]},
    {"enum": []}, {"enum": "a"}, {"type": "string", "enum": ["1", "2"]},
    {"anyOf": [{"type": "string"}, {"type": "null"}]}, {"oneOf": [{"type": "integer"}, {"type": "boolean"}]},
    {"allOf": [{"type": "number"}]}, {"anyOf": [{}, {"type": "integer"}]}, {"anyOf": {"type": "integer"}},
    {"anyOf": [{"anyOf": [{"type": "array"}]}, 3]}, {"$ref": "#/$defs/X"},
    {"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "object", "properties": {"c": {"type": "integer"}}}}},
    {"type": "array", "items": {"type": "string"}}, "string", None, True, ["string"],
]
KEYS = ["city", "n", "a", "b", "x y", "key ", " lead", "größe", "a\"b", "a\\b", "name", "zeile\nzwei", ""]
NAMES = ["get_weather", "f", "suche", "a.b-c", "größe", "f f"]


def tool(rng, name, schemas=SCHEMAS):
    keys = rng.sample(KEYS, rng.randrange(1, 6))
    function = {"name": name, "parameters": {"type": "object", "properties": {k: rng.choice(schemas) for k in keys}}}
    k = rng.random()
    if k < 0.03:
        function["parameters"] = None
    elif k < 0.06:
        function["parameters"] = {}
    elif k < 0.08:
        function["parameters"]["properties"] = None
    elif k < 0.10:
        function["parameters"]["properties"] = rng.choice((["a"], "abc", 5, [], 0))
    elif k < 0.12:
        del function["parameters"]
    return {"type": "function", "function": function}


def tools_of(rng):
    if rng.random() < 0.12:
        return None
    return [tool(rng, rng.choice(NAMES[:4])) for _ in range(rng.choice((1, 1, 2, 3)))]


def request_of(rng, tools, **fields):
    raw = {"messages": [{"role": "user", "content": "x"}], "model": "m"}
    if tools:
        raw["tools"] = tools
        raw["tool_choice"] = rng.choice(("auto",) * 8 + ("none", "none", None))
    elif rng.random() < 0.3:
        raw["tool_choice"] = rng.choice(("none", None))
    if rng.random() < 0.15:
        raw["include_reasoning"] = False
    if rng.random() < 0.15:
        raw["parallel_tool_calls"] = rng.choice((False, False, None))
    return {**raw, **fields}


def validated(raw):
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest

    return ChatCompletionRequest.model_validate(json.loads(json.dumps(raw)))


def request_fields(request):
    choice = request.tool_choice
    return {
        "tools": None if request.tools is None else json.dumps([t.model_dump() for t in request.tools]),
        "tool_choice": choice if choice is None or isinstance(choice, str) else {"name": choice.function.name},
        "parallel_tool_calls": request.parallel_tool_calls,
        "include_reasoning": request.include_reasoning,
    }


# --------------------------------------------------------------- outputs


class Speech:
    """Token sequences a Qwen4 model could give, and ones it should not.

    An answer is a list of pieces: a text, or the name of a special token in a
    tuple, which becomes that token's id.
    """

    THINK, NOTHINK, CALL, NOCALL = ("<think>",), ("</think>",), ("<tool_call>",), ("</tool_call>",)

    def __init__(self, tok, rng):
        self.tok, self.rng = tok, rng
        self.names = list(tok.special_tokens)
        self.markers = ["<think>", "</think>", "<tool_call>", "</tool_call>"]
        self.others = [tok.convert_ids_to_tokens(i) for i in tok.all_special_ids if i != EOS]
        self.others = [n for n in self.others if n not in self.markers]
        self.not_dropped = ["<|fim_pad|>", "<|repo_name|>", "<|reserved_token_248100|>", "<tts_pad>"]

    def prose(self, most=3):
        rng = self.rng
        parts = []
        for _ in range(rng.randrange(0, most + 1)):
            k = rng.random()
            if k < 0.5:
                parts.append(rng.choice(("Ich denke nach. ", "Also ", "3 < 4 und 5 > 2 ", "\n", "\n\n", " ", "Fertig.",
                                         "Größe 中文 😀 ", "a<b", ">", "x>", "<", "<t", "<tool", "<func")))
            elif k < 0.75:
                parts.append(random_text(rng, self.names)[: rng.choice((4, 12, 40))])
            elif k < 0.9:  # markup spelled as text
                parts.append(rng.choice(("<tool_call>", "</tool_call>", "<think>", "</think>", "<function=", "</function>",
                                         "<parameter=", "</parameter>", "<|im_end|>", "<function=f>", "<tool_call>\n<function=")))
            else:
                parts.append(rng.choice(STRINGS))
        return "".join(parts)

    def value(self):
        rng = self.rng
        k = rng.random()
        if k < 0.75:
            return rng.choice(STRINGS)
        if k < 0.9:
            return "".join(rng.choice(STRINGS) + rng.choice(("", " ", "\n")) for _ in range(rng.randrange(1, 6)))
        return random_text(rng, self.names)

    def call(self, request):
        """The pieces of one tool call, mostly as the chat template asks for it."""
        rng = self.rng
        tools = request.tools or []
        name = rng.choice([t.function.name for t in tools] * 3 + NAMES)
        keys = []
        for t in tools:
            properties = (t.function.parameters or {}).get("properties")
            if t.function.name == name and isinstance(properties, dict):
                keys = list(properties)
        ws = lambda: "" if rng.random() < 0.96 else rng.choice((" ", "\n", "\x1c", "\x85", "\u2003"))
        parts = ["\n<function=", name, ">", "\n"]
        for _ in range(rng.choice((0, 1, 1, 2, 2, 3, 5))):
            key = rng.choice(keys * 4 + KEYS)
            wrap = "\n" if rng.random() < 0.8 else ""
            parts += [f"<{ws()}parameter{ws()}={ws()}{key}", ">", wrap, self.value(), wrap,
                      f"<{ws()}/{ws()}parameter{ws()}>", "\n"]
        if rng.random() < 0.06:  # a JSON body, which no Qwen4 template asks for
            parts = ["\n<function=", rng.choice(("", " ", name)), ">", self.json_body(name)]
        parts += ["</function>", "\n"]
        pieces = [self.CALL, *parts, self.NOCALL]
        for _ in range(rng.choice((0,) * 12 + (1, 1, 2, 3))):
            at = rng.randrange(len(pieces))
            k = rng.random()
            if k < 0.45:
                del pieces[at]
            elif k < 0.6:
                pieces.insert(at, pieces[rng.randrange(len(pieces))])
            elif k < 0.75:
                pieces.insert(at, (rng.choice(self.markers + self.others[:4]),))
            elif k < 0.9:
                pieces.insert(at, self.prose())
            else:
                pieces = pieces[:at]
            if not pieces:
                break
        return pieces

    def json_body(self, name):
        rng = self.rng
        body = {"name": rng.choice((name, "", " ", 5, None, "a\"b")), rng.choice(("arguments", "parameters", "input")): rng.choice(
            ({"city": "7", "n": 7, "a": {"c": "5"}, "b": [1, "2", None, 2.0]}, "{\"n\":\"7\"}", "text", None, [1], {}))}
        if rng.random() < 0.3:
            body = {"x": {"name": ""}, **body}
        text = json.dumps(body, ensure_ascii=rng.random() < 0.5)
        k = rng.random()
        if k < 0.3:
            text = text.replace('"name"', '"n\\u0061me"')
        elif k < 0.4:
            text = text.replace(": ", rng.choice((" : ", ":", ":\n")))
        elif k < 0.5:
            text = text[: rng.randrange(len(text))]
        elif k < 0.55:
            text = "[" + text + "]"
        elif k < 0.6:
            text = text.replace("null", "9" * 4301)
        return rng.choice(("", "\n")) + text

    def answer(self, request, open_reasoning):
        rng = self.rng
        pieces = []
        if open_reasoning or rng.random() < 0.2:
            if rng.random() < 0.1:
                pieces.append(self.THINK)
            pieces.append(self.prose(5))
            if rng.random() < 0.85:
                pieces += [self.NOTHINK, rng.choice(("", "\n\n", "\n\n"))]
        if rng.random() < 0.08:
            pieces.append(rng.choice((self.NOTHINK, self.THINK, self.NOCALL, (rng.choice(self.others),),
                                      (rng.choice(self.not_dropped),))))
        pieces.append(self.prose() if rng.random() < 0.7 else "")
        if rng.random() < 0.75:
            for _ in range(rng.choice((1, 1, 1, 2, 2, 3))):
                pieces += self.call(request)
                pieces.append(rng.choice(("", "", "\n", "\n", " ", self.prose())))
        return pieces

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
                ids.append(self.tok.special_tokens[piece[0]])
            elif rng.random() < 0.06:  # one token per byte
                ids += [self.tok.model.encode_single_token(bytes([b])) for b in piece.encode()]
            else:
                ids += self.tok.tokenize_segment(piece, allow_special=rng.random() < 0.03)
        return ids

    def chaos(self):
        rng = self.rng
        pool = [(m,) for m in self.markers] * 2 + [("<|im_start|>",), "<function=", "f", ">", "</function>", "<parameter=", "a", "</parameter>", "\n",
                " ", "<", "</", "x", "1", "\"name\": \"g\"", "\"name\": \"\"", "<function", "=f>", "parameter", "/parameter>",
                (rng.choice(self.others),), (rng.choice(self.not_dropped),), "\x1c", "中"]
        return [rng.choice(pool) for _ in range(rng.randrange(1, 24))]

    def output(self, request, open_reasoning):
        rng = self.rng
        pieces = self.chaos() if rng.random() < 0.15 else self.answer(request, open_reasoning)
        ids = self.encode(pieces)
        if ids and rng.random() < 0.08:
            ids = ids[: rng.randrange(1, len(ids) + 1)]
        return ids

    def prompt(self, thinking):
        rng = self.rng
        ids = lambda name: self.tok.special_tokens[name]
        history = []
        for _ in range(rng.randrange(0, 3)):
            history += [ids("<|im_start|>"), 9, 8, rng.choice((ids("<think>"), 7)), 5, rng.choice((ids("</think>"), 7)),
                        rng.choice((ids("<tool_call>"), 7)), 6, ids("<|im_end|>"), 198]
        k = rng.random()
        tail = [ids("<think>"), 198] if thinking else [ids("<think>"), 271, ids("</think>"), 271]
        if k < 0.1:
            tail = rng.choice(([], [ids("</think>"), 5], [ids("<tool_call>"), 5, 6], [ids("<think>"), 5, ids("</think>"), 9],
                               [ids("</tool_call>"), 5], [ids("</think>"), ids("<think>"), 5]))
        return history + [ids("<|im_start|>"), 9, 8] + tail


THINKING = [
    ({}, True), ({"enable_thinking": True}, True), ({"enable_thinking": False}, False), ({"thinking": False}, False),
]


def make_case(rng, speech, tok, classes, restart, tools=None, config=None):
    """A request, its parser class and an output."""
    config = config or rng.choice(("both",) * 5 + ("reasoning",) * 2 + ("tools",) * 2 + ("none",))
    request = validated(request_of(rng, tools if tools is not None else tools_of(rng)))
    kwargs, thinking = rng.choice(THINKING[:2] * 3 + THINKING)
    prompt = speech.prompt(thinking)
    cls = classes[config]
    parser = None
    adjusted = False
    if cls is not None:
        restart()
        parser = cls(tok, request.tools, chat_template_kwargs=kwargs)
        # `OnlineRenderer.preprocess_chat`; no grammar in these requests.
        if CONFIGS[config][0] or request.tool_choice != "none":
            for part in (parser.reasoning_parser, parser.tool_parser):
                if part is not None:
                    part.adjust_request(request)
            adjusted = True
            assert request.skip_special_tokens is False and request.spaces_between_special_tokens is False
    open_reasoning = thinking and not (CONFIGS[config][0] and parser.is_reasoning_end(prompt))
    ids = speech.output(request, open_reasoning)
    case = {"config": config, "thinking": thinking, "prompt": prompt, **request_fields(request)}
    return case, request, cls, parser, ids, adjusted


# ------------------------------------------------------------------ full


def full_result(case, request, cls, parser, tok, text, ids, engine_reason):
    """`chat_completion_full_generator` for one choice."""
    from vllm.entrypoints.openai.chat_completion.message_assembly import assemble_chat_message_fields
    from vllm.entrypoints.openai.chat_completion.protocol import ChatMessage
    from vllm.entrypoints.serve.utils.tool_calls_utils import resolve_finish_reason

    auto = CONFIGS[case["config"]][1]
    try:
        reasoning_tokens = 0
        if parser is not None:
            parser.set_prompt_token_ids(case["prompt"])
            reasoning, content, tool_calls = parser.parse(
                text, request, enable_auto_tools=auto, model_output_token_ids=ids)
            reasoning_tokens = parser.count_reasoning_tokens(ids)
        else:
            reasoning, content, tool_calls = None, text, []
        fields = assemble_chat_message_fields(
            request, reasoning, content, tool_calls, enable_auto_tools=auto, parser_cls=cls)
        message = ChatMessage(role="assistant", reasoning=fields.reasoning, content=fields.content,
                              tool_calls=fields.tool_calls)
        return {"message": message.model_dump_json(), "reasoning_tokens": reasoning_tokens,
                "finish": resolve_finish_reason(engine_reason, request, bool(message.tool_calls))}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"[:200]}


def final_text(tok, ids, adjusted):
    ended = bool(ids) and ids[-1] == EOS
    return tok.decode(ids[:-1] if ended else ids, skip_special_tokens=not adjusted)


def part_full(args):
    tok = load_tokenizer(args.model)
    rng = random.Random(SEED + 91)
    restart = count_ids()
    speech = Speech(tok, rng)
    classes = {config: parser_class(config, tok) for config in CONFIGS}
    out = Out(args.out / "full.jsonl")
    seen = {}
    for _ in range(12000):
        case, request, cls, parser, ids, adjusted = make_case(rng, speech, tok, classes, restart)
        reason = "stop"
        if rng.random() < 0.8:
            ids = ids + [EOS]
        else:
            reason = rng.choice(("length", "stop", "abort"))
        text = final_text(tok, ids, adjusted)
        result = full_result(case, request, cls, parser, tok, text, ids, reason)
        kind = result.get("error", "").split(":")[0] or result["finish"]
        seen[kind] = seen.get(kind, 0) + 1
        out.write({**case, "text": text, "ids": ids, "reason": reason, **result})
    print("finish", seen)
    out.close()


# ---------------------------------------------------------------- stream


def stream_result(case, request, cls, parser, chunks):
    """The parser's part of `chat_completion_stream_generator` for one choice."""
    from vllm.entrypoints.openai.chat_completion.stream_processor import ChatStreamProcessor

    processor = ChatStreamProcessor(
        request, parser, enable_auto_tools=CONFIGS[case["config"]][1], parser_cls=cls)
    generated, steps = [], []
    for text, ids, reason in chunks:
        try:
            delta, finish = processor.step(text, list(ids), reason, case["prompt"])
        except Exception as e:
            steps.append({"error": f"{type(e).__name__}: {e}"[:200]})
            break
        generated += ids
        try:
            count = 0 if parser is None else parser.count_reasoning_tokens(tuple(generated))
        except Exception as e:
            count = f"{type(e).__name__}: {e}"[:200]
        steps.append([None if delta is None else delta.model_dump_json(exclude_unset=True), finish, count])
    return {"chunks": [list(c) for c in chunks], "steps": steps, "hide_metadata": processor.hide_metadata}


def summary(seen, result):
    for step in result["steps"]:
        kinds = ["error"] if isinstance(step, dict) else [
            k for k in ("reasoning", "content", "tool_calls") if step[0] is not None and f'"{k}"' in step[0]]
        for kind in kinds:
            seen[kind] = seen.get(kind, 0) + 1


def part_stream(args):
    tok = load_tokenizer(args.model)
    rng = random.Random(SEED + 92)
    restart = count_ids()
    speech = Speech(tok, rng)
    classes = {config: parser_class(config, tok) for config in CONFIGS}
    out = Out(args.out / "stream.jsonl")
    seen = {}
    for _ in range(7000):
        case, request, cls, parser, ids, adjusted = make_case(rng, speech, tok, classes, restart)
        stops = []
        if rng.random() < 0.4:  # they hold text back, and mostly never come
            stops = [rng.choice(("niemals im Text", "\n\n\n\n", "</fun", "Observation:", "<|im_start|>", "zz"))]
        spec = spec_of("r", case["prompt"], skip=not adjusted, spaces=not adjusted, stop=stops)
        proc = Processor(tok)
        proc.add(spec)
        if rng.random() < 0.8:
            finish, ids = "stop", ids + [EOS]
        else:
            finish = "length"
        steps = steps_of(rng, ids, rng.choice((1, 1, 1, 2, 4, 12))) or [[]]
        slow = rng.random() < 0.15
        chunks = []
        for i, tokens in enumerate(steps):
            last = i + 1 == len(steps)
            proc.step([{"spec": spec, "id": "r", "tokens": tokens, "finish": finish if last else None, "stop": None}])
            if slow and not last and rng.random() < 0.6:
                continue
            proc.read("r")
            read = proc.events[-1]["out"]
            if read is not None:
                (choice,) = read["outputs"]
                chunks.append((choice["text"], choice["tokens"], choice["finish"]))
                if choice["finish"] is not None:
                    break
        assert chunks[-1][2] is not None
        result = stream_result(case, request, cls, parser, chunks)
        summary(seen, result)
        out.write({**case, **result})
    print("finish", seen)
    out.close()


def lagging(rng, tok, ids, adjusted):
    """Chunks whose text is any number of characters behind the tokens."""
    full = final_text(tok, ids, adjusted)
    # Long outputs in few chunks: every chunk decodes all tokens so far.
    steps = steps_of(rng, ids, rng.choice((1, 1, 2, 5)) if len(ids) < 2000 else 900)
    most = rng.choice((1, 3, 10, 25, 60))
    done, sent, chunks = [], 0, []
    for i, tokens in enumerate(steps):
        done += tokens
        text = final_text(tok, done, adjusted)
        if i + 1 == len(steps):
            until = len(full)
        else:
            while text.endswith("\ufffd"):  # a character that is not complete
                text = text[:-1]
            until = max(sent, min(len(full), len(text)) - rng.randrange(most + 1))
        chunks.append((full[sent:until], tokens, "stop" if i + 1 == len(steps) else None))
        sent = until
    return chunks


def part_lag(args):
    tok = load_tokenizer(args.model)
    rng = random.Random(SEED + 93)
    restart = count_ids()
    speech = Speech(tok, rng)
    classes = {config: parser_class(config, tok) for config in CONFIGS}
    out = Out(args.out / "lag.jsonl")
    seen = {}
    while out.n < 7000:
        case, request, cls, parser, ids, adjusted = make_case(
            rng, speech, tok, classes, restart, config=rng.choice(("both", "both", "both", "reasoning", "tools")))
        if not ids:
            continue
        chunks = lagging(rng, tok, ids + [EOS], adjusted)
        if rng.random() < 0.1:  # an abort comes without tokens
            chunks[-1] = (*chunks[-1][:2], None)
            chunks.append(("", [], "abort"))
        result = stream_result(case, request, cls, parser, chunks)
        summary(seen, result)
        out.write({**case, **result})
    print("finish", seen)
    out.close()


# ------------------------------------------------------------------ args


# Bodies of a call that no template asks for: tags with white space in them or
# around other tags, keys that repeat or are missing, ends that never come.
ODD = [
    "<para<parameter=a>1</parameter>meter=b>2", "<para<parameter=a>1</parameter>meter=>x<parameter=b>y",
    "<para<parameter=a>1<parameter=c>2</parameter>meter=b>3", "<parameter=\t >x</parameter>", "<parameter=\t >x", "<parameter= \t>x",
    "<parameter=>x", "<parameter=>x</parameter><parameter=b>y", "<parameter>x</parameter><parameter=a>2",
    "<parameter=a>1< / parameter >\n< parameter = b >2\n< /parameter><parameter=c>3",
    "<parameter=a>\"name\": \"f\"< / parameter ><parameter=b>2</parameter>", "<parameter=a>\n\"name\": \"f\"\n< /parameter>",
    "<parameter=a>\"name\": \"f\" und mehr\n\n</parameter>", "<parameter=a>\"name\": \"f\"</parameter><parameter=a>2</parameter>",
    "<parameter=a>x</parameter\n\n>", "<parameter=a>x<\n/\nparameter\n", "<parameter=a>x< parameter y\n", "<parameter=a><<</parameter>",
    "<parameter=a></parameterx>y</parameter>", "<parameter=a>\n\n\nx\n\n\n</parameter>", "<parameter=a>\n</parameter>", "<parameter=a>\n",
    "<parameter=a>eins</parameter><parameter=b>2</parameter><parameter=a>zwei</parameter>",
    "<parameter=a>eins</parameter><parameter=a>eins und</parameter>", "<parameter=a>7</parameter><parameter=a>70</parameter><parameter=b>1</parameter>",
    "davor<parameter=a>1</parameter>dazwischen<parameter=b>2</parameter>danach",
]
# Calls written as JSON, which keep the types the model gave them.
VALUES = [
    {"a": "7", "b": 7, "c": 7.0}, {"a": ["7", 7, None], "b": [], "c": [["1"], {"a": 1}]},
    {"a": {"a": 1, "b": {"c": "5"}}, "b": {"b": {"c": 5}}, "c": {}}, {"a": True, "b": None, "c": "true"},
    {"a": 1e22, "b": -0.0, "c": 1.5, "d": "1"},
]


def json_calls():
    for value in VALUES:
        yield {"name": "f", "arguments": value}
        yield {"name": "f", "parameters": json.dumps(value, separators=(",", ":"))}
        yield {"name": "f", **value}
    yield {"name": "f", "parameters": {"a": "2"}, "arguments": {"a": "1"}}
    yield {"name": "f", "arguments": "kein JSON"}
    yield {"name": " f ", "arguments": {"a": "1"}}
    yield {"name": "f"}


def part_args(args):
    """Every string against every schema, as whole outputs and token by token;
    calls with an odd body."""
    tok = load_tokenizer(args.model)
    rng = random.Random(SEED + 94)
    restart = count_ids()
    cls = parser_class("both", tok)
    out = Out(args.out / "args.jsonl")
    start, end = (tok.special_tokens[name] for name in ("<tool_call>", "</tool_call>"))

    def record(properties, body, name="f", ended=True):
        tools = [{"type": "function", "function": {
            "name": "f", "parameters": {"type": "object", "properties": properties}}}]
        request = validated({"messages": [{"role": "user", "content": "x"}], "tools": tools})
        text = f"\n<function={name}>\n{body}" + "</function>\n" * ended
        ids = [start, *tok.tokenize_segment(text, allow_special=False), *[end] * ended]
        text = "<tool_call>" + text + "</tool_call>" * ended
        assert tok.decode(ids) == text
        case = {"config": "both", "thinking": False, "prompt": [], **request_fields(request)}
        kwargs = {"enable_thinking": False}
        restart()
        full = full_result(case, request, cls, cls(tok, request.tools, chat_template_kwargs=kwargs),
                           tok, text, ids, "stop")
        restart()
        chunks = lagging(rng, tok, ids + [EOS], True)
        streamed = stream_result(case, request, cls, cls(tok, request.tools, chat_template_kwargs=kwargs), chunks)
        out.write({**case, "text": text, "ids": ids, "reason": "stop", **full, **streamed})

    values = STRINGS + ["[" * 40 + "]" * 40]
    # Python converts at most 4300 digits.
    huge = ["0" * 4299 + "7", "0" * 4300 + "7", "-" + "9" * 4300, "9" * 4300 + ".0", "[" + "1" * 4301 + "]"]
    for schema in SCHEMAS:
        order = rng.sample(values, len(values))
        if schema in ({"type": "integer"}, {"type": "number"}, {"type": "array"}, {}):
            order += [""] * (-len(order) % 8) + huge
        for at in range(0, len(order), 8):
            part = order[at : at + 8]
            record({f"p{i}": schema for i in range(len(part))},
                   "".join(f"<parameter=p{i}>\n{v}\n</parameter>\n" for i, v in enumerate(part)))
    for body in ODD:
        for schema in ({"type": "string"}, {"type": "integer"}):
            for name in ("f", "g", ""):
                for ended in (True, False):
                    for _ in range(3):
                        record({"a": schema, "b": schema, "\t": schema}, body, name, ended)
    for call in json_calls():
        schemas = SCHEMAS + [{"type": "array", "items": {"type": "integer"}}]
        # The last one is not an object, which fails only where it is read.
        for properties in [{key: schema for key in "abc"} for schema in schemas] + [["a"]]:
            # The parser takes the name from the text, and then no arguments
            # from the JSON, unless the key is written with an escape.
            for key in ('"name"', '"n\\u0061me"'):
                record(properties, json.dumps(call).replace('"name"', key), "")
    out.close()


# --------------------------------------------------------------- request


def requests():
    """Requests around tools and thinking."""
    message = [{"role": "user", "content": "x"}]
    plain = {"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}

    def with_strict(*flags):
        return [{"type": "function", "function": {**plain["function"], "name": f"f{i}", **({} if s == "-" else {"strict": s})}}
                for i, s in enumerate(flags)]

    named = {"type": "function", "function": {"name": "f0"}}
    for tools in (None, [], with_strict("-"), with_strict(None), with_strict(False), with_strict(True), with_strict("-", True)):
        for choice in ("-", None, "none", "auto", "required", named):
            for parallel in ("-", None, True, False):
                raw = {"messages": message}
                if tools is not None:
                    raw["tools"] = tools
                if choice != "-":
                    raw["tool_choice"] = choice
                if parallel != "-":
                    raw["parallel_tool_calls"] = parallel
                yield raw
    for extra in ({}, {"skip_special_tokens": True}, {"skip_special_tokens": False}, {"spaces_between_special_tokens": True},
                  {"spaces_between_special_tokens": False}, {"include_reasoning": False}):
        for choice in ("none", "auto"):
            yield {"messages": message, "tools": with_strict("-"), "tool_choice": choice, **extra}
    for effort in ("-", None, "none", "low", "medium", "high", "max"):
        for kwargs in (None, {}, {"enable_thinking": True}, {"enable_thinking": False}, {"enable_thinking": None},
                       {"enable_thinking": "auto"}, {"enable_thinking": 0}, {"thinking": False}, {"thinking": True},
                       {"thinking": None, "enable_thinking": False}, {"thinking": "auto", "enable_thinking": False},
                       {"thinking": True, "enable_thinking": False}, {"thinking": False, "enable_thinking": True},
                       {"reasoning_effort": "off"}, {"reasoning_effort": "none"}, {"reasoning_effort": "low"},
                       {"reasoning_effort": "off", "enable_thinking": True}, {"reasoning_effort": None}):
            raw = {"messages": message}
            if effort != "-":
                raw["reasoning_effort"] = effort
            if kwargs is not None:
                raw["chat_template_kwargs"] = kwargs
            yield raw


def part_request(args):
    if args.strict is None:
        runs = [
            subprocess.Popen(
                [sys.executable, sys.argv[0], "--part", "request", "--model", args.model, "--out", str(args.out),
                 "--strict", strict],
                env={**os.environ, "VLLM_ENFORCE_STRICT_TOOL_CALLING": strict})
            for strict in ("1", "0")
        ]
        if any([run.wait() for run in runs]):
            sys.exit(1)
        return

    from vllm import envs
    from vllm.entrypoints.serve.engine.protocol import ErrorResponse
    from vllm.renderers.online_renderer import OnlineRenderer

    assert envs.VLLM_ENFORCE_STRICT_TOOL_CALLING is (args.strict == "1")
    renderer = load_renderer(args.model, 262144)
    online = {
        config: OnlineRenderer(
            renderer.model_config, renderer, request_logger=None, chat_template=None,
            chat_template_content_format="auto", enable_auto_tools=tools,
            tool_parser=PARSER if tools else None, reasoning_parser=PARSER if reasoning else None)
        for config, (reasoning, tools) in CONFIGS.items()
    }
    out = Out(args.out / f"request-{args.strict}.jsonl")
    refused = constrained = 0

    async def run():
        nonlocal refused, constrained
        for raw in requests():
            for config, server in online.items():
                case = {"config": config}
                try:
                    request = validated(raw)
                except Exception as e:  # the HTTP server's part
                    out.write({**case, "request": json.dumps(raw), "invalid": f"{type(e).__name__}: {e}"[:200]})
                    break
                case |= {
                    **request_fields(request), "reasoning_effort": request.reasoning_effort,
                    "chat_template_kwargs": json.dumps(request.chat_template_kwargs),
                    "spaces_given": "spaces_between_special_tokens" in request.model_fields_set,
                    "before": [request.skip_special_tokens, request.spaces_between_special_tokens],
                }
                try:
                    result = await server.render_chat(request)
                except Exception as e:
                    out.write({**case, "error": f"{type(e).__name__}: {e}"[:300]})
                    continue
                if isinstance(result, ErrorResponse):
                    refused += 1
                    out.write({**case, "refused": result.error.message, "param": result.error.param})
                    continue
                kwargs = request.build_chat_params(None, "auto", reasoning_effort_map={}).with_defaults({}).chat_template_kwargs
                parser = None if server.parser is None else server.parser(
                    renderer.tokenizer, request.tools, chat_template_kwargs=kwargs)
                case["after"] = [request.skip_special_tokens, request.spaces_between_special_tokens]
                case["grammar"] = request.structured_outputs is not None
                constrained += case["grammar"]
                if CONFIGS[config][0] and PARSER == "qwen4":
                    case["thinking"] = parser.reasoning_parser._parser_engine.thinking_enabled
                out.write(case)

    asyncio.run(run())
    print(f"finish strict={args.strict}: {refused} refused, {constrained} with a grammar")
    out.close()


def main():
    parts = {"full": part_full, "stream": part_stream, "lag": part_lag, "args": part_args, "request": part_request}
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=tuple(parts))
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--strict", choices=("0", "1"), help="set by the request part for its two processes")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    parts[args.part](args)


if __name__ == "__main__":
    main()
