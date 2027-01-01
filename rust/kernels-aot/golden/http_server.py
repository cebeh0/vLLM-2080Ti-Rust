# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Goldens of the HTTP server (Phase 5, building block 10).

Runs the reference's own FastAPI application with the server arguments of the
launcher (route `4x262K`) over the reference's `AsyncLLM`. Only the engine core
behind it is made up here: it takes the requests as the core would get them and
gives back prescribed outputs, step by step. The parts run on their own, so
`http_server.sh` starts them side by side:

  schema           OUT/schema.json         the request models as pydantic-core
                                           validates them
  numbers          OUT/numbers.jsonl       numbers written as text -> the number
                                           or the kind of the error
  check-<route>    OUT/check-<route>.jsonl  request bodies -> the refusal, or the
                                           validated fields
  serve-<config>   OUT/serve-<config>.jsonl requests with the core's outputs ->
                                           what the core got and what the
                                           client got, chunk by chunk
                   (`drafts`: with DFlash2)
  long             OUT/long.jsonl          prompts at the limit of the context
  misc             OUT/misc.jsonl          the other routes, headers and methods
  images           OUT/images.jsonl        chats with images -> what the core gets
                                           (ids, places, pixels) or the refusal

Ids, times and the hash in `system_fingerprint` differ from run to run; they
are replaced (`normal`).

Test-time only; the Rust runtime does not use Python.
"""
import argparse
import asyncio
import copy
import dataclasses
import gc
import itertools
import json
import os
import random
import re
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chat_parser import Speech, tools_of  # noqa: E402
from output import Tokens, entries, finish_of, logprob_row, pick_stops, steps_of  # noqa: E402
from text import Out, png, random_requests, random_text  # noqa: E402

NAME = "Qwen4-35B-A3B-UNCENSORED-NVFP4"
MAX_LEN = 262144
CONFIGS = {
    # The launcher's defaults: a reasoning parser, no tool parser.
    "launcher": ["--reasoning-parser", "qwen4", "--enable-prompt-tokens-details"],
    # The launcher with ENABLE_AUTO_TOOL_CHOICE=1.
    "tools": ["--reasoning-parser", "qwen4", "--tool-call-parser", "qwen4", "--enable-auto-tool-choice",
              "--enable-prompt-tokens-details"],
    # Neither, with what else the launcher can set.
    "plain": ["--default-chat-template-kwargs", '{"enable_thinking": false}'],
    # The launcher with DFlash2; `part_serve` adds the config of the draft
    # model, whose directory is an argument.
    "drafts": ["--reasoning-parser", "qwen4", "--enable-prompt-tokens-details",
               "--per-request-spec-decode-metrics", "detailed"],
}
NUM_DRAFTS = 7


def speculative_config(draft):
    """`--speculative-config` as the launcher writes it for this route."""
    return ["--speculative-config", json.dumps({
        "method": "dflash", "num_speculative_tokens": NUM_DRAFTS, "draft_tensor_parallel_size": 2,
        "draft_decode_context_parallel_size": 1, "draft_load_config": {"load_format": "safetensors"}, "model": draft,
        "attention_backend": "TRITON_ATTN", "kv_cache_dtype": "float16", "draft_sample_method": "greedy"})]


# ----------------------------------------------------------------- server


def server_args(model, extra, origins='["*"]', names=(NAME,)):
    from vllm.entrypoints.common.cli_args import make_arg_parser, validate_parsed_serve_args
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    args = make_arg_parser(FlexibleArgumentParser()).parse_args([
        "--host", "127.0.0.1", "--port", "8000", "--model", model, "--served-model-name", *names,
        "--dtype", "half", "--tensor-parallel-size", "2", "--generation-config", "auto",
        "--gpu-memory-utilization", "0.95", "--max-model-len", str(MAX_LEN), "--enable-chunked-prefill",
        "--max-num-seqs", "4", "--max-num-batched-tokens", "4096", "--trust-remote-code",
        "--kernel-config.enable_jit_warmup=false", "--engram-config", '{"disk_offload":true}',
        "--no-enable-extensible-kv-cache", "--allowed-origins", origins,
        "--quantization", "modelopt_mixed", "--kv-cache-dtype", "fp8", "--mamba-cache-mode", "align",
        "--enforce-eager", "--enable-prefix-caching",
        "--limit-mm-per-prompt", '{"image":64,"video":0,"audio":0}',
        "--mm-processor-kwargs", '{"size":{"shortest_edge":65536,"longest_edge":1048576}}', *extra,
    ])
    validate_parsed_serve_args(args)
    return args


class Core:
    """The engine core's client, as `AsyncLLM` uses it."""

    engine_ranks_managed = [0]
    engine_status = {"status": "healthy"}

    def __init__(self):
        self.resources = SimpleNamespace(engine_dead=False)
        self.outputs = asyncio.Queue()
        self.requests, self.aborted = [], []
        self.idle = False

    async def get_supported_tasks_async(self):
        return ("generate",)

    async def add_request_async(self, request):
        self.requests.append(request)

    async def get_output_async(self):
        self.idle = self.outputs.empty()
        made = await self.outputs.get()
        self.idle = False
        if isinstance(made, Exception):
            raise made
        return made

    async def abort_requests_async(self, ids):
        self.aborted += ids

    def shutdown(self, timeout=None):
        pass


class Server:
    """The reference's application on one event loop."""

    @classmethod
    async def start(cls, args):
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.entrypoints.launchers.api_server.app_state import init_app_state
        from vllm.entrypoints.launchers.app import build_app
        from vllm.v1.engine.async_llm import AsyncLLM
        from vllm.v1.engine.core_client import EngineCoreClient

        self = cls()
        self.args = args
        self.core = Core()
        EngineCoreClient.make_async_mp_client = staticmethod(lambda **_: self.core)
        config = AsyncEngineArgs.from_cli_args(args).create_engine_config()
        self.engine = AsyncLLM.from_vllm_config(config)
        self.app = build_app(args, ("generate",), self.engine.model_config)
        await init_app_state(self.engine, self.app.state, args, ("generate",))
        self.tok = self.engine.get_tokenizer()
        self.fingerprint = self.app.state.openai_serving_chat.system_fingerprint
        return self

    def request(self, method, path, headers, body):
        return Exchange(self, method, path, headers, body)

    async def settle(self, done=lambda: True):
        """Waits until `done` holds and nothing is left to run."""
        for _ in range(100000):
            queues = [s.queue for s in self.engine.output_processor.request_states.values()]
            if self.core.idle and done() and all(q is None or q.output is None for q in queues):
                break
            await asyncio.sleep(0)
        else:
            raise RuntimeError("the server does not come to rest")
        for _ in range(60):
            await asyncio.sleep(0)


class Exchange:
    """One HTTP request over the ASGI interface."""

    def __init__(self, server, method, path, headers, body):
        self.server, self.step = server, 0
        self.status, self.headers, self.chunks = None, None, []
        self.gone = asyncio.Event()
        sent = [False]
        path, _, query = path.partition("?")
        scope = {
            "type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1",
            "method": method, "scheme": "http", "path": path, "raw_path": path.encode(), "query_string": query.encode(),
            "root_path": "", "headers": [(k.lower().encode(), v.encode("latin-1")) for k, v in headers],
            "client": ("127.0.0.1", 1), "server": ("127.0.0.1", 8000), "state": {},
        }

        async def receive():
            if not sent[0]:
                sent[0] = True
                return {"type": "http.request", "body": body, "more_body": False}
            await self.gone.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            if message["type"] == "http.response.start":
                self.status = message["status"]
                self.headers = [(k.decode(), v.decode("latin-1")) for k, v in message["headers"]]
            elif message.get("body"):
                self.chunks.append((self.step, message["body"].decode()))

        self.task = asyncio.ensure_future(server.app(scope, receive, send))

    async def finish(self):
        try:
            await asyncio.wait_for(self.task, 20)
        except asyncio.TimeoutError:
            raise
        except Exception:
            # Starlette sends the response to an unexpected error, then
            # raises it again for the server's log.
            if self.status is None:
                raise

    def response(self, all_headers=False):
        kept = [(k, v) for k, v in self.headers
                if all_headers or k.lower() in ("content-type", "allow")]
        chunks = [[step, normal(text)] for step, text in self.chunks]
        return {"status": self.status, "headers": kept, "chunks": chunks}


NORMAL = [
    (re.compile(r'"created":( ?)\d{10}'), r'"created":\g<1>0'),
    (re.compile(r"\b(cmpl|chatcmpl|chatcmpl-tool|modelperm)-[0-9a-f]{16}\b"), r"\1-R"),
]


def normal(text):
    for pattern, by in NORMAL:
        text = pattern.sub(by, text)
    return text


# ----------------------------------------------------------------- schema


def part_schema(args):
    """The core schemas, without what does not change a result: titles,
    documentation and serialization."""
    import enum

    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.openai.completion.protocol import CompletionRequest
    from vllm.entrypoints.serve.tokenize.protocol import (
        DetokenizeRequest,
        TokenizeChatRequest,
        TokenizeCompletionRequest,
    )

    dropped = {"serialization", "metadata", "computed_fields", "serialization_alias", "root_model", "custom_init",
               "model_name", "dataclass_name", "collect_init_only", "slots", "frozen", "kw_only", "init"}

    def conv(node, used):
        if isinstance(node, (list, tuple)):
            return [conv(v, used) for v in node]
        if isinstance(node, enum.Enum):
            return node.value
        if isinstance(node, type):
            return node.__name__
        if not isinstance(node, dict):
            assert node is None or isinstance(node, (str, int, float, bool)), node
            return node
        out = {}
        for k, v in node.items():
            if k in dropped or (k == "ref" and v not in used):
                continue
            if k == "function":
                assert v["type"] == "no-info", v
                name = v["function"].__qualname__
                out[k] = "null_is_zero" if name == "<lambda>" else name
            elif k == "config":
                extra = v.get("extra_fields_behavior")
                assert set(v) <= {"title", "extra_fields_behavior"}, v
                if extra is not None:
                    out["extra_fields_behavior"] = extra
            elif k == "default_factory":
                out[k] = v.__name__
            elif k == "fields" and isinstance(v, dict):
                # The order counts.
                out[k] = [[name, conv(field, used)] for name, field in v.items()]
            else:
                out[k] = conv(v, used)
        return out

    def refs(node, found):
        if isinstance(node, dict):
            if node.get("type") == "definition-ref":
                found.add(node["schema_ref"])
            for v in node.values():
                refs(v, found)
        elif isinstance(node, (list, tuple)):
            for v in node:
                refs(v, found)
        return found

    def short(node, names):
        """References by number: their names hold addresses."""
        if isinstance(node, dict):
            return {k: names.setdefault(v, f"d{len(names)}") if k in ("ref", "schema_ref") else short(v, names)
                    for k, v in node.items()}
        return [short(v, names) for v in node] if isinstance(node, list) else node

    out = {}
    for model in (ChatCompletionRequest, CompletionRequest, TokenizeCompletionRequest, TokenizeChatRequest,
                  DetokenizeRequest):
        schema = model.__pydantic_core_schema__
        out[model.__name__] = short(conv(schema, refs(schema, set())), {})
    text = json.dumps(out, ensure_ascii=True, separators=(",", ":"))
    (args.out / "schema.json").write_text(text + "\n")
    print(f"schema.json: {len(text)} bytes written")


# ---------------------------------------------------------------- numbers


def part_numbers(args):
    """Every short text over the characters of a number, and long ones around
    the limit for the digits of an integer."""
    from itertools import product

    from pydantic import TypeAdapter, ValidationError

    full = "9" * 4300
    long = [sign + zeros + full + more for sign in ("", "-", "+", " ", " -", "--", "-_") for zeros in ("", "0", "0_", "00000")
            for more in ("", "9", ".0", "9.0", ".5", "9.5", "_9", "9_9", " ", "9 ", "x", "9x", "9_", "e5", "9e5")]
    long += [sign + text for sign in ("", "-") for text in (
        "0" * 4300, "0" * 4301, "0" * 5000 + "1", "1" + "0" * 4299, "1" + "0" * 4300, "1." + "0" * 5000, "_".join(full), "_".join(full + "9"))]
    spaces = [f"{a}1{b}" for c in "\t\n\x0b\x0c\r\x1c\x1f\x85\u00a0\u1680\u180e\u2003\u200b\u2028\u202f\u205f\u3000\ufeff" for a, b in ((c, ""), ("", c))]
    words = [sign + word for sign in ("", "-", "+", "_") for word in (
        "inf", "Inf", "INF", "infinity", "iNfinity", "infinit", "nan", "NaN", "nan1", "1e400", "1e-400", "1_0.5", "1e1_0", "1_e1", "0x10", "1f", "1.7976931348623159e308")]
    kinds = {"int": (int, "01_.-+ ", long + spaces), "float": (float, "01_.-+e ", words + spaces)}
    with open(args.out / "numbers.jsonl", "w") as f:
        for kind, (cls, letters, texts) in kinds.items():
            adapter = TypeAdapter(cls)
            texts = ["".join(t) for n in range(6) for t in product(letters, repeat=n)] + texts
            for text in texts:
                try:
                    got = repr(adapter.validate_python(text))
                except ValidationError as e:
                    got = e.errors()[0]["type"]
                f.write(json.dumps([kind, text, got]) + "\n")
            print(f"{kind}: {len(texts)} cases")


# ------------------------------------------------------------------ check

BIG = 10**400
SCALARS = [
    None, True, False, 0, 1, -1, 2, 5, -2, 2**31, 2**63 - 1, 2**63, -(2**63), -(2**63) - 1, 10**30, 0.0, 1.0, 0.5, 1.5, -0.5,
    2.0, 1e300, float("nan"), float("inf"), float("-inf"), 1e22, 123456789012345680.0,
    "", "x", "1", "0", "-1", " 7 ", "1.0", "1.5", "+3", "1_000", "0x10", "1e3", "true", "false", "True", "yes", "no", "on", "off",
    "t", "f", "y", "n", "nan", "inf", "auto", "none", "required", "function", "text", "left", "right", "high", "NaN", "é中😀", "a\nb'c\"",
    "z" * 250, "١٢", "9" * 5000, "9" * 4300, "-" + "9" * 4300, "9" * 4301,
]
BOXES = [[], {}, [1], ["a"], [1, "a"], [[1, 2], [3]], ["a", 1.5], {"a": 1}, {"a": "b"}, [None], [{}], {"1": 2.0}, [True], [1.0], ["1"],
         [1.5], ["a", "b", "c", "d"], ["a", "b", "c", "d", "e"], {"a": {"b": 1}}, {"a": [1, "x", 2.5]}, {"a": None}, {"name": "f"},
         [[]], [["a"]], [-1], [2**70]]


class Bodies:
    """Request bodies, valid and damaged."""

    def __init__(self, rng, tok):
        self.rng, self.tok = rng, tok
        self.names = list(tok.special_tokens)
        self.texts = [r["messages"] for r in random_requests(rng, self.names, 300)]

    def scalar(self):
        return self.rng.choice(SCALARS)

    def anything(self):
        return copy.deepcopy(self.rng.choice(SCALARS * 2 + BOXES * 3))

    def part(self):
        rng = self.rng
        kind = rng.choice(("text", "text", "text", "image_url", "input_audio", "video_url", "audio_url", "refusal", "file",
                           "thinking", "image_embeds", "tool_reference", "image_pil", "input_text", "prompt_embeds", "x"))
        body = {
            "text": {"text": "hallo"}, "image_url": {"image_url": {"url": "data:,", "detail": rng.choice(("auto", "low", "x"))}},
            "input_audio": {"input_audio": {"data": "AA", "format": rng.choice(("wav", "mp3", "ogg"))}},
            "video_url": {"video_url": {"url": "x"}}, "audio_url": {"audio_url": {"url": "x"}}, "refusal": {"refusal": "nein"},
            "file": {"file": {"file_id": "a", "filename": "b"}}, "thinking": {"thinking": "hm", "closed": True},
            "image_embeds": {"image_embeds": rng.choice(("AA", {"a": "b"}, None))}, "tool_reference": {"name": "f"},
            "image_pil": {"image_pil": None}, "input_text": {"text": "t"}, "prompt_embeds": {"data": "AA"}, "x": {},
        }[kind]
        part = {"type": kind, **body}
        k = rng.random()
        if k < 0.12:
            part.pop(rng.choice(list(part)))
        elif k < 0.24:
            part[rng.choice(list(part))] = self.anything()
        elif k < 0.3:
            part[rng.choice(("uuid", "extra", "cache_control", "prompt_cache_breakpoint"))] = self.anything()
        elif k < 0.34:
            return self.anything()
        return part

    def content(self):
        rng = self.rng
        k = rng.random()
        if k < 0.35:
            return rng.choice(("hallo", "", "x\ny", "é"))
        if k < 0.85:
            return [self.part() for _ in range(rng.choice((0, 1, 1, 2, 3)))]
        return self.anything()

    def tool_call(self):
        rng = self.rng
        call = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
        k = rng.random()
        if k < 0.15:
            call = {"id": "c2", "type": "custom", "custom": {"name": "f", "input": "x"}}
        elif k < 0.3:
            call.pop(rng.choice(list(call)))
        elif k < 0.45:
            call[rng.choice(list(call))] = self.anything()
        elif k < 0.6:
            call["function"][rng.choice(("name", "arguments", "x"))] = self.anything()
        elif k < 0.65:
            return self.anything()
        return call

    def message(self):
        rng = self.rng
        k = rng.random()
        if k < 0.04:
            return self.anything()
        if k < 0.1:  # the shape of `openai_harmony.Message`
            message = {"author": {"role": rng.choice(("user", "assistant", "tool", "x"))}, "content": rng.choice(([{}], [], "x")),
                       "recipient": rng.choice((None, "a", 5))}
            for key in ("author", "content", "recipient"):
                if rng.random() < 0.2:
                    del message[key]
            if rng.random() < 0.3:
                message["role"] = "user"
            return message
        role = rng.choice(("user", "user", "assistant", "assistant", "system", "developer", "tool", "function", "robot"))
        message = {"role": role, "content": self.content()}
        if role == "assistant":
            for key, make in (("tool_calls", lambda: [self.tool_call() for _ in range(rng.choice((0, 1, 2)))]),
                              ("reasoning", self.content), ("reasoning_content", self.content), ("refusal", self.scalar),
                              ("audio", self.anything), ("function_call", self.anything), ("name", self.scalar)):
                if rng.random() < 0.2:
                    message[key] = make()
            if rng.random() < 0.2:
                message.pop("content")
        if role == "tool" and rng.random() < 0.8:
            message["tool_call_id"] = rng.choice(("c1", "c1", 5, None))
        if role in ("system", "developer") and rng.random() < 0.2:
            message["tools"] = self.anything() if rng.random() < 0.5 else self.tools()
        if rng.random() < 0.15:
            message[rng.choice(("name", "extra", "role", "content", "tool_calls", "tool_call_id", "task", "mask"))] = self.anything()
        if rng.random() < 0.05:
            message.pop("role", None)
        if rng.random() < 0.1:  # the order of the keys
            items = list(message.items())
            rng.shuffle(items)
            message = dict(items)
        return message

    def messages(self):
        rng = self.rng
        k = rng.random()
        if k < 0.5:
            return [{"role": "user", "content": "x"}]
        if k < 0.65:
            return copy.deepcopy(rng.choice(self.texts))
        if k < 0.97:
            return [self.message() for _ in range(rng.choice((1, 1, 1, 2, 2, 3, 6)))]
        return self.anything()

    def tools(self):
        rng = self.rng
        k = rng.random()
        if k < 0.1:
            return self.anything()
        tools = []
        for _ in range(rng.choice((0, 1, 1, 2))):
            function = {"name": rng.choice(("f", "g")), "description": "d", "parameters": {"type": "object", "properties": {}}}
            tool = {"type": "function", "function": function}
            k = rng.random()
            if k < 0.2:
                function[rng.choice(("name", "description", "parameters", "strict", "defer_loading", "x"))] = self.anything()
            elif k < 0.3:
                function.pop(rng.choice(list(function)))
            elif k < 0.45:
                tool[rng.choice(("type", "function", "defer_loading", "x"))] = self.anything()
            elif k < 0.5:
                tool.pop(rng.choice(list(tool)))
            tools.append(tool)
        return tools

    def tool_choice(self):
        rng = self.rng
        k = rng.random()
        if k < 0.45:
            return rng.choice(("auto", "none", "required", None))
        choice = {"type": "function", "function": {"name": rng.choice(("f", "f", "g", "h", "", 5, None))}}
        if k < 0.75:
            return choice
        if k < 0.85:
            choice.pop(rng.choice(list(choice)))
        elif k < 0.92:
            choice["function"] = self.anything()
        else:
            return self.anything()
        return choice

    def response_format(self):
        rng = self.rng
        k = rng.random()
        made = {"type": rng.choice(("text", "json_object", "json_schema", "xml"))}
        if made["type"] == "json_schema" and rng.random() < 0.8:
            made["json_schema"] = {"name": "n", "schema": {"type": "object"}, "strict": True}
        if k < 0.25:
            made["json_schema"] = self.anything()
        elif k < 0.35 and isinstance(made.get("json_schema"), dict):
            made["json_schema"][rng.choice(("name", "schema", "strict", "description", "x"))] = self.anything()
        elif k < 0.45:
            made[rng.choice(("type", "x"))] = self.anything()
        elif k < 0.5:
            return self.anything()
        if made.get("type") == "structural_tag":
            made["type"] = "text"
        return made

    def structured_outputs(self):
        rng = self.rng
        k = rng.random()
        if k < 0.1:
            return self.anything()
        fields = {"json": {"type": "object"}, "regex": "a+", "choice": ["a", "b"], "grammar": "root ::= \"a\"", "json_object": True,
                  "disable_any_whitespace": True, "disable_additional_properties": True, "whitespace_pattern": "x"}
        made = {name: fields[name] for name in rng.sample(list(fields), rng.choice((0, 1, 1, 1, 2, 3)))}
        if rng.random() < 0.3:
            made[rng.choice(list(fields) + ["x", "_backend"])] = self.anything()
        return made

    def special(self, name):
        rng = self.rng
        if name == "stream_options":
            options = {k: rng.choice((True, False, None, 1, "yes", "x")) for k in ("include_usage", "continuous_usage_stats", "x")
                       if rng.random() < 0.5}
            return options
        if name == "stop":
            return rng.choice(("x", "", ["a"], ["a", ""], [], ["a", "b", "c", "d"], ["a", "b", "c", "d", "e"], [5], None, 5))
        if name == "logit_bias":
            return rng.choice(({"5": 1}, {"5": 1.5, "6": -200}, {"x": 1}, {"5": "a"}, {"5": "1.5"}, {}, {"-1": 0}, None, [[5, 1]]))
        if name == "repetition_detection":
            fields = {"max_pattern_size": rng.choice((5, 0, 3, "5", -1)), "min_pattern_size": rng.choice((0, 2, 9)),
                      "min_count": rng.choice((2, 0, 1, 3))}
            return {k: v for k, v in fields.items() if rng.random() < 0.8} | ({"x": 1} if rng.random() < 0.1 else {})
        if name == "vllm_xargs":
            return rng.choice(({"a": 1}, {"a": "1"}, {"a": 1.0}, {"a": [1, "2", 3.5]}, {"a": True}, {"a": None}, {"a": {"b": 1}}, {}, None))
        if name == "kv_transfer_params":
            return rng.choice(({"prompt_token_ids": [1]}, {"a": 1}, {}, None, "x"))
        if name in ("return_mm_kwargs", "mm_payload"):
            return rng.choice((False, True, None, "none", "tensors", "x"))
        if name == "cache_salt":
            return rng.choice(("salz", "", "a@b", "a/b", "a\\b", "a\x00", "x" * 128, "x" * 129, "x" * 1025, None, 5))
        if name == "reasoning_effort":
            return rng.choice(("none", "minimal", "low", "medium", "high", "xhigh", "max", "x", "LOW", None, 5))
        return self.anything()

    def fields(self, body, names, count):
        rng = self.rng
        for name in rng.sample(names, count):
            maker = getattr(self, name, None) if name in ("tools", "tool_choice", "response_format", "structured_outputs") else None
            if maker is not None:
                body[name] = maker()
            elif rng.random() < 0.5:
                body[name] = self.special(name)
            else:
                body[name] = self.anything() if rng.random() < 0.6 else self.scalar()
        return body


def edge_bodies(name, valid):
    """What the random bodies meet too seldom."""
    if name not in ("chat", "completion"):
        return
    for salt in ("", "x", "é" * 1024, "x" * 1025):
        yield {**valid, "cache_salt": salt}
    for sizes in ((3, -1), (-1, 3), (0, 0)):
        yield {**valid, "repetition_detection": {"max_pattern_size": sizes[0], "min_pattern_size": sizes[1], "min_count": 2}}
    for count in (0, 1, -1, -2, "0", None):
        for stream in (True, False):
            yield {**valid, "prompt_logprobs": count, "stream": stream}
            yield {**valid, "logprobs": True, "top_logprobs": count, "stream": stream} if name == "chat" else {**valid, "logprobs": count, "stream": stream}
    for length in (*range(840, 880), 3000):  # the text of an error ends after 1 000 characters
        yield {**valid, "logit_bias": {"k" * length: "x"}}
    if name == "completion":
        for count in (1024, 1025):  # the most prompts of a request
            yield {"prompt": ["x"] * count}
            yield {"prompt": [[1]] * count}
            yield {"prompt": [1] * count}
            yield {"prompt": None, "prompt_embeds": ["AA"] * count}
            yield {"prompt": ["x"] * count, "prompt_embeds": ["AA"] * 2}
        return
    # Prompt ids of a chat count only if it has nothing but text.
    ids = {"kv_transfer_params": {"prompt_token_ids": [1, 2], "a": 1}}
    contents = ["x", None, [], ["x"], [{"text": "x"}], [{"type": "text", "text": "x"}], [{"type": "text", "text": "x"}, {"type": "image_url", "image_url": {"url": "x"}}]]
    contents += [[{"type": kind, "text": "x", "refusal": "x", "thinking": "x", "name": "f", "closed": True}] for kind in (
        "text", "refusal", "input_text", "output_text", "thinking", "tool_reference", "other", "")]
    for key in ("audio_embeds", "audio_url", "image_embeds", "image_pil", "image_url", "input_audio", "input_image", "prompt_embeds", "video_embeds",
                "video_url", "refusal", "thinking", "file"):
        contents += [[{key: value}] for value in ("AA", {"url": "x"}, None)] + [[{"type": "text", "text": "x", key: "AA"}]]
    for role in ("user", "assistant", "developer"):
        for content in contents:
            yield {"messages": [{"role": "user", "content": "x"}, {"role": role, "content": content}], **ids}
    for field in ("reasoning", "reasoning_content", "thinking"):
        for value in ({"type": "prompt_embeds", "data": "AA"}, {"type": "text", "text": "x"}, {"type": "prompt_embeds"}, "x", None):
            yield {"messages": [{"role": "assistant", "content": "x", field: value}, {"role": "user", "content": "x"}], **ids}


def damaged(rng, body, bodies, names):
    """`body` with a few of its values changed, wherever they are."""
    body = copy.deepcopy(body)

    def walk(box):
        for key in list(box) if isinstance(box, dict) else range(len(box)):
            yield box, key
            if isinstance(box[key], (dict, list)):
                yield from walk(box[key])

    for _ in range(rng.choice((1, 1, 2, 3, 6))):
        places = list(walk(body))
        if not places:
            break
        box, key = rng.choice(places)
        kind = rng.random()
        if kind < 0.45:
            box[key] = copy.deepcopy(bodies.anything())
        elif kind < 0.6:
            del box[key]
        elif kind < 0.7:
            box[key] = [box[key]]
        elif kind < 0.85:
            other, name = rng.choice(places)
            box[key] = copy.deepcopy(other[name])
        elif isinstance(box, dict):
            box[rng.choice(names)] = box.pop(key)
        else:
            box.insert(key, copy.deepcopy(box[key]))
    return body


def raw_bodies(valid):
    """Bodies that are no JSON object, with the content types that may come."""
    text = json.dumps(valid)
    json_type = [("content-type", "application/json")]
    for body in ("", " ", "{", "[]", "null", "5", '"x"', "true", "{\"a\":}", "{'a': 1}", text[:-1], text + "x", "[1,]", "{\"a\" 1}",
                 "\ufeff" + text, "NaN", "-", "{\"a\": 01}", "\"\\x\"", "\"\n\"", "{\"a\":1,}", "[" * 5, "nul", "é", "{\n\n  x"):
        yield body.encode(), json_type
    yield text.encode("utf-16"), json_type
    yield text.encode("utf-16-le"), json_type
    yield text.encode("utf-32"), json_type
    yield b"\xff\xfe", json_type
    yield b'{"a": "\xff"}', json_type
    yield b"\x80", json_type
    for kind in ("application/json; charset=utf-8", "APPLICATION/JSON", "application/json;", " application/json ", "text/plain",
                 "application/x-www-form-urlencoded", "application/vnd.api+json", "application/json-patch+json", "", "json",
                 "multipart/form-data; boundary=x"):
        yield text.encode(), [("content-type", kind)]
        yield b"{", [("content-type", kind)]
    yield text.encode(), []
    yield b"{", []


def plain(value):
    """A validated value as JSON can hold it."""
    from pydantic import BaseModel

    if isinstance(value, BaseModel):
        return plain(value.model_dump())
    if dataclasses.is_dataclass(value):
        return {f.name: plain(getattr(value, f.name)) for f in dataclasses.fields(value) if not f.name.startswith("_")}
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (str, int, float, bool, type(None))):
        return value
    return [plain(v) for v in value]


CHECKS = {
    "chat": ("/v1/chat/completions", 7000), "chat2": ("/v1/chat/completions", 7000),
    "completion": ("/v1/completions", 6000), "tokenize": ("/tokenize", 5000), "detokenize": ("/detokenize", 800),
}


def part_check(args, name):
    from starlette.exceptions import HTTPException
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
    from vllm.entrypoints.openai.completion.protocol import CompletionRequest
    from vllm.entrypoints.openai.completion.serving import OpenAIServingCompletion
    from vllm.entrypoints.serve.tokenize.protocol import DetokenizeRequest, TokenizeChatRequest, TokenizeCompletionRequest
    from vllm.entrypoints.serve.tokenize.serving import ServingTokenization

    path, count = CHECKS[name]
    seed = os.environ.get("GOLDEN_SEED", "")
    rng = random.Random(f"check-{name}{seed}")
    seen = {}
    result = {}

    async def dump(self, request, raw_request=None):
        try:
            fields = {k: plain(getattr(request, k)) for k in type(request).model_fields}
            # The default is random.
            if "request_id" not in request.model_fields_set:
                fields.pop("request_id", None)
            # As text: some values are no JSON.
            result.update(model=type(request).__name__, valid=json.dumps(fields), set=sorted(request.model_fields_set))
        except Exception as e:  # content is validated where it is read
            seen["late"] = seen.get("late", 0) + 1
            result.update(late=f"{type(e).__name__}: {e}")
        raise HTTPException(status_code=299)

    OpenAIServingChat.create_chat_completion = dump
    OpenAIServingCompletion.create_completion = dump
    ServingTokenization.create_tokenize = dump
    ServingTokenization.create_detokenize = dump

    async def run():
        server = await Server.start(server_args(args.model, CONFIGS["tools"]))
        bodies = Bodies(rng, server.tok)
        out = Out(args.out / f"check-{name}.jsonl")
        chat = [f for f in ChatCompletionRequest.model_fields if f != "messages"]
        completion = [f for f in CompletionRequest.model_fields if f != "prompt"]
        tokenize = [f for f in TokenizeChatRequest.model_fields if f != "messages"] + ["add_special_tokens", "return_token_strs"]
        assert {"prompt"} | set(tokenize) >= set(TokenizeCompletionRequest.model_fields)

        def body_of():
            some = rng.choice((0, 1, 1, 1, 2, 2, 3))
            if name.startswith("chat"):
                body = {"messages": bodies.messages()}
                bodies.fields(body, chat, some)
                if rng.random() < 0.25:
                    body["tools"], body["tool_choice"] = bodies.tools(), bodies.tool_choice()
                if rng.random() < 0.03:
                    del body["messages"]
            elif name == "completion":
                body = {"prompt": rng.choice(("x", "", [1, 2], [[1], [2, 3]], ["a", "b"], None, bodies.anything(), bodies.anything()))}
                bodies.fields(body, completion, some)
                if rng.random() < 0.03:
                    del body["prompt"]
            elif name == "tokenize":
                key = rng.random()
                body = {"prompt": rng.choice(("x", "", bodies.anything()))} if key < 0.3 else {"messages": bodies.messages()}
                if key > 0.95:
                    body["prompt"] = "x"
                bodies.fields(body, tokenize, some)
            else:
                body = {"tokens": bodies.anything()}
                bodies.fields(body, list(DetokenizeRequest.model_fields), rng.choice((0, 0, 1)))
                if rng.random() < 0.1:
                    body.pop("tokens", None)
            if seed and rng.random() < 0.7:
                body = damaged(rng, body, bodies, ["type", "text", "role", "content", "function", "name", "image_url", "tool_calls", "arguments", *chat])
            for key in ("response_format", "structured_outputs"):  # these need the grammar library
                value = body.get(key)
                if isinstance(value, dict) and (value.get("type") == "structural_tag" or value.get("structural_tag") is not None):
                    del body[key]
            if rng.random() < 0.05:
                body[rng.choice(("extra", "guided_json", "é"))] = bodies.anything()
            return body

        cases = []
        if name != "chat2":
            valid = {"chat": {"messages": [{"role": "user", "content": "x"}]}, "completion": {"prompt": "x"},
                     "tokenize": {"prompt": "x"}, "detokenize": {"tokens": [1]}}[name]
            cases += raw_bodies(valid)
            cases += [(json.dumps(body).encode(), [("content-type", "application/json")]) for body in edge_bodies(name, valid)]
        for _ in range(count):
            text = json.dumps(body_of(), ensure_ascii=rng.random() < 0.7)
            if rng.random() < 0.01:  # lone surrogates
                text = text.replace("x", "\\ud800", 1)
            cases.append((text.encode("utf-8", "replace"), [("content-type", "application/json")]))
        for body, headers in cases:
            result.clear()
            exchange = server.request("POST", path, headers, body)
            await exchange.finish()
            kind = int(exchange.status)
            seen[kind] = seen.get(kind, 0) + 1
            case = {"path": path, "headers": headers, "body": body.decode("latin-1"), "status": kind}
            assert bool(result) == (kind == 299), exchange.chunks
            case |= result or {"error": "".join(t for _, t in exchange.chunks)}
            out.write(case)
        print("answers written", seen)
        out.close()

    asyncio.run(run())


# ------------------------------------------------------------------ serve


def sampling_of(params):
    """The fields of `SamplingParams` the engine and its frontend read."""
    detection = params.repetition_detection
    return {
        "presence_penalty": params.presence_penalty, "frequency_penalty": params.frequency_penalty,
        "repetition_penalty": params.repetition_penalty, "temperature": params.temperature, "top_p": params.top_p,
        "top_k": params.top_k, "min_p": params.min_p, "seed": params.seed,
        "stop_token_ids": sorted(params.stop_token_ids), "ignore_eos": params.ignore_eos, "max_tokens": params.max_tokens,
        "min_tokens": params.min_tokens, "logprobs": params.logprobs, "prompt_logprobs": params.prompt_logprobs,
        "logprob_token_ids": params.logprob_token_ids,
        "logit_bias": [[t, b] for t, b in (params.logit_bias or {}).items()],
        "allowed_token_ids": params.allowed_token_ids, "bad_words": params.bad_words or [],
        "thinking_token_budget": params.thinking_token_budget,
        "repetition_detection": None if detection is None else [
            detection.max_pattern_size, detection.min_pattern_size, detection.min_count],
        "bad_words_token_ids": params.bad_words_token_ids or [], "eos_token_id": params.eos_token_id,
        "all_stop_token_ids": sorted(params.all_stop_token_ids),
    }


class Play:
    """The engine core's part in one exchange."""

    def __init__(self, rng, server, drafts=False):
        self.rng, self.server, self.drafts = rng, server, drafts
        self.gen, self.speech = Tokens(server.tok, rng), Speech(server.tok, rng)

    def tokens(self, request, chat):
        """What the model says to a request."""
        rng = self.rng
        if chat is None:
            return self.gen.sequence(1, rng.choice((3, 12, 30)))
        tail = request.prompt_token_ids[-4:]
        thinking = self.server.tok.special_tokens["</think>"] not in tail
        return self.speech.output(chat, thinking) or [220]

    def outputs(self, requests, chat, stops):
        """The steps of the requests: lists of outputs, each with the place of
        its request."""
        rng = self.rng
        plans = []
        for place, request in enumerate(requests):
            params = request.sampling_params
            ids = self.tokens(request, chat)
            finish, stop, ids = finish_of(rng, ids)
            if finish == "error" and rng.random() < 0.7:
                finish = "length"
            steps = steps_of(rng, ids, rng.choice((1, 1, 1, 3, 40)))
            if rng.random() < 0.05:  # a chunk of the prompt before the first token
                steps.insert(0, [])
            plans.append({"place": place, "params": params, "steps": steps, "finish": finish, "stop": stop, "first": True,
                          "prompt": request.prompt_token_ids, "group": request.external_req_id})
        while plans:
            # Requests of different prompts reach the client over different
            # queues; the reference leaves their order open within a step.
            group = rng.choice(plans)["group"]
            made = []
            for plan in [p for p in plans if p["group"] == group]:
                if made and rng.random() < 0.3:
                    continue
                made.append(self.output(plan))
                if not plan["steps"]:
                    plans.remove(plan)
            aborted = yield made
            plans = [p for p in plans if p["place"] not in aborted]

    def output(self, plan):
        rng, params = self.rng, plan["params"]
        tokens = plan["steps"].pop(0)
        last = not plan["steps"]
        made = {"place": plan["place"], "tokens": tokens, "finish": plan["finish"] if last else None,
                "stop": plan["stop"] if last else None}
        if params.logprobs is not None or params.logprob_token_ids:
            if params.logprob_token_ids:
                rows = []
                for t in tokens:
                    ids = [t, *params.logprob_token_ids]
                    rows.append((ids, [-rng.random() * 9 for _ in ids], rng.randrange(1, 99)))
                num = -1
            else:
                num = params.logprobs
                width = 1 + (12 if num == -1 else num + rng.choice((0, 0, 2)))
                rows = [logprob_row(rng, self.gen, t, width) for t in tokens]
            made["rows"] = rows
            made["logprobs"] = [entries(row, num) for row in rows]
        if plan["first"]:
            prompt = plan["prompt"]
            hit = rng.choice((0, 0, len(prompt) // 2))
            made["prefill"] = [len(prompt), hit, rng.choice((0, len(prompt) - hit))]
            if params.prompt_logprobs is not None and len(prompt) > 1:
                width = 1 + (9 if params.prompt_logprobs == -1 else params.prompt_logprobs)
                made["prompt_rows"] = [logprob_row(rng, self.gen, t, width) for t in prompt[1:]]
            plan["first"] = False
        if self.drafts and last:
            made["drafts"] = self.request_drafts()
        return made

    def request_drafts(self):
        """The drafts of a request that ends: per step how many the engine
        verified and accepted. Without steps, and as with `summary` or `none`
        too."""
        rng = self.rng
        steps = []
        for _ in range(rng.choice((0, 1, 2, 5, 40))):
            drafted = rng.choice((NUM_DRAFTS, NUM_DRAFTS, NUM_DRAFTS, rng.randrange(1, NUM_DRAFTS + 1)))
            steps.append((drafted, rng.randrange(drafted + 1)))
        return {"level": rng.choice(("detailed",) * 6 + ("summary", "none")), "steps": steps}

    def step_drafts(self):
        """The drafts of all requests in a step of the engine."""
        rng = self.rng
        return [(NUM_DRAFTS, rng.randrange(NUM_DRAFTS + 1)) for _ in range(rng.choice((0, 0, 1, 1, 2, 4)))]

    def core_outputs(self, requests, made):
        import numpy as np
        import torch
        from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, FinishReason
        from vllm.v1.metrics.stats import PrefillStats, RequestSpecDecodeMetrics, SchedulerStats
        from vllm.v1.outputs import LogprobsLists, LogprobsTensors
        from vllm.v1.spec_decode.metrics import SpecDecodingStats

        ecos, log = [], []
        for o in made:
            eco = EngineCoreOutput(
                request_id=requests[o["place"]].request_id, new_token_ids=list(o["tokens"]),
                finish_reason=None if o["finish"] is None else FinishReason[o["finish"].upper()], stop_reason=o["stop"])
            item = {k: o[k] for k in ("place", "tokens", "finish", "stop")}
            if o.get("rows"):
                ids, lps, ranks = zip(*o["rows"])
                eco.new_logprobs = LogprobsLists(np.array(ids, dtype=np.int64), np.array(lps, dtype=np.float64),
                                                 np.array(ranks, dtype=np.int64))
                item["logprobs"] = o["logprobs"]
            if o.get("prompt_rows"):
                ids, lps, ranks = zip(*o["prompt_rows"])
                eco.new_prompt_logprobs_tensors = LogprobsTensors(
                    torch.tensor(ids, dtype=torch.int64), torch.tensor(lps, dtype=torch.float32),
                    torch.tensor(ranks, dtype=torch.int64))
                item["prompt_logprobs"] = {
                    "width": len(ids[0]), "ids": [t for row in ids for t in row],
                    "logprobs": np.array(lps, dtype=np.float32).view(np.uint32).ravel().tolist(), "ranks": list(ranks)}
            if o.get("prefill"):
                prompt, hit, created = o["prefill"]
                stats = PrefillStats()
                stats.set(prompt, hit, 0)
                stats.finalize(created)
                eco.prefill_stats = stats
                item["prefill"] = [prompt, stats.num_cached_tokens, stats.num_cache_creation_tokens]
            if o.get("drafts") and o["drafts"]["level"] != "none":
                drafts = RequestSpecDecodeMetrics.new(NUM_DRAFTS)
                for drafted, accepted in o["drafts"]["steps"]:
                    drafts.observe(drafted, accepted, detailed=o["drafts"]["level"] == "detailed")
                eco.spec_decode_metrics = drafts
                item["drafts"] = dataclasses.asdict(drafts)
            ecos.append(eco)
            log.append(item)
        stats, verified = SchedulerStats(), []
        if self.drafts:
            verified = self.step_drafts()
            if verified:
                stats.spec_decoding_stats = SpecDecodingStats.new(NUM_DRAFTS)
            for drafted, accepted in verified:
                stats.spec_decoding_stats.observe_draft(drafted, accepted)
        return EngineCoreOutputs(outputs=ecos, scheduler_stats=stats), log, verified


def expected_requests(path, body):
    """How many requests a valid body puts into the engine."""
    if not isinstance(body, dict) or "tokenize" in path:
        return 0
    n = body.get("n")
    prompts = 1
    if path == "/v1/completions":
        prompt = body.get("prompt")
        if isinstance(prompt, list) and prompt and isinstance(prompt[0], (list, str)):
            prompts = len(prompt)
    return prompts * (1 if n is None else n)


async def play(server, player, path, headers, body, chat, leave=None):
    """Runs one exchange; returns the case."""
    core, rng = server.core, player.rng
    core.requests.clear()
    core.aborted.clear()
    raw = json.dumps(body, ensure_ascii=rng.random() < 0.5).encode("utf-8", "surrogatepass")
    exchange = server.request("POST", path, headers, raw)
    want = expected_requests(path, body)
    await server.settle(lambda: exchange.task.done() or (want > 0 and len(core.requests) >= want))
    requests = list(core.requests)
    steps, engine = [], []
    if requests and not exchange.task.done():
        for r in requests:
            engine.append({"prompt": list(r.prompt_token_ids), "salt": r.cache_salt, "params": sampling_of(r.sampling_params)})
        script = player.outputs(requests, chat, None)
        aborted = None
        while True:
            try:
                made = script.send(aborted)
            except StopIteration:
                break
            message, log, verified = player.core_outputs(requests, made)
            exchange.step += 1
            before = len(core.aborted)
            core.outputs.put_nowait(message)
            await asyncio.sleep(0)
            await server.settle()
            ids = [r.request_id for r in requests]
            places = sorted(ids.index(i) for i in core.aborted[before:] if i in ids)
            steps.append({"outputs": log, "aborted": places, **({"verified": verified} if verified else {})})
            aborted = places
            if exchange.task.done():
                break
            if leave is not None and exchange.step >= leave:
                exchange.gone.set()
                await server.settle(exchange.task.done)
                places = sorted(ids.index(i) for i in core.aborted[before:] if i in ids)
                return {"path": path, "sent_headers": headers, "body": raw.decode("latin-1"), "engine": engine, "steps": steps,
                        "left": exchange.step, "aborted": places}
    await exchange.finish()
    await server.settle()
    # After an error in the stream's parser the reference lets go of the request
    # when Python collects its generator.
    left = list(server.engine.output_processor.request_states)
    if left:
        gc.collect()
        await server.settle()
        await server.engine.abort(list(server.engine.output_processor.request_states), internal=True)
        await server.settle()
    assert not server.engine.output_processor.request_states, "requests left over"
    return {"path": path, "sent_headers": headers, "body": raw.decode("latin-1"), "engine": engine, "steps": steps,
            **exchange.response()}


# `kv_transfer_params` with a prompt that another server has tokenized.
PROMPT_IDS = (None, {}, {"a": 1}, *({"prompt_token_ids": ids} for ids in (
    [5, 6, 700], [248045, 8678, 198, 248068], [0, 5], None, [], [-1], [5, 300000, 6], [True], ["5"], [2.0], "x", 5)))


class Requests:
    """Valid requests, and ones the server refuses after validation."""

    def __init__(self, rng, server, config):
        self.rng, self.tok, self.config = rng, server.tok, config
        self.gen = Tokens(server.tok, rng)
        self.names = list(server.tok.special_tokens)

    def text(self):
        return random_text(self.rng, self.names)

    def common(self, body):
        """Fields both APIs have."""
        rng = self.rng
        choices = {
            "temperature": (0, 0.0, 0.7, 1, 0.001, 2.0), "top_p": (0.5, 1, 1.0, 0.95), "top_k": (0, -1, 5, 40), "min_p": (0.0, 0.1),
            "presence_penalty": (0, 1.5, -2), "frequency_penalty": (0.0, 0.25), "repetition_penalty": (1.0, 1.1),
            "seed": (0, 7, -1, 2**63 - 1), "stop_token_ids": ([], [5], [248044, 5, 5], None), "ignore_eos": (True, False),
            "min_tokens": (0, 1), "skip_special_tokens": (True, False, None), "spaces_between_special_tokens": (True, False),
            "include_stop_str_in_output": (True, False), "logit_bias": ({"5": 1.5, "7": -100}, {}, {"9": 0}, {"5": 150, "7": -1e9, " 5": 2}, {"6": float("nan"), "7": 101}),
            "allowed_token_ids": ([5, 6, 7], None), "bad_words": ([], ["böse"], ["the", "a b", "the"]),
            "cache_salt": ("salz", None), "user": ("u",), "vllm_xargs": ({"a": 1}, {}), "priority": (0,),
            "repetition_detection": ({"max_pattern_size": 4, "min_count": 3}, {"max_pattern_size": 0}, None),
            "stream_interval": (1, 3, 100), "length_penalty": (1.0,), "watermarking": (None, False),
            "return_token_ids": (True, True, False, None), "return_tokens_as_token_ids": (True, False), "session_id": ("s",),
            "truncate_prompt_tokens": (-1, 3, 5), "truncation_side": ("left", "right"),
            "kv_transfer_params": PROMPT_IDS,
            "return_token_offsets": (True, False), "mm_payload": ("none",), "structured_outputs": (None,),
        }
        if self.config != "plain":
            choices["thinking_token_budget"] = (5, 0, -1, None)
        for name in rng.sample(list(choices), rng.choice((0, 1, 2, 3, 5))):
            body[name] = rng.choice(choices[name])
        bad = {
            "temperature": (-1, 3, 1e400), "top_p": (0, 1.5, -0.5), "top_k": (-2,), "min_p": (-0.1, 1.2), "presence_penalty": (3, -2.5),
            "frequency_penalty": (-3,), "repetition_penalty": (0, -1), "min_tokens": (-1, 10**6), "stop_token_ids": ([-1], [300000], [5, 300000]),
            "logit_bias": ({"300000": 1}, {"x": 1}, {"-1": 1, "-2": 3}), "allowed_token_ids": ([], [300000], [6, 300000, 5]), "bad_words": ([""], [" "]),
            "stop": ("", ["a", ""]), "n": (0, -1, 16385), "vllm_xargs": ({"a": 2**64}, {"a": -2**63 - 1}, {"a": 2**64 - 1}, {"a": [1, 2**70]}), "seed": (2**62,), "priority": (3,), "thinking_token_budget": (5,),
            "truncate_prompt_tokens": (MAX_LEN + 1, MAX_LEN), "max_tokens": (MAX_LEN + 5, -1), "model": ("andere", 'x"y'),
            "stream_interval": (0, -1), "prompt_logprobs": (-1, 21), "logprob_token_ids": ([300000], [5] * 200, [-3], [5, 300000]), "suffix": ("x", ""),
            "cache_salt": ("x",), "truncation_side": ("right",),
        }
        if rng.random() < 0.12:
            name = rng.choice(list(bad))
            body[name] = rng.choice(bad[name])
            if name == "logprob_token_ids":
                body["logprobs"] = True if "messages" in body else rng.choice((1, len(body[name])))
        k = rng.random()
        if k < 0.35:
            body["model"] = NAME
        elif k < 0.38:
            body["model"] = ""
        if rng.random() < 0.5:
            body["stream"] = True
            if rng.random() < 0.5:
                body["stream_options"] = rng.choice(({"include_usage": True}, {"include_usage": True, "continuous_usage_stats": True},
                                                     {"continuous_usage_stats": True}, {"include_usage": False}, {}))
        elif rng.random() < 0.1:
            body["stream"] = rng.choice((False, None))
        if rng.random() < 0.3 and "n" not in body:
            body["n"] = rng.choice((1, 2, 3, 2, 3, None))
        if rng.random() < 0.3 and "stop" not in body:
            body["stop"] = pick_stops(rng, self.text()) or rng.choice(("e", None, []))
        return body

    def media_options(self, body):
        """No fields of a request with a prompt, but the reference reads them."""
        if self.rng.random() < 0.03:
            body[self.rng.choice(("mm_processor_kwargs", "media_io_kwargs"))] = self.rng.choice(({"image": {"a": 1}}, {}, "x", 0, None))

    def completion(self):
        rng = self.rng
        k = rng.random()
        if k < 0.5:
            prompt = self.gen.sequence(1, 12)
        elif k < 0.6:
            prompt = [self.gen.sequence(1, 6) for _ in range(rng.choice((1, 2, 3)))]
        elif k < 0.9:
            prompt = self.text()
        else:
            prompt = [self.text() for _ in range(rng.choice((1, 2)))]
        if rng.random() < 0.02:
            prompt = rng.choice(([], [[]], [300000], [[1], []], [2**40], [7, 300000, 7], [7, -5, 8], [248320], ["", "x"], [-5]))
        body = {"prompt": prompt}
        if rng.random() < 0.6:
            body["max_tokens"] = rng.choice((1, 5, 100, None) if rng.random() < 0.97 else (0,))
        self.common(body)
        if rng.random() < 0.4:
            body["logprobs"] = rng.choice((0, 1, 3, 20) if rng.random() < 0.96 else (-1, 21))
        if rng.random() < 0.3:
            body["echo"] = True
        if rng.random() < 0.15 and not body.get("stream"):
            body["prompt_logprobs"] = rng.choice((0, 1, 4))
        if rng.random() < 0.08 and "logprob_token_ids" not in body:
            body["logprob_token_ids"] = [5, 6, 700]
            body["logprobs"] = rng.choice((3, 3, 1))
        if rng.random() < 0.1:
            body["add_special_tokens"] = rng.choice((True, False))
        if rng.random() < 0.05:
            body["echo"], body["max_tokens"] = True, 0
        self.media_options(body)
        return body

    def chat(self):
        rng = self.rng
        while True:
            body = next(random_requests(rng, self.names, 1))
            if body["messages"]:
                break
        if rng.random() < 0.9:  # `input_text` is refused
            for message in body["messages"]:
                for part in message["content"] if isinstance(message["content"], list) else ():
                    part["type"] = "text"
        if rng.random() < 0.05:
            body["messages"].append({"role": "assistant", "content": rng.choice(("vor", None, [{"type": "text", "text": "vor"}]))})
            body["echo"] = True
        if rng.random() < 0.6:
            body["max_tokens" if rng.random() < 0.5 else "max_completion_tokens"] = rng.choice((1, 5, 100, None))
        self.common(body)
        if rng.random() < 0.35:
            body["logprobs"] = True
            if rng.random() < 0.8:
                body["top_logprobs"] = rng.choice((0, 1, 3, 20, None) if rng.random() < 0.93 else (21, -1))
        if rng.random() < 0.15:
            body["echo"] = True
        if rng.random() < 0.1 and not body.get("stream"):
            body["prompt_logprobs"] = rng.choice((0, 1, 4))
        if rng.random() < 0.06 and "logprob_token_ids" not in body:
            body["logprob_token_ids"], body["logprobs"] = [5, 6, 700], True
        if rng.random() < 0.15:
            body["include_reasoning"] = False
        if rng.random() < 0.1:
            body["return_prompt_text"] = rng.choice((True, None))
        if rng.random() < 0.15:
            body["reasoning_effort"] = rng.choice(("none", "low", "high", "xhigh", None) if rng.random() < 0.9 else ("max", "medium"))
        if rng.random() < 0.015:
            body[rng.choice(("mm_processor_kwargs", "media_io_kwargs"))] = rng.choice(({"image": {"a": 1}}, {}))
        if rng.random() < 0.01:
            body["chat_template"] = "{{ x }}"
            if rng.random() < 0.5:
                body["mm_processor_kwargs"] = {"image": {"a": 1}}
        if rng.random() < 0.03:
            body["continue_final_message"], body["add_generation_prompt"] = True, False
            if rng.random() < 0.5:
                body["echo"] = True
        if rng.random() < 0.03:
            body["messages"] = rng.choice(([], [{"role": "user", "content": [{"type": "bogus"}]}],
                                           [{"role": "user", "content": [{"type": "text"}]}], [{"role": "x\u200b", "content": "a"}]))
        # Tools that need no grammar.
        body.pop("tools", None)
        if rng.random() < (0.7 if self.config == "tools" else 0.05):
            body["tools"] = tools_of(rng)
            if body["tools"] is None:
                del body["tools"]
            elif rng.random() < 0.6:
                body["tool_choice"] = rng.choice(("auto", "auto", "none", None))
        if rng.random() < 0.1:
            body["parallel_tool_calls"] = rng.choice((True, None))
        if rng.random() < 0.05:
            body["response_format"] = {"type": "text"}
        return body

    def tokenize(self):
        rng = self.rng
        if rng.random() < 0.4:
            body = {"prompt": self.text()}
            if rng.random() < 0.4:
                body["add_special_tokens"] = rng.choice((True, False))
        else:
            body = next(random_requests(rng, self.names, 1))
            if rng.random() < 0.05:
                body["continue_final_message"], body["add_generation_prompt"] = True, False
            if rng.random() < 0.05:
                body["chat_template"] = "x"
            if rng.random() < 0.05 or "chat_template" in body and rng.random() < 0.5:
                body["mm_processor_kwargs"] = rng.choice(({"image": {"a": 1}}, {}))
            if rng.random() < 0.15:  # no field of this request, but the reference reads it
                body["kv_transfer_params"] = rng.choice(PROMPT_IDS)
                if rng.random() < 0.2:
                    body["echo"] = rng.choice((True, False, "false", 0, None))
        if "prompt" in body:
            self.media_options(body)
        if rng.random() < 0.4:
            body["return_token_strs"] = rng.choice((True, True, False, None))
        if rng.random() < 0.5:
            body["model"] = rng.choice((NAME, NAME, "andere"))
        return body

    def detokenize(self):
        rng = self.rng
        kinds = Tokens.KINDS + (("outside",) if rng.random() < 0.1 else ())
        body = {"tokens": self.gen.sequence(0, 20, kinds)}
        if rng.random() < 0.5:
            body["model"] = rng.choice((NAME, NAME, "andere"))
        return body

    def headers(self):
        rng = self.rng
        headers = [("content-type", "application/json")]
        k = rng.random()
        if k < 0.6:
            headers.append(("x-request-id", f"req-{rng.randrange(1000)}"))
        return headers


def counters():
    """The counters of `/metrics` that the outputs of the engine move."""
    from prometheus_client import REGISTRY

    return {(sample.name, sample.labels.get("finished_reason", sample.labels.get("position", ""))): int(sample.value)
            for metric in REGISTRY.collect() for sample in metric.samples
            if sample.name in ("vllm:prompt_tokens_total", "vllm:generation_tokens_total", "vllm:request_success_total")
            or sample.name.startswith("vllm:spec_decode_") and sample.name.endswith("_total")}


def draft_page():
    """The lines of `/metrics` about drafts, before any request."""
    from prometheus_client import REGISTRY, generate_latest

    page = [line for line in generate_latest(REGISTRY).decode().splitlines() if "vllm:spec_decode_" in line]
    return [re.sub(r"(_created\{.*\}) .*", r"\1 0", line) for line in page]


def part_serve(args, config, count):
    async def run():
        from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest

        rng = random.Random(f"serve-{config}")
        names = (NAME, "zweiter Name") if config == "plain" else (NAME,)
        drafts = config == "drafts"
        extra = CONFIGS[config] + (speculative_config(args.draft) if drafts else [])
        server = await Server.start(server_args(args.model, extra, names=names))
        requests, player = Requests(rng, server, config), Play(rng, server, drafts)
        out = Out(args.out / f"serve-{config}.jsonl")
        out.write({"config": config, "names": names, "fingerprint": server.fingerprint, "root": args.model,
                   **({"page": draft_page()} if drafts else {})})
        seen = {}
        for number in range(count):
            k = rng.random()
            chat = None
            if k < 0.42:
                path, body = "/v1/completions", requests.completion()
            elif k < 0.9:
                path, body = "/v1/chat/completions", requests.chat()
                chat = SimpleNamespace(tools=None)
                try:
                    chat = ChatCompletionRequest.model_validate(copy.deepcopy(body))
                except Exception:
                    pass
            elif k < 0.98:
                path, body = "/tokenize", requests.tokenize()
            else:
                path, body = "/detokenize", requests.detokenize()
            leave = rng.choice((1, 2)) if number % 40 == 7 else None
            before = counters()
            case = await play(server, player, path, requests.headers(), body, chat, leave)
            case["counted"] = [[*key, value - before[key]] for key, value in sorted(counters().items()) if value != before[key]]
            kind = (path.rsplit("/", 1)[1], "left" if "left" in case else case["status"], bool(body.get("stream")))
            seen[kind] = seen.get(kind, 0) + 1
            out.write(case)
        for kind in sorted(seen, key=str):
            print("answers written", *kind, seen[kind])
        out.close()

    asyncio.run(run())


# ------------------------------------------------------------------- misc


def part_long(args):
    """`count` is how often the token 5 stands in the prompt, or the letter x
    in its text; it is not written out in the golden."""
    async def run():
        out = Out(args.out / "long.jsonl")
        server = await Server.start(server_args(args.model, CONFIGS["launcher"]))
        json_type = ("content-type", "application/json")
        for path in ("/v1/completions", "/v1/chat/completions"):
            for count in (MAX_LEN - 2, MAX_LEN - 1, MAX_LEN, MAX_LEN + 1):
                for fields in ({}, {"max_tokens": 1}, {"max_tokens": 2}, {"max_tokens": 1, "stream": True}, {"max_tokens": 0}, {"max_tokens": 0, "echo": True},
                               {"truncate_prompt_tokens": -1}, {"truncate_prompt_tokens": MAX_LEN - 1}, {"truncate_prompt_tokens": MAX_LEN, "max_tokens": 1}):
                    ids = [5] * count
                    body = {"prompt": ids} if path == "/v1/completions" else {
                        "messages": [{"role": "user", "content": "x"}], "kv_transfer_params": {"prompt_token_ids": ids}}
                    server.core.requests.clear()
                    exchange = server.request("POST", path, [json_type], json.dumps({**body, **fields}).encode())
                    await server.settle(lambda: exchange.task.done() or len(server.core.requests) > 0)
                    case = {"path": path, "count": count, "fields": fields}
                    if server.core.requests:
                        request = server.core.requests[0]
                        case["accepted"] = [len(request.prompt_token_ids), request.sampling_params.max_tokens]
                        exchange.gone.set()
                        exchange.task.cancel()
                        await asyncio.gather(exchange.task, return_exceptions=True)
                        await server.settle()
                    else:
                        await exchange.finish()
                        case |= exchange.response()
                    out.write(case)
        # A text with more characters than any prompt can have.
        count = MAX_LEN * 128 + 1
        exchange = server.request("POST", "/v1/completions", [json_type], json.dumps({"prompt": "x" * count}).encode())
        await exchange.finish()
        out.write({"path": "/v1/completions", "count": count, "fields": {}, "text": True, "accepted": None, **exchange.response()})
        out.close()

    asyncio.run(run())


def part_misc(args):
    async def run():
        out = Out(args.out / "misc.jsonl")
        rng = random.Random("misc")
        body = json.dumps({"prompt": [1, 2]})
        json_type = ("content-type", "application/json")
        for origins, key in (('["*"]', None), ('["http://a.test", "https://b.test:8080"]', None), ("[]", "geheim")):
            extra = CONFIGS["launcher"] + (["--api-key", key] if key else [])
            server = await Server.start(server_args(args.model, extra, origins=origins))
            requests = [("GET", p, []) for p in ("/health", "/v1/models", "/version", "/load", "/ping", "/nix", "/v1/completions", "/",
                                                 "/v1/models/", "/health/", "/v1/nix", "/tokenize", "/health?x=1")]
            requests += [(m, p, []) for m in ("HEAD", "PUT", "DELETE", "PATCH", "OPTIONS")
                         for p in ("/health", "/v1/models", "/v1/completions", "/v1/chat/completions", "/metrics", "/nix")]
            requests += [("POST", p, []) for p in ("/health", "/v1/models", "/ping", "/v1/completions", "/tokenize")]
            for origin in ("http://a.test", "http://c.test", "null", ""):
                requests += [("GET", p, [("origin", origin)]) for p in ("/health", "/v1/models", "/nix")]
                requests.append(("GET", "/health", [("origin", origin), ("cookie", "a=b")]))
                requests.append(("POST", "/v1/completions", [("origin", origin)]))
                asks = ("access-control-request-method", "GET")
                requests += [("OPTIONS", "/health", [("origin", origin)]), ("GET", "/health", [("origin", origin), asks]),
                             ("OPTIONS", "/health", [("origin", origin), asks, ("access-control-request-private-network", "true")])]
                for path in ("/v1/completions", "/nix"):
                    for more in ([], [("access-control-request-headers", "content-type, x-a")]):
                        for method in ("POST", "GET", "X"):
                            requests.append(("OPTIONS", path, [("origin", origin), ("access-control-request-method", method), *more]))
            if key is not None:
                for value in ("Bearer geheim", "bearer geheim", "Bearer falsch", "geheim", "Bearer", "Bearer  geheim", "Basic geheim", ""):
                    for path in ("/v1/models", "/health", "/v1/nix", "/v2/x", "/version", "/tokenize"):
                        requests.append(("GET", path, [("authorization", value)]))
                requests.append(("OPTIONS", "/v1/models", []))
            for method, path, headers in requests:
                if method == "POST" and path == "/v1/completions":
                    continue_with = [*headers, json_type]
                    exchange = server.request(method, path, continue_with, b"{}")
                    headers, sent = continue_with, "{}"
                else:
                    exchange, sent = server.request(method, path, headers, b""), ""
                await exchange.finish()
                out.write({"origins": json.loads(origins), "key": key, "method": method, "path": path, "sent_headers": headers, "body": sent,
                           **exchange.response(all_headers=True)})
        assert body and rng
        # Prompts the server does not take.
        server = await Server.start(server_args(args.model, CONFIGS["launcher"]))
        embeds = {"prompt": "x", "prompt_embeds": "AA"}
        for refused in (embeds, {**embeds, "echo": True}, {**embeds, "prompt_logprobs": 1}, {**embeds, "suffix": "s"},
                        *({"prompt": prompt, "suffix": "s"} for prompt in ("x", ["x"], [1], [[1]], [])),
                        {"prompt": "x", "suffix": "s", "echo": True}, {"prompt": "x", "suffix": "s", "truncate_prompt_tokens": 3},
                        {"prompt": "x", "mm_processor_kwargs": {"image": {"a": 1}}}):
            sent = json.dumps(refused)
            exchange = server.request("POST", "/v1/completions", [json_type], sent.encode())
            await exchange.finish()
            out.write({"origins": ["*"], "key": None, "method": "POST", "path": "/v1/completions", "sent_headers": [json_type], "body": sent,
                       **exchange.response(all_headers=True)})
        # An engine that died.
        server = await Server.start(server_args(args.model, CONFIGS["launcher"]))
        exchange = server.request("POST", "/v1/completions", [json_type], body.encode())
        await server.settle(lambda: len(server.core.requests) == 1)
        streamed = server.request("POST", "/v1/completions", [json_type], json.dumps({"prompt": [1], "stream": True}).encode())
        await server.settle(lambda: len(server.core.requests) == 2)
        chat = server.request("POST", "/v1/chat/completions", [json_type],
                              json.dumps({"messages": [{"role": "user", "content": "x"}], "stream": True}).encode())
        await server.settle(lambda: len(server.core.requests) == 3)
        from vllm.v1.engine.exceptions import EngineDeadError

        server.core.resources.engine_dead = True
        server.core.outputs.put_nowait(EngineDeadError())
        for name, e in (("running", exchange), ("running-stream", streamed), ("running-chat-stream", chat)):
            await e.finish()
            out.write({"dead": name, **e.response(all_headers=True)})
        for method, path, sent in (("GET", "/health", b""), ("POST", "/v1/completions", body.encode()),
                                   ("POST", "/v1/completions", json.dumps({"prompt": [1], "stream": True}).encode()),
                                   ("GET", "/v1/models", b""), ("POST", "/tokenize", b'{"prompt": "x"}'),
                                   # What is wrong with a request shows only as far as it is looked at.
                                   ("POST", "/v1/completions", b'{"prompt": [300000]}'), ("POST", "/v1/completions", b'{"prompt": "x", "model": "y"}'),
                                   ("POST", "/v1/completions", b'{"prompt": "x", "n": -1}'),
                                   ("POST", "/v1/chat/completions", b'{"messages": [{"role": "user", "content": "x"}], "stream": true}'),
                                   ("POST", "/v1/chat/completions", b'{"messages": [{"role": "user", "content": "x"}], "model": "y"}'),
                                   ("POST", "/v1/chat/completions", b'{"messages": [{"role": "user", "content": "x"}], "tool_choice": "auto", "tools": [{"type": "function", "function": {"name": "f"}}]}'),
                                   ("POST", "/v1/chat/completions", b'{"messages": [{"role": "user", "content": "x"}], "temperature": -1}'),
                                   ("POST", "/v1/chat/completions", b'{"messages": []}')):
            e = server.request(method, path, [json_type], sent)
            await e.finish()
            out.write({"dead": "later", "method": method, "path": path, "body": sent.decode(), **e.response(all_headers=True)})
        out.close()

    asyncio.run(run())


# ----------------------------------------------------------------- images


def picture(rng, w, h, kind="PNG", shades=True):
    """A small file with some shades."""
    import io

    import numpy as np
    from PIL import Image

    y, x = np.mgrid[0:h, 0:w]
    a, b, c = (rng.randrange(1, 9) if shades else 0 for _ in range(3))
    pixels = np.stack([(x * a) // 4 + y, (y * b) // 3, (x + y) // c], axis=-1) if shades else np.full((h, w, 3), 99)
    buffer = io.BytesIO()
    Image.fromarray(pixels.astype(np.uint8), "RGB").save(buffer, kind)
    return buffer.getvalue()


def data_url(data, kind="png"):
    import base64

    return f"data:image/{kind};base64," + base64.b64encode(data).decode()


def image_bodies(rng, site, count):
    """path, body"""
    from image_urls import whole

    good = [data_url(picture(rng, w, h)) for w, h in ((32, 32), (1, 1), (28, 28), (64, 64), (100, 40), (33, 500), (640, 480), (300, 2), (257, 255), (900, 5))]
    good += [data_url(picture(rng, 200, 150, kind), kind) for kind in ("JPEG", "WEBP", "GIF", "BMP")]
    good += [data_url(picture(rng, 2000, 1500, "JPEG"), "jpeg"), data_url(picture(rng, 90, 3000, "JPEG"), "jpeg")]
    small = [data_url(picture(rng, 8 + i, 9)) for i in range(5)]
    site.answers["ok"] = [[whole(picture(rng, 120, 90))]]
    site.answers["gone"] = [[whole(b"", status="404 x")]]
    site.answers["down"] = [[whole(b"", status="503 so sorry")]]
    site.answers["text"] = [[whole(b"<html></html>")]]
    site.answers["there"] = [["HTTP/1.1 302 x\r\nLocation: ../ok/x\r\nContent-Length: 0\r\n\r\n"]]
    good += ["http://{base}/ok/a.png", "http://{base}/there/b?c=d", "HTTP://{base}/ok/a b"]
    flat = picture(rng, 30, 30)
    bad = ["", None, "x", "http://", "file:///etc/hosts", "ftp://{base}/a", "data:", "data:image/png,abc", "data:image/png;base64,*", "data:image/png;base64,AA==", data_url(b"<html></html>"), data_url(flat[:-40]),
           data_url(flat[:60]), data_url(picture(rng, 2010, 10)), data_url(picture(rng, 1, 201)), "http://{base}/gone/x", "http://{base}/down/x", "http://{base}/text/x", "http://127.0.0.1:1/x", "http://127.0.0.1:99999/x",
           "http://127.0.0.1/a\nb c", "http://[::1", "http://a\tb/"]
    word = lambda: " ".join(rng.choice(("Was", "ist", "das", "?", "Bild", "\n", "a", "<|image_pad|>", "Ä")) for _ in range(rng.randrange(1, 9)))

    def image(url):
        k = rng.random()
        if k < 0.7:
            part = {"type": "image_url", "image_url": {"url": url}}
        elif k < 0.8:
            part = {"type": "image_url", "image_url": {"url": url, "detail": rng.choice(("auto", "low", "high"))}}
        elif k < 0.9:
            part = {"type": "input_image", "image_url": url, "detail": "auto"}
        elif k < 0.91:
            part = {"type": "input_image", "image_url": url}
        elif k < 0.93:
            return {"type": "image_url", "image_url": None, "uuid": "u1"}
        else:
            part = {"image_url": url}
        if rng.random() < 0.05:
            part["uuid"] = rng.choice(("u1", "u2"))
        return part

    def content(share):
        parts = []
        for _ in range(rng.choice((1, 1, 2, 2, 3, 4))):
            if rng.random() < 0.5:
                parts.append({"type": "text", "text": word()})
            else:
                parts.append(image(rng.choice(bad if rng.random() < share else good)))
        return parts

    for number in range(count):
        share = rng.choice((0, 0, 0, 0.3, 1))
        roles = rng.choice((["user"], ["user"], ["system", "user"], ["user", "assistant", "user"], ["user", "assistant", "user", "assistant"], ["user", "tool", "user"]))
        messages = []
        for role in roles:
            message = {"role": role, "content": content(share) if role == "user" or rng.random() < 0.2 else word()}
            if role == "tool":
                message["tool_call_id"] = "t"
            messages.append(message)
        body = {"messages": messages}
        path = "/tokenize" if rng.random() < 0.3 else "/v1/chat/completions"
        if path != "/tokenize":
            if rng.random() < 0.35:
                body["truncate_prompt_tokens"] = rng.choice((-1, 1, 5, 20, 70, 100, 200, 400, 1000, 3000, MAX_LEN, MAX_LEN + 1))
                if rng.random() < 0.4:
                    body["truncation_side"] = rng.choice(("left", "right"))
            if rng.random() < 0.3:
                body[rng.choice(("max_tokens", "max_completion_tokens"))] = rng.choice((0, 1, 9, MAX_LEN - 300, MAX_LEN - 60, MAX_LEN - 1, MAX_LEN))
            if rng.random() < 0.1:
                body["echo"] = True
            if rng.random() < 0.2:
                body["stream"] = True
        if rng.random() < 0.1:
            body["add_generation_prompt"] = False
        if rng.random() < 0.1:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        yield path, body
    # What the reference looks at only when it reads the part.
    fine = small[0]
    marks = (None, {}, {"mode": "explicit"}, {"mode": "x", "ttl": 5}, {"mode": "explicit", "ttl": "30m"}, {"mode": "explicit", "ttl": "1h"}, 5)
    odd = []
    for kind in ("image_url", "video_url", "audio_url"):
        inner = [None, fine, 5, [], {}, {"url": None}, {"url": 5}, {"url": ""}, {"url": fine}, {"url": fine, "extra": 1}, {"detail": "auto"}, {"url": 5, "detail": "x"}]
        inner += [{"url": fine, "detail": detail} for detail in ("auto", "low", "high", "original", "x", None, 5)]
        odd += [{"type": kind, kind: value} for value in inner] + [{kind: value} for value in inner] + [{"type": kind, kind: value, "uuid": "u"} for value in inner]
        odd += [{"type": kind}, {"type": kind, "uuid": "u"}, {"type": kind, kind: {"url": 5}, "prompt_cache_breakpoint": 5}]
        odd += [{"type": kind, kind: {"url": fine}, "prompt_cache_breakpoint": mark} for mark in marks]
    for value in (None, fine, "", 5, {"url": fine}):
        odd += [{"type": "input_image", "image_url": value, **more} for more in (
            {}, {"detail": "auto"}, {"detail": "original"}, {"detail": "x"}, {"detail": None}, {"detail": "auto", "file_id": "f"}, {"detail": "auto", "file_id": 5}, {"detail": 5, "file_id": 5}, {"uuid": "u"})]
    odd += [{"type": "input_image", "image_url": fine, "detail": "low", "prompt_cache_breakpoint": mark} for mark in marks]
    odd += [{"type": "input_image", "detail": "auto"}, {"type": "input_image", "detail": "auto", "file_id": "f"}, {"type": "input_image"}]
    for part in odd:
        yield "/tokenize", {"messages": [{"role": "user", "content": [part]}]}
    good_part = {"type": "image_url", "image_url": {"url": fine}}
    video = {"type": "video_url", "video_url": {"url": "x"}}
    for parts in ([good_part, odd[5]], [odd[5], video], [video, odd[5]], [{"type": "image_url", "image_url": {"url": "x"}}, odd[5]], [good_part, video], [good_part] * 64 + [odd[5]], [good_part] * 65 + [odd[5]]):
        yield "/tokenize", {"messages": [{"role": "user", "content": parts}]}
    # Token ids from another server count only for messages of text.
    ids = {"kv_transfer_params": {"prompt_token_ids": [5, 6, 7]}}
    text_part = {"type": "text", "text": "a"}
    mixed = ([good_part], [text_part], [text_part, good_part], [{"image_url": fine}], [{"type": "image_url", "image_url": None, "uuid": "u"}],
             [{**text_part, "image_url": None}], [{"type": "input_text", "text": "b"}], [{"type": "refusal", "refusal": "c"}],
             [{"type": "tool_reference", "name": "d"}], ["e"], "f", [{"text": "g"}], [])
    for content in mixed:
        for more in ({}, {"echo": True}, {"add_generation_prompt": False}):
            for path in ("/v1/chat/completions", "/tokenize"):
                yield path, {"messages": [{"role": "user", "content": content}], **ids, **more}
                yield path, {"messages": [{"role": "user", "content": content}, {"role": "assistant", "content": "h"}], **ids, **more}
    # Parts with nothing in them, with a type that does not fit their key, and
    # forms of reasoning and of calls that only the reading of a chat refuses.
    keys = {"text": "text", "input_text": "text", "output_text": "text", "refusal": "refusal", "thinking": "thinking", "tool_reference": "name",
            "prompt_embeds": "data", "image_embeds": "image_embeds", "audio_embeds": "audio_embeds", "video_embeds": "video_embeds", "input_audio": "input_audio"}
    empty = [{"type": kind, **more} for kind, key in keys.items() for more in ({}, {key: None}, {key: ""}, {key: "AA"}, {key: 5}, {key: "AA", "uuid": "u"}, {key: None, "uuid": "u"})]
    empty += [{**kind, "audio_embeds": "AA", **more} for kind in ({}, {"type": None}, {"type": "video_embeds"}, {"type": "audio_embeds"}, {"type": "x"}, {"type": "text"})
              for more in ({}, {"uuid": "u"}, {"video_embeds": "AA"}, {"video_embeds": "AA", "uuid": "u"}, {"tool_reference": 1, "name": "f", "uuid": "u"}, {"image_url": None, "uuid": "u"})]
    # Of a URL that is null, the check of the request reads nothing else.
    empty += [{"type": kind, kind: {"url": None, **more}} for kind in ("image_url", "video_url", "audio_url")
              for more in ({}, {"detail": "auto"}, {"detail": "original"}, {"detail": "x"}, {"detail": None}, {"detail": 5}, {"extra": 1})]
    for part in empty:
        for role in ("user", "assistant"):
            yield "/tokenize", {"messages": [{"role": role, "content": [part]}]}
    for field in ("reasoning", "reasoning_content"):
        for value in ({"type": "prompt_embeds"}, {"type": "prompt_embeds", "data": None}, {"type": "prompt_embeds", "data": ""}, {"type": "prompt_embeds", "data": "AA"},
                      {"type": "text", "text": "x"}, {"type": "text"}, {"data": "AA"}, {}, [{"type": "text", "text": "x"}], "x", "", None, 5):
            yield "/tokenize", {"messages": [{"role": "assistant", "content": "a", field: value}, {"role": "user", "content": "b"}]}
    function = {"name": "f", "arguments": "{\"a\": 1}"}
    for calls in ([{"id": "1", "function": function}], [{"id": "1", "type": "function", "function": function}], [{"id": "1", "type": None, "function": function}],
                  [{"id": "1", "type": "custom", "function": function}], [{"id": "1", "type": "function"}], [{"id": "1", "type": "function", "function": None}],
                  [{"id": "1", "type": "custom", "custom": {"name": "f", "input": "x"}}], [{"type": "function", "function": function}], [{}], ["x"], [None], [], None, "x", "", 5, {},
                  {"function": function}, [{"id": "1", "type": "function", "function": function}, {"id": "2", "function": {"name": "g"}}]):
        for role in ("assistant", "user", "tool"):
            for more in ({}, {"tool_call_id": "1"}):
                yield "/tokenize", {"messages": [{"role": "user", "content": "a"}, {"role": role, "content": "b", "tool_calls": calls, **more}, {"role": "tool", "tool_call_id": "1", "content": "c"}]}
    # Truncated from the left, a prompt can lose its placeholders and keep a
    # text that looks like one.
    look = "<|image_pad|>"
    for text in (look, f"a{look}b", f"ab {look} {look}Ä c", f"<|im_end|>{look} <|vision_start|>x", f"{look} Ä🎉 " * 3, "<|image_pad"):
        for images in (1, 2):
            for limit in (12, 14, 17, 20, 30, 80, 100, 200):
                yield "/v1/chat/completions", {"messages": [
                    {"role": "user", "content": [*({"type": "image_url", "image_url": {"url": url}} for url in small[:images]), {"type": "text", "text": text}]}],
                    "truncate_prompt_tokens": limit}
    # The same with room for the images there.
    for side, images, looks in itertools.product(("left", "right"), (1, 2, 3), (1, 2, 3, 4)):
        parts = [{"type": "image_url", "image_url": {"url": url}} for url in small[:images]]
        text = " y ".join([look] * looks)
        filler = "x " * 1100
        parts = [*parts, {"type": "text", "text": filler + text}] if side == "left" else [{"type": "text", "text": text + filler}, *parts]
        for limit in (700, 1000):
            yield "/v1/chat/completions", {"messages": [{"role": "user", "content": parts}], "truncate_prompt_tokens": limit, "truncation_side": side}
    many = lambda n: [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": small[i % 5]}} for i in range(n)]}]
    for n in (63, 64, 65):
        for path in ("/tokenize", "/v1/chat/completions"):
            yield path, {"messages": many(n)}
    # 1 024 tokens each: near the end of the context
    large = {"type": "image_url", "image_url": {"url": data_url(picture(rng, 1024, 1024, shades=False))}}
    full = [{"role": "user", "content": [large] * 64}]
    for n in (190000, 196600, 196650, 196700, 197000):
        yield "/v1/chat/completions", {"messages": [*full, {"role": "user", "content": "x " * n}]}
    yield "/v1/chat/completions", {"messages": full, "max_tokens": MAX_LEN - 64 * 1024}
    yield "/v1/chat/completions", {"messages": full, "max_tokens": MAX_LEN - 60 * 1024}
    ids = {"kv_transfer_params": {"prompt_token_ids": [5, 6, 7]}}
    for path in ("/tokenize", "/v1/chat/completions"):
        yield path, {"messages": many(1), **ids}
        yield path, {"messages": many(1), "mm_processor_kwargs": {"size": {"shortest_edge": 65536, "longest_edge": 262144}}}
        yield path, {"messages": many(1), "media_io_kwargs": {"image": {"image_mode": "L"}}}


def packed(ids):
    """Runs of the same id as [id, count]."""
    from itertools import groupby

    out = []
    for token, run in groupby(ids):
        count = len(list(run))
        out += [[token, count]] if count > 3 else [token] * count
    return out


def part_images(args):
    import hashlib
    import os
    import tempfile

    from image_urls import Site

    def feature(item):
        made = [item.modality, item.mm_position.offset, item.mm_position.length]
        for name, field in sorted(item.data.items()):
            value = field.data
            made.append([name, str(value.dtype).removeprefix("torch."), list(value.shape), hashlib.sha256(value.contiguous().numpy().tobytes()).hexdigest() if value.numel() > 9 else value.tolist()])
        return made

    async def run():
        rng = random.Random("images")
        out = Out(args.out / "images.jsonl")
        # Without its pauses the reference gives the same answers sooner.
        os.environ["VLLM_MEDIA_FETCH_MAX_RETRIES"] = "1"
        json_type = ("content-type", "application/json")
        with tempfile.TemporaryDirectory() as place:
            site = await Site.start(Path(place))
            for domains in (None, ["localhost", "a.test"]):
                extra = [*CONFIGS["launcher"], "--mm-processor-cache-gb", "0"]
                if domains:
                    extra += ["--allowed-media-domains", *domains]
                server = await Server.start(server_args(args.model, extra))
                # A generator: the answers of the site come with the first body.
                bodies = list(image_bodies(rng, site, args.count if domains is None else 40))
                out.write({"names": (NAME,), "fingerprint": server.fingerprint, "root": args.model, "domains": domains or [],
                           "answers": {case: answers[0][0] for case, answers in site.answers.items()}})
                for path, body in bodies:
                    raw = json.dumps(body, ensure_ascii=False)
                    if domains and "http://" not in raw.lower():
                        continue
                    server.core.requests.clear()
                    exchange = server.request("POST", path, [json_type], site.real(raw).encode())
                    while not exchange.task.done() and not server.core.requests:
                        await asyncio.sleep(0.001)
                    case = {"path": path, "body": raw}
                    if server.core.requests:
                        request = server.core.requests[0]
                        case["accepted"] = {"prompt": packed(request.prompt_token_ids), "max_tokens": request.sampling_params.max_tokens, "features": [feature(item) for item in request.mm_features or []]}
                        exchange.gone.set()
                        exchange.task.cancel()
                        await asyncio.gather(exchange.task, return_exceptions=True)
                        await server.settle()
                    else:
                        await exchange.finish()
                        made = exchange.response()
                        made["chunks"] = [site.named(text) for _, text in made["chunks"]]
                        if case["path"] == "/tokenize" and made["status"] == 200:
                            answer = json.loads(made.pop("chunks")[0])
                            made["tokens"] = [answer["count"], packed(answer["tokens"])]
                        case |= made
                    out.write(case)
                    kind = case.get("status", "accepted")
                    print("images", path, kind, ascii(case.get("chunks", ""))[:300] if kind != 200 else "")
        out.close()

    asyncio.run(run())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--part", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--count", type=int, default=2500)
    p.add_argument("--draft", help="the draft model, for `serve-drafts`")
    args = p.parse_args()
    kind, _, name = args.part.partition("-")
    if kind == "schema":
        part_schema(args)
    elif kind == "numbers":
        part_numbers(args)
    elif kind == "check":
        part_check(args, name)
    elif kind == "serve":
        part_serve(args, name, args.count)
    elif kind == "long":
        part_long(args)
    elif kind == "images":
        args.count = min(args.count, 600)
        part_images(args)
    else:
        assert kind == "misc", args.part
        part_misc(args)
    sys.stdout.flush()


if __name__ == "__main__":
    assert png
    main()
