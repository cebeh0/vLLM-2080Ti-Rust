# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Detokenizer and output goldens (Phase 5, building block 8).

Runs the reference's `OutputProcessor` with its slow incremental detokenizer,
its logprobs processor and its per-request queue on the CPU, against engine
outputs made up here, and the helpers of the completions and chat routes that
turn a request's output into a response. The parts run on their own, so
`output.sh` starts them side by side:

  text      OUT/text.jsonl      detokenizer: any token ids, flags, prompts
  stop      OUT/stop.jsonl      stop strings, several tokens per step, n > 1,
                                aborts, stream interval, slow readers
  logprobs  OUT/logprobs.jsonl  sample and prompt logprobs, response formats
  words     OUT/words.jsonl     `bad_words` -> token ids, or the error
            OUT/format.json     usage, finish reasons, checks on `stop`

A case of the first three is a list of events. `step` holds what the engine
core returns and the requests the processor then asks it to abort; `abort`
the requests a client gives up; `read` what the reader of one request gets
from its queue, which merges the outputs it has not read yet.

Not recorded because no route serves them: the rank of a sampled token, the
cumulative logprob, and the outputs' copy of the prompt.

Test-time only; the Rust runtime does not use Python.
"""
import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from text import SEED, Out, dump, error, load_tokenizer, random_text  # noqa: E402

TOP = 248320
STOP_TOKENS = (248046, 248044)
DETOKENIZER = "SlowIncrementalDetokenizer"


class Tokens:
    """Random token sequences of several kinds."""

    def __init__(self, tok, rng):
        self.tok, self.rng, self.specials = tok, rng, list(tok.special_tokens)
        self.single = [tok.model.encode_single_token(bytes([b])) for b in range(256)]
        self.added = sorted(tok.added_tokens_decoder)
        self.skipped = tok.all_special_ids

    def piece(self, kind):
        rng = self.rng
        n = rng.randrange(1, 9)
        if kind == "text":
            return self.tok.encode(random_text(rng, self.specials), add_special_tokens=False)[: 3 * n]
        if kind == "bytes":  # multi-byte characters, one token per byte
            text = "".join(rng.choice("éß中文😀👩\u0301\u200da Z\n") for _ in range(n))
            return [self.single[b] for b in text.encode()]
        if kind == "broken":  # the same with a byte lost
            ids = self.piece("bytes")
            del ids[rng.randrange(len(ids))]
            return ids
        if kind == "noise":
            return [self.single[rng.randrange(256)] for _ in range(n)]
        if kind == "any":
            return [rng.randrange(TOP) for _ in range(n)]
        if kind == "special":
            return [
                rng.choice((rng.choice(self.added), rng.choice(self.skipped),
                            rng.randrange(TOP - 290, TOP)))
                for _ in range(rng.randrange(1, 4))
            ]
        assert kind == "outside", kind
        return [TOP + rng.randrange(1000)]

    KINDS = ("text", "text", "bytes", "broken", "noise", "any", "special")

    def sequence(self, low, high, kinds=KINDS):
        ids = []
        length = self.rng.randrange(low, high)
        while len(ids) < length:
            ids += self.piece(self.rng.choice(kinds))
        return ids[:length]


def make_request(spec, tok):
    from vllm.sampling_params import RequestOutputKind, SamplingParams
    from vllm.v1.engine import EngineCoreRequest

    params = SamplingParams(
        n=spec["n"], stop=list(spec["stop"]), min_tokens=spec["min_tokens"], max_tokens=10000,
        include_stop_str_in_output=spec["include"], skip_special_tokens=spec["skip"],
        spaces_between_special_tokens=spec["spaces"], logprobs=spec["logprobs"],
        prompt_logprobs=spec["prompt_logprobs"], stream_interval=spec["interval"],
        seed=5 if spec["n"] > 1 else None,
        output_kind=RequestOutputKind.DELTA if spec["stream"] else RequestOutputKind.FINAL_ONLY,
    )
    return EngineCoreRequest(
        request_id=spec["id"], external_req_id="x-" + spec["id"],
        prompt_token_ids=list(spec["prompt"]), mm_features=None, sampling_params=params,
        pooling_params=None, arrival_time=0.0, lora_request=None, cache_salt=None,
        data_parallel_rank=None,
    )


def entries(row, num):
    """The dict of a position: the sampled token first, then the top ones."""
    ids, lps, _ = row
    cut = len(ids) if num == -1 else num + 1
    return [[t, lp] for t, lp in dict(zip(ids[:cut], lps[:cut])).items()]


class Processor:
    """`AsyncLLM` around the output processor: adds requests, feeds the engine
    core's outputs, and reads the requests' queues."""

    def __init__(self, tok):
        from vllm.v1.engine.output_processor import OutputProcessor

        self.tok = tok
        self.op = OutputProcessor(tok, log_stats=False, stream_interval=1)
        self.queues, self.events, self.children = {}, [], {}
        self.specs = {}

    def add(self, spec):
        """`AsyncLLM.add_request`; returns the engine's request ids."""
        from copy import copy

        from vllm.v1.engine.output_processor import RequestOutputCollector
        from vllm.v1.engine.parallel_sampling import ParentRequest

        request = make_request(spec, self.tok)
        params = request.sampling_params
        queue = RequestOutputCollector(params.output_kind, request.request_id)
        self.queues[spec["id"]], self.specs[spec["id"]] = queue, spec
        if spec["n"] == 1:
            self.op.add_request(request, None, None, 0, queue)
            self.children[spec["id"]] = [spec["id"]]
            return
        parent = ParentRequest(request)
        ids = []
        for i in range(spec["n"]):
            child_id, child_params = parent.get_child_info(i)
            assert child_params.seed == 5 + i
            child = copy(request)
            child.request_id, child.sampling_params = child_id, child_params
            self.op.add_request(child, None, parent, i, queue)
            ids.append(child_id)
        self.children[spec["id"]] = ids

    def step(self, outputs):
        import numpy as np
        import torch
        from vllm.v1.engine import EngineCoreOutput, FinishReason
        from vllm.v1.metrics.stats import PrefillStats
        from vllm.v1.outputs import LogprobsLists, LogprobsTensors

        ecos, log = [], []
        for o in outputs:
            spec = o["spec"]
            eco = EngineCoreOutput(
                request_id=o["id"], new_token_ids=list(o["tokens"]),
                finish_reason=None if o["finish"] is None else FinishReason[o["finish"].upper()],
                stop_reason=o["stop"],
            )
            item = {k: o[k] for k in ("id", "tokens", "finish", "stop")}
            if o.get("rows") is not None:
                ids, lps, ranks = zip(*o["rows"])
                eco.new_logprobs = LogprobsLists(
                    np.array(ids, dtype=np.int64), np.array(lps, dtype=np.float64),
                    np.array(ranks, dtype=np.int64),
                )
                item["logprobs"] = [entries(row, spec["logprobs"]) for row in o["rows"]]
            if o.get("prompt_rows") is not None:
                ids, lps, ranks = zip(*o["prompt_rows"])
                eco.new_prompt_logprobs_tensors = LogprobsTensors(
                    torch.tensor(ids, dtype=torch.int64), torch.tensor(lps, dtype=torch.float32),
                    torch.tensor(ranks, dtype=torch.int64),
                )
                item["prompt_logprobs"] = {
                    "width": len(ids[0]), "ids": [t for row in ids for t in row],
                    # f32 bits: the port gets the tensor's values.
                    "logprobs": np.array(lps, dtype=np.float32).view(np.uint32).ravel().tolist(),
                    "ranks": list(ranks),
                }
            if o.get("cached") is not None:
                prompt, hit, cached = o["cached"]
                stats = PrefillStats()
                stats.set(prompt, hit, 0)
                stats.finalize(cached)
                eco.prefill_stats = stats
                item["prefill"] = [stats.num_cached_tokens, stats.num_cache_creation_tokens]
            ecos.append(eco)
            log.append(item)
        result = self.op.process_outputs(ecos)
        assert not result.request_outputs
        self.events.append({"ev": "step", "outputs": log, "to_abort": result.reqs_to_abort})

    def abort(self, ids):
        aborted = self.op.abort_requests(ids, internal=True)
        # A parent's children are a set in the reference.
        self.events.append({"ev": "abort", "ids": ids, "aborted": sorted(aborted)})

    def running(self, engine_id):
        return self.op.has_request(engine_id)

    def read(self, rid, formats=None):
        out = self.queues[rid].get_nowait()
        if out is None:
            self.events.append({"ev": "read", "req": rid, "out": None})
            return
        assert out.request_id == "x-" + rid

        def position(entry, ranks):
            if entry is None:
                return None
            return [[t, lp.logprob, *([lp.rank] if ranks else []), lp.decoded_token]
                    for t, lp in entry.items()]

        item = {
            "finished": out.finished, "cached": out.num_cached_tokens,
            "created": out.num_cache_creation_tokens,
            "outputs": [
                {
                    "index": c.index, "text": c.text, "tokens": list(c.token_ids),
                    "finish": c.finish_reason, "stop": c.stop_reason,
                    **({} if c.logprobs is None else
                       {"logprobs": [position(p, False) for p in c.logprobs]}),
                }
                for c in out.outputs
            ],
        }
        # Before the formats: `clamp_prompt_logprobs` changes the entries.
        if out.prompt_logprobs is not None:
            item["prompt_logprobs"] = [position(p, True) for p in out.prompt_logprobs]
        event = {"ev": "read", "req": rid, "out": item}
        if formats is not None:
            event["formats"] = formats(self.specs[rid], out)
        self.events.append(event)


def spec_of(rid, prompt, **fields):
    spec = {"id": rid, "prompt": prompt, "n": 1, "stream": True, "interval": None, "stop": [],
            "include": False, "min_tokens": 0, "skip": True, "spaces": True, "logprobs": None,
            "prompt_logprobs": None}
    assert set(fields) <= set(spec), fields
    return {**spec, **fields}


def case_of(proc):
    return {"requests": list(proc.specs.values()), "events": proc.events}


# ------------------------------------------------------------------ text


def part_text(args):
    tok = load_tokenizer(args.model)
    rng = random.Random(SEED + 81)
    gen = Tokens(tok, rng)
    out = Out(args.out / "text.jsonl")
    for case in range(6000):
        kinds = Tokens.KINDS
        if case % 5 == 0:
            kinds += ("outside",)
        elif case % 5 == 1:
            kinds = ("bytes", "special")
        spec = spec_of("r", gen.sequence(1, rng.choice((3, 8, 20))), skip=rng.random() < 0.6,
                       spaces=rng.random() < 0.6)
        ids = gen.sequence(1, 40, kinds)
        out.write({"prompt": spec["prompt"], "ids": ids, "skip": spec["skip"],
                   "spaces": spec["spaces"], "deltas": deltas_of(tok, spec, ids)})
    # The prompt ends inside a character, with special tokens in between:
    # skipped ones still count among the prompt tokens that are looked at.
    for _ in range(500):
        char = [gen.single[b] for b in rng.choice("😀👩中文é").encode()]
        cut = rng.randrange(1, len(char))
        prompt = char[:cut]
        for _ in range(rng.randrange(0, 7)):
            prompt.insert(rng.randrange(1, len(prompt) + 1), rng.choice(gen.skipped))
        spec = spec_of("r", gen.sequence(1, 6) + prompt, skip=rng.random() < 0.8,
                       spaces=rng.random() < 0.6)
        ids = char[cut:] + gen.sequence(1, 6)
        out.write({"prompt": spec["prompt"], "ids": ids, "skip": spec["skip"],
                   "spaces": spec["spaces"], "deltas": deltas_of(tok, spec, ids)})
    out.close()


def deltas_of(tok, spec, ids):
    """The text each token adds, without stop strings."""
    from vllm.v1.engine.detokenizer import IncrementalDetokenizer

    detok = IncrementalDetokenizer.from_new_request(tok, make_request({**spec, "stop": []}, tok))
    assert type(detok).__name__ == DETOKENIZER
    deltas = []
    for t in ids:
        assert detok.update([t], False) is None
        deltas.append(detok.get_next_output_text(False, True))
    assert "".join(deltas) == detok.output_text
    return deltas


# ------------------------------------------------------------------ stop


def steps_of(rng, ids, most):
    """`ids` cut into the tokens of single steps."""
    cut = []
    while ids:
        n = rng.randrange(1, most + 1)
        cut.append(ids[:n])
        ids = ids[n:]
    return cut


def pick_stops(rng, text):
    """Up to four stop strings, mostly pieces of the text to come."""
    stops = []
    for _ in range(rng.choice((0, 1, 1, 1, 2, 2, 3, 4))):
        if text and rng.random() < 0.85:
            at = rng.randrange(len(text))
            at = max(at, rng.randrange(len(text)))  # rather late in the text
            stops.append(text[at : at + rng.choice((1, 2, 3, 5, 9, 16))])
        else:
            stops.append(rng.choice(("never", "\n\n", " ", "\ufffd", "<|im_end|>", "é中")))
    if stops and rng.random() < 0.3:  # one inside another: the earliest end wins
        stops.append(rng.choice((stops[0][:-1], stops[0][1:], stops[0] + "x")) or "x")
    return [s for s in stops if s][:4]


def finish_of(rng, ids):
    """How the engine ends a request, and its last token."""
    kind = rng.choice(("length", "eos", "token", "repetition", "error", "length", "eos"))
    if kind == "eos":
        return "stop", None, ids + [STOP_TOKENS[0]]
    if kind == "token":
        t = rng.choice((STOP_TOKENS[1], ids[-1]))
        return "stop", t, ids[:-1] + [t]
    if kind == "repetition":
        return "repetition", "repetition_detected", ids
    return kind, None, ids


def part_stop(args):
    tok = load_tokenizer(args.model)
    rng = random.Random(SEED + 82)
    gen = Tokens(tok, rng)
    out = Out(args.out / "stop.jsonl")
    seen = {}
    for case in range(4000):
        proc = Processor(tok)
        plans = {}  # engine request id -> (steps, finish, stop)
        for r in range(rng.choice((1, 1, 2, 3))):
            n = rng.choice((1, 1, 1, 2, 4))
            spec = spec_of(
                f"r{r}", gen.sequence(1, 12), n=n, stream=rng.random() < 0.65,
                interval=rng.choice((None, None, None, 1, 2, 5)), include=rng.random() < 0.4,
                min_tokens=rng.choice((0, 0, 0, 1, 5, 12, 60)), skip=rng.random() < 0.7,
                spaces=rng.random() < 0.7,
            )
            sequences = [gen.sequence(1, 45, ("text", "text", "text", "bytes", "broken",
                                              "special", "any")) for _ in range(n)]
            spec["stop"] = pick_stops(rng, "".join(deltas_of(tok, spec, sequences[0])))
            proc.add(spec)
            most = rng.choice((1, 1, 1, 4, 9))
            for engine_id, ids in zip(proc.children[spec["id"]], sequences):
                finish, stop, ids = finish_of(rng, ids)
                plans[engine_id] = [spec, steps_of(rng, ids, most), finish, stop, True]
        slow = rng.random() < 0.4
        while plans:
            outputs = []
            for engine_id in [e for e in plans if rng.random() < 0.8]:
                spec, steps, finish, stop, first = plans[engine_id]
                tokens = steps.pop(0)
                outputs.append({
                    "spec": spec, "id": engine_id, "tokens": tokens,
                    "finish": finish if not steps else None, "stop": stop if not steps else None,
                    "cached": (len(spec["prompt"]), rng.randrange(len(spec["prompt"]) + 1),
                               rng.randrange(40)) if first else None,
                })
                plans[engine_id][4] = False
                if not steps:
                    del plans[engine_id]
            proc.step(outputs)
            for engine_id in proc.events[-1]["to_abort"]:
                # The engine's next step may still hold a token of it.
                if rng.random() < 0.5:
                    plans.pop(engine_id, None)
            if rng.random() < 0.02:
                rid = rng.choice(list(proc.specs))
                proc.abort([rid])
            for rid in proc.specs:
                if not slow or rng.random() < 0.25:
                    proc.read(rid)
        for rid in proc.specs:
            proc.read(rid)
        assert not proc.op.has_unfinished_requests() and not proc.op.parent_requests
        for e in proc.events:
            if e["ev"] == "read" and e["out"] is not None:
                for c in e["out"]["outputs"]:
                    kind = "stop string" if isinstance(c["stop"], str) and c["finish"] == "stop" \
                        else c["finish"]
                    seen[kind] = seen.get(kind, 0) + 1
        out.write(case_of(proc))
    print("finish reasons", seen)
    out.close()


# -------------------------------------------------------------- logprobs


def logprob_row(rng, gen, token, width):
    """A row as the sampler returns it: the sampled token, then the top ones."""
    top = [rng.choice((rng.choice(gen.single), rng.randrange(TOP), rng.randrange(1000)))
           for _ in range(4 * width)]
    top = list(dict.fromkeys(top))[: width - 1]
    values = sorted((-rng.random() * 12 for _ in top), reverse=True)
    if top and rng.random() < 0.6:
        at = rng.randrange(len(top))
        if token not in top:
            top[at] = token
        else:
            at = top.index(token)
        rank, value = at + 1, values[at]
    else:
        rank, value = rng.randrange(width, 5000), rng.choice((-15.5, -1e-05, -9999.5, 0.0))
    if top and rng.random() < 0.1 and token != top[-1]:
        values[-1] = float("-inf")
    if token in top:
        # The rank counts tied logits in, the place among the top ones not.
        rank, value = top.index(token) + rng.choice((1, 1, 2)), values[top.index(token)]
    return [token] + top, [value] + values, rank


def part_logprobs(args):
    from vllm.entrypoints.generate.base.serving import clamp_prompt_logprobs
    from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
    from vllm.entrypoints.openai.completion.serving import OpenAIServingCompletion

    tok = load_tokenizer(args.model)
    rng = random.Random(SEED + 83)
    gen = Tokens(tok, rng)
    servers = {}
    for name, cls in (("completion", OpenAIServingCompletion), ("chat", OpenAIServingChat)):
        servers[name] = cls.__new__(cls)
        servers[name].return_tokens_as_token_ids = False

    def to_json(model):
        text = model.model_dump_json()
        assert text == model.model_dump_json(exclude_unset=True)
        return text

    def formats(spec, res):
        """What the routes make of the output, as JSON text."""
        made = []
        prompt = res.prompt_logprobs
        for c in res.outputs:
            if c.logprobs is None:
                continue
            as_id = rng.random() < 0.15
            offset = rng.choice((0, 0, 17))
            num = spec["logprobs"]
            top = rng.choice((None, num, num))
            chosen = [1] if rng.random() < 0.1 else None  # `logprob_token_ids`
            entry = {"index": c.index, "as_id": as_id, "offset": offset, "top": top,
                     "all": chosen is not None}
            entry["completion"] = to_json(servers["completion"]._create_completion_logprobs(
                token_ids=c.token_ids, top_logprobs=c.logprobs, num_output_top_logprobs=num,
                tokenizer=tok, logprob_token_ids=chosen, initial_text_offset=offset,
                return_as_token_id=as_id))
            entry["chat"] = to_json(servers["chat"]._create_chat_logprobs(
                token_ids=c.token_ids, top_logprobs=c.logprobs, tokenizer=tok,
                num_output_top_logprobs=top, logprob_token_ids=chosen,
                return_as_token_id=as_id))
            if prompt:
                entry["echo"] = to_json(servers["completion"]._create_completion_logprobs(
                    token_ids=[*res.prompt_token_ids, *c.token_ids],
                    top_logprobs=[*prompt, *c.logprobs], num_output_top_logprobs=num,
                    tokenizer=tok, logprob_token_ids=chosen, return_as_token_id=as_id))
            made.append(entry)
        out = {"choices": made}
        if prompt is not None:
            from vllm.entrypoints.openai.completion.protocol import CompletionResponseChoice

            choice = CompletionResponseChoice(index=0, text="",
                                              prompt_logprobs=clamp_prompt_logprobs(prompt))
            out["prompt"] = choice.model_dump_json(include={"prompt_logprobs"})
        return out

    out = Out(args.out / "logprobs.jsonl")
    for case in range(1500):
        proc = Processor(tok)
        n = rng.choice((1, 1, 1, 2))
        num = rng.choice((0, 0, 1, 3, 20, -1))
        prompt_num = rng.choice((None, None, None, 0, 1, 4, -1))
        prompt = gen.sequence(1, 14)
        spec = spec_of("r", prompt, n=n, logprobs=rng.choice((None, num, num, num)),
                       prompt_logprobs=prompt_num, stream=rng.random() < 0.6,
                       interval=rng.choice((None, None, None, 3)), include=rng.random() < 0.4,
                       skip=rng.random() < 0.7)
        sequences = [gen.sequence(1, 25) for _ in range(n)]
        if rng.random() < 0.4:
            spec["stop"] = pick_stops(rng, "".join(deltas_of(tok, spec, sequences[0])))
        proc.add(spec)
        most = rng.choice((1, 1, 1, 4))
        plans = {}
        for engine_id, ids in zip(proc.children["r"], sequences):
            finish, stop, ids = finish_of(rng, ids)
            plans[engine_id] = [steps_of(rng, ids, most), finish, stop, True]
        # A neighbour in the batch may have asked for more columns.
        width = 1 + (12 if num == -1 else num + rng.choice((0, 0, 2)))
        prompt_width = None if prompt_num is None else 1 + (9 if prompt_num == -1 else prompt_num)
        while plans:
            outputs = []
            for engine_id in list(plans):
                steps, finish, stop, first = plans[engine_id]
                tokens = steps.pop(0)
                item = {"spec": spec, "id": engine_id, "tokens": tokens,
                        "finish": finish if not steps else None,
                        "stop": stop if not steps else None}
                if spec["logprobs"] is not None:
                    item["rows"] = [logprob_row(rng, gen, t, width) for t in tokens]
                if first and prompt_width is not None and len(prompt) > 1:
                    item["prompt_rows"] = [logprob_row(rng, gen, t, prompt_width)
                                           for t in prompt[1:]]
                outputs.append(item)
                plans[engine_id][3] = False
                if not steps:
                    del plans[engine_id]
            proc.step(outputs)
            for engine_id in proc.events[-1]["to_abort"]:
                plans.pop(engine_id, None)
            if rng.random() < 0.7:
                proc.read("r", formats)
        proc.read("r", formats)
        out.write(case_of(proc))
    out.close()


# ----------------------------------------------------------------- words


def part_words(args):
    from types import SimpleNamespace

    from vllm.entrypoints.openai.chat_completion import serving as chat
    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionNamedFunction,
        ChatCompletionNamedToolChoiceParam,
    )
    from vllm.entrypoints.serve.engine.protocol import UsageInfo
    from vllm.entrypoints.serve.utils.tool_calls_utils import resolve_finish_reason
    from vllm.exceptions import VLLMValidationError
    from vllm.sampling_params import SamplingParams

    tok = load_tokenizer(args.model)
    rng = random.Random(SEED + 84)
    specials = Tokens(tok, rng).specials

    def encode(words):
        try:
            params = SamplingParams(bad_words=words)
            params.update_from_tokenizer(tok)
        except (ValueError, VLLMValidationError) as e:
            value = getattr(e, "value", None)
            return {"words": words, "error": {**error(e), "text": str(e), "value": repr(value)}}
        return {"words": words, "ids": params.bad_words_token_ids}

    out = Out(args.out / "words.jsonl")
    for words in (
        [], ["the"], [" the"], ["the", "the", " the"], ["hello world"], [""], ["a", ""],
        [" "], ["ok", " \t\n"], ["\x1c\x1dword"], ["\x85\xa0\u3000word"], ["\u200bword"],
        ["\x1f"], ["<|im_end|>"], [" <|im_end|>x"], ["é", "中文", "😀"], ["\ufffd"], ["it's", 'q"'],
        [f"w{i}" for i in range(100)], [f"w{i}" for i in range(101)],
        [f"word {i}" for i in range(1200)],
    ):
        out.write(encode(words))
    for _ in range(3000):
        out.write(encode([random_text(rng, specials)[: rng.randrange(1, 30)]
                          for _ in range(rng.randrange(1, 6))]))
    out.close()

    usage = []
    for details in (False, True):
        for cached, created in ((0, 0), (0, 128), (2304, 96), (7, 0)):
            for mm in (None, {}, {"image": 1024}, {"video": 3, "image": 5}):
                for reasoning in (None, 0, 12):
                    info = UsageInfo(
                        prompt_tokens=2500, completion_tokens=40, total_tokens=2540,
                        completion_tokens_details=None if reasoning is None
                        else chat._make_completion_tokens_details(reasoning))
                    info.prompt_tokens_details = chat._make_prompt_tokens_details(
                        details, cached, created, mm)
                    usage.append([details, cached, created, mm, reasoning,
                                  info.model_dump_json()])
    named = SimpleNamespace(tool_choice=ChatCompletionNamedToolChoiceParam(
        function=ChatCompletionNamedFunction(name="f")))
    auto = SimpleNamespace(tool_choice="auto")
    finish = [
        [reason, forced, made, resolve_finish_reason(reason, named if forced else auto, made)]
        for reason in (None, "stop", "length", "abort", "repetition")
        for forced in (False, True) for made in (False, True)
    ]
    stops = []
    for stop in (None, [], "x", ["x", "y"], "", ["x", ""]):
        try:
            stops.append([stop, SamplingParams(stop=stop).stop, None])
        except (ValueError, VLLMValidationError) as e:
            stops.append([stop, None, {**error(e), "text": str(e)}])
    (args.out / "format.json").write_text(dump({"usage": usage, "finish": finish, "stop": stops}))
    print("format.json written")


def main():
    parts = {"text": part_text, "stop": part_stop, "logprobs": part_logprobs, "words": part_words}
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=tuple(parts))
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    parts[args.part](args)


if __name__ == "__main__":
    main()
