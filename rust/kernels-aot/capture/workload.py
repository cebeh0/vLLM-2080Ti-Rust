# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Request workload for the kernel capture run (kernels-aot).

Drives a running reference server of the route through the code paths that
select Triton and Humming kernel variants: exact prompt lengths around the
specialization boundaries (value 1, multiples of 16, the 32-row and 4096-token
limits of the SM75 QSA prefill, the 4096-token chunk), prefix-cache hits,
long decode, every sampling path of the OpenAI API, images of several sizes,
several requests at a time (routes with MAX_NUM_SEQS above 1) and long
contexts up to the route's MAX_MODEL_LEN. The phases spec and end are for the
modes with speculative decoding (Phase 6): drafts that are all, partly or not
at all accepted, also across a KV block's end, and a request that runs into the
end of the context, where fewer drafts fit. The phase mixed is for routes whose
launcher sets the pace of v0.3.8 (chunks of 128 tokens beside other requests):
very short prompts and prompts that end just behind a chunk or a KV block,
beside a long prompt that is still being read and beside a running decode, and
every pair of sampling settings. Each phase name is written to <trace-dir>/PHASE, which capture/sitecustomize.py
stores with every captured specialization.

Prompts are token IDs drawn from ordinary words with a per-request seed, so
no request hits the prefix cache unless the phase means it to.

Usage: workload.py --model-dir DIR --served-name NAME --trace-dir DIR
                   --out FILE [--port 8000] [--max-model-len N]
                   [--max-num-seqs N]
                   [--phases lengths,decode,prefix,sampling,chat,image,multi,long,spec,end,mixed]

--phases runs only the named phases (default: all but spec, end and mixed). A run that
adds cases to a phase can then skip the long-context phase; collect.py merges
it with the earlier runs.
"""
import argparse
import base64
import io
import itertools
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from PIL import Image, ImageDraw
from transformers import AutoTokenizer

WORDS = (
    "the of and to in is was for on that with as by at from his her an were are which this be "
    "or had not but have one all their they there been has more when who will would no if out so "
    "said what up its about into than them can only other new some could time these two may then "
    "do first any my now such like our over man me even most made after also did many before must "
    "through back years where much your way well down should because each just those people how "
    "too little state good very make world still own see men work long get here between both life "
    "being under never day same another know while last might us great old year off come since "
    "against go came right used take three"
).split()

# Prompt lengths in tokens. Every length up to 17 (prompts of at most 1 + 7
# tokens run as decode requests, and the QSA indexer specializes on their
# query length), around multiples of 16, around the 32-row bound and the
# 4096-token limit of the SM75 short QSA prefill, around the 4096-token chunk,
# then powers of two up to the long-context phase.
LENGTHS = [
    *range(1, 18), 31, 32, 33, 34, 47, 48, 49, 63, 64, 65, 100, 127, 128, 129,
    255, 256, 257, 300, 511, 512, 513, 1000, 1023, 1024, 1025, 2047, 2048, 2049, 3000, 4063,
    4064, 4095, 4096, 4097, 5000, 8191, 8192, 8193, 12289, 16384, 32768, 65537,
]

# In the order they run.
PHASES = ("lengths", "decode", "prefix", "sampling", "chat", "image", "multi", "long", "spec", "end", "mixed")


class Workload:
    def __init__(self, args):
        self.args = args
        self.base = f"http://127.0.0.1:{args.port}/v1"
        self.tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
        self.vocab = sorted({i for w in WORDS for i in self.tok.encode(" " + w, add_special_tokens=False)})
        self.out = open(args.out, "a", encoding="utf-8")
        self.seed = 0
        self.phases = set((args.phases or ",".join(PHASES[:-3])).split(","))
        if unknown := self.phases - set(PHASES):
            raise SystemExit(f"unknown phases: {sorted(unknown)}")
        self.lock = threading.Lock()

    def wants(self, name: str) -> bool:
        return name in self.phases

    def phase(self, name: str) -> None:
        Path(self.args.trace_dir, "PHASE").write_text(name + "\n")
        time.sleep(1.0)
        print(f"== {name}", flush=True)

    def tokens(self, n: int, seed: int | None = None) -> list[int]:
        if seed is None:
            with self.lock:
                self.seed += 1
                seed = 1_000_000 + self.seed
        rng = random.Random(seed)
        return [rng.choice(self.vocab) for _ in range(n)]

    def post(self, label: str, endpoint: str, payload: dict) -> dict:
        start = time.perf_counter()
        error = None
        usage = {}
        try:
            r = requests.post(f"{self.base}/{endpoint}", json=payload, timeout=3600)
            body = r.json()
            if r.status_code != 200:
                error = f"HTTP {r.status_code}: {json.dumps(body)[:300]}"
            usage = body.get("usage") or {}
        except Exception as exc:  # noqa: BLE001 - recorded, the run goes on
            error = f"{type(exc).__name__}: {exc}"
        rec = {
            "label": label,
            "endpoint": endpoint,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "wall_s": round(time.perf_counter() - start, 3),
            "error": error,
        }
        with self.lock:
            self.out.write(json.dumps(rec) + "\n")
            self.out.flush()
            print(f"{label:>24}: {rec['prompt_tokens']}+{rec['completion_tokens']} "
                  f"{rec['wall_s']}s {error or ''}", flush=True)
        return rec

    def complete(self, label: str, prompt: list[int], max_tokens: int, **sampling) -> dict:
        payload = {
            "model": self.args.served_name,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "ignore_eos": True,
        }
        payload.update(sampling)
        return self.post(label, "completions", payload)

    def chat(self, label: str, content, max_tokens: int, **extra) -> dict:
        payload = {
            "model": self.args.served_name,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
        }
        payload.update(extra)
        # Template arguments of the route (parity/routes.sh): Muse's date.
        kwargs = json.loads(os.environ.get("RUSTPORT_CHAT_KWARGS") or "{}") | payload.get("chat_template_kwargs", {})
        if kwargs:
            payload["chat_template_kwargs"] = kwargs
        return self.post(label, "chat/completions", payload)

    def run(self) -> None:
        for name in PHASES:
            if self.wants(name):
                self.phase(name)
                getattr(self, "run_" + name)()
        self.phase("done")

    def run_lengths(self) -> None:
        for n in LENGTHS:
            self.complete(f"len-{n}", self.tokens(n), 8)

    def run_decode(self) -> None:
        self.complete("decode-64+1500", self.tokens(64), 1500)
        self.complete("decode-4000+300", self.tokens(4000), 300)

    def run_prefix(self) -> None:
        base = self.tokens(6000)
        self.complete("prefix-base-6000", base, 8)
        self.complete("prefix-hit+50", base + self.tokens(50), 8)
        self.complete("prefix-hit+4100", base + self.tokens(4100), 8)
        self.complete("prefix-hit+0", base, 8)
        short = self.tokens(700)
        self.complete("prefix-short-700", short, 8)
        self.complete("prefix-short-hit+40", short + self.tokens(40), 8)

    def run_sampling(self) -> None:
        p = self.tokens(200)
        cases = [
            ("temp-0.7", dict(temperature=0.7)),
            ("top-p-0.9", dict(temperature=1.0, top_p=0.9)),
            ("top-k-20", dict(temperature=1.0, top_k=20)),
            ("top-k-top-p", dict(temperature=0.6, top_k=50, top_p=0.95)),
            ("min-p-0.05", dict(temperature=1.0, min_p=0.05)),
            ("rep-penalty", dict(temperature=0.0, repetition_penalty=1.1)),
            ("pres-freq", dict(temperature=0.8, presence_penalty=0.5, frequency_penalty=0.5)),
            ("seed-42", dict(temperature=0.8, seed=42)),
            # Top-k logprob width is next_power_of_2(k + 1) for k up to max_logprobs = 20.
            ("logprobs-0", dict(logprobs=0)),
            ("logprobs-1", dict(logprobs=1)),
            ("logprobs-2", dict(logprobs=2)),
            ("logprobs-5", dict(logprobs=5)),
            ("logprobs-10", dict(logprobs=10)),
            ("logprobs-20-temp", dict(temperature=1.0, logprobs=20)),
            ("n-2", dict(temperature=0.8, n=2)),
            ("logit-bias", dict(logit_bias={str(self.vocab[0]): 5.0})),
            ("min-tokens", dict(temperature=0.7, min_tokens=32, ignore_eos=False)),
            ("prompt-logprobs", dict(prompt_logprobs=1)),
            ("prompt-logprobs-20", dict(prompt_logprobs=20)),
            # The route serves with --generation-config auto: a request that
            # leaves top_k or top_p unset gets the checkpoint's top_k 20 and
            # top_p 0.95, so top-p alone needs top_k=0. With a seed the
            # sampler takes the Gumbel path and filters with
            # apply_top_k_top_p_triton, also where FlashInfer would sample
            # unseeded requests; top-p without top-k there uses the split
            # kernels (_topp_sb_*).
            ("top-p-only-0.9", dict(temperature=1.0, top_p=0.9, top_k=0)),
            ("top-k-only-20", dict(temperature=1.0, top_k=20, top_p=1.0)),
            ("seed-top-p-only-0.9", dict(temperature=1.0, top_p=0.9, top_k=0, seed=5)),
            ("seed-top-k-only-20", dict(temperature=1.0, top_k=20, top_p=1.0, seed=6)),
            ("seed-top-p-0.9", dict(temperature=1.0, top_p=0.9, seed=1)),
            ("seed-top-k-20", dict(temperature=1.0, top_k=20, seed=2)),
            ("seed-top-k-top-p", dict(temperature=0.6, top_k=50, top_p=0.95, seed=3)),
            ("seed-min-p-0.05", dict(temperature=1.0, min_p=0.05, seed=4)),
            ("bad-words", dict(temperature=0.0, bad_words=["the"])),
            ("allowed-token-ids", dict(temperature=0.8, allowed_token_ids=self.vocab[:64])),
        ]
        for label, sampling in cases:
            self.complete(label, p, 64, **sampling)

    def run_chat(self) -> None:
        self.chat("chat-thinking", "Explain in two sentences why the sky is blue.", 192)
        # The thinking budget forces the end of the reasoning block
        # (sample/thinking_budget.py); logprob_token_ids add the logprobs of
        # fixed tokens (_fill_logprob_token_ids_kernel). Both are chat-only.
        self.chat("chat-thinking-budget", "Explain in two sentences why the sky is blue.", 96,
                  thinking_token_budget=16)
        self.chat("chat-logprob-token-ids", "Name three prime numbers.", 32,
                  logprobs=True, top_logprobs=2, logprob_token_ids=self.vocab[:4],
                  chat_template_kwargs={"enable_thinking": False})
        self.chat("chat-no-thinking", "Name three prime numbers.", 64,
                  chat_template_kwargs={"enable_thinking": False})
        tools = [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Weather for a city",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                               "required": ["city"]},
            },
        }]
        self.chat("chat-tool", "What is the weather in Berlin? Use the tool.", 128, tools=tools,
                  tool_choice="auto", chat_template_kwargs={"enable_thinking": False})

    def run_image(self) -> None:
        for w, h in ((256, 256), (300, 300), (512, 384), (1024, 1024), (2000, 500), (640, 1600)):
            self.chat(f"image-{w}x{h}", [
                {"type": "text", "text": "Describe the picture in one sentence."},
                {"type": "image_url", "image_url": {"url": picture(w, h)}},
            ], 32, chat_template_kwargs={"enable_thinking": False})
        self.chat("image-two", [
            {"type": "text", "text": "Compare the two pictures."},
            {"type": "image_url", "image_url": {"url": picture(256, 320)}},
            {"type": "image_url", "image_url": {"url": picture(800, 600)}},
        ], 32, chat_template_kwargs={"enable_thinking": False})

    @staticmethod
    def together(jobs, stagger: float = 0.0) -> list:
        """Runs the callables at the same time, each `stagger` seconds after the last."""
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            futures = []
            for i, job in enumerate(jobs):
                if i and stagger:
                    time.sleep(stagger)
                futures.append(pool.submit(job))
            return [f.result() for f in futures]

    def run_multi(self) -> None:
        """Several requests at a time (Phase 5). The schedule tape
        (parity/probes/rp_schedule.py) records which steps really ran
        together; arrival over HTTP is not reproducible."""
        s = self.args.max_num_seqs
        if s < 2:
            print("multi: skipped, the route serves one request at a time", flush=True)
            return
        # Prefills of several requests in one step, then decode batches that
        # shrink from k to 1 as the requests reach their max_tokens.
        for k in range(2, s + 1):
            self.together([
                (lambda i=i: self.complete(f"multi-decode-{k}-{i}", self.tokens(40 + 13 * i), 40 + 40 * i))
                for i in range(k)
            ])
        # Prefills of many lengths next to a running decode (mixed steps).
        main = lambda: self.complete("multi-join-main", self.tokens(64), 900)  # noqa: E731

        def joiners():
            time.sleep(2.0)
            for n in (1, 2, 7, 16, 17, 33, 100, 255, 1000, 3000, 4095, 4097):
                self.together([
                    (lambda j=j: self.complete(f"multi-join-{n}-{j}", self.tokens(n + j), 8))
                    for j in range(s - 1)
                ])
        self.together([main, joiners])
        # Chunked prefills next to s - 1 running decodes: the token budget
        # left after the decodes sets the chunk.
        decodes = [(lambda i=i: self.complete(f"multi-chunk-dec-{i}", self.tokens(80 + i), 500))
                   for i in range(s - 1)]
        late = lambda: (time.sleep(2.0), self.complete("multi-chunk-10000", self.tokens(10000), 16))[1]  # noqa: E731
        self.together([*decodes, late])
        # Prefix-cache hits in a batch: the base first alone, then several
        # requests on it at once, one of them the base itself; then requests
        # that share an uncached prefix and arrive together.
        base = self.tokens(6000)
        self.complete("multi-prefix-base", base, 8)
        tails = (0, 10, 100, 1000, 5000)[:s]
        self.together([
            (lambda t=t: self.complete(f"multi-prefix-hit+{t}", base + self.tokens(t) if t else base, 32))
            for t in tails
        ])
        fresh = self.tokens(3000)
        self.together([
            (lambda j=j: self.complete(f"multi-prefix-fresh-{j}", fresh + self.tokens(20 + j), 32))
            for j in range(s)
        ], stagger=0.3)
        # Different sampling parameters in one batch.
        p = self.tokens(200)
        mix = [
            dict(),
            dict(temperature=0.7, top_k=20, top_p=0.95, seed=11),
            dict(temperature=1.0, top_p=0.9, top_k=0, seed=12, logprobs=5),
            dict(temperature=1.0, min_p=0.05, seed=13, presence_penalty=0.5, frequency_penalty=0.5),
            dict(repetition_penalty=1.1, logprobs=2),
            dict(temperature=0.8, n=2, seed=14),
        ]
        # The whole mix, s requests at a time. The first group alone misses
        # combinations with fewer sequences: a top-k request next to a
        # top-p-only one (HAS_K of the top-p kernels) needs the third entry.
        for start in range(0, len(mix), s):
            self.together([
                (lambda i=i, m=m: self.complete(f"multi-sampling-{i}", p + self.tokens(i + 1), 96, **m))
                for i, m in enumerate(mix[start:start + s], start)
            ])
        self.together([
            (lambda: self.complete("multi-prompt-logprobs", self.tokens(300), 16, prompt_logprobs=2)),
            *[(lambda i=i: self.complete(f"multi-prompt-logprobs-dec-{i}", self.tokens(50 + i), 64))
              for i in range(s - 1)],
        ])
        # Requests that stop on their own (EOS) at different steps.
        prompts = ("Name three prime numbers.", "What is the capital of France?",
                   "Say hello in German.", "Count from one to five.")
        self.together([
            (lambda q=q, i=i: self.chat(f"multi-stop-{i}", q, 64,
                                        chat_template_kwargs={"enable_thinking": False}))
            for i, q in enumerate(prompts[:s])
        ], stagger=0.5)
        # An image next to running text decodes.
        img = lambda: (time.sleep(2.0), self.chat("multi-image-512x384", [  # noqa: E731
            {"type": "text", "text": "Describe the picture in one sentence."},
            {"type": "image_url", "image_url": {"url": picture(512, 384)}},
        ], 32, chat_template_kwargs={"enable_thinking": False}))[1]
        self.together([
            *[(lambda i=i: self.complete(f"multi-image-dec-{i}", self.tokens(60 + i), 300)) for i in range(s - 1)],
            img,
        ])
        # A long prefill next to running decodes, then decodes at long context.
        n = 65537
        if not self.args.max_model_len or n + 64 <= self.args.max_model_len:
            late_long = lambda: (time.sleep(2.0), self.complete(f"multi-long-{n}", self.tokens(n), 64))[1]  # noqa: E731
            self.together([
                *[(lambda i=i: self.complete(f"multi-long-dec-{i}", self.tokens(70 + i), 2000)) for i in range(s - 1)],
                late_long,
            ])

    def run_long(self) -> None:
        for n in (131072, 262144):
            # A route with a shorter max_model_len (NVFP4 KV: 208896) skips
            # what it cannot serve; max-N below covers its longest prompt.
            if not self.args.max_model_len or n + 16 <= self.args.max_model_len:
                self.complete(f"long-{n}", self.tokens(n), 16)
        if self.args.max_model_len:
            n = self.args.max_model_len - 64
            self.complete(f"max-{n}", self.tokens(n), 32)

    def run_spec(self) -> None:
        """Speculative decoding (Phase 6). Random words get few drafts
        accepted; a repeated text gets nearly all of them."""
        repeat = self.tok.encode(" 1 2 3 4" * 600, add_special_tokens=False)
        # Over the end of a KV block (2,304 tokens): with many accepted tokens
        # a step can pass it in the middle of its drafts.
        self.complete("spec-repeat-2000+700", repeat[:2000], 700)
        self.complete("spec-random-2200+300", self.tokens(2200), 300)
        # Output that ends at every position within the drafts.
        for n in range(1, 18):
            self.complete(f"spec-stop-{n}", repeat[:64], n)
        text = "Once upon a time, in a small village by the sea,"
        story = self.tok.encode(text, add_special_tokens=False)
        for name, prompt in (("repeat", repeat[:300]), ("story", story)):
            self.complete(f"spec-{name}-greedy", prompt, 200)
            self.complete(f"spec-{name}-seed", prompt, 200, temperature=0.7, seed=21)
            self.complete(f"spec-{name}-unseeded", prompt, 200, temperature=1.0)
            self.complete(f"spec-{name}-logprobs", prompt, 100, temperature=0.8, seed=22, logprobs=5)
            self.complete(f"spec-{name}-penalties", prompt, 200, temperature=0.8, seed=23,
                          repetition_penalty=1.1, presence_penalty=0.3, frequency_penalty=0.2)
        self.chat("spec-chat-thinking", "Write a Python function that checks whether a string is a "
                  "palindrome, ignoring case and punctuation.", 500)
        s = self.args.max_num_seqs
        # Batches whose requests get different numbers of drafts accepted and
        # end one after the other.
        for k in range(2, s + 1):
            self.together([
                (lambda i=i: self.complete(f"spec-multi-{k}-{i}", (repeat[:500 + i], self.tokens(300), story)[i % 3],
                                           120 + 60 * i, **({} if i % 2 else dict(temperature=0.7, seed=30 + i))))
                for i in range(k)
            ])

    def run_end(self) -> None:
        """One request into the end of the context: the last steps have room
        for fewer drafts."""
        if not self.args.max_model_len:
            raise SystemExit("phase end needs --max-model-len")
        n = self.args.max_model_len - 40
        self.complete(f"end-{n}+40", self.tokens(n), 40)

    def run_mixed(self) -> None:
        """Requests of very different lengths at the same time, at the pace of
        v0.3.8's launcher. A prompt of one token next to a request in its
        prompt is not padded to eight, so it takes the kernels of a decode
        without drafts although the route has a draft model."""
        def after(delay, *request, **sampling):
            return lambda: (time.sleep(delay), self.complete(*request, **sampling))[1]

        block = 2304
        same = self.tokens(block)
        for n in (block, block + 1, block + 2, 2 * block + 1):
            self.complete(f"mixed-alone-{n}", self.tokens(n), 20)
        for k in (1, 2, 9):
            self.complete(f"mixed-behind-block-{k}", same + self.tokens(k), 20)
        if self.args.max_num_seqs < 2:
            print("mixed: the rest is skipped, the route serves one request at a time", flush=True)
            return
        for i, delay in enumerate((0.1, 0.4, 0.8, 1.3)):
            self.together([after(0, f"mixed-long-{i}", self.tokens(20000), 16),
                           after(delay, f"mixed-one-{i}", self.tokens(1), 40)])
        for k in (2, 3, 7, 8, 9, 129, block + 1, 2 * block + 1):
            self.together([after(0, f"mixed-long-beside-{k}", self.tokens(12000), 16),
                           after(0.5, f"mixed-short-{k}", self.tokens(k), 40)])
        # Each decode ends at another step of the pace.
        for n in (3, 5, 6, 10, 13):
            self.together([after(0, f"mixed-ends-{n}", self.tokens(30), n + 40),
                           after(0.3, f"mixed-9000-{n}", self.tokens(9000), 8),
                           after(0.35, f"mixed-one-after-{n}", self.tokens(1), n)])
        for n in (1, 129, 130, 257, 385, block + 1):
            self.together([after(0, f"mixed-decode-{n}", self.tokens(40), 150),
                           after(0.3, f"mixed-join-{n}", self.tokens(n), 20)])
        for k in (1, 2, 9):
            self.together([after(0, f"mixed-decode-block-{k}", self.tokens(40), 150),
                           after(0.3, f"mixed-join-block-{k}", same + self.tokens(k), 20)])
        # Every pair of sampling settings. The checkpoint's generation config
        # adds top_k 20 and top_p 0.95 where a request names neither.
        settings = {
            "greedy": dict(temperature=0),
            "both": dict(temperature=0.7, top_k=20, top_p=0.95, seed=1),
            "top-k": dict(temperature=0.8, top_k=30, top_p=1.0, seed=2),
            "top-p": dict(temperature=0.8, top_k=0, top_p=0.9, seed=3),
            "neither": dict(temperature=0.8, top_k=0, top_p=1.0, seed=4),
            "logprobs": dict(temperature=1.0, top_k=0, top_p=0.9, seed=5, logprobs=5),
            "penalties": dict(temperature=0.8, seed=6, repetition_penalty=1.1, presence_penalty=0.3),
        }
        for (a, one), (b, two) in itertools.combinations(settings.items(), 2):
            self.together([after(0, f"mixed-{a}-beside-{b}", self.tokens(40), 60, **one),
                           after(0, f"mixed-{b}-beside-{a}", self.tokens(50), 60, **two)])


def picture(w: int, h: int) -> str:
    img = Image.new("RGB", (w, h), (240, 240, 230))
    d = ImageDraw.Draw(img)
    for i in range(0, max(w, h), 37):
        d.line([(i, 0), (0, i)], fill=(i % 255, 80, 160), width=3)
    d.rectangle([w // 4, h // 4, w // 2, h // 2], outline=(20, 20, 20), width=4)
    d.text((10, 10), f"{w}x{h}", fill=(0, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--served-name", required=True)
    ap.add_argument("--trace-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-model-len", type=int, default=0,
                    help="also send one prompt of MAX_MODEL_LEN - 64 tokens")
    ap.add_argument("--max-num-seqs", type=int, default=1,
                    help="the route's MAX_NUM_SEQS; the multi phase needs at least 2")
    ap.add_argument("--phases", default="",
                    help="comma-separated phases to run (default: all but spec, end and mixed)")
    args = ap.parse_args()
    Workload(args).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
