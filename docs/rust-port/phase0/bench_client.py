# SPDX-License-Identifier: Apache-2.0
# Phase-0 measurement client for the Rust port of vLLM 2080 Ti Definitive
# Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM.
#
# Runs inside the reference image (python3 with requests, transformers, PIL)
# with --pid host, so it can read /proc of the server processes. It reuses
# stream_request() from the fork's tools/profile_request.py and the same
# prompt construction and metric formulas as that helper (completions +
# --repeat-text " 1 2 3 4" + --ignore-eos), which is the launcher's documented
# benchmark method. Per request it also records the CPU time the server
# processes spent (utime + stime from /proc/<pid>/stat).
import argparse
import base64
import io
import json
import os
import sys
import time
from pathlib import Path

import requests
from transformers import AutoTokenizer

sys.path.insert(0, "/rp-tools")
import profile_request as pr  # noqa: E402

CLK = os.sysconf("SC_CLK_TCK")
REPEAT_TEXT = " 1 2 3 4"
# Both servers plan a step ahead: when a request ends, one more step of it still
# runs, up to 18 ms in mode aggressive. A request sent at once waits for it, and
# how long depends on what the client does in between. So let the server idle.
IDLE_S = 0.3
# What keeps the reasoning short, and what else the template needs to write the
# same prompt every day (rust/parity/routes.sh).
CHAT_KWARGS = json.loads(os.environ.get("RUSTPORT_CHAT_KWARGS") or "{}") | json.loads(
    os.environ.get("RUSTPORT_QUIET_KWARGS") or '{"enable_thinking": false}')


def server_pids() -> list[tuple[int, str]]:
    out = []
    for item in filter(None, os.environ.get("RP_PIDS", "").split(";")):
        pid, label = item.split(":", 1)
        out.append((int(pid), label))
    return out


def cpu_times(pids: list[tuple[int, str]]) -> dict[str, float]:
    times = {}
    for pid, label in pids:
        try:
            with open(f"/proc/{pid}/stat") as f:
                fields = f.read().rsplit(")", 1)[1].split()
            times[f"{pid}:{label}"] = (int(fields[11]) + int(fields[12])) / CLK
        except OSError:
            continue
    return times


def memory_mib(pids: list[tuple[int, str]]) -> dict[str, dict[str, float]]:
    """Resident set (VmRSS) and its peak since process start (VmHWM), in MiB."""
    out = {}
    for pid, label in pids:
        try:
            with open(f"/proc/{pid}/status") as f:
                rows = dict(line.split(":", 1) for line in f if ":" in line)
            out[f"{pid}:{label}"] = {
                key: round(int(rows[key].split()[0]) / 1024, 1) for key in ("VmRSS", "VmHWM")
            }
        except (OSError, KeyError, ValueError):
            continue
    return out


def repeat_prompt(tok, prompt_tokens: int, gen_tokens: int, variant: str):
    pattern = tok.encode(REPEAT_TEXT, add_special_tokens=False)
    prefix = tok.encode(f"{variant}\n", add_special_tokens=False) if variant else []
    filler = prompt_tokens - len(prefix)
    count = filler + gen_tokens
    repeated = (pattern * ((count + len(pattern) - 1) // len(pattern)))[:count]
    return prefix + repeated[:filler], repeated[filler:]


def card_png(variant: int = 0) -> bytes:
    """The test card. Its corner pixel tells variants apart, so that no request
    finds the picture of another one in the server's encoder cache."""
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (448, 224), "white")
    if variant:
        img.putpixel((0, 0), (255, 255, 255 - variant))
    d = ImageDraw.Draw(img)
    d.rectangle((24, 40, 164, 180), fill=(30, 80, 220))
    d.ellipse((284, 40, 424, 180), fill=(245, 140, 20))
    try:
        font = ImageFont.load_default(size=28)
    except TypeError:
        font = ImageFont.load_default()
    d.text((196, 186), "K7P", fill="black", font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class Client:
    def __init__(self, args):
        self.args = args
        self.base = f"http://127.0.0.1:{args.port}"
        self.tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
        self.pids = server_pids()
        self.out = open(args.out, "a", encoding="utf-8")

    def phase(self, name: str) -> None:
        if self.args.trace_dir:
            Path(self.args.trace_dir, "PHASE").write_text(name + "\n")
            time.sleep(2.0)  # pollers switch within 0.5 s

    def profile(self, action: str) -> None:
        t = time.perf_counter()
        r = requests.post(f"{self.base}/{action}_profile", timeout=1800)
        r.raise_for_status()
        print(f"{action}_profile {time.perf_counter() - t:.1f}s", flush=True)

    def completion(self, label: str, prompt_tokens: int, gen_tokens: int) -> dict:
        variant = f"rustport-{self.args.run}-{label}"
        prompt, expected = repeat_prompt(self.tok, prompt_tokens, gen_tokens, variant)
        payload = {
            "model": self.args.served_name,
            "prompt": prompt,
            "max_tokens": gen_tokens,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "ignore_eos": True,
            "return_token_ids": True,
            "add_special_tokens": False,
        }
        return self._run(label, "completions", payload, len(prompt), gen_tokens, expected)

    def image(self, label: str, variant: int = 0) -> dict:
        prompt, n = pr.build_exact_prompt(self.tok, 256, image=True, pure_filler=False)
        enc = base64.b64encode(card_png(variant)).decode("ascii")
        payload = {
            "model": self.args.served_name,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": f"rustport-{self.args.run}-{label}\n{prompt}"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{enc}"}},
            ]}],
            "max_tokens": 128,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": CHAT_KWARGS,
        }
        return self._run(label, "chat/completions", payload, n, 128, None)

    def _run(self, label, endpoint, payload, prompt_tokens, gen_tokens, expected) -> dict:
        time.sleep(IDLE_S)
        cpu0 = cpu_times(self.pids)
        started = time.time_ns()  # to find the request in a trace (rust/parity/trace)
        wall0 = time.perf_counter()
        res = pr.stream_request(f"{self.base}/v1", payload, endpoint, self.args.read_timeout)
        wall = time.perf_counter() - wall0
        ended = time.time_ns()
        cpu1 = cpu_times(self.pids)
        text = res.pop("text")
        ids = res.pop("completion_token_ids")
        res.pop("raw_events_preview", None)
        usage = res.get("usage") or {}
        completion = int(res.get("completion_tokens_from_ids") or 0) or int(
            usage.get("completion_tokens") or 0
        )
        ttft = res.get("ttft_s")
        decode_s = decode_tok_s = None
        delivered = completion
        fb = int(res.get("first_token_batch_size") or 0)
        tds = res.get("token_delivery_s")
        if fb > 0 and isinstance(tds, (int, float)):
            delivered = completion - fb
            if delivered > 0 and tds > 0:
                decode_s, decode_tok_s = float(tds), delivered / float(tds)
        elif isinstance(ttft, (int, float)):
            decode_s = max(float(res["elapsed_s"]) - float(ttft), 1e-9)
            decode_tok_s = completion / decode_s
        rec = {
            "run": self.args.run,
            "mode": self.args.mode,
            "label": label,
            "endpoint": endpoint,
            "prompt_tokens": usage.get("prompt_tokens", prompt_tokens),
            "requested_completion_tokens": gen_tokens,
            "completion_tokens": completion,
            **res,
            "prefill_tok_s": prompt_tokens / ttft if ttft else None,
            "decode_s": decode_s,
            "decode_tokens": delivered,
            "decode_tok_s": decode_tok_s,
            "wall_s": wall,
            "unix_ns": [started, ended],
            "server_cpu_s": {k: round(cpu1[k] - cpu0[k], 3) for k in cpu1 if k in cpu0},
            "server_mem_mib": memory_mib(self.pids),
            "content_sample": text[:300],
        }
        if expected is not None:
            rec["repeat_text_matches"] = ids == expected
        if endpoint != "completions":
            rec["image_card_correct"] = pr.image_card_correct(text)
            rec["image_card_text_correct"] = pr.image_card_text_correct(text)
        self.out.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.out.flush()
        print(
            f"{label:>10}: ttft={ttft if ttft is None else round(ttft, 3)}s "
            f"prefill={rec['prefill_tok_s'] and round(rec['prefill_tok_s'])} "
            f"decode={decode_tok_s and round(decode_tok_s, 1)} tok/s "
            f"err={res.get('error')}",
            flush=True,
        )
        return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--mode", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--served-name", required=True)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--trace-dir", default="")
    ap.add_argument("--read-timeout", type=float, default=1800.0)
    # One in the baseline runs of Phase 0; the time to the first token of a
    # single image request varies by a third (BASELINE.md, section 1).
    ap.add_argument("--images", type=int, default=1, help="number of image requests")
    args = ap.parse_args()
    c = Client(args)

    c.phase("warm")
    c.completion("warmup", 4096, 128)
    # Documented launcher lanes: 3 x 4K/128, then 32K/512 (here three times).
    for i in range(1, 4):
        c.completion(f"4k-{i}", 4096, 128)
    for i in range(1, 4):
        c.completion(f"32k-{i}", 32768, 512)
    for i in range(1, 6):
        c.completion(f"short-{i}", 128, 16)
    c.completion("cpu-2048", 128, 2048)
    if args.images == 1:
        c.image("image")
    else:
        for i in range(1, args.images + 1):
            c.image(f"image-{i}", i)

    if args.trace_dir:
        eager = args.mode == "safe"
        # Without full CUDA graphs (safe, normal) every kernel launch is a
        # trace event; exporting 1024 decode tokens then needs more than the
        # 15 GiB host RAM (two workers were OOM-killed in stop_profile).
        with open("/proc/meminfo") as f:
            mem_gib = int(f.readline().split()[1]) / 2**20
        long_window = args.mode in ("fast", "aggressive") or mem_gib >= 48
        c.phase("hot")
        for label, p, g in (
            ("p1-4k", 4096, 128),
            ("p2-32k", 32768, 128 if eager else 512),
            ("p3-dec", 128, 1024 if long_window else 256),
        ):
            c.profile("start")
            c.completion(label, p, g)
            c.profile("stop")
        c.profile("start")
        c.image("p4-image")
        c.profile("stop")
        c.phase("done")


if __name__ == "__main__":
    main()
