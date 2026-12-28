# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Records the raw answers of a running server to a fixed list of requests
with images (Phase 5, building block 14), in the format of http_answers.py:
http_compare.py compares two recordings.

image_set.py checks tokens and logprobs of many pictures. This checks what a
client sees around them with the real model: streaming, usage, pictures that
the server fetches itself, `uuid`, several choices, tools, prompt logprobs and
errors. That the server refuses the same requests for the same reasons is
checked at length without a model (kernels-aot/golden/http_server.py, part
images), so there are only a few errors here.

The pictures behind a URL come from a small HTTP server in this process, on
a fixed port, since the requests of two recordings have to be the same.

Left out is what the port does otherwise (FINDINGS-PHASE5.md section 18.5): a
picture named by its `uuid` alone, which the reference finds in its cache.

Usage: http_image_answers.py --model-dir DIR --served-name NAME --out FILE
                             --image-limit N [--port 8000]
"""
import argparse
import http.server
import json
import sys
import threading
import time

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import http_answers  # noqa: E402
import image_set  # noqa: E402
from http_answers import EACH_USAGE, QUIET, USAGE, WEATHER  # noqa: E402
from image_set import user  # noqa: E402

FILES_PORT = 8199
FILES = f"http://127.0.0.1:{FILES_PORT}"
TWO_SEQUENCES = ("n2", "n2-stream")


class Files(http.server.BaseHTTPRequestHandler):
    """/<name> is a picture of image_set.py, /moved/<name> a way to it."""

    def do_GET(self):
        name = self.path.removeprefix("/")
        if name.startswith("moved/"):
            self.send_response(302)
            self.send_header("Location", "/" + name.removeprefix("moved/"))
            self.end_headers()
        elif name in image_set.PICTURES:
            data = image_set.picture(name)
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        else:
            self.send_error(404)

    def log_message(self, *_):
        pass


def by_url(url: str, text: str, **more) -> dict:
    return {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}, **more},
                                        {"type": "text", "text": text}]}


def cases(model: str, image_limit: int):
    """(id, method, path, body) of every request, in order."""
    def chat(messages, max_tokens, **more):
        return "POST", "/v1/chat/completions", {
            "model": model, "temperature": 0, "messages": messages, "max_tokens": max_tokens, **more}

    chart = [user("chart.png", "Which bar is the tallest?")]
    sign = [user("sign-koeln.png", "Welche Stadt steht auf dem Schild?")]
    yield "chat", *chat(chart, 48, **QUIET)
    yield "stream", *chat(chart, 48, **QUIET, stream=True)
    yield "stream-usage", *chat(chart, 24, **QUIET, **USAGE)
    yield "stream-each-usage", *chat(sign, 24, **QUIET, **EACH_USAGE)
    yield "thinking", *chat(chart, 200)
    yield "thinking-stream", *chat(chart, 200, **USAGE)
    yield "logprobs", *chat(sign, 8, **QUIET, logprobs=True, top_logprobs=3)
    yield "prompt-logprobs", *chat(sign, 4, **QUIET, prompt_logprobs=2, return_token_ids=True)
    yield "sampled", *chat(chart, 48, **QUIET, temperature=0.9, top_p=0.9, seed=21)
    yield "stop", *chat(chart, 48, **QUIET, stop=["B"])
    yield "n2", *chat(chart, 24, **QUIET, n=2, temperature=0.9, seed=11)
    yield "n2-stream", *chat(sign, 16, **QUIET, n=2, temperature=0.9, seed=12, **USAGE)
    call = [user("sign-koeln.png", "Use the tool to get the weather for the next 2 days of the city on the sign.")]
    yield "tool", *chat(call, 200, **QUIET, tools=[WEATHER])
    yield "tool-stream", *chat(call, 200, **QUIET, tools=[WEATHER], stream=True)
    yield "tokenize", "POST", "/tokenize", {"model": model, "messages": chart, "return_token_strs": True}

    yield "url", *chat([by_url(f"{FILES}/sign-paris.png", "Which city is it?")], 24, **QUIET)
    yield "url-moved", *chat([by_url(f"{FILES}/moved/sign-paris.png", "Which city is it?")], 24, **QUIET)
    yield "url-detail", *chat([{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"{FILES}/chart-420.jpg", "detail": "low"}},
        {"type": "text", "text": "What is this?"}]}], 24, **QUIET)
    yield "url-missing", *chat([by_url(f"{FILES}/none.png", "Which city is it?")], 24, **QUIET)
    paris = image_set.data_url("sign-paris.png")
    yield "uuid", *chat([by_url(paris, "Which city is it?", uuid="picture-1")], 24, **QUIET)
    yield "uuid-again", *chat([by_url(paris, "Which country is it in?", uuid="picture-1")], 24, **QUIET)
    # The server takes the uuid's word for it that the picture is the same.
    koeln = image_set.data_url("sign-koeln.png")
    yield "uuid-of-another", *chat([by_url(koeln, "Which city is it?", uuid="picture-1")], 24, **QUIET)

    yield "too-many", *chat([user(*["tiny.png"] * (image_limit + 1), "How many?")], 4)
    yield "no-picture", *chat([by_url("data:image/png;base64,aGVsbG8=", "What is it?")], 4)
    yield "bad-base64", *chat([by_url("data:image/png;base64,???", "What is it?")], 4)
    start = koeln.index(",") + 1
    yield "cut-off", *chat([by_url(koeln[:start + (len(koeln) - start) // 8 * 4], "What is it?")], 4)
    yield "after-errors", *chat(sign, 24, **QUIET)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", help="taken for the common client arguments, not read")
    ap.add_argument("--served-name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--image-limit", type=int, required=True)
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    files = http.server.ThreadingHTTPServer(("127.0.0.1", FILES_PORT), Files)
    threading.Thread(target=files.serve_forever, daemon=True).start()
    with open(a.out, "w", encoding="utf-8") as out:
        for name, method, path, body in cases(a.served_name, a.image_limit):
            body = http_answers.with_kwargs(body)
            start = time.perf_counter()
            if name in TWO_SEQUENCES:
                answer = http_answers.ask_behind(a.port, a.served_name, method, path, body)
            else:
                answer = http_answers.ask(a.port, method, path, body)
            wall = round(time.perf_counter() - start, 3)
            record = {"id": name, "method": method, "path": path, "request": body,
                      "behind": http_answers.AHEAD if name in TWO_SEQUENCES else None, **answer, "wall_s": wall}
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            print(f"{name:>24}: HTTP {answer['status']}, {len(answer['body'])} characters, {wall:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
