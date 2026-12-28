# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Greedy results of a running server for the parity set with images (Phase 5,
building block 14): chats over /v1/chat/completions, in the record format of
reference.py, so that compare.py and spread.py read them. `usage` is in each
record too: how many prompt tokens there were, how many of them came from
the prefix cache and how many belong to images is the same at any length.

The pictures are drawn here from fixed seeds and written in many file formats
by the Pillow of the reference image, or are files that this image has. So
the set is fixed by the image, like prompts.py. The texts around them in the
long chats are the documents of prompts.py.

Two groups, told apart by the length of the prompt with its images:
  up to 2,048 tokens   formats, sizes, several images, turns, tools, thinking
  above                many images, images before, after and inside of long
                       texts and across the end of a chunk, chats that share
                       a prefix with and without the same images

--image-limit leaves out the chats with more images than the route takes per
prompt, --max-model-len those that are too long for it, --longer-than those
whose prompt has at most that many tokens in the recording given by --known
(a second pass that reads from the prefix cache). --block-tokens is the KV
block of the server: with speculative decoding 2,304 tokens instead of 2,112.

Usage: image_set.py --model-dir DIR --served-name NAME --out FILE
                    --image-limit N [--port 8000] [--only ID,...]
                    [--max-model-len N] [--known FILE --longer-than N]
                    [--block-tokens N]
"""
import argparse
import base64
import functools
import hashlib
import io
import json
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from transformers import AutoTokenizer

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import prompts  # noqa: E402
import reference  # noqa: E402
import tape_image  # noqa: E402
from http_answers import QUIET, with_kwargs  # noqa: E402

FILES = {  # in the packages of the reference image
    "workflow.jpg": "vllm/distributed/kv_transfer/disagg_prefill_workflow.jpg",
    "simulate.png": "lmcache/tools/cache_simulator/docs/simulate_example.png",
    "logo.png": "lmcache/lmcache_frontend/static/img/logo.png",
    "decoder.png": "samples/jupyter/SimpleDecoderAPIs.png",
    "supervisor.gif": "supervisor/ui/images/supervisor.gif",
}


def drawn(w: int, h: int, seed: int) -> Image.Image:
    return Image.open(io.BytesIO(tape_image.picture(w, h, seed))).convert("RGB")


def sign(text: str, w: int = 512, h: int = 256) -> Image.Image:
    img = Image.new("RGB", (w, h), (0, 70, 160))
    d = ImageDraw.Draw(img)
    d.rectangle([8, 8, w - 9, h - 9], outline=(255, 255, 255), width=6)
    d.text((w // 2, h // 2), text, font=ImageFont.load_default(size=h // 4), fill=(255, 255, 255), anchor="mm")
    return img


def chart(values: dict) -> Image.Image:
    img = Image.new("RGB", (640, 480), (255, 255, 255))
    d = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=24)
    top = max(values.values())
    for i, (name, value) in enumerate(values.items()):
        x, colour = 40 + i * 150, ((200, 40, 40), (40, 150, 60), (40, 80, 200), (230, 170, 30))[i % 4]
        d.rectangle([x, 420 - 340 * value // top, x + 100, 420], fill=colour)
        d.text((x + 50, 440), name, font=font, fill=(0, 0, 0), anchor="mm")
        d.text((x + 50, 405 - 340 * value // top), str(value), font=font, fill=(0, 0, 0), anchor="mm")
    return img


def file(image: Image.Image, kind: str, **options) -> bytes:
    out = io.BytesIO()
    image.save(out, format=kind, **options)
    return out.getvalue()


def rotated_by_exif(image: Image.Image) -> bytes:
    exif = Image.Exif()
    exif[0x0112] = 6
    return file(image, "JPEG", quality=92, exif=exif)


def with_alpha(image: Image.Image) -> Image.Image:
    image = image.convert("RGBA")
    image.putalpha(Image.radial_gradient("L").resize(image.size))
    return image


PICTURES = {
    # The formats
    "chart.png": lambda: file(chart({"A": 30, "B": 75, "C": 50, "D": 12}), "PNG"),
    "chart-420.jpg": lambda: file(chart({"Q1": 5, "Q2": 9, "Q3": 14, "Q4": 11}), "JPEG", quality=80, subsampling=2),
    "progressive.jpg": lambda: file(drawn(800, 600, 41), "JPEG", quality=93, subsampling=0, progressive=True),
    "gray.jpg": lambda: file(drawn(512, 384, 42).convert("L"), "JPEG"),
    "cmyk.jpg": lambda: file(drawn(480, 480, 43).convert("CMYK"), "JPEG"),
    "turned.jpg": lambda: rotated_by_exif(sign("NORDEN 7", 640, 320)),
    "lossy.webp": lambda: file(drawn(700, 500, 44), "WEBP", quality=70),
    "lossless.webp": lambda: file(with_alpha(drawn(400, 500, 45)), "WEBP", lossless=True),
    "animated.gif": lambda: file(sign("ONE"), "GIF", save_all=True, append_images=[sign("TWO"), sign("THREE")], duration=100),
    "plain.bmp": lambda: file(drawn(320, 240, 46), "BMP"),
    "palette.png": lambda: file(sign("PALETTE").quantize(16), "PNG", transparency=0),
    "alpha.png": lambda: file(with_alpha(drawn(600, 400, 47)), "PNG"),
    "gray16.png": lambda: file(Image.linear_gradient("L").resize((500, 300)).convert("I;16"), "PNG"),
    "bits.png": lambda: file(sign("1 BIT").convert("1"), "PNG"),
    # Sizes, from the smallest that is made larger to the largest
    "tiny.png": lambda: tape_image.picture(40, 40, 50),
    "wide.png": lambda: tape_image.picture(1500, 160, 51),
    "tall.png": lambda: tape_image.picture(333, 1000, 52),
    "big-a.png": lambda: tape_image.picture(1024, 1024, 60),
    "big-b.png": lambda: tape_image.picture(1024, 1024, 61),
    "big-c.png": lambda: tape_image.picture(1024, 1024, 62),
    "big-d.png": lambda: tape_image.picture(1024, 1024, 63),
    "huge.jpg": lambda: file(drawn(3000, 2000, 64), "JPEG", quality=85),
    "sign-koeln.png": lambda: file(sign("Köln"), "PNG"),
    "sign-paris.png": lambda: file(sign("Paris"), "PNG"),
    "white.png": lambda: file(Image.new("RGB", (256, 256), (255, 255, 255)), "PNG"),
    "black.png": lambda: file(Image.new("RGB", (300, 300)), "PNG"),
    **{f"small-{i}.png": functools.partial(tape_image.picture, 200, 200, 100 + i) for i in range(64)},
    **{f"mid-{i}.png": functools.partial(tape_image.picture, 640, 480, 200 + i) for i in range(10)},
}


@functools.lru_cache(maxsize=None)
def picture(name: str) -> bytes:
    if name in FILES:
        packages = Path(Image.__file__).parent.parent
        return (packages / FILES[name]).read_bytes()
    return PICTURES[name]()


def data_url(name: str) -> str:
    kind = {"jpg": "jpeg"}.get(name.rsplit(".", 1)[1], name.rsplit(".", 1)[1])
    return f"data:image/{kind};base64," + base64.b64encode(picture(name)).decode("ascii")


def is_picture(part: str) -> bool:
    return part in PICTURES or part in FILES


def content(*parts: str) -> list:
    """Content parts of a message: names of pictures and texts."""
    return [{"type": "image_url", "image_url": {"url": data_url(part)}} if is_picture(part)
            else {"type": "text", "text": part} for part in parts]


def user(*parts: str) -> dict:
    return {"role": "user", "content": content(*parts)}


def images_of(messages: list) -> list[str]:
    """The checksums of the image URLs of a chat: a recording names its pictures by them."""
    parts = [part for m in messages if isinstance(m["content"], list) for part in m["content"]]
    urls = [part["image_url"]["url"] for part in parts if part["type"] == "image_url"]
    return [hashlib.sha256(url.encode()).hexdigest() for url in urls]


def pictures_of(messages: list) -> int:
    return len(images_of(messages))


def line(record: dict) -> str:
    cached = (record["usage"].get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    return (f"{record['id']:>22}: {len(record['prompt_token_ids']):>7} + {len(record['output_token_ids']):>4} "
            f"{len(record['images']):>2} images, {cached:>6} cached, {record['finish_reason']:<6} {record['wall_s']:6.1f}s")


def short_chats():
    """(id, messages, max_tokens, further fields)"""
    describe = "Describe this picture in two sentences."
    for name in ("chart.png", "chart-420.jpg", "progressive.jpg", "gray.jpg", "cmyk.jpg", "turned.jpg", "lossy.webp",
                 "lossless.webp", "animated.gif", "plain.bmp", "palette.png", "alpha.png", "gray16.png", "bits.png",
                 "tiny.png", "wide.png", "tall.png", "big-a.png", "huge.jpg", "white.png", "black.png", *FILES):
        yield f"one-{name}", [user(name, describe)], 48, QUIET
    yield "after-text", [user("Welcher Balken ist am höchsten, und wie hoch ist er?", "chart.png")], 48, QUIET
    yield "alone", [user("chart.png")], 48, QUIET
    yield "between", [user("Here is a sign:", "sign-koeln.png", "Which city does it name? 请用中文回答。")], 48, QUIET
    yield "two", [user("sign-koeln.png", "sign-paris.png", "How far apart are these two cities?")], 64, QUIET
    yield "twice", [user("chart.png", "and", "tall.png", "and again", "chart.png", "Which of them are the same?")], 48, QUIET
    yield "four", [user("tiny.png", "wide.png", "gray.jpg", "plain.bmp", "Which picture is the smallest?")], 48, QUIET
    yield "twelve", [user(*(f"small-{i}.png" for i in range(12)), "How many pictures are there?")], 32, QUIET
    yield "thinking", [user("chart-420.jpg", "What is the sum of all bars? Think briefly.")], 160, {}
    yield "system", [{"role": "system", "content": "You answer in at most five words."},
                     user("sign-paris.png", "Which country is it in?")], 24, QUIET
    yield "turns", [user("chart.png", "Which bar is the lowest?"), {"role": "assistant", "content": "D, with 12."},
                    user("And in this one?", "chart-420.jpg"), {"role": "assistant", "content": "Q1, with 5."},
                    user("Add the two numbers.")], 48, QUIET
    call = {"id": "c1", "type": "function", "function": {"name": "screenshot", "arguments": "{}"}}
    yield "tool-result", [user("What does the screen show?"), {"role": "assistant", "content": None, "tool_calls": [call]},
                          {"role": "tool", "tool_call_id": "c1", "content": content("sign-koeln.png")}], 48, QUIET


def long_chats(tokenizer, block_tokens: int):
    """All answer to their last token: where the reference scatters against
    itself, an answer that ends early would change the server's counters."""
    for name, messages, max_tokens, more in long_texts(tokenizer, block_tokens):
        yield name, messages, max_tokens, {**more, "ignore_eos": True}


def long_texts(tokenizer, block_tokens: int):
    source, at = prompts.Sources(tokenizer), 40

    def document(tokens: int) -> str:
        nonlocal at
        text, at = source.document(at, tokens)
        at += 7
        return text

    big = [f"big-{x}.png" for x in "abcd"]
    mid = [f"mid-{i}.png" for i in range(10)]
    which = "Which of the pictures has the most rectangles? Give a reason."
    yield "big-2", [user(*big[:2], which)], 64, QUIET
    yield "big-3", [user("First", big[0], "second", big[1], "third", big[2], which)], 64, QUIET
    yield "big-5", [user(*big, "huge.jpg", which)], 64, QUIET
    yield "mid-10", [user(*mid, which)], 64, QUIET
    yield "small-64", [user(*(f"small-{i}.png" for i in range(64)), "How many pictures are there?")], 32, QUIET
    yield "thinking-3", [user(*big[1:], which)], 200, {}
    yield "text-4k-picture", [user(document(4000), "chart.png", "What do the bars in the picture show?")], 64, QUIET
    yield "picture-text-8k", [user("chart.png", document(8000), "Name the tallest bar, then summarize the code.")], 64, QUIET
    # The picture lies across the end of the first chunk of 4,096 tokens.
    yield "across-chunks", [user(document(3500), big[0], "Describe the picture.")], 64, QUIET
    yield "text-16k-inside", [user(document(6000), mid[0], document(4000), mid[1], document(6000), which)], 64, QUIET
    yield "text-32k", [user("sign-koeln.png", document(32000), "Which city was on the sign at the start?")], 48, QUIET
    parts = [part for i in range(10) for part in (document(4800), mid[i])]
    yield "text-48k-ten", [user(*parts, which)], 48, QUIET
    # The same text with the same picture, with another question and with
    # another picture: the last one may read only the text from the cache.
    text = document(6000)
    yield "shared-first", [user(text, big[0], text[:3000], "What is in the picture?")], 48, QUIET
    yield "shared-question", [user(text, big[0], text[:3000], "What does the code do?")], 48, QUIET
    yield "shared-text", [user(text, big[1], text[:3000], "What is in the picture?")], 48, QUIET
    # Pictures at the start: two of them and the text after them fill the first
    # block, so another third one leaves it as it is.
    text = document(2000)
    lead = 600 if block_tokens <= 2112 else 1600

    def three(first: str, second: str, third: str) -> list:
        return [user(first, second, text[:lead], third, text, "Compare the pictures.")]

    yield "pictures-first", three(*big[:3]), 48, QUIET
    yield "pictures-third-other", three(*big[:2], big[3]), 48, QUIET
    yield "pictures-first-other", three(big[3], *big[1:3]), 48, QUIET
    turns = []
    for name in big:
        turns += [user(name, "What stands out here?"), {"role": "assistant", "content": f"The shapes around {name[4]}."}]
    yield "turns-4", [*turns, user("Which one was the most colourful?")], 64, QUIET
    yield "text-100k", [user("sign-paris.png", document(100_000), "chart.png",
                             "Which city was on the first sign, and which bar is the tallest?")], 32, QUIET


def ask(base: str, served: str, messages: list, max_tokens: int, more: dict) -> dict:
    body = {"model": served, "messages": messages, "max_tokens": max_tokens, "temperature": 0.0, "logprobs": True,
            "top_logprobs": reference.TOP_LOGPROBS, "return_token_ids": True, "return_tokens_as_token_ids": True, **more}
    answer = reference.post(f"{base}/v1/chat/completions", with_kwargs(body))
    choice = answer["choices"][0]
    top = [[[reference.token_id(t["token"]), t["logprob"]] for t in place["top_logprobs"]]
           for place in choice["logprobs"]["content"]]
    if len(top) != len(choice["token_ids"]):
        raise RuntimeError(f"{len(top)} logprobs for {len(choice['token_ids'])} tokens")
    return {"prompt_token_ids": answer["prompt_token_ids"], "max_tokens": max_tokens,
            "ignore_eos": more.get("ignore_eos", False),
            "output_token_ids": choice["token_ids"], "finish_reason": choice["finish_reason"], "top_logprobs": top,
            "message": choice["message"], "usage": answer["usage"], **reference.drafts_of(answer)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--served-name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--image-limit", type=int, required=True)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--only", default="")
    ap.add_argument("--max-model-len", type=int, default=0, help="skip chats that do not fit into it (0: none)")
    ap.add_argument("--known", help="a recording of this set")
    ap.add_argument("--longer-than", type=int, default=0)
    ap.add_argument("--block-tokens", type=int, default=2112)
    a = ap.parse_args()
    base = f"http://127.0.0.1:{a.port}"
    tokenizer = AutoTokenizer.from_pretrained(a.model_dir, trust_remote_code=True)
    only = set(filter(None, a.only.split(",")))
    if a.known:
        with open(a.known, encoding="utf-8") as f:
            only |= {r["id"] for r in map(json.loads, f) if len(r["prompt_token_ids"]) > a.longer_than}
    with open(a.out, "w", encoding="utf-8") as out:
        for kind, chats in (("image-short", short_chats()), ("image-long", long_chats(tokenizer, a.block_tokens))):
            for name, messages, max_tokens, more in chats:
                if (only or a.known) and name not in only:
                    continue
                count = pictures_of(messages)
                if count > a.image_limit:
                    print(f"{name:>22}: skipped, {count} images", flush=True)
                    continue
                if a.max_model_len:
                    request = with_kwargs({"model": a.served_name, "messages": messages, **more})
                    length = reference.post(f"{base}/tokenize", request)["count"]
                    if length + max_tokens > a.max_model_len:
                        print(f"{name:>22}: skipped, {length} tokens", flush=True)
                        continue
                start = time.perf_counter()
                record = ask(base, a.served_name, messages, max_tokens, more)
                record = {"id": name, "kind": kind, **record, "images": images_of(messages),
                          "wall_s": round(time.perf_counter() - start, 3)}
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                out.flush()
                print(line(record), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
