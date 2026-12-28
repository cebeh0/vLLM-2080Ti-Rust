# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Client of run_tape.sh for chats with images (Phase 5, block 13).

For each scenario it arms the tape hook through <trace-dir>/TAPE with the
scenario's label and flags, sends one chat with its images as data URLs, waits
for the answer and disarms the hook. The pictures are drawn here from their
size and a seed and written as PNG files to <out>/../images/, so that a test
can load, preprocess and embed the same files.

Scenarios:
  full      one small picture; every module output of every step (the vision
            tower's and the text model's), the weight manifest and the module
            list.
  two       two pictures of different sizes: one run of the vision tower over
            both.
  repeat    the same picture twice around another one: the second copy is
            taken from the encoder cache of the same step.
  budget    five pictures of 1024 tokens: more than the encoder's budget of
            4096 tokens for one step.
  cut       a picture across the end of the first chunk of 4096 tokens, after
            a long text: both chunks take a part of the picture's embeddings.
  size-WxH  one picture of that size, one output token.
But for `full`, only the vision tower's stages, the text model's output and
the logits are dumped, and the QSA block selections (above the indexer budget
of 2048 tokens the reference does not select them deterministically).

Muse Glimmer (Phase 8) gets the same pictures, which become more tokens each,
but for `full`: one just larger than a window of its encoder, of which only the
encoder's modules are dumped.

Every request is greedy and asks for logprobs 5 with token ids. Output: one
line per request with the scenario, the pictures, the prompt token ids (with
the pictures' placeholders expanded), the output token ids and top logprobs.

Usage: tape_image.py --model-dir DIR --served-name NAME --trace-dir DIR --out FILE
                     [--scenarios full,two] [--port 8000]
"""
import argparse
import base64
import io
import json
import os
import random
import sys
import time

from PIL import Image, ImageDraw

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import reference  # noqa: E402
from engine_load import model_type  # noqa: E402

LOGPROBS = 5
# The blocks and the patch embedding have no hooks: `support_torch_compile`
# calls their forward directly.
STAGES = ["visual", "visual.input_norm", "visual.patch_embed.proj", "visual.blocks.0.mlp",
          "visual.blocks.13.mlp", "visual.blocks.26.mlp", "visual.merger",
          "language_model.model", "language_model.logits_processor"]
MUSE_BLOCK = ["ln_1", "attn.qkv_proj", "attn.apply_rotary_emb", "attn.attn", "attn.o_proj", "attn",
              "ln_2", "mlp.c_fc", "mlp.c_proj", "mlp"]
# The text model runs no hooks: its output is the one of the module "".
MUSE_STAGES = ["vision_encoder.conv1_linear", "vision_encoder.ln_pre",
               *(f"vision_encoder.transformer.{b}" for b in (0, 3, 24, 48, 49)),
               "vision_encoder.ln_post", "vision_encoder", "vision_adapter", "vision_projection",
               "perception_emb_norm", "", "logits_processor"]
MUSE_FULL = [*MUSE_STAGES, "vision_adapter.c_fc", "vision_adapter.c_proj",
             *(f"vision_encoder.transformer.{b}" for b in range(50)),
             *(f"vision_encoder.transformer.{b}.{m}" for b in range(50) for m in MUSE_BLOCK)]
SIZES = ((256, 256), (40, 40), (500, 2000), (2000, 500), (1024, 1024), (1333, 777),
         (3000, 2000), (6000, 40), (40, 6000), (333, 1000), (700, 700), (1500, 160))

# name -> (content parts, max_tokens, flags). A part is a text, ("words", n) for
# n numbered words, or (width, height, seed) for a picture.
SCENARIOS = {
    "full": ([(288, 256, 1), "Describe the picture in one sentence."], 4,
             {"dump": True, "values": True, "weights": True}),
    "two": (["Compare the two pictures.", (256, 320, 2), (640, 480, 3)], 3, {}),
    "repeat": ([(300, 260, 4), "Then", (420, 380, 5), "and again", (300, 260, 4),
                "What changed?"], 3, {}),
    "budget": ([(1024, 1024, seed) for seed in range(10, 15)]
               + ["Which picture has the most lines?"], 3, {}),
    "cut": ([("words", 1500), (1024, 1024, 20), "What is in the picture?"], 3, {}),
    **{f"size-{w}x{h}": ([(w, h, 30 + i), "What is it?"], 1, {})
       for i, (w, h) in enumerate(SIZES)},
}


MUSE_SCENARIOS = {name: (parts, max_tokens, {"dump_only": MUSE_STAGES})
                  for name, (parts, max_tokens, _) in SCENARIOS.items()}
MUSE_SCENARIOS["full"] = ([(500, 480, 1), "Describe the picture in one sentence."], 2,
                          {"dump_only": MUSE_FULL, "values": True})


def picture(w: int, h: int, seed: int) -> bytes:
    """A PNG with a colour gradient, shapes, text and a patch of noise."""
    rng = random.Random(seed)
    img = Image.linear_gradient("L").resize((w, h))
    base = Image.merge("RGB", (img, img.transpose(Image.Transpose.ROTATE_180),
                               Image.new("L", (w, h), rng.randrange(256))))
    d = ImageDraw.Draw(base)
    for _ in range(24):
        x0, y0 = rng.randrange(w), rng.randrange(h)
        x1, y1 = x0 + rng.randrange(1, w + 1) // 3, y0 + rng.randrange(1, h + 1) // 3
        color = tuple(rng.randrange(256) for _ in range(3))
        rng.choice((d.rectangle, d.ellipse))([x0, y0, x1, y1], fill=color)
        d.line([x0, y1, x1, y0], fill=(0, 0, 0), width=2)
    d.text((min(8, w // 4), min(8, h // 4)), f"{w}x{h} #{seed}", fill=(255, 255, 255))
    nw, nh = min(w, 64), min(h, 64)
    noise = Image.frombytes("RGB", (nw, nh), rng.randbytes(3 * nw * nh))
    base.paste(noise, (w - nw, h - nh))
    buf = io.BytesIO()
    base.save(buf, format="PNG")
    return buf.getvalue()


def build(parts, images_dir):
    content, names = [], []
    for part in parts:
        if isinstance(part, str):
            content.append({"type": "text", "text": part})
        elif part[0] == "words":
            words = " ".join(f"{i} apples" for i in range(part[1]))
            content.append({"type": "text", "text": words})
        else:
            name = "{}x{}-{}.png".format(*part)
            data = picture(*part)
            with open(os.path.join(images_dir, name), "wb") as f:
                f.write(data)
            url = "data:image/png;base64," + base64.b64encode(data).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": url}})
            names.append(name)
    return content, names


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--served-name", required=True)
    ap.add_argument("--trace-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scenarios", default=",".join(SCENARIOS))
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    muse = model_type(a.model_dir) == "muse_glimmer"
    scenarios = MUSE_SCENARIOS if muse else SCENARIOS
    base = f"http://127.0.0.1:{a.port}"
    images_dir = os.path.join(os.path.dirname(a.out), "images")
    os.makedirs(images_dir, exist_ok=True)
    control = os.path.join(a.trace_dir, "TAPE")
    with open(a.out, "w", encoding="utf-8") as out:
        for name in a.scenarios.split(","):
            parts, max_tokens, flags = scenarios[name]
            content, images = build(parts, images_dir)
            body = {"model": a.served_name, "messages": [{"role": "user", "content": content}],
                    "max_tokens": max_tokens, "temperature": 0.0, "logprobs": True,
                    "top_logprobs": LOGPROBS, "return_token_ids": True,
                    "return_tokens_as_token_ids": True}
            # Muse Glimmer's template writes the day into the prompt.
            body["chat_template_kwargs"] = (
                {"current_date": "2026-12-28"} if muse else {"enable_thinking": False})
            label = f"image-{name}"
            with open(control, "w") as f:
                json.dump({"label": label, "skip": 0, "steps": 1000,
                           **(flags or {"dump_only": STAGES, "dump_topk": True})}, f)
            time.sleep(0.5)
            start = time.perf_counter()
            try:
                res = reference.post(f"{base}/v1/chat/completions", body)
            finally:
                with open(control, "w") as f:
                    json.dump({"label": ""}, f)
            choice = res["choices"][0]
            top = [[[reference.token_id(t["token"]), t["logprob"]] for t in pos["top_logprobs"]]
                   for pos in choice["logprobs"]["content"]]
            rec = {"scenario": name, "label": label, "images": images,
                   "text": [p for p in parts if isinstance(p, str)],
                   "prompt_token_ids": res["prompt_token_ids"],
                   "output_token_ids": choice["token_ids"], "top_logprobs": top,
                   "finish_reason": choice["finish_reason"], "usage": res["usage"],
                   "wall_s": round(time.perf_counter() - start, 3)}
            out.write(json.dumps(rec) + "\n")
            out.flush()
            print(f"{label:>18}: {len(rec['prompt_token_ids']):>6} + "
                  f"{len(rec['output_token_ids'])} {rec['wall_s']:.1f}s", flush=True)
            time.sleep(0.5)
    return 0


if __name__ == "__main__":
    sys.exit(main())
