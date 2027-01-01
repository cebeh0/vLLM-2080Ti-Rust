# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Goldens of the image processor of Muse Glimmer (Phase 8, building block 9).

`MuseGlimmerImageProcessor` of transformers, which v0.3.8 of the reference
runs on the CPU. Pillow's side of an image, from the file to its pixels, is the
same for both models and has its goldens in image.py. The parts:

  resize  many sizes and token limits: the pixels a picture is resized to for
          all of them, the patches for some
  batch   several images in one call, of equal and of different sizes: whether
          an image has the same patches as by itself
  values  what the processor makes of each of the 256 values of a color, and
          that value in float16, as the vision tower takes it

Each part writes OUT/<part>.jsonl. The patches are those before the
normalization, in the order the processor returns them.

Test-time only; the Rust runtime does not use Python.
"""
import argparse
import hashlib
import json
import os
import random
import warnings
from pathlib import Path

import numpy as np
import torch
from image import pattern, pil

# Another number makes other random cases than those of the tests.
SEED = int(os.environ.get("GOLDEN_SEED", 0))


def image_processor(model):
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(model).image_processor


def patches(processor, images, **options):
    """The patches of `images` as 8-bit values, and their grids."""
    made = processor(images=images, do_rescale=False, do_normalize=False, return_tensors="pt", **options)
    pixels = made["pixel_values"]
    assert pixels.dtype == torch.uint8, pixels.dtype
    return pixels, made["image_grid_thw"].tolist()


def sha256(pixels):
    return hashlib.sha256(pixels.contiguous().numpy().tobytes()).hexdigest()


def part_resize(args):
    from transformers.models.muse_glimmer.image_processing_muse_glimmer import smart_resize

    processor = image_processor(args.model)
    unit = processor.patch_size * processor.merge_size
    rng = random.Random(SEED + 150)
    side = lambda: int(2 ** rng.uniform(0, rng.choice((5, 9, 12, 14))))
    with open(args.out / "resize.jsonl", "w") as out:
        for number in range(20000):
            w, h = side(), side()
            # Squares have several grids that fit equally well.
            if number % 5 == 0:
                h = w
            most = rng.choice((4096, 4096, 4096, 256, 1, rng.randrange(1, 9000)))
            case = {"size": [w, h], "tokens": most, "made": smart_resize(h, w, unit, most)}
            if w * h < 10**6 and case["made"][0] * case["made"][1] < 2 * 10**6 and number % 8 < 2:
                pixels, grid = patches(processor, [pil(pattern(w, h))], max_image_tokens=most)
                assert grid == [[1, case["made"][0] // processor.patch_size, case["made"][1] // processor.patch_size]], case
                case["sha256"] = sha256(pixels)
            print(json.dumps(case), file=out)
    print("20000 cases")


def part_batch(args):
    processor = image_processor(args.model)
    sizes = [(300, 300), (640, 480), (300, 300), (97, 301), (640, 480), (300, 300), (28, 28), (1200, 900), (1200, 900)]
    images = [pil(pattern(w, h)) for w, h in sizes]
    # Equal sizes with different pixels
    images[2] = images[2].transpose(0)
    images[5] = images[5].transpose(1)
    images[8] = images[8].transpose(1)
    pixels, grids = patches(processor, images)
    differ, at = 0, 0
    with open(args.out / "batch.jsonl", "w") as out:
        for image, grid in zip(images, grids):
            count = grid[1] * grid[2]
            alone, own = patches(processor, [image])
            same = own == [grid] and torch.equal(alone, pixels[at:at + count])
            differ += not same
            print(json.dumps({"size": list(image.size), "grid": grid, "same": same}), file=out)
            at += count
    assert at == len(pixels)
    print(f"{len(images)} cases")
    if differ:
        raise SystemExit(f"{differ} images differ from the ones by themselves")


def part_values(args):
    processor = image_processor(args.model)
    unit = processor.patch_size * processor.merge_size
    size = (16 * unit, unit)
    ramp = np.arange(size[0] * size[1] * 3, dtype=np.int64).reshape(size[1], size[0], 3) * 37 % 256
    image = pil(ramp.astype(np.uint8))
    raw, _ = patches(processor, [image])
    made = processor(images=[image], return_tensors="pt")["pixel_values"]
    assert made.dtype == torch.float32 and made.shape == raw.shape
    with open(args.out / "values.jsonl", "w") as out:
        for value in range(256):
            found = made[raw == value]
            assert len(found) and (found == found[0]).all(), value
            bits = [int(found[:1].view(torch.int32)), int(found[:1].to(torch.float16).view(torch.int16)) & 0xFFFF]
            print(json.dumps({"value": value, "float32": bits[0], "float16": bits[1]}), file=out)
    print("256 cases")


PARTS = {"resize": part_resize, "batch": part_batch, "values": part_values}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--part", required=True, choices=PARTS)
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    warnings.simplefilter("ignore")
    torch.set_num_threads(2)
    PARTS[args.part](args)


if __name__ == "__main__":
    main()
