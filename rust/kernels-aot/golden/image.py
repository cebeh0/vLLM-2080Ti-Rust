# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Goldens of the images (Phase 5, building block 12).

Makes a set of PNG, JPEG, WebP, GIF and BMP files and lets the reference's
`ImageMediaIO` load each one, as it does for a request. The files come from
Pillow's own writers, from libwebp with settings Pillow does not offer, and
from small writers below for what no library writes on request: interlaced and
16-bit PNG, unusual sampling factors in JPEG, frames beside the origin in GIF
and WebP, run lengths in BMP. The parts run on their own, so `image.sh` starts
them side by side:

  files    every kind of file, whole
  broken   the small ones of them again, damaged at random
  jpeg     JPEG files with scans or data missing, large ones, and ones with
           arithmetic coding, made with the library that Pillow comes with
  webp     random WebP streams, whole and with their end missing, and the
           files with other data in them
  exif     a small picture with random EXIF tags around its orientation
  sizes    images whose size matters: the checkpoint's image processor with
           the limits of the launcher and with its own
  urls, fetch  images by URL, see image_urls.py
  resize   many sizes and limits, for pictures both sides can draw; only
           OUT/resize.jsonl
  positions  the M-RoPE positions of prompts with images (building block 13); only
           OUT/positions.jsonl

Each part writes OUT/<part>.bin, the files one after the other, OUT/<part>.rgb,
the pixels one after the other, and OUT/<part>.jsonl with a line per file:
where it is, and either its size and pixels or the kind and text of the error.
`sizes` has the patches of the image processor instead of the pixels.

Test-time only; the Rust runtime does not use Python.
"""
import argparse
import ctypes
import glob
import hashlib
import io
import json
import os
import random
import re
import struct
import warnings
import zlib
from pathlib import Path

import numpy as np
import torch
from image_urls import part_fetch, part_urls

# ---------------------------------------------------------------- pictures


def photo(w, h, channels=3, seed=0, noise=6):
    """Slow waves, an edge and a little noise."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    planes = []
    for c in range(channels):
        fx, fy, phase = rng.uniform(0.02, 0.3), rng.uniform(0.02, 0.3), rng.uniform(0, 6)
        plane = 128 + 90 * np.sin(fx * x + phase) * np.cos(fy * y + c)
        plane[(x - w * 0.6) ** 2 + (y - h * 0.4) ** 2 < (min(w, h) * 0.25) ** 2] += 70 * (-1) ** c
        planes.append(plane + rng.normal(0, noise, (h, w)))
    return np.clip(np.stack(planes, -1), 0, 255).astype(np.uint8)


def random_pixels(w, h, channels=3, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (h, w, channels), dtype=np.uint8)


def flat(w, h, seed=0, colors=9):
    """Blocks of few colors."""
    rng = np.random.default_rng(seed)
    palette = rng.integers(0, 256, (colors, 3), dtype=np.uint8)
    cells = rng.integers(0, colors, (h // 5 + 1, w // 7 + 1))
    index = np.repeat(np.repeat(cells, 5, 0), 7, 1)[:h, :w]
    return palette[index], index.astype(np.uint8), palette


def pil(array, mode=None):
    from PIL import Image

    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]
    return Image.fromarray(array) if mode is None else Image.fromarray(array).convert(mode)


def saved(image, kind, **options):
    buffer = io.BytesIO()
    image.save(buffer, kind, **options)
    return buffer.getvalue()


def exif(orientation, order="MM", kind=3, count=1, prefix=b"Exif\0\0", more=()):
    """An EXIF block with the orientation and maybe other tags."""
    end = ">" if order == "MM" else "<"
    tags = sorted([(0x112, kind, count, orientation), *more])
    out = order.encode() + struct.pack(end + "HI", 42, 8) + struct.pack(end + "H", len(tags))
    for tag, kind, count, value in tags:
        form = "B3x" if kind in (1, 2) and value < 256 else end + ("Hxx" if kind == 3 else "I")
        out += struct.pack(end + "HHI", tag, kind, count) + struct.pack(form, value)
    return prefix + out + struct.pack(end + "I", 0)


# --------------------------------------------------------------------- PNG


def chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def png(samples, depth, color, interlace=0, filters=(0, 1, 2, 3, 4), level=6, strategy=0, before=(), after=(), split=None,
        height=None):
    """`samples`: height x width x channels."""
    h, w, channels = samples.shape
    bpp = max(1, depth * channels // 8)

    def rows(part):
        out, last = b"", None
        for number, row in enumerate(part):
            if depth == 16:
                raw = row.astype(">u2").tobytes()
            elif depth == 8:
                raw = row.astype(np.uint8).tobytes()
            else:
                bits = ((row.reshape(-1, 1).astype(int) >> np.arange(depth - 1, -1, -1)) & 1).reshape(-1)
                raw = np.packbits(bits.astype(np.uint8)).tobytes()
            line = np.frombuffer(raw, np.uint8).astype(int)
            up = np.zeros_like(line) if last is None else last
            left = np.concatenate([np.zeros(bpp, int), line])[: len(line)]
            corner = np.concatenate([np.zeros(bpp, int), up])[: len(line)]
            kind = filters[number % len(filters)]
            if kind == 0:
                by = 0
            elif kind == 1:
                by = left
            elif kind == 2:
                by = up
            elif kind == 3:
                by = (left + up) // 2
            else:
                p = left + up - corner
                pa, pb, pc = abs(p - left), abs(p - up), abs(p - corner)
                by = np.where((pa <= pb) & (pa <= pc), left, np.where(pb <= pc, up, corner))
            out += bytes([kind]) + ((line - by) % 256).astype(np.uint8).tobytes()
            last = line
        return out

    if interlace:
        raw = b""
        for x0, y0, dx, dy in ((0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)):
            part = samples[y0::dy, x0::dx]
            if part.shape[0] and part.shape[1]:
                raw += rows(part)
    else:
        raw = rows(samples)
    packer = zlib.compressobj(level, zlib.DEFLATED, 15, 9, strategy)
    data = packer.compress(raw) + packer.flush()
    split = split or len(data)
    out = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, height or h, depth, color, 0, 0, interlace))
    for piece in before:
        out += chunk(*piece)
    for at in range(0, len(data), split):
        out += chunk(b"IDAT", data[at: at + split])
    for piece in after:
        out += chunk(*piece)
    return out + chunk(b"IEND", b"")


def png_files():
    rng = np.random.default_rng(1)
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
    for color, depths in ((0, (1, 2, 4, 8, 16)), (2, (8, 16)), (3, (1, 2, 4, 8)), (4, (8, 16)), (6, (8, 16))):
        for depth in depths:
            for interlace in (0, 1):
                for w, h in ((37, 29), (8, 8), (1, 1), (3, 9), (5, 1)):
                    if depth >= 8 and color != 3:
                        scale = 257 if depth == 16 else 1
                        samples = photo(w, h, channels[color], depth + color).astype(int) * scale
                        if depth == 16:
                            samples = np.clip(samples + rng.integers(-200, 200, samples.shape), 0, 65535)
                    else:
                        samples = rng.integers(0, 1 << depth, (h, w, 1))
                    palette = rng.integers(0, 256, 3 << depth, dtype=np.uint8).tobytes() if color == 3 else None
                    before = [(b"PLTE", palette)] if palette else []
                    name = f"png-{color}-{depth}-{'i' if interlace else 'n'}-{w}x{h}"
                    yield name, png(samples, depth, color, interlace, before=before)
                    if w != 37:
                        continue
                    # Transparency: a color that occurs, and one that does not.
                    if color in (0, 2):
                        for which, pixel in (("hit", samples[3, 4]), ("miss", samples[3, 4] ^ 1)):
                            trns = struct.pack(f">{channels[color]}H", *map(int, pixel))
                            yield f"{name}-trns-{which}", png(samples, depth, color, interlace, before=[(b"tRNS", trns)])
                        yield f"{name}-trns-high", png(samples, depth, color, interlace,
                                                       before=[(b"tRNS", b"\x01\x00" * channels[color])])
                    if color == 3:
                        size = 1 << depth
                        for which, trns in (("all", rng.integers(0, 256, size, dtype=np.uint8).tobytes()),
                                            ("one", b"\xff" * (size // 2) + b"\0" + b"\xff" * (size // 2 - 1)),
                                            ("short", bytes([0, 128][: size // 2])), ("solid", b"\xff" * size), ("empty", b""),
                                            ("long", bytes(range(256)) + b"\x01" * 9)):
                            yield f"{name}-trns-{which}", png(samples, depth, color, interlace,
                                                              before=[(b"PLTE", palette), (b"tRNS", trns)])
                        yield f"{name}-palette-short", png(samples, depth, color, interlace, before=[(b"PLTE", palette[:4])])
                        yield f"{name}-palette-none", png(samples, depth, color, interlace)
                        yield f"{name}-trns-first", png(samples, depth, color, interlace,
                                                        before=[(b"tRNS", b"\x00\x40"), (b"PLTE", palette)])
    base = photo(41, 33, 3, 5)
    for number in range(5):
        yield f"png-filter-{number}", png(base, 8, 2, filters=(number,))
    yield "png-filter-bad", png(base, 8, 2, filters=(0, 1, 9, 2))
    yield "png-stored", png(base, 8, 2, level=0)
    yield "png-fixed", png(base, 8, 2, strategy=zlib.Z_FIXED)
    yield "png-huffman-only", png(base, 8, 2, strategy=zlib.Z_HUFFMAN_ONLY)
    yield "png-flat", png(flat(83, 61, 3)[0], 8, 2, level=9)
    yield "png-pieces", png(base, 8, 2, split=7)
    yield "png-pieces-empty", png(base, 8, 2, split=1000, before=[(b"IDAT", b"")])
    yield "png-too-many-rows", png(base, 8, 2, height=20)
    yield "png-too-few-rows", png(base, 8, 2, height=40)
    yield "png-too-few-rows-interlaced", png(base, 8, 2, interlace=1, height=40)
    yield "png-tail", png(base, 8, 2) + b"tail"
    yield "png-no-end", png(base, 8, 2)[:-12]
    xmp = b'<x:xmpmeta><rdf:Description tiff:Orientation="6"/></x:xmpmeta>'
    raw_exif = exif(6)
    profile = f"\nexif\n{len(raw_exif):8}\n{raw_exif.hex()}\n".encode()
    marks = {
        "exif": (b"eXIf", raw_exif[6:]), "exif-prefixed": (b"eXIf", raw_exif), "exif-bad": (b"eXIf", b"MM\0*"),
        "exif-empty": (b"eXIf", b""), "exif-text": (b"tEXt", b"exif\0" + raw_exif),
        "raw-profile": (b"zTXt", b"Raw profile type exif\0\0" + zlib.compress(profile)),
        "raw-profile-plain": (b"tEXt", b"Raw profile type exif\0" + profile),
        "raw-profile-odd": (b"tEXt", b"Raw profile type exif\0\nexif\n 4\nabc\n"),
        "xmp": (b"iTXt", b"XML:com.adobe.xmp\0\0\0\0\0" + xmp),
        "xmp-packed": (b"iTXt", b"XML:com.adobe.xmp\0\x01\0\0\0" + zlib.compress(xmp)),
        "xmp-latin": (b"iTXt", b"XML:com.adobe.xmp\0\0\0\0\0" + b"\xff" + xmp.replace(b'="6"', b">3<")),
        "xmp-text": (b"tEXt", b"XML:com.adobe.xmp\0" + xmp), "xmp-one": (b"tEXt", b"xmp\0" + xmp),
        "transparency-text": (b"tEXt", b"transparency\0x"), "text-method": (b"zTXt", b"k\0\x05" + b"x"),
        "text-bad": (b"zTXt", b"k\0\0" + b"xyz"), "text-latin": (b"tEXt", b"\xe4\xf6\0\xff\xfe"), "text-empty": (b"tEXt", b""),
        "icc-method": (b"iCCP", b"name\0\x01xx"), "icc-short": (b"iCCP", b"name"), "icc-bad": (b"iCCP", b"name\0\0xx"),
        "phys-short": (b"pHYs", b"\0"), "gamma-short": (b"gAMA", b"\0"), "chrm-short": (b"cHRM", b"\0" * 31),
        "srgb-short": (b"sRGB", b""), "trns-short": (b"tRNS", b"\0\0\0"), "private": (b"abCD", b"123"), "odd-name": (b"a1_2", b"x"),
        "bad-name": (b"a.b2", b"x"), "actl": (b"acTL", struct.pack(">II", 2, 0)), "actl-short": (b"acTL", b"\0" * 7),
        "actl-zero": (b"acTL", b"\0" * 8), "fctl-short": (b"fcTL", b"\0"), "fctl": (b"fcTL", struct.pack(">IIIIIHHBB", 0, 9, 7, 3, 2, 1, 10, 0, 0)),
        "fctl-full": (b"fcTL", struct.pack(">IIIIIHHBB", 0, 41, 33, 0, 0, 1, 10, 2, 1)),
        "fctl-out": (b"fcTL", struct.pack(">IIIIIHHBB", 0, 41, 33, 1, 0, 1, 10, 0, 0)),
        "fctl-sequence": (b"fcTL", struct.pack(">IIIIIHHBB", 3, 41, 33, 0, 0, 1, 10, 0, 0)), "ihdr-again": (b"IHDR", struct.pack(">IIBBBBB", 20, 30, 8, 2, 0, 0, 0)),
        "ihdr-gray": (b"IHDR", struct.pack(">IIBBBBB", 41, 99, 8, 0, 0, 0, 0)), "dummy-idat": (b"DDAT", b"xx"),
        "fdat": (b"fdAT", b"\0\0\0\0" + b"xx"),
    }
    for name, mark in marks.items():
        yield f"png-mark-{name}", png(base, 8, 2, before=[mark])
        yield f"png-mark-{name}-after", png(base, 8, 2, after=[mark])
    for name, header in {
        "short": struct.pack(">IIBBBB", 4, 4, 8, 2, 0, 0), "long": struct.pack(">IIBBBBBB", 41, 33, 8, 2, 0, 0, 0, 7),
        "depth": struct.pack(">IIBBBBB", 41, 33, 3, 2, 0, 0, 0), "color": struct.pack(">IIBBBBB", 41, 33, 8, 5, 0, 0, 0),
        "filter": struct.pack(">IIBBBBB", 41, 33, 8, 2, 0, 1, 0), "packing": struct.pack(">IIBBBBB", 41, 33, 8, 2, 9, 0, 0),
        "interlace": struct.pack(">IIBBBBB", 41, 33, 8, 2, 0, 0, 7), "flat": struct.pack(">IIBBBBB", 41, 0, 8, 2, 0, 0, 0),
        "large": struct.pack(">IIBBBBB", 20000, 20000, 8, 2, 0, 0, 0), "huge": struct.pack(">IIBBBBB", 13400, 13400, 1, 0, 0, 0, 0),
        "negative": struct.pack(">IIBBBBB", 2**31 + 5, 1, 1, 0, 0, 0, 0),
    }.items():
        yield f"png-header-{name}", b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + png(base, 8, 2)[33:]
    yield "png-signature-only", b"\x89PNG\r\n\x1a\n"
    yield "png-no-header", b"\x89PNG\r\n\x1a\n" + png(base, 8, 2)[33:]
    # Image data that goes on in the chunks of an animation
    whole = png(base, 8, 2)
    at = whole.index(b"IDAT") + 4
    size = int.from_bytes(whole[at - 8: at - 4], "big")
    packed, half = whole[at: at + size], size // 2
    head, first = whole[: at - 8], chunk(b"IDAT", packed[:half])
    for name, parts in {
        "frame": [first, chunk(b"fdAT", b"\0\0\0\0" + packed[half:])], "frame-1": [first, chunk(b"fdAT", b"\0\0\0\1" + packed[half:])],
        "frames": [first, chunk(b"fdAT", b"\0\0\0\0" + packed[half:-9]), chunk(b"fdAT", b"\0\0\0\1" + packed[-9:])],
        "frames-0": [first, chunk(b"fdAT", b"\0\0\0\0" + packed[half:-9]), chunk(b"fdAT", b"\0\0\0\0" + packed[-9:])],
        "frame-short": [first, chunk(b"fdAT", b"\0\0")], "other": [first, chunk(b"tEXt", b"a\0b"), chunk(b"IDAT", packed[half:])],
        "other-exif": [first, chunk(b"eXIf", exif(6)[6:]), chunk(b"IDAT", packed[half:])], "text-exif": [chunk(b"IDAT", packed), chunk(b"eXIf", exif(6)[6:]), chunk(b"IDAT", b"")],
        "dummy": [first, chunk(b"DDAT", packed[half:])], "empty": [first, chunk(b"IDAT", b""), chunk(b"IDAT", packed[half:])],
    }.items():
        yield f"png-data-{name}", head + b"".join(parts) + chunk(b"IEND", b"")
    for name, area in {"flat": (0, 33, 0, 0), "thin": (41, 0, 0, 0), "flat-beside": (0, 3, 9, 7), "thin-beside": (3, 0, 9, 7), "one": (1, 1, 40, 32), "wide": (42, 33, 0, 0), "high": (41, 34, 0, 0)}.items():
        yield f"png-mark-fctl-{name}", png(base, 8, 2, before=[(b"fcTL", struct.pack(">IIIIIHHBB", 0, *area, 1, 10, 0, 0))])
    broken_sum = bytearray(png(base, 8, 2, before=[(b"tEXt", b"a\0b")]))
    broken_sum[33 + 8 + 3] ^= 1
    yield "png-checksum", bytes(broken_sum)
    frames = [pil(photo(33, 21, 3, seed)) for seed in range(3)]
    yield "png-animated", saved(frames[0], "PNG", save_all=True, append_images=frames[1:], duration=50)
    yield "png-animated-default", saved(frames[0], "PNG", save_all=True, append_images=frames[1:], default_image=True)
    for mode in ("1", "L", "LA", "P", "RGB", "RGBA", "I;16"):
        image = pil(photo(45, 31, 4, 8), "RGBA")
        image = image.convert("I").point(lambda v: v * 200 + 7).convert("I;16") if mode == "I;16" else image.convert(mode)
        yield f"png-pillow-{mode.replace(';', '')}", saved(image, "PNG")


# -------------------------------------------------------------------- JPEG


def segments(data):
    """Offsets of the markers up to the first scan."""
    at = 2
    while True:
        assert data[at] == 0xFF, at
        yield data[at + 1], at
        if data[at + 1] == 0xDA:
            return
        at += 2 + struct.unpack(">H", data[at + 2: at + 4])[0]


def patched(data, factors=None, size=None, adobe=None, ids=None):
    """Changes the frame header; the entropy-coded data stays as it is."""
    data = bytearray(data)
    for marker, at in list(segments(data)):
        if marker in (0xC0, 0xC1, 0xC2):
            if size:
                data[at + 5: at + 9] = struct.pack(">HH", size[1], size[0])
            for c in range(data[at + 9]):
                if factors:
                    data[at + 11 + 3 * c] = factors[c]
                if ids:
                    data[at + 10 + 3 * c] = ids[c]
        elif marker == 0xDA and ids:
            for c in range(data[at + 4]):
                data[at + 5 + 2 * c] = ids[c]
        elif marker == 0xEE and adobe is not None:
            data[at + 15] = adobe
    return bytes(data)


def with_segment(data, marker, payload):
    return data[:2] + bytes([0xFF, marker]) + struct.pack(">H", len(payload) + 2) + payload + data[2:]


def without(data, dropped):
    out, last = data[:2], None
    for marker, at in segments(data):
        if last is not None and last[0] not in dropped:
            out += data[last[1]: at]
        last = (marker, at)
    return out + data[last[1]:]


def jpeg_files():
    image = pil(photo(67, 45, 3, 11))
    for quality in (1, 5, 30, 75, 90, 95, 100):
        for subsampling in (0, 1, 2):
            for progressive in (False, True):
                yield (f"jpeg-q{quality}-s{subsampling}-{'p' if progressive else 'b'}",
                       saved(image, "JPEG", quality=quality, subsampling=subsampling, progressive=progressive))
    noise = pil(random_pixels(50, 39, 3, 2))
    for subsampling in (0, 1, 2):
        yield f"jpeg-noise-s{subsampling}", saved(noise, "JPEG", quality=92, subsampling=subsampling)
        yield f"jpeg-noise-s{subsampling}-p", saved(noise, "JPEG", quality=92, subsampling=subsampling, progressive=True)
    for w, h in ((1, 1), (2, 2), (3, 3), (4, 5), (5, 4), (7, 9), (8, 8), (16, 16), (17, 15), (1, 40), (40, 1), (2, 33), (33, 2), (31, 32),
                 (49, 65), (128, 96)):
        for subsampling in (0, 1, 2):
            for progressive in (False, True):
                yield (f"jpeg-{w}x{h}-s{subsampling}-{'p' if progressive else 'b'}",
                       saved(pil(photo(w, h, 3, w * h)), "JPEG", quality=85, subsampling=subsampling, progressive=progressive))
    # The other sampling factors with as many blocks as a unit had.
    square = pil(photo(64, 64, 3, 13))
    two, one = saved(square, "JPEG", quality=88, subsampling=2), saved(square, "JPEG", quality=88, subsampling=1)
    none = saved(square, "JPEG", quality=88, subsampling=0)
    for name, data, factors, sizes in (
        ("1x2", one, (0x12, 0x11, 0x11), ((64, 64), (61, 63), (5, 256))), ("4x1", two, (0x41, 0x11, 0x11), ((128, 32), (123, 30), (100, 40))),
        ("1x4", two, (0x14, 0x11, 0x11), ((32, 128), (30, 121))), ("full-2x1", two, (0x21, 0x21, 0x21), ((64, 64),)),
        ("odd-v", two, (0x21, 0x12, 0x21), ((64, 64), (63, 50))), ("odd-h", two, (0x12, 0x21, 0x12), ((64, 64), (63, 50))),
        ("chroma-larger", one, (0x11, 0x21, 0x11), ((64, 64), (61, 59))), ("luma-smaller", one, (0x11, 0x11, 0x21), ((64, 64),)),
        ("3x1", one, (0x31, 0x11, 0x11), ((64, 64),)), ("2x3", two, (0x22, 0x13, 0x11), ((64, 64),)), ("all-2x2", none, (0x22, 0x22, 0x22), ((64, 64),)),
        ("zero", one, (0x01, 0x11, 0x11), ((64, 64),)), ("five", one, (0x51, 0x11, 0x11), ((64, 64),)), ("too-many", two, (0x44, 0x22, 0x22), ((64, 64),)),
        ("gray-chroma", two, (0x11, 0x22, 0x11), ((64, 64), (60, 60))), ("2x1-1x1-2x1", one, (0x21, 0x11, 0x21), ((64, 64),)),
    ):
        for w, h in sizes:
            yield f"jpeg-factors-{name}-{w}x{h}", patched(data, factors, (w, h))
    gray = saved(pil(photo(51, 38, 1, 4)), "JPEG", quality=80)
    yield "jpeg-gray", gray
    yield "jpeg-gray-p", saved(pil(photo(51, 38, 1, 4)), "JPEG", quality=80, progressive=True)
    # A single component is never interleaved, whatever its factors.
    yield "jpeg-gray-2x2", patched(gray, (0x22,))
    yield "jpeg-gray-4x1", patched(gray, (0x41,))
    cmyk = saved(pil(photo(43, 34, 4, 6), "RGBA").convert("RGB").convert("CMYK"), "JPEG", quality=90)
    yield "jpeg-cmyk", cmyk
    yield "jpeg-cmyk-p", saved(pil(photo(43, 34, 3, 6)).convert("CMYK"), "JPEG", quality=90, progressive=True)
    yield "jpeg-ycck", patched(cmyk, adobe=2)
    yield "jpeg-ycck-1", patched(cmyk, adobe=1)
    yield "jpeg-cmyk-9", patched(cmyk, adobe=9)
    yield "jpeg-cmyk-plain", without(cmyk, {0xEE})
    wide = photo(43, 34, 4, 9)
    from PIL import Image

    channels = Image.merge("CMYK", [pil(wide[..., c: c + 1]) for c in range(4)])
    for subsampling in (0, 1, 2):
        yield f"jpeg-cmyk-s{subsampling}", saved(channels, "JPEG", quality=90, subsampling=subsampling)
    rgb = saved(image, "JPEG", quality=85, keep_rgb=True)
    yield "jpeg-rgb", rgb
    yield "jpeg-rgb-adobe-1", patched(rgb, adobe=1)
    yield "jpeg-rgb-adobe-7", patched(rgb, adobe=7)
    plain = without(saved(image, "JPEG", quality=85), {0xE0})
    yield "jpeg-no-jfif", plain
    yield "jpeg-ids-rgb", patched(plain, ids=b"RGB")
    yield "jpeg-ids-012", patched(plain, ids=(0, 1, 2))
    yield "jpeg-ids-odd", patched(plain, ids=(7, 9, 200))
    yield "jpeg-ids-same", patched(plain, ids=(1, 1, 1))
    yield "jpeg-ids-rgb-jfif", patched(saved(image, "JPEG", quality=85), ids=b"RGB")
    yield "jpeg-ids-rgb-adobe", patched(rgb, ids=b"RGB", adobe=0)
    yield "jpeg-optimized", saved(image, "JPEG", quality=85, optimize=True)
    for blocks in (1, 3, 7):
        for progressive in (False, True):
            yield (f"jpeg-restart-{blocks}-{'p' if progressive else 'b'}",
                   saved(image, "JPEG", quality=85, restart_marker_blocks=blocks, progressive=progressive))
    yield "jpeg-restart-rows", saved(image, "JPEG", quality=85, restart_marker_rows=1)
    yield "jpeg-tables-16", saved(image, "JPEG", qtables=[[min(65535, 40 * (i + 1)) for i in range(64)], [300] * 64])
    yield "jpeg-tables-3", saved(image, "JPEG", qtables=[[i + 1 for i in range(64)], [9] * 64, [30] * 64])
    data = saved(image, "JPEG", quality=85)
    yield "jpeg-tail", data + b"tail\xff\xd8\xff"
    yield "jpeg-no-end", data[:-2]
    yield "jpeg-fill", data[:2] + b"\xff\xff\xff" + data[2:]
    yield "jpeg-junk", data[:2] + data[2:20] + b"\x01\x02" + data[20:]
    yield "jpeg-comment", with_segment(data, 0xFE, b"hello")
    yield "jpeg-shorter", patched(data, size=(67, 20))
    yield "jpeg-taller", patched(data, size=(67, 90))
    yield "jpeg-narrower", patched(data, size=(40, 45))
    yield "jpeg-flat", patched(data, size=(67, 0))
    yield "jpeg-large", patched(data, size=(20000, 20000))
    for kind in (0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB):
        other = bytearray(data)
        other[next(at for marker, at in segments(data) if marker == 0xC0) + 1] = kind
        yield f"jpeg-kind-{kind:x}", bytes(other)
    twelve = bytearray(data)
    twelve[next(at for marker, at in segments(data) if marker == 0xC0) + 4] = 12
    yield "jpeg-12-bit", bytes(twelve)
    small = pil(photo(35, 22, 3, 20))
    base = saved(small, "JPEG", quality=85)
    for orientation in range(0, 10):
        yield f"jpeg-exif-{orientation}", with_segment(base, 0xE1, exif(orientation))
    for name, block in {
        "little": exif(6, "II"), "long": exif(6, kind=4), "byte": exif(6, kind=1), "slong": exif(6, kind=9), "text": exif(6, kind=2),
        "undefined": exif(6, kind=7), "two": exif(6, count=2), "none": exif(6, count=0), "float": exif(6, kind=11), "unknown": exif(6, kind=99),
        "more": exif(6, more=[(0x10F, 3, 1, 5), (0x8769, 4, 1, 26)]), "twice": exif(3, more=[(0x112, 3, 1, 8)]), "cut": exif(6)[:-8],
        "double-prefix": b"Exif\0\0" + exif(6), "header": b"Exif\0\0XX\0*\0\0\0\x08", "big": b"Exif\0\0MM\0+" + b"\0\x08\0\0" + bytes(7) + b"\x10",
        "empty": b"Exif\0\0", "far": b"Exif\0\0MM\0*\0\0\xff\0", "data-outside": exif(6, more=[(0x10F, 2, 90, 5000), (0x110, 2, 9, 5000)]),
        "count": exif(6)[:14] + b"\0\x09" + exif(6)[16:],
    }.items():
        yield f"jpeg-exif-{name}", with_segment(base, 0xE1, block)
    yield "jpeg-exif-split", with_segment(with_segment(base, 0xE1, b"Exif\0\0" + exif(6)[20:]), 0xE1, exif(6)[:20])
    xap = b"http://ns.adobe.com/xap/1.0/\0"
    for name, text in {"attribute": b'<a tiff:Orientation="8"/>', "element": b"<tiff:Orientation>5</tiff:Orientation>",
                       "two": b"tiff:Orientation='6' tiff:Orientation=\"3\"", "word": b'tiff:Orientation="x"', "nine": b'tiff:Orientation="9"',
                       "long": b'tiff:Orientation="63"'}.items():
        yield f"jpeg-xmp-{name}", with_segment(base, 0xE1, xap + text)
    yield "jpeg-xmp-exif", with_segment(with_segment(base, 0xE1, xap + b'tiff:Orientation="3"'), 0xE1, exif(6))
    other = exif(6).replace(struct.pack(">H", 0x112), struct.pack(">H", 0x111))
    yield "jpeg-xmp-exif-other", with_segment(with_segment(base, 0xE1, xap + b'tiff:Orientation="3"'), 0xE1, other)
    yield "jpeg-photoshop", with_segment(base, 0xED, b"Photoshop 3.0\0" + b"8BIM\x03\xed\0\0\0\0\0\x02ab")
    resource = lambda name, data, size=None: b"8BIM\x03\xed" + bytes([len(name)]) + name + b"\0" * (~len(name) & 1) + struct.pack(">I", len(data) if size is None else size) + data + b"\0" * (len(data) % 2)
    for number, resources in enumerate([
        [(b"a", b"xy")], [(b"ab", b"xy")], [(b"abc", b"xyz")], [(b"8BIM8BIM", b"x")], [(b"", b"xyz"), (b"a", b"")], [(b"ab", b"x"), (b"abc", b"xyz" * 40)],
        [(b"", b"\0" * 16), (b"", b"")], [(b"", b"ab", 5)], [(b"a", b"ab", 2**31)], [(b"abcd", b"", 1), (b"", b"ab")],
    ]):
        block = b"".join(resource(*r) for r in resources)
        for cut in (0, 1, 3, 6):
            yield f"jpeg-photoshop-{number}-{cut}", with_segment(base, 0xED, b"Photoshop 3.0\0" + block[: len(block) - cut] + b"8BIM"[: cut])
    for number, block in enumerate([b"JFIF\0\1\1\1\0\1\0", b"JFIF\0\1\1\0\0\1\0\1\0\0", b"JFIF\0\1\1\3\0\1\0\1\0\0", b"JFIF\0\1\1\2\0\1\0\1", b"JFIF\0\1\1\1\0\0\0\0\0\0", b"JFIF\0\1\1", b"JFIF\0"]):
        # Without a density, the EXIF block has to have one.
        for name, more in {"": (), "-resolution": [(0x11A, 5, 1, 38), (0x128, 3, 1, 2)], "-text": [(0x11A, 2, 3, 0x61620000)]}.items():
            yield f"jpeg-density-{number}{name}", with_segment(with_segment(without(base, {0xE0}), 0xE1, exif(6, more=more)), 0xE0, block)
    yield "jpeg-photoshop-cut", with_segment(base, 0xED, b"Photoshop 3.0\0" + b"8BIM\x03")
    yield "jpeg-jfif-short", with_segment(without(base, {0xE0}), 0xE0, b"JFIF\0")
    yield "jpeg-adobe-short", with_segment(base, 0xEE, b"Adobe")
    yield "jpeg-icc-short", with_segment(base, 0xE2, b"ICC_PROFILE\0\x01")
    yield "jpeg-segment-short", base[:2] + b"\xff\xe5\0\0" + base[2:]
    buffer = io.BytesIO()
    small.save(buffer, "MPO", save_all=True, append_images=[pil(photo(35, 22, 3, 21))])
    yield "jpeg-mpo", buffer.getvalue()


# -------------------------------------------------------------------- WebP


class WebPConfig(ctypes.Structure):
    _fields_ = [(name, ctypes.c_float if name in ("quality", "target_PSNR") else ctypes.c_int) for name in (
        "lossless quality method image_hint target_size target_PSNR segments sns_strength filter_strength filter_sharpness filter_type "
        "autofilter alpha_compression alpha_filtering alpha_quality pass_ show_compressed preprocessing partitions partition_limit "
        "emulate_jpeg_size thread_level low_memory near_lossless exact use_delta_palette use_sharp_yuv qmin qmax").split()]


WRITER = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t, ctypes.c_void_p)


class WebPPicture(ctypes.Structure):
    _fields_ = [
        ("use_argb", ctypes.c_int), ("colorspace", ctypes.c_int), ("width", ctypes.c_int), ("height", ctypes.c_int),
        ("y", ctypes.c_void_p), ("u", ctypes.c_void_p), ("v", ctypes.c_void_p), ("y_stride", ctypes.c_int), ("uv_stride", ctypes.c_int),
        ("a", ctypes.c_void_p), ("a_stride", ctypes.c_int), ("pad1", ctypes.c_uint32 * 2), ("argb", ctypes.c_void_p),
        ("argb_stride", ctypes.c_int), ("pad2", ctypes.c_uint32 * 3), ("writer", WRITER), ("custom_ptr", ctypes.c_void_p),
        ("extra_info_type", ctypes.c_int), ("extra_info", ctypes.c_void_p), ("stats", ctypes.c_void_p), ("error_code", ctypes.c_int),
        ("progress_hook", ctypes.c_void_p), ("user_data", ctypes.c_void_p), ("pad3", ctypes.c_uint32 * 3), ("pad4", ctypes.c_void_p),
        ("pad5", ctypes.c_void_p), ("pad6", ctypes.c_uint32 * 8), ("memory", ctypes.c_void_p), ("memory_argb", ctypes.c_void_p),
        ("pad7", ctypes.c_void_p * 2),
    ]


def webp(pixels, quality=75, **settings):
    """`WebPEncode` with any setting of its configuration."""
    import PIL
    from PIL import _webp  # noqa: F401  (loads the library)

    lib = ctypes.CDLL(glob.glob(f"{Path(PIL.__file__).parent.parent}/pillow.libs/libwebp-*")[0])
    config, picture, out = WebPConfig(), WebPPicture(), []
    version = 0x0210
    lib.WebPConfigInitInternal.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_int]
    assert lib.WebPConfigInitInternal(ctypes.byref(config), 0, quality, version)
    for name, value in settings.items():
        setattr(config, name, value)
    assert lib.WebPValidateConfig(ctypes.byref(config)), settings
    assert lib.WebPPictureInitInternal(ctypes.byref(picture), version)
    h, w, channels = pixels.shape
    picture.width, picture.height, picture.use_argb = w, h, config.lossless

    @WRITER
    def write(data, size, _):
        out.append(ctypes.string_at(data, size))
        return 1

    picture.writer = write
    data = np.ascontiguousarray(pixels)
    load = lib.WebPPictureImportRGBA if channels == 4 else lib.WebPPictureImportRGB
    assert load(ctypes.byref(picture), data.ctypes.data_as(ctypes.c_void_p), w * channels)
    assert lib.WebPEncode(ctypes.byref(config), ctypes.byref(picture)), picture.error_code
    lib.WebPPictureFree(ctypes.byref(picture))
    return b"".join(out)


def riff(*chunks):
    body = b"WEBP" + b"".join(kind + struct.pack("<I", len(data)) + data + b"\0" * (len(data) % 2) for kind, data in chunks)
    return b"RIFF" + struct.pack("<I", len(body)) + body


def webp_chunks(data):
    at, out = 12, []
    while at + 8 <= len(data):
        size = struct.unpack("<I", data[at + 4: at + 8])[0]
        out.append((data[at: at + 4], data[at + 8: at + 8 + size]))
        at += 8 + size + size % 2
    return out


def vp8x(w, h, flags):
    return b"VP8X", bytes([flags, 0, 0, 0]) + struct.pack("<I", w - 1)[:3] + struct.pack("<I", h - 1)[:3]


def anmf(x, y, w, h, flags, chunks, duration=100):
    head = b"".join(struct.pack("<I", v)[:3] for v in (x // 2, y // 2, w - 1, h - 1, duration)) + bytes([flags])
    return b"ANMF", head + riff(*chunks)[12:]


def webp_files():
    image, alpha = photo(67, 45, 3, 31), photo(67, 45, 4, 32)
    alpha[10:30, 5:40, 3] = 0
    alpha[..., 3][alpha[..., 3] > 200] = 255
    for quality in (0, 10, 50, 75, 90, 100):
        for method in (0, 4, 6):
            yield f"webp-q{quality}-m{method}", webp(image, quality, method=method)
    for w, h in ((1, 1), (2, 2), (3, 5), (15, 17), (16, 16), (17, 15), (33, 1), (1, 33), (64, 48), (130, 97)):
        yield f"webp-{w}x{h}", webp(photo(w, h, 3, w + h), 70)
        yield f"webp-{w}x{h}-alpha", webp(photo(w, h, 4, w + h), 70)
        yield f"webp-{w}x{h}-lossless", webp(photo(w, h, 3, w + h), 70, lossless=1)
        yield f"webp-{w}x{h}-lossless-alpha", webp(photo(w, h, 4, w + h), 70, lossless=1)
    for strength in (0, 20, 63, 100):
        for sharpness in (0, 3, 7):
            for kind in (0, 1):
                yield (f"webp-filter-{strength}-{sharpness}-{kind}",
                       webp(image, 30, filter_strength=strength, filter_sharpness=sharpness, filter_type=kind))
    yield "webp-autofilter", webp(image, 20, autofilter=1)
    for count in (1, 2, 3, 4):
        yield f"webp-segments-{count}", webp(image, 40, segments=count, sns_strength=100)
    for count in (1, 2, 3):
        yield f"webp-partitions-{count}", webp(photo(90, 150, 3, 33), 60, partitions=count)
    yield "webp-partition-limit", webp(image, 90, partition_limit=100)
    yield "webp-sharp", webp(image, 80, use_sharp_yuv=1)
    yield "webp-passes", webp(image, 60, pass_=6, target_size=900)
    yield "webp-noise", webp(random_pixels(64, 50, 3, 1), 95)
    yield "webp-noise-low", webp(random_pixels(64, 50, 3, 1), 3)
    for kind in (0, 1, 2):
        for quality in (100, 60, 0):
            yield f"webp-alpha-{kind}-{quality}", webp(alpha, 60, alpha_filtering=kind, alpha_quality=quality)
    yield "webp-alpha-raw", webp(alpha, 60, alpha_compression=0)
    yield "webp-alpha-raw-filtered", webp(alpha, 60, alpha_compression=0, alpha_filtering=2)
    steps = alpha.copy()
    steps[..., 3] = steps[..., 3] // 64 * 85
    yield "webp-alpha-steps", webp(steps, 60)
    for filtering in (0, 1, 2, 3):
        # The filter of the raw alpha plane, set by hand.
        chunks = dict(webp_chunks(webp(alpha, 60, alpha_compression=0)))
        chunks[b"ALPH"] = bytes([filtering << 2]) + chunks[b"ALPH"][1:]
        yield f"webp-alpha-by-hand-{filtering}", riff(*chunks.items())
        chunks[b"ALPH"] = bytes([filtering << 2 | 1 << 4]) + chunks[b"ALPH"][1:]
        yield f"webp-alpha-by-hand-{filtering}-levels", riff(*chunks.items())
    for quality in (0, 25, 50, 75, 100):
        for method in (0, 3, 6):
            yield f"webp-lossless-q{quality}-m{method}", webp(alpha, quality, lossless=1, method=method)
            yield f"webp-lossless-rgb-q{quality}-m{method}", webp(image, quality, lossless=1, method=method)
    yield "webp-lossless-exact", webp(alpha, 75, lossless=1, exact=1)
    yield "webp-lossless-near", webp(image, 75, lossless=1, near_lossless=20)
    yield "webp-lossless-noise", webp(random_pixels(60, 41, 4, 5), 75, lossless=1)
    for colors in (1, 2, 3, 4, 5, 16, 17, 200, 256, 300):
        for method in (0, 4, 6):
            yield f"webp-colors-{colors}-m{method}", webp(flat(71, 53, colors, colors)[0], 80, lossless=1, method=method)
    rows = np.repeat(np.repeat(random_pixels(9, 7, 3, 3), 30, 0), 20, 1)
    yield "webp-lossless-large", webp(rows, 100, lossless=1, method=6)
    lossy, lossy_alpha = webp_chunks(webp(image, 60)), webp_chunks(webp(alpha, 60))
    lossless = webp_chunks(webp(alpha, 60, lossless=1))
    picture = [c for c in lossy_alpha if c[0] != b"VP8X"]
    yield "webp-vp8x-plain", riff(vp8x(67, 45, 0), *lossy)
    yield "webp-vp8x-flag", riff(vp8x(67, 45, 16), *lossy)
    yield "webp-vp8x-no-flag", riff(vp8x(67, 45, 0), *picture)
    yield "webp-vp8x-lossless", riff(vp8x(67, 45, 16), *lossless)
    yield "webp-vp8x-lossless-no-flag", riff(vp8x(67, 45, 0), *lossless)
    yield "webp-vp8x-size", riff(vp8x(68, 45, 0), *lossy)
    yield "webp-alpha-after", riff(vp8x(67, 45, 16), *picture[::-1])
    yield "webp-alpha-lossless", riff(vp8x(67, 45, 16), picture[0], *lossless)
    yield "webp-unknown", riff(vp8x(67, 45, 0), (b"ABCD", b"123"), *lossy, (b"EFGH", b""))
    yield "webp-alpha-no-vp8x", riff(*picture)
    yield "webp-tail", riff(*lossy) + b"tail"
    yield "webp-size-odd", b"RIFF" + struct.pack("<I", 10) + riff(*lossy)[8:]
    yield "webp-size-long", b"RIFF" + struct.pack("<I", 10**6) + riff(*lossy)[8:]
    for name, block in {"exif": exif(6), "exif-bare": exif(6)[6:], "exif-bad": b"abc"}.items():
        yield f"webp-{name}", riff(vp8x(67, 45, 8), *lossy, (b"EXIF", block))
        yield f"webp-{name}-no-flag", riff(vp8x(67, 45, 0), *lossy, (b"EXIF", block))
    yield "webp-exif-first", riff(vp8x(67, 45, 8), (b"EXIF", exif(3)), *lossy)
    yield "webp-xmp", riff(vp8x(67, 45, 4), *lossy, (b"XMP ", b'<a tiff:Orientation="8"/>'))
    anim = (b"ANIM", bytes([10, 20, 30, 40, 0, 0]))
    for name, x, y, flags, chunks, size in (
        ("whole", 0, 0, 0, lossy, (67, 45)), ("beside", 10, 6, 0, lossy, (90, 60)), ("beside-alpha", 10, 6, 0, picture, (90, 60)),
        ("beside-lossless", 4, 2, 2, lossless, (80, 50)), ("dispose", 10, 6, 1, picture, (90, 60)), ("outside", 40, 6, 0, lossy, (90, 60)),
    ):
        for flag in (2, 18):
            yield (f"webp-animated-{name}-{flag}",
                   riff(vp8x(*size, flag), anim, anmf(x, y, 67, 45, flags, chunks), anmf(0, 0, 67, 45, 0, lossless)))
    yield "webp-animated-one", riff(vp8x(67, 45, 2), anim, anmf(0, 0, 67, 45, 0, lossy))
    yield "webp-animated-none", riff(vp8x(67, 45, 2), anim)
    yield "webp-animated-size", riff(vp8x(67, 45, 2), anim, anmf(0, 0, 60, 45, 0, lossy))
    yield "webp-animated-no-anim", riff(vp8x(67, 45, 2), anmf(0, 0, 67, 45, 0, lossy))
    frames = [pil(photo(33, 21, 3, seed)) for seed in range(3)]
    yield "webp-pillow-animated", saved(frames[0], "WEBP", save_all=True, append_images=frames[1:], duration=50)
    yield "webp-pillow", saved(frames[0], "WEBP")
    yield "webp-empty", riff((b"VP8 ", b""))
    yield "webp-inter-frame", riff((b"VP8 ", bytes([lossy[0][1][0] | 1]) + lossy[0][1][1:]))
    for profile in (1, 2, 3, 4):
        yield f"webp-profile-{profile}", riff((b"VP8 ", bytes([lossy[0][1][0] | profile << 1]) + lossy[0][1][1:]))
    hidden = bytearray(lossy[0][1])
    hidden[0] &= ~0x10
    yield "webp-hidden", riff((b"VP8 ", bytes(hidden)))
    scaled = bytearray(lossy[0][1])
    scaled[7] |= 0x40
    yield "webp-scaled", riff((b"VP8 ", bytes(scaled)))


class LosslessStream:
    """A random picture in the lossless format, with all that a stream may
    have and no encoder makes."""

    order = [17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]

    def __init__(self, rng, w, h, header=True, palette_only=False):
        self.rng, self.value, self.size, self.data = rng, 0, 0, bytearray()
        if header:
            self.put(0x2F, 8), self.put(w - 1, 14), self.put(h - 1, 14), self.put(rng.randrange(2), 1), self.put(0, 3)
        kinds = [3] if palette_only else rng.sample(range(4), rng.choice((0, 1, 1, 2, 3, 4)))
        for kind in kinds:
            self.put(1, 1), self.put(kind, 2)
            if kind < 2:
                bits = rng.randrange(8)
                self.put(bits, 3)
                self.image(-(-w >> bits + 2), -(-h >> bits + 2))
            elif kind == 3:
                count = rng.choice((1, 2, 3, 4, 5, 9, 16, 17, 100, 256))
                self.put(count - 1, 8)
                self.image(count, 1)
                w = -(-w >> (0 if count > 16 else 1 if count > 4 else 2 if count > 2 else 3))
        self.put(0, 1)
        self.image(w, h, top=True, gray=palette_only)
        self.data = bytes(self.data) + self.value.to_bytes((self.size + 7) // 8, "little")

    def put(self, value, bits):
        self.value |= value << self.size
        self.size += bits
        if self.size >= 1024:
            self.data += (self.value & (1 << 1024) - 1).to_bytes(128, "little")
            self.value >>= 1024
            self.size -= 1024

    def code(self, lengths):
        """The code words for these lengths, first bit lowest."""
        words, word, last = {}, 0, 0
        for length, symbol in sorted((int(l), symbol) for symbol, l in enumerate(lengths) if l):
            word <<= length - last
            words[symbol] = int(format(word, f"0{length}b")[::-1], 2), length
            word, last = word + 1, length
        return words if len(words) > 1 else {symbol: (0, 0) for symbol in words}

    def random_code(self, alphabet, least=1, likely=0.4):
        rng = self.rng
        if rng.random() < likely and least == 1:
            count = rng.choice((1, 2))
            symbols = [rng.randrange(min(alphabet, 256)) for _ in range(count)]
            self.put(1, 1), self.put(count - 1, 1)
            short = symbols[0] < 2 and rng.random() < 0.5
            self.put(not short, 1), self.put(symbols[0], 1 if short else 8)
            if count == 2:
                self.put(symbols[1], 8)
            return self.code([s in symbols for s in range(alphabet)])
        leaves, done = [0], []
        for _ in range(min(rng.choice((least, 2, 5, 30, alphabet // 2, alphabet)), alphabet) - 1):
            if not leaves:
                break
            length = leaves.pop(rng.randrange(max(len(leaves) - 3, 0) if rng.random() < 0.3 else 0, len(leaves))) + 1
            (leaves if length < 15 else done).extend((length, length))
        leaves += done
        lengths = [0] * alphabet
        for symbol, length in zip(rng.sample(range(alphabet), len(leaves)), leaves):
            lengths[symbol] = max(length, 1)
        self.put(0, 1), self.put(15, 4)
        of_lengths = [4] * 13 + [5] * 6
        rng.shuffle(of_lengths)
        for symbol in self.order:
            self.put(of_lengths[symbol], 3)
        words, at, previous = self.code(of_lengths), 0, 8
        self.put(0, 1)
        while at < alphabet:
            run = 1
            while at + run < alphabet and run < 138 and lengths[at + run] == lengths[at]:
                run += 1
            if lengths[at] == 0 and run >= 11:
                self.put(*words[18]), self.put(run - 11, 7)
            elif lengths[at] == 0 and run >= 3:
                self.put(*words[17]), self.put(run - 3, 3)
            elif lengths[at] == previous and run >= 3:
                run = min(run, 6)
                self.put(*words[16]), self.put(run - 3, 2)
            else:
                run = 1
                self.put(*words[lengths[at]])
                previous = lengths[at] or previous
            at += run
        return self.code(lengths)

    def image(self, w, h, top=False, gray=False, is_map=False):
        rng, cache, groups, tiles, tile_bits = self.rng, 0, 1, None, 0
        if not gray and rng.random() < 0.4:
            cache = rng.choice((1, 2, 5, 8, 11))
            self.put(1, 1), self.put(cache, 4)
        else:
            self.put(0, 1)
        if top:
            has_map = rng.random() < 0.4
            self.put(has_map, 1)
            if has_map:
                tile_bits = rng.randrange(4)
                self.put(tile_bits, 3)
                tile_bits += 2
                across = -(-w >> tile_bits)
                tiles = self.image(across, -(-h >> tile_bits), is_map=True)
                tiles = {(i % across, i // across): t for i, t in enumerate(tiles)}
                groups = max(tiles.values()) + 1
        codes, likely = [], 0.4 if groups < 10 else 0.95
        for _ in range(groups):
            green = self.random_code(280 + (cache and 1 << cache), 1 if groups >= 10 or rng.random() < 0.3 else 40, likely)
            literals = [s for s in green if s < 256 or s >= 280]
            if not literals:
                raise ValueError("only copies")
            if gray:
                others = []
                for _ in range(3):
                    self.put(1, 4)
                    others.append({0: (0, 0)})
            else:
                others = []
                if is_map:
                    # Red is the high byte of the number of a group.
                    high = 5 if rng.random() < 0.05 else 0
                    self.put(0b101, 3), self.put(high, 8)
                    others.append({high: (0, 0)})
                others += [self.random_code(256, likely=likely) for _ in range(3 - len(others))]
            codes.append((green, literals, others, self.random_code(40, likely=likely)))
        at, seen, known = 0, [], tiles is None and not top and w * h <= 65536
        while at < w * h:
            x, y = at % w, at // w
            group = tiles[x >> tile_bits, y >> tile_bits] if tiles else 0
            green, literals, others, distances = codes[group]
            symbol = rng.choice(list(green))
            if 256 <= symbol < 280:
                extra = (symbol - 258) >> 1 if symbol >= 260 else 0
                more = rng.randrange(1 << extra)
                length = (symbol - 256 if symbol < 260 else (2 + (symbol & 1) << extra) + more) + 1
                far = rng.choice(list(distances)) if distances else None
                extra_far = (far - 2) >> 1 if far >= 4 else 0
                more_far = rng.randrange(1 << extra_far)
                code = (far if far < 4 else (2 + (far & 1) << extra_far) + more_far) + 1
                if code > 120:
                    distance = code - 120
                else:
                    near = self.near[code - 1]
                    distance = max((near >> 4) * w + 8 - (near & 15), 1)
                if distance <= at and length <= w * h - at:
                    self.put(*green[symbol]), self.put(more, extra), self.put(*distances[far]), self.put(more_far, extra_far)
                    for _ in range(length):
                        seen.append(seen[-distance])
                    at += length
                    continue
                symbol = rng.choice(literals)
            self.put(*green[symbol])
            value = [symbol]
            if symbol < 256:
                for other in others:
                    value.append(rng.choice(list(other)))
                    self.put(*other[value[-1]])
                seen.append(value[1] << 8 | value[0])
            else:
                seen.append(None)
            at += 1
        if known and None in seen:
            raise ValueError("needs the color cache")
        return seen


class LossyStream:
    """A key frame of random data: every value there is gives some picture."""

    def __init__(self, rng, w, h):
        self.rng, self.low, self.range, self.bits = rng, 0, 255, 0
        across, down = -(-w // 16), -(-h // 16)
        some = lambda bits: [self.flag(rng.random() < 0.5) and (self.number(rng.randrange(1 << bits), bits), self.flag(rng.randrange(2)))]
        self.number(rng.randrange(4), 2)
        if self.flag(rng.random() < 0.5):
            has_map = self.flag(rng.random() < 0.8)
            if self.flag(rng.random() < 0.8):
                self.flag(rng.randrange(2))
                for bits in (7,) * 4 + (6,) * 4:
                    some(bits)
            for _ in range(3 * has_map):
                if self.flag(rng.random() < 0.8):
                    self.number(rng.randrange(256), 8)
        self.flag(rng.random() < 0.3)
        self.number(rng.choice((0, 1, 5, 14, 15, 30, 40, 63)), 6)
        self.number(rng.randrange(8), 3)
        if self.flag(rng.random() < 0.5) and self.flag(rng.random() < 0.8):
            for _ in range(8):
                some(6)
        parts = rng.randrange(4)
        self.number(parts, 2)
        self.number(rng.choice((0, 1, 10, 60, 127)), 7)
        for _ in range(5):
            some(4)
        for _ in range(3000 + 100 * across * down):
            self.flag(rng.randrange(2))
        first = self.finish()
        parts = [rng.randbytes(1200 * across * (down // (1 << parts) + 1)) for _ in range(1 << parts)]
        sizes = b"".join(struct.pack("<I", len(part))[:3] for part in parts[:-1])
        head = struct.pack("<I", len(first) << 5 | 1 << 4 | rng.randrange(4) << 1)[:3] + b"\x9d\x01\x2a" + struct.pack("<HH", w, h)
        self.data = head + first + sizes + b"".join(parts)

    def flag(self, bit):
        """A bit with even chances, as an exact number of any length."""
        split = 1 + (self.range - 1) * 128 // 256
        if bit:
            self.low += split
            self.range -= split
        else:
            self.range = split
        while self.range < 128:
            self.range *= 2
            self.low *= 2
            self.bits += 1
        return bit

    def number(self, value, bits):
        for i in reversed(range(bits)):
            self.flag(value >> i & 1)

    def finish(self):
        more = -(self.bits + 8) % 8 + 8
        return (self.low << more).to_bytes((self.bits + 8 + more) // 8, "big")


def more_webp_files():
    """Random streams in both formats, also as the alpha of a picture."""
    import PIL

    rng = random.Random(100)
    library = Path(glob.glob(str(Path(PIL.__file__).parents[1] / "pillow.libs" / "libwebp-*"))[0]).read_bytes()
    at = library.index(bytes([0x18, 0x07, 0x17, 0x19, 0x28, 0x06, 0x27, 0x29]))
    LosslessStream.near = library[at: at + 120]
    sides = (1, 2, 3, 7, 8, 9, 16, 17, 31, 40)
    lossy = dict(webp_chunks(webp(photo(40, 31, 3, 101), 50)))[b"VP8 "]

    def lossless(*args, **options):
        while True:
            try:
                return LosslessStream(rng, *args, **options).data
            except ValueError:
                pass

    for number in range(2500):
        w, h = rng.choice(sides), rng.choice(sides)
        data = lossless(w, h)
        yield f"lossless-{w}x{h}-{number}", riff((b"VP8L", data))
        cut = data[:-rng.choice((1, 1, 2, 3))]
        yield f"lossless-{w}x{h}-{number}-cut", riff((b"VP8L", cut))
    for number in range(1500):
        w, h = rng.choice(sides), rng.choice(sides)
        data = LossyStream(rng, w, h).data
        yield f"lossy-{w}x{h}-{number}", riff((b"VP8 ", data))
    for number in range(2500):
        head = bytes([1 | rng.randrange(4) << 2 | rng.choice((0, 0, 0, 1, 2, 3)) << 4 | rng.choice((0, 0, 0, 0, 1, 2, 3)) << 6])
        alpha = head + lossless(40, 31, header=False, palette_only=number % 5 != 0)
        for cut in (0, 1, 2):
            data = alpha[:len(alpha) - cut]
            yield f"alpha-{number}-cut-{cut}", riff(vp8x(40, 31, 16), (b"ALPH", data), (b"VP8 ", lossy))


def part_webp(args):
    out = Out(args, "webp")
    for name, data in more_webp_files():
        out.put(name, data, outcome(data, out.pixels))
    rng = random.Random(110)
    for name, data in webp_files():
        # Data is changed, sizes are not.
        for number in range(20 if 60 < len(data) < 6000 else 0):
            file = bytearray(data)
            for _ in range(rng.choice((1, 1, 2, 5))):
                file[rng.randrange(40, len(file))] = rng.randrange(256)
            out.put(f"{name}+{number}", bytes(file), outcome(bytes(file), out.pixels))
    out.close()


# --------------------------------------------------------------------- GIF


def lzw(pixels, bits, clear="full"):
    """`clear`: a clear code when the table is full, never again, or after
    every 50 codes."""
    clear_code, end = 1 << bits, (1 << bits) + 1
    out, acc, used = bytearray(), 0, 0
    table, width, count = {}, bits + 1, 0

    def put(code):
        nonlocal acc, used
        acc |= code << used
        used += width
        while used >= 8:
            out.append(acc & 255)
            acc >>= 8
            used -= 8

    put(clear_code)
    table, next_code, prefix = {(i,): i for i in range(1 << bits)}, end + 1, ()
    for pixel in pixels:
        if prefix + (pixel,) in table:
            prefix += (pixel,)
            continue
        put(table[prefix])
        count += 1
        if next_code < 4096:
            table[prefix + (pixel,)] = next_code
            next_code += 1
            if next_code > 1 << width and width < 12:
                width += 1
        if (clear == "full" and next_code == 4096) or (clear == "often" and count % 50 == 0):
            put(clear_code)
            table, next_code, width = {(i,): i for i in range(1 << bits)}, end + 1, bits + 1
        prefix = (pixel,)
    if prefix:
        put(table[prefix])
    put(end)
    if used:
        out.append(acc & 255)
    return bytes(out)


def blocks(data, size=255):
    return b"".join(bytes([len(data[at: at + size])]) + data[at: at + size] for at in range(0, len(data), size)) + b"\0"


def gif(index, bits, palette=None, local=None, at=(0, 0), screen=None, interlace=False, transparent=None, dispose=0, background=0,
        clear="full", block=255, code_bits=None, before=b"", after=b"", version=b"GIF89a"):
    h, w = index.shape
    screen = screen or (w, h)
    out = version + struct.pack("<HHBBB", *screen, (0x80 | (bits - 1)) if palette is not None else 0, background, 0)
    out += palette if palette is not None else b""
    if transparent is not None or dispose:
        out += b"!\xf9\x04" + bytes([dispose << 2 | (transparent is not None), 5, 0, transparent or 0, 0])
    out += before
    out += b"," + struct.pack("<HHHHB", *at, w, h, (0x80 | (bits - 1) if local is not None else 0) | (0x40 if interlace else 0))
    out += local if local is not None else b""
    if interlace:
        index = np.concatenate([index[0::8], index[4::8], index[2::4], index[1::2]])
    code_bits = code_bits or max(2, bits)
    return out + bytes([code_bits]) + blocks(lzw(index.reshape(-1).tolist(), code_bits, clear), block) + after + b";"


def gif_files():
    rng = np.random.default_rng(40)
    for bits in range(1, 9):
        palette = rng.integers(0, 256, 3 << bits, dtype=np.uint8).tobytes()
        index = np.repeat(rng.integers(0, 1 << bits, (31, 47 // 2 + 1), dtype=np.uint8), 2, 1)[:, :47]
        for interlace in (False, True):
            name = f"gif-{bits}-{'i' if interlace else 'n'}"
            yield name, gif(index, bits, palette, interlace=interlace)
            yield f"{name}-transparent", gif(index, bits, palette, interlace=interlace, transparent=1)
    index = np.repeat(rng.integers(0, 256, (61, 24), dtype=np.uint8), 2, 1)
    palette = rng.integers(0, 256, 768, dtype=np.uint8).tobytes()
    other = rng.integers(0, 256, 768, dtype=np.uint8).tobytes()
    noise = rng.integers(0, 256, (90, 80), dtype=np.uint8)
    for clear in ("full", "never", "often"):
        yield f"gif-clear-{clear}", gif(noise, 8, palette, clear=clear)
        yield f"gif-clear-{clear}-blocks", gif(noise, 8, palette, clear=clear, block=3)
    for w, h in ((1, 1), (1, 9), (9, 1), (3, 4), (300, 2)):
        yield f"gif-{w}x{h}", gif(rng.integers(0, 16, (h, w), dtype=np.uint8), 4, palette[:48])
        yield f"gif-{w}x{h}-i", gif(rng.integers(0, 16, (h, w), dtype=np.uint8), 4, palette[:48], interlace=True)
    gray = bytes(v for i in range(256) for v in (i, i, i))
    yield "gif-gray", gif(index, 8, gray)
    yield "gif-gray-transparent", gif(index, 8, gray, transparent=int(index[5, 5]))
    yield "gif-gray-4", gif(index % 16, 4, gray[:48])
    yield "gif-gray-local", gif(index, 8, palette, local=gray)
    yield "gif-local", gif(index, 8, palette, local=other)
    yield "gif-local-only", gif(index, 8, None, local=other)
    yield "gif-no-palette", gif(index, 8)
    yield "gif-palette-short", gif(index, 8, palette[:24], code_bits=8)
    for name, options in {
        "beside": {}, "beside-transparent": {"transparent": 3}, "beside-background": {"background": 7}, "beside-dispose-2": {"dispose": 2},
        "beside-dispose-3": {"dispose": 3, "transparent": 9}, "beside-local": {"local": other}, "beside-interlaced": {"interlace": True},
    }.items():
        yield f"gif-{name}", gif(index, 8, palette, at=(7, 5), screen=(70, 80), **options)
    yield "gif-beside-gray", gif(index, 8, gray, at=(7, 5), screen=(70, 80))
    for w, h in ((0, 0), (0, 4), (4, 0)):
        for at in ((0, 0), (7, 5), (90, 0)):
            for name, options in {"": {}, "-dispose-2": {"dispose": 2}, "-dispose-3": {"dispose": 3, "transparent": 9}}.items():
                yield f"gif-empty-{w}x{h}-{at[0]}{name}", gif(index[:h, :w], 8, palette, at=at, screen=(70, 80), **options)
    for bits in (0, 1, 7):
        data = bytearray(gif(index, 8, None, local=other))
        data[10] = bits
        yield f"gif-no-palette-size-{bits}", bytes(data)
    yield "gif-outside", gif(index, 8, palette, at=(30, 40), screen=(50, 50))
    yield "gif-screen-small", gif(index, 8, palette, screen=(10, 10))
    yield "gif-screen-flat", gif(index, 8, palette, screen=(0, 0))
    yield "gif-screen-wide", gif(index, 8, palette, screen=(65535, 65535))
    yield "gif-87a", gif(index, 8, palette, version=b"GIF87a")
    yield "gif-comment", gif(index, 8, palette, before=b"!\xfe\x03abc\x02de\0!\x01\x02xx\0!\xff\x0bNETSCAPE2.0\x03\x01\0\0\0")
    yield "gif-comment-orientation", gif(index, 8, palette, before=b"!\xfe\x15tiff:Orientation=\"6\"\0")
    yield "gif-xmp", gif(index, 8, palette, before=b"!\xff\x0bXMP DataXMP<a tiff:Orientation=\"6\"/>\0")
    second = gif(index[::-1], 8, palette)[13 + 768:-1]
    yield "gif-animated", gif(index, 8, palette, transparent=4, after=second + second)
    yield "gif-junk", gif(index, 8, palette, before=b"xyz\0\0")
    yield "gif-no-end", gif(index, 8, palette)[:-1]
    whole = gif(index, 8, palette)
    yield "gif-code-size", whole[: 13 + 768 + 10] + b"\x0c" + whole[13 + 768 + 11:]
    yield "gif-code-size-0", whole[: 13 + 768 + 10] + b"\x00" + whole[13 + 768 + 11:]
    yield "gif-code-size-13", whole[: 13 + 768 + 10] + b"\x0d" + whole[13 + 768 + 11:]
    yield "gif-no-image", whole[: 13 + 768] + b";"
    yield "gif-header-only", whole[:10]
    yield "gif-rows-missing", gif(index[:40], 8, palette).replace(struct.pack("<HH", 48, 40), struct.pack("<HH", 48, 61))
    yield "gif-rows-too-many", gif(index, 8, palette).replace(struct.pack("<HH", 48, 61), struct.pack("<HH", 48, 40))
    yield "gif-pillow", saved(pil(photo(77, 50, 3, 41)), "GIF")
    yield "gif-pillow-gray", saved(pil(photo(77, 50, 1, 42)), "GIF")
    transparent = photo(77, 50, 4, 43)
    transparent[10:20, 10:40, 3] = 0
    yield "gif-pillow-rgba", saved(pil(transparent), "GIF")


# --------------------------------------------------------------------- BMP


def bmp(w, h, bits, data, palette=b"", header=40, compression=0, flip=False, colors=0, masks=b"", offset=None, gap=b""):
    if header == 12:
        info = struct.pack("<IHHHH", 12, w, h, 1, bits)
    else:
        info = struct.pack("<IIiHHIIiiII", header, w, -h if flip else h, 1, bits, compression, len(data), 2835, 2835, colors, 0)
        info += (masks if header > 40 else b"").ljust(header - 40, b"\0")
        info += masks if header == 40 else b""
    start = 14 + len(info) + len(palette) + len(gap)
    return b"BM" + struct.pack("<IHHI", start + len(data), 0, 0, start if offset is None else offset) + info + palette + gap + data


def bmp_rows(samples, bits):
    """Rows from the bottom, each a multiple of four bytes long."""
    out = b""
    for row in samples[::-1]:
        if bits < 8:
            flags = ((row.reshape(-1, 1).astype(int) >> np.arange(bits - 1, -1, -1)) & 1).reshape(-1)
            raw = np.packbits(flags.astype(np.uint8)).tobytes()
        else:
            raw = row.tobytes()
        out += raw + b"\0" * (-len(raw) % 4)
    return out


def bmp_files():
    rng = np.random.default_rng(50)
    w, h = 37, 26
    for bits in (1, 4, 8):
        index = rng.integers(0, 1 << bits, (h, w), dtype=np.uint8)
        colors = rng.integers(0, 256, (1 << bits, 4), dtype=np.uint8)
        rows = bmp_rows(index, bits)
        yield f"bmp-{bits}", bmp(w, h, bits, rows, colors.tobytes())
        yield f"bmp-{bits}-flip", bmp(w, h, bits, rows, colors.tobytes(), flip=True)
        yield f"bmp-{bits}-os2", bmp(w, h, bits, rows, colors[:, :3].tobytes(), header=12)
        yield f"bmp-{bits}-few", bmp(w, h, bits, rows, colors[: max(2, len(colors) // 2)].tobytes(), colors=max(2, len(colors) // 2))
        yield f"bmp-{bits}-one", bmp(w, h, bits, rows, colors[:1].tobytes(), colors=1)
        yield f"bmp-{bits}-many", bmp(w, h, bits, rows, colors.tobytes() * 2, colors=2 << bits)
        yield f"bmp-{bits}-too-many", bmp(w, h, bits, rows, colors.tobytes(), colors=70000)
        yield f"bmp-{bits}-header-only-offset", bmp(w, h, bits, rows, colors.tobytes(), offset=54)
        levels = np.repeat(np.arange(1 << bits)[:, None], 4, 1).astype(np.uint8)
        yield f"bmp-{bits}-gray", bmp(w, h, bits, rows, (levels * 255 if bits == 1 else levels).tobytes())
        yield f"bmp-{bits}-gray-flip", bmp(w, h, bits, rows, (levels * 255 if bits == 1 else levels).tobytes(), flip=True)
        yield f"bmp-{bits}-gray-inverse", bmp(w, h, bits, rows, (255 - levels * (255 if bits == 1 else 1)).astype(np.uint8).tobytes())
        for header in (52, 56, 64, 108, 124):
            yield f"bmp-{bits}-header-{header}", bmp(w, h, bits, rows, colors.tobytes(), header=header)
    values = rng.integers(0, 65536, (h, w), dtype=np.uint16).astype("<u2")
    rows = bmp_rows(values, 16)
    red565, red555 = struct.pack("<III", 0xF800, 0x7E0, 0x1F), struct.pack("<III", 0x7C00, 0x3E0, 0x1F)
    yield "bmp-16", bmp(w, h, 16, rows)
    yield "bmp-16-565", bmp(w, h, 16, rows, compression=3, masks=red565)
    yield "bmp-16-555", bmp(w, h, 16, rows, compression=3, masks=red555)
    yield "bmp-16-565-v4", bmp(w, h, 16, rows, compression=3, masks=red565, header=108)
    yield "bmp-16-other", bmp(w, h, 16, rows, compression=3, masks=struct.pack("<III", 0xF00, 0xF0, 0xF))
    color = photo(w, h, 3, 51)
    rows = bmp_rows(color, 24)
    yield "bmp-24", bmp(w, h, 24, rows)
    yield "bmp-24-flip", bmp(w, h, 24, rows, flip=True)
    yield "bmp-24-os2", bmp(w, h, 24, rows, header=12)
    yield "bmp-24-gap", bmp(w, h, 24, rows, gap=b"\1\2\3\4\5")
    yield "bmp-24-offset-0", bmp(w, h, 24, rows, offset=0)
    yield "bmp-24-offset-far", bmp(w, h, 24, rows, offset=10**6)
    yield "bmp-24-bitfields", bmp(w, h, 24, rows, compression=3, masks=struct.pack("<III", 0xFF0000, 0xFF00, 0xFF))
    yield "bmp-24-short", bmp(w, h, 24, rows)[:-200]
    yield "bmp-24-long", bmp(w, h, 24, rows) + b"tail"
    for x in range(1, 6):
        yield f"bmp-24-w{x}", bmp(x, 3, 24, bmp_rows(photo(x, 3, 3, x), 24))
        yield f"bmp-4-w{x}", bmp(x, 3, 4, bmp_rows(rng.integers(0, 16, (3, x), dtype=np.uint8), 4), rng.integers(0, 256, 64, dtype=np.uint8).tobytes())
        yield f"bmp-1-w{x}", bmp(x, 3, 1, bmp_rows(rng.integers(0, 2, (3, x), dtype=np.uint8), 1), rng.integers(0, 256, 8, dtype=np.uint8).tobytes())
    rows = bmp_rows(photo(w, h, 4, 52), 32)
    yield "bmp-32", bmp(w, h, 32, rows)
    yield "bmp-32-flip", bmp(w, h, 32, rows, flip=True)
    for name, masks in {
        "bgrx": (0xFF0000, 0xFF00, 0xFF, 0), "xbgr": (0xFF000000, 0xFF0000, 0xFF00, 0), "bgxr": (0xFF000000, 0xFF00, 0xFF, 0),
        "abgr": (0xFF000000, 0xFF0000, 0xFF00, 0xFF), "rgba": (0xFF, 0xFF00, 0xFF0000, 0xFF000000), "bgra": (0xFF0000, 0xFF00, 0xFF, 0xFF000000),
        "bgar": (0xFF000000, 0xFF00, 0xFF, 0xFF0000), "zero": (0, 0, 0, 0), "other": (0xF, 0xF0, 0xF00, 0),
    }.items():
        yield f"bmp-32-{name}", bmp(w, h, 32, rows, compression=3, masks=struct.pack("<IIII", *masks), header=124)
        yield f"bmp-32-{name}-v3", bmp(w, h, 32, rows, compression=3, masks=struct.pack("<IIII", *masks), header=56)
        yield f"bmp-32-{name}-v2", bmp(w, h, 32, rows, compression=3, masks=struct.pack("<III", *masks[:3]), header=52)
        yield f"bmp-32-{name}-v1", bmp(w, h, 32, rows, compression=3, masks=struct.pack("<III", *masks[:3]))
    colors8, colors4 = rng.integers(0, 256, 1024, dtype=np.uint8).tobytes(), rng.integers(0, 256, 64, dtype=np.uint8).tobytes()
    gray8 = bytes(v for i in range(256) for v in (i, i, i, 0))
    for number in range(24):
        for bits, palette, compression in ((8, colors8, 1), (4, colors4, 2), (8, gray8, 1)):
            stream, x, y = b"", 0, 0
            rng2 = random.Random(number * 10 + bits)
            while y < h:
                kind = rng2.random()
                room = w - x
                if kind < 0.45 and room:
                    count = rng2.randint(1, room if number % 3 else min(255, room + 9))
                    stream += bytes([count, rng2.randrange(256)])
                    x += min(count, room)
                elif kind < 0.8 and room >= 3:
                    count = rng2.randint(3, room)
                    size = count if bits == 8 else (count + 1) // 2
                    stream += bytes([0, count]) + bytes(rng2.randrange(256) for _ in range(size)) + b"\0" * (size % 2)
                    x += count
                elif kind < 0.85:
                    right, up = rng2.randint(0, max(0, room - 1)), rng2.randint(0, 2)
                    stream += bytes([0, 2, right, up])
                    x, y = x + right, y + up
                else:
                    stream += b"\0\0"
                    x, y = 0, y + 1
            yield (f"bmp-rle{bits}-{'gray-' if palette is gray8 else ''}{number}",
                   bmp(w, h, bits, stream + b"\0\1", palette, compression=compression, flip=number % 5 == 4, gap=b"\0" * (number % 2)))
    yield "bmp-rle8-short", bmp(w, h, 8, b"\x05\x01\0\0\x03", colors8, compression=1)
    yield "bmp-rle8-empty", bmp(w, h, 8, b"", colors8, compression=1)
    yield "bmp-rle8-in-24-bit", bmp(w, h, 24, b"\x05\x01\0\x01", compression=1)
    yield "bmp-rle8-in-4-bit", bmp(w, h, 4, b"\x05\x01\0\x01", colors4, compression=1)
    for compression in (4, 5, 6, 11):
        yield f"bmp-compression-{compression}", bmp(w, h, 24, bmp_rows(color, 24), compression=compression)
    for bits in (0, 2, 3, 64):
        yield f"bmp-depth-{bits}", bmp(w, h, bits, bmp_rows(color, 24))
    for header in (16, 41, 200):
        yield f"bmp-header-{header}", bmp(w, h, 24, bmp_rows(color, 24), header=header) if header > 40 else (
            b"BM" + struct.pack("<IHHI", 0, 0, 0, 30) + struct.pack("<I", header) + bytes(400))
    yield "bmp-flat", bmp(w, 0, 24, b"")
    yield "bmp-large", bmp(20000, 20000, 24, b"")
    yield "bmp-high", bmp(w, 2**24, 24, b"")
    yield "bmp-header-only", b"BM" + bytes(12)
    for mode in ("1", "L", "P", "RGB", "RGBA"):
        yield f"bmp-pillow-{mode}", saved(pil(photo(45, 31, 4, 53), "RGBA").convert(mode), "BMP")


# ------------------------------------------------------------------- parts


def all_files(model):
    for make in (png_files, jpeg_files, webp_files, gif_files, bmp_files):
        yield from make()
    for name, data in {"empty": b"", "one": b"\x89", "text": b"hello world, this is no image at all", "zeros": bytes(300),
                       "pdf": b"%PDF-1.7\n" + bytes(100), "svg": b"<svg xmlns='http://www.w3.org/2000/svg'/>"}.items():
        yield f"none-{name}", data
    for path in sorted(Path(model).glob("*.png")):
        data = path.read_bytes()
        yield f"real-{path.stem}", data
        from PIL import Image

        image = Image.open(io.BytesIO(data)).convert("RGB")
        yield f"real-{path.stem}-jpeg", saved(image, "JPEG", quality=85)
        yield f"real-{path.stem}-jpeg-p", saved(image, "JPEG", quality=92, progressive=True, subsampling=1)
        yield f"real-{path.stem}-webp", saved(image, "WEBP", quality=80)
        yield f"real-{path.stem}-webp-lossless", saved(Image.open(io.BytesIO(data)), "WEBP", lossless=True)
        yield f"real-{path.stem}-gif", saved(image, "GIF")


def outcome(data, pixels):
    """What `ImageMediaIO` makes of a file."""
    from vllm.multimodal.media.image import ImageMediaIO

    try:
        image = ImageMediaIO().load_bytes(data).media
    except Exception as error:
        text = re.sub(r" at 0x[0-9a-f]+", "", str(error))
        return {"error": type(error).__name__, "text": text}
    assert image.mode == "RGB", image.mode
    raw = np.asarray(image).tobytes()
    out = {"size": list(image.size), "at": pixels.tell(), "sha256": hashlib.sha256(raw).hexdigest()}
    pixels.write(raw)
    return out


class Out:
    def __init__(self, args, part):
        self.files = open(args.out / f"{part}.bin", "wb")
        self.pixels = open(args.out / f"{part}.rgb", "wb")
        self.cases = open(args.out / f"{part}.jsonl", "w")
        self.part, self.count, self.names, self.errors = part, 0, set(), 0

    def put(self, name, data, case):
        assert name not in self.names, name
        self.names.add(name)
        self.count += 1
        self.errors += '"error"' in json.dumps(case)
        case = {"name": name, "file": [self.files.tell(), len(data)], **case}
        self.files.write(data)
        self.cases.write(json.dumps(case) + "\n")

    def close(self):
        for file in (self.files, self.pixels, self.cases):
            file.close()
        print(f"{self.part}: {self.errors} refused of {self.count} cases")


def part_files(args):
    out = Out(args, "files")
    for name, data in all_files(args.model):
        out.put(name, data, outcome(data, out.pixels))
    out.close()


def damaged(rng, data):
    data = bytearray(data)
    for _ in range(rng.choice((1, 1, 1, 2, 3))):
        if len(data) < 4:
            break
        kind = rng.random()
        at = rng.randrange(2, len(data))
        if kind < 0.45:
            data[at] = rng.randrange(256)
        elif kind < 0.6:
            data[at] ^= 1 << rng.randrange(8)
        elif kind < 0.75:
            del data[at:]
        elif kind < 0.83:
            length = rng.randint(1, 20)
            data[at: at + length] = bytes(len(data[at: at + length]))
        elif kind < 0.9:
            data[at: at] = bytes(rng.randrange(256) for _ in range(rng.randint(1, 4)))
        elif kind < 0.96:
            del data[at: at + rng.randint(1, 4)]
        else:
            data[at] = 255
    return bytes(data)


def part_broken(args):
    from PIL import Image

    # A damaged header may ask for a large image. Smaller limits than the
    # server's would change what is tested, so such files are left out.
    out, rng, left = Out(args, "broken"), random.Random(int(os.environ.get("GOLDEN_SEED", 60))), 0
    for name, data in all_files(args.model):
        if len(data) > 6000 or name.startswith("none"):
            continue
        for number in range(args.damages):
            file = damaged(rng, data)
            try:
                w, h = Image.open(io.BytesIO(file)).size
                if w * h > 200_000 and w * h <= 178_956_970:
                    left += 1
                    continue
            except Exception:
                pass
            out.put(f"{name}+{number}", file, outcome(file, out.pixels))
    out.close()
    print(f"broken: {left} left out, their header asks for a large image")


class Tiff:
    """Directories with random tags, among them the orientation."""

    known = [254, 256, 258, 259, 262, 266, 269, 270, 271, 272, 273, 279, 282, 283, 284, 296, 297, 301, 305, 306, 315, 318, 319, 320, 330, 340,
             342, 347, 529, 530, 531, 700, 33432, 33723, 34377, 36864, 40960, 45057, 45059, 45570, 45573, 45576, 50741, 50780, 33434, 37121, 37500,
             50706, 59932, 1]
    exif = [33434, 33437, 34850, 34855, 36864, 36867, 37121, 37377, 37380, 37385, 37500, 37510, 40960, 40961, 40962, 41486, 41728, 41730, 41988,
            42034, 42036, 262, 274, 5]
    gps = list(range(0, 33))
    texts = [b"cm\0", b"inch\0", b"RGB", b"JPEG\0", b"none\0", b"Canon\0", b"\0", b"a", b"Safe", b"2026:12:22 10:00:00\0", b"\xe4\xf6", b"3/4\0"]
    sizes = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 13: 4, 16: 8}

    def __init__(self, rng):
        self.rng, self.end, self.out = rng, rng.choice("<>"), bytearray()

    def values(self, kind, count):
        rng, end = self.rng, self.end
        if kind == 2:
            return rng.choice(self.texts)
        if kind in (1, 7):
            return bytes(rng.randrange(256) for _ in range(count))
        out = b""
        for _ in range(count):
            small = rng.random() < 0.7
            n = rng.choice((0, 1, 2, 5, 72, 300)) if small else rng.choice((65535, 65536, 2**31 - 1, 2**31, 2**32 - 1))
            sign = rng.choice((1, 1, -1))
            if kind in (3, 4, 13):
                out += struct.pack(end + ("H" if kind == 3 else "I"), n % 65536 if kind == 3 else n)
            elif kind == 16:
                out += struct.pack(end + "Q", rng.choice((n, n * 2**30)))
            elif kind in (6, 8, 9):
                form, limit = {6: ("b", 127), 8: ("h", 32767), 9: ("i", 2**31 - 1)}[kind]
                out += struct.pack(end + form, sign * min(n, limit))
            elif kind == 5:
                out += struct.pack(end + "II", n, rng.choice((0, 1, 1, 10, 72, 2**32 - 1)))
            elif kind == 10:
                out += struct.pack(end + "ii", sign * min(n, 2**31 - 1), rng.choice((0, 1, 10, -3, 2**31 - 1)))
            else:
                v = rng.choice((0.0, 1.5, -2.0, 6.0, 300.25, 1e30, -0.0, float("nan"), float("inf"), 1e-20))
                out += struct.pack(end + ("f" if kind == 11 else "d"), v)
        return out

    def directory(self, tags):
        """`tags`: (tag, kind, count or bytes); returns where it starts."""
        entries = b""
        for tag, kind, data, count in tags:
            if len(data) > 4:
                at = len(self.out)
                self.out += data + b"\0" * (len(data) % 2)
                data = struct.pack(self.end + "I", at)
            entries += struct.pack(self.end + "HHI", tag, kind, count) + data.ljust(4, b"\0")
        at = len(self.out)
        self.out += struct.pack(self.end + "H", len(tags)) + entries + struct.pack(self.end + "I", 0)
        return at

    def tag(self, tag, kind=None, count=None):
        rng = self.rng
        kind = kind or rng.choice((1, 2, 2, 3, 3, 3, 4, 4, 5, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16))
        data = self.values(kind, count or rng.choice((1, 1, 1, 1, 2, 3)))
        return tag, kind, data, len(data) // self.sizes[kind]

    def make(self, number, resolution=False):
        rng = self.rng
        self.out += (b"II*\0" if self.end == "<" else b"MM\0*") + bytes(4)
        tags = [self.tag(t) for t in rng.sample(self.known, rng.choice((0, 1, 1, 2, 3)))]
        kind = 3 if number % 5 else rng.choice(list(self.sizes))
        orientation = rng.randint(2, 8)
        if kind == 3:
            data = struct.pack(self.end + "H", orientation)
        elif kind in (5, 10):
            data = struct.pack(self.end + "II", orientation * 3, 3)
        elif kind in (11, 12):
            data = struct.pack(self.end + ("f" if kind == 11 else "d"), orientation)
        else:
            data = orientation.to_bytes(self.sizes[kind], "little" if self.end == "<" else "big")
        tags.append((274, kind, data, 1))
        if resolution:
            tags = [t for t in tags if t[0] not in (282, 296)] + [self.tag(282), self.tag(296, 3)]
        for tag, names in ((34665, self.exif), (34853, self.gps)):
            if rng.random() < 0.3:
                inner = [self.tag(t) for t in rng.sample(names, rng.choice((0, 1, 1, 2)))]
                if tag == 34665 and rng.random() < 0.3:
                    if rng.random() < 0.6:
                        place = self.directory([self.tag(t) for t in rng.sample((1, 2, 3, 4097), 1)])
                        inner.append((40965, 4, struct.pack(self.end + "I", place), 1))
                    else:
                        inner.append(self.tag(40965))
                if rng.random() < 0.85:
                    place = struct.pack(self.end + "I", self.directory(inner))
                    tags.append((tag, 4, place, 1))
                else:
                    tags.append(self.tag(tag))
        rng.shuffle(tags)
        struct.pack_into(self.end + "I", self.out, 4, self.directory(tags))
        return bytes(self.out)


def part_exif(args):
    """The orientation next to tags Pillow can and cannot write back."""
    out, rng = Out(args, "exif"), random.Random(80)
    pixels = random_pixels(3, 2, 3, 80)
    for number in range(6000):
        data = png(pixels, 8, 2, before=[(b"eXIf", Tiff(rng).make(number))])
        out.put(f"exif-{number}", data, outcome(data, out.pixels))
    # Without a density of its own, a JPEG is only opened after a look into
    # its EXIF block.
    base = saved(pil(pixels), "JPEG", quality=95, subsampling=0)
    for number in range(2000):
        data = with_segment(base, 0xE1, b"Exif\0\0" + Tiff(rng).make(number, resolution=True))
        out.put(f"exif-jpeg-{number}", data, outcome(data, out.pixels))
    # Every tag with a name, and a stranger, with values of every form
    for data, name in tag_files(pixels):
        out.put(f"exif-tag-{name}", data, outcome(data, out.pixels))
    out.close()


def tag_files(pixels, neighbors=False):
    from PIL.ExifTags import GPS, Interop
    from PIL.TiffTags import TAGS_V2, TAGS_V2_GROUPS

    names = {"root": sorted({*TAGS_V2, 60000}), "exif": sorted({*TAGS_V2_GROUPS[34665], *Tiff.exif}), "gps": sorted({*map(int, GPS), 32}), "interop": sorted({*map(int, Interop), 5})}
    forms = {"bytes": (1, b"\1\2\3\4\5\6"), "text": (2, b"abcdefghijkl\0"), "short": (3, b"\0\1\0\2\0\3\0\4\0\5\0\6\0\7"), "long": (4, b"\0\1\0\0\0\2\0\0" * 4),
             "ratio": (5, b"\0\0\0\3\0\0\0\2" * 7), "undefined": (7, b"abcdefg"), "double": (12, struct.pack(">7d", *(1.5 * i for i in range(7))))}
    if neighbors:
        names = {group: sorted({near for tag in tags for near in (tag - 1, tag, tag + 1) if 0 <= near < 65536}) for group, tags in names.items()}
    for group, tags in names.items():
        for tag in tags:
            if group == "root" and tag in (274, 34665, 34853):
                continue
            for form, (kind, data) in forms.items():
                for count in (0, 1, 2, 3, 6, 7):
                    data_ = data if kind == 2 else data[: count * Tiff.sizes[kind]]
                    if kind == 2 and count != 1 or len(data) < count * Tiff.sizes[kind]:
                        continue
                    tiff = Tiff(random.Random(1))
                    tiff.end = ">"
                    tiff.out += b"MM\0*" + bytes(4)
                    entry = (tag, kind, data_, len(data_) // Tiff.sizes[kind])
                    top = [(274, 3, b"\0\6", 1)]
                    if group == "root":
                        top.append(entry)
                    else:
                        place = tiff.directory([entry])
                        if group == "interop":
                            place = tiff.directory([(40965, 4, struct.pack(">I", place), 1)])
                        top.append((34853 if group == "gps" else 34665, 4, struct.pack(">I", place), 1))
                    struct.pack_into(">I", tiff.out, 4, tiff.directory(sorted(top)))
                    yield png(pixels, 8, 2, before=[(b"eXIf", bytes(tiff.out))]), f"{group}-{tag}-{form}-{len(data_) // Tiff.sizes[kind]}"
        for tag in tags if group == "root" else ():
            for text in {*TAGS_V2[tag].enum} if tag in TAGS_V2 else ():
                tiff = Tiff(random.Random(1))
                tiff.end = ">"
                tiff.out += b"MM\0*" + bytes(4)
                for ending in (b"", b"\0"):
                    data = text.encode() + ending
                    top = tiff.directory([(274, 3, b"\0\6", 1), (tag, 2, data, len(data))])
                    struct.pack_into(">I", tiff.out, 4, top)
                    yield png(pixels, 8, 2, before=[(b"eXIf", bytes(tiff.out))]), f"name-{tag}-{text}-{len(ending)}"


class Libjpeg:
    """The library Pillow comes with, for what Pillow does not write."""

    def __init__(self):
        import PIL

        place = Path(PIL.__file__).parents[1] / "pillow.libs"
        self.lib = ctypes.CDLL(glob.glob(str(place / "libjpeg-*"))[0])
        self.lib.jpeg_std_error.restype = ctypes.c_void_p

    def __call__(self, pixels, quality=80, progressive=False, arithmetic=True, factors=None, restart=0, lossless=None, script=None):
        # `struct jpeg_compress_struct` of version 6.2
        info, errors, lib = (ctypes.c_ubyte * 2048)(), (ctypes.c_ubyte * 512)(), self.lib
        put = lambda kind, at, value: kind.from_buffer(info, at).__setattr__("value", value)
        put(ctypes.c_void_p, 0, lib.jpeg_std_error(ctypes.byref(errors)))
        lib.jpeg_CreateCompress(ctypes.byref(info), 62, ctypes.c_size_t(520))
        data, size = ctypes.c_void_p(), ctypes.c_ulong()
        lib.jpeg_mem_dest(ctypes.byref(info), ctypes.byref(data), ctypes.byref(size))
        h, w, channels = pixels.shape
        put(ctypes.c_uint, 48, w)
        put(ctypes.c_uint, 52, h)
        put(ctypes.c_int, 56, channels)
        put(ctypes.c_int, 60, {1: 1, 3: 2, 4: 4}[channels])
        lib.jpeg_set_defaults(ctypes.byref(info))
        lib.jpeg_set_quality(ctypes.byref(info), quality, 1)
        if factors:
            # `struct jpeg_component_info` has 96 bytes.
            components = ctypes.c_void_p.from_buffer(info, 88).value
            for c, (across, down) in enumerate(factors):
                ctypes.c_int.from_address(components + 96 * c + 8).value = across
                ctypes.c_int.from_address(components + 96 * c + 12).value = down
        if lossless:
            lib.jpeg_enable_lossless(ctypes.byref(info), *lossless)
        elif arithmetic:
            put(ctypes.c_int, 260, 1)
        put(ctypes.c_uint, 280, restart)
        if progressive:
            lib.jpeg_simple_progression(ctypes.byref(info))
        if script:
            # `jpeg_scan_info`: the components, the coefficients, the bits
            plan = [(len(parts), *(*parts, 0, 0, 0)[:4], *rest) for parts, *rest in script]
            plan = (ctypes.c_int * (9 * len(plan)))(*(v for scan in plan for v in scan))
            put(ctypes.c_int, 240, len(script))
            put(ctypes.c_void_p, 248, ctypes.addressof(plan))
        lib.jpeg_start_compress(ctypes.byref(info), 1)
        for row in np.ascontiguousarray(pixels):
            line = ctypes.c_void_p(row.ctypes.data)
            assert lib.jpeg_write_scanlines(ctypes.byref(info), ctypes.byref(line), 1) == 1
        lib.jpeg_finish_compress(ctypes.byref(info))
        out = ctypes.string_at(data, size.value)
        lib.jpeg_destroy_compress(ctypes.byref(info))
        return out


def scans(data):
    """What comes before the first scan, then each scan with its tables."""
    parts, at, start = [], 2, 2
    while data[at + 1] != 0xD9:
        end = at + 2 + int.from_bytes(data[at + 2: at + 4], "big")
        if data[at + 1] == 0xDA:
            while not (data[end] == 0xFF and data[end + 1] and not 0xD0 <= data[end + 1] <= 0xD7):
                end += 1
            parts.append(data[start:end])
            start = end
        elif not parts and data[at + 1] in (0xC0, 0xC2, 0xC9, 0xCA):
            head, start = data[:end], end
        at = end
    return head, parts


def more_jpeg_files():
    """Files with scans or data missing, arithmetic coding, large files."""
    rng, end, library = random.Random(90), b"\xff\xd9", Libjpeg()
    pictures = [(8, 8), (16, 16), (17, 15), (40, 1), (1, 40), (24, 56), (51, 70), (100, 33), (130, 129), (33, 200)]
    layouts = {"s0": {"subsampling": 0}, "s1": {"subsampling": 1}, "s2": {"subsampling": 2}, "gray": {}, "cmyk": {}, "down": {"subsampling": 0}}
    for number, (w, h) in enumerate(pictures):
        for name, options in layouts.items():
            image = pil(photo(w, h, 1 if name == "gray" else 3, 90 + number, noise=3))
            image = image.convert("CMYK") if name == "cmyk" else image
            quality = (30, 75, 92)[number % 3]
            data = saved(image, "JPEG", quality=quality, progressive=True, **options)
            if name == "down":
                data = patched(data, (0x12, 0x11, 0x11), (w, 2 * h))
            for coder, data in (("", data), ("-arithmetic", None)):
                if data is None:
                    if name not in ("s2", "gray"):
                        continue
                    data = library(np.asarray(image).reshape(h, w, -1), quality, progressive=True)
                head, parts = scans(data)
                for keep in range(1, len(parts) + 1):
                    kept = b"".join(parts[:keep])
                    yield f"scans-{w}x{h}-{name}{coder}-{keep}", head + kept + end
                    cut = len(kept) - rng.randrange(len(parts[keep - 1]) * 3 // 4)
                    yield f"scans-{w}x{h}-{name}{coder}-{keep}-cut", head + kept[:cut] + end
                for pick in range(3):
                    kept = [part for part in parts if rng.random() < 0.6]
                    yield f"scans-{w}x{h}-{name}{coder}-some-{pick}", head + b"".join(kept) + end
    for number, (w, h) in enumerate(pictures):
        for channels in (1, 3, 4):
            pixels = photo(w, h, channels, 120 + number, noise=(1, 30)[number % 2])
            for name, options in {
                "baseline": {}, "progressive": {"progressive": True}, "restart": {"restart": 3}, "poor": {"quality": 4}, "exact": {"quality": 100},
                "restart-progressive": {"restart": 5, "progressive": True}, "full": {"factors": [(1, 1)] * channels},
                "across": {"factors": [(2, 1)] + [(1, 1)] * (channels - 1)},
            }.items():
                data = library(pixels, **options)
                yield f"arithmetic-{w}x{h}-{channels}-{name}", data
                yield f"arithmetic-{w}x{h}-{channels}-{name}-cut", data[:rng.randrange(len(data) // 2, len(data))]
    # Scans of some of the components
    scripts = {
        "pair": [((0,), 0, 63, 0, 0), ((1, 2), 0, 63, 0, 0)], "pair-first": [((0, 1), 0, 63, 0, 0), ((2,), 0, 63, 0, 0)],
        "outer": [((0, 2), 0, 63, 0, 0), ((1,), 0, 63, 0, 0)], "single": [((c,), 0, 63, 0, 0) for c in range(3)],
        "progressive": [((0, 1), 0, 0, 0, 1), ((2,), 0, 0, 0, 0), ((0, 1), 0, 0, 1, 0), *(((c,), 1, 63, 0, 0) for c in range(3))],
    }
    for number, (w, h) in enumerate(pictures):
        pixels = photo(w, h, 3, 150 + number, noise=3)
        for name, script in scripts.items():
            for factors, layout in (([(1, 1)] * 3, "full"), ([(2, 2), (1, 1), (1, 1)], "s2"), ([(2, 1), (1, 2), (1, 1)], "odd")):
                data = library(pixels, 85, arithmetic=False, factors=factors, script=script)
                yield f"parts-{w}x{h}-{name}-{layout}", data
                head, parts = scans(data)
                for keep in range(1, len(parts)):
                    yield f"parts-{w}x{h}-{name}-{layout}-{keep}", head + b"".join(parts[:keep]) + end
    image = pil(photo(67, 45, 3, 91))
    for name, options in {"b": {}, "p": {"progressive": True}, "o": {"optimize": True}}.items():
        data = saved(image, "JPEG", quality=85, **options)
        yield f"no-huffman-tables-{name}", without(data, {0xC4})
        yield f"no-quantization-{name}", without(data, {0xDB})
        yield f"no-end-of-scan-{name}", data[:-2] + b"\xff\xda\0\2" + end
        data = saved(image, "JPEG", quality=85, restart_marker_blocks=3, **options)
        marks = [i for i in range(len(data) - 1) if data[i] == 0xFF and 0xD0 <= data[i + 1] <= 0xD7]
        for number in range(40):
            changed = bytearray(data)
            for at in sorted(rng.sample(marks, rng.choice((1, 1, 2, 4))), reverse=True):
                kind = rng.randrange(4)
                if kind == 0:
                    changed[at + 1] = 0xD0 + rng.randrange(8)
                elif kind == 1:
                    del changed[at: at + 2]
                elif kind == 2:
                    changed[at:at] = b"\xff" + bytes([0xD0 + rng.randrange(8)])
                else:
                    changed[at: at + 2] = b"\xff" + bytes([rng.choice((1, 2, 0xBF, 0xC0, 0xD8, 0xD9, 0xFE, 0xFF))])
            yield f"restarts-{name}-{number}", bytes(changed)
        for number in range(40):
            tables = [[rng.choice((1, 16, 255, 4000, 30000, 65535)) if rng.random() < 0.3 else rng.randrange(1, 9) for _ in range(64)] for _ in range(2)]
            yield f"extreme-{name}-{number}", saved(image, "JPEG", qtables=tables, **options)
            # Coefficients that were not made for these tables.
            data = bytearray(saved(image, "JPEG", quality=(100, 60)[number % 2], **options))
            for marker, at in list(segments(bytes(data))):
                if marker == 0xDB:
                    for i in range(at + 5, at + 5 + 64):
                        data[i] = rng.choice((0, 1, 7, 100, 255)) if rng.random() < 0.5 else data[i]
            yield f"wrong-tables-{name}-{number}", bytes(data)
        data = saved(pil(photo(760, 520, 3, 92, noise=25)), "JPEG", quality=95, **options)
        assert len(data) > 200_000, len(data)
        yield f"large-{name}", data
        for number in range(30):
            yield f"large-{name}-cut-{number}", data[:rng.randrange(1000, len(data))]
        yield f"large-{name}-middle", data[:len(data) // 2] + end
    for name, options in {"b": {}, "p": {"progressive": True}}.items():
        yield f"large-arithmetic-{name}", library(photo(500, 420, 3, 93, noise=25), 95, **options)
    for name, (predictor, shift) in {"1-0": (1, 0), "7-2": (7, 2)}.items():
        yield f"lossless-{name}", library(photo(30, 20, 3, 94), lossless=(predictor, shift))


def part_jpeg(args):
    out, rng = Out(args, "jpeg"), random.Random(91)
    for name, data in more_jpeg_files():
        out.put(name, data, outcome(data, out.pixels))
        if len(data) > 6000 or name.startswith("lossless"):
            continue
        for number in range(2):
            from PIL import Image

            file = damaged(rng, data)
            try:
                w, h = Image.open(io.BytesIO(file)).size
                if 200_000 < w * h <= 178_956_970:
                    continue
            except Exception:
                pass
            out.put(f"{name}+{number}", file, outcome(file, out.pixels))
    out.close()


def part_sizes(args):
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True).image_processor
    from vllm.multimodal.media.image import ImageMediaIO

    out = Out(args, "sizes")
    limits = {"launcher": {"shortest_edge": 65536, "longest_edge": 1048576}, "own": dict(processor.size)}
    sizes = [(300, 300), (288, 288), (256, 256), (1, 1), (1, 200), (200, 1), (1, 201), (201, 1), (2, 401), (3, 5), (17, 900), (64, 64), (100, 50),
             (1024, 1024), (1025, 1023), (1023, 1025), (1040, 1008), (1041, 1009), (2048, 512), (2049, 513), (512, 2048), (640, 480), (1280, 720),
             (1920, 1080), (4000, 3000), (3000, 4000), (4096, 64), (8000, 200), (272, 240), (240, 272), (241, 271), (255, 257), (16, 16), (48, 48),
             (80, 80), (304, 336), (33, 31), (1000, 1000), (997, 1009), (5000, 25), (333, 777), (6000, 6000)]
    for w, h in sizes:
        image = pil(photo(w, h, 3, w * 3 + h, noise=20))
        data = saved(image, "JPEG", quality=90) if w * h > 10**6 else saved(image, "PNG")
        media = ImageMediaIO().load_bytes(data).media
        case = {}
        for name, size in limits.items():
            try:
                made = processor(images=[media], size=size, do_rescale=False, do_normalize=False, return_tensors="pt")
            except Exception as error:
                case[name] = {"error": type(error).__name__, "text": str(error)}
                continue
            pixels, grid = made["pixel_values"], made["image_grid_thw"]
            assert str(pixels.dtype) == "torch.uint8" and grid.shape == (1, 3), (pixels.dtype, grid)
            raw = pixels.numpy().tobytes()
            case[name] = {"grid": grid[0].tolist(), "shape": list(pixels.shape), "sha256": hashlib.sha256(raw).hexdigest(),
                          "at": out.pixels.tell()}
            if w * h <= 100_000:
                out.pixels.write(raw)
        out.put(f"{w}x{h}", data, case)
    out.close()


def pattern(w, h):
    """A picture both sides can draw: slopes, edges and noise."""
    y, x, c = np.meshgrid(np.arange(h), np.arange(w), np.arange(3), indexing="ij")
    noise = (x * 7919 + y * 104729 + c * 1299709) * 2654435761 % 2**32 >> 27
    return ((x * (3 + c) >> 1) + (y * 5 >> 2) + (x // 9 + y // 7) % 2 * 90 + noise).astype(np.uint8)


def part_resize(args):
    """Many sizes and limits: the grid for all of them, the patches for some."""
    from transformers import AutoProcessor
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True).image_processor
    rng = random.Random(120)
    side = lambda: int(2 ** rng.uniform(0, rng.choice((5, 9, 12, 14))))
    with open(args.out / "resize.jsonl", "w") as out:
        for number in range(20000):
            w, h = side(), side()
            low = rng.choice((65536, 65536, 1, 3136, rng.randrange(1, 300000)))
            high = rng.choice((1048576, 1048576, 16777216, max(low, rng.randrange(1, 3000000))))
            case = {"size": [w, h], "limits": [low, high]}
            try:
                case["made"] = smart_resize(h, w, 32, low, high)
            except ValueError as error:
                case["text"] = str(error)
            if "made" in case and w * h < 10**6 and case["made"][0] * case["made"][1] < 2 * 10**6 and number % 8 == 0:
                limits = {"shortest_edge": low, "longest_edge": high}
                made = processor(images=[pil(pattern(w, h))], size=limits, do_rescale=False, do_normalize=False, return_tensors="pt")
                case["sha256"] = hashlib.sha256(made["pixel_values"].numpy().tobytes()).hexdigest()
            print(json.dumps(case), file=out)


def part_positions(args):
    """Prompts of text and images in many orders and sizes: the positions of
    their tokens and how far those after the prompt are behind."""
    from types import SimpleNamespace

    from vllm.model_executor.models.qwen3_vl import Qwen3VLForConditionalGeneration
    from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
    from vllm.transformers_utils.config import get_config

    config = get_config(args.model, trust_remote_code=True)
    merge = config.vision_config.spatial_merge_size
    rng = random.Random(130)
    with open(args.out / "positions.jsonl", "w") as out:
        for number in range(3000):
            images, tokens = [], []
            for _ in range(rng.choice((0, 1, 1, 2, 3, 8))):
                tokens += [1] * rng.choice((0, 1, 2, rng.randrange(3000)))
                h, w = (rng.choice((1, 2, 8, 32, rng.randint(1, 64))) for _ in range(2))
                images.append([len(tokens), h * merge, w * merge])
                tokens += [config.image_token_id] * (h * w)
            tokens += [1] * rng.choice((0, 1, 5, rng.randrange(3000)))
            if not tokens:
                continue
            features = [MultiModalFeatureSpec(
                data={"image_grid_thw": SimpleNamespace(data=torch.tensor([1, h, w]))}, modality="image", identifier=str(i),
                mm_position=PlaceholderRange(at, h * w // merge**2)) for i, (at, h, w) in enumerate(images)]
            made, delta = Qwen3VLForConditionalGeneration._get_mrope_input_positions(tokens, features, config)
            assert made.shape == (3, len(tokens)) and str(made.dtype) == "torch.int64", (made.shape, made.dtype)
            case = {"tokens": len(tokens), "merge": merge, "images": images, "delta": delta,
                    "sha256": hashlib.sha256(made.numpy().tobytes()).hexdigest()}
            print(json.dumps(case), file=out)


# -------------------------------------------------------------------- edges


def edge_pngs():
    """Lengths of chunks, the order of chunks, and what makes a file animated."""
    gray, color = random_pixels(3, 2, 1, 90), random_pixels(3, 2, 3, 90)
    kinds = {"gray": lambda **more: png(gray, 8, 0, **more), "gray16": lambda **more: png(gray.astype(int) * 257, 16, 0, **more),
             "bit": lambda **more: png(gray & 1, 1, 0, **more), "rgb": lambda **more: png(color, 8, 2, **more),
             "palette": lambda **more: png(gray & 3, 8, 3, **{**more, "before": [(b"PLTE", bytes(range(100, 112))), *more.get("before", ())]})}
    lengths = {b"gAMA": (0, 3, 4, 5), b"cHRM": (0, 31, 32, 33), b"sRGB": (0, 1, 2), b"pHYs": (0, 8, 9, 10), b"tRNS": (0, 1, 2, 3, 5, 6, 7),
               b"acTL": (0, 7, 8, 9), b"zTXt": (0, 1, 2, 3), b"iTXt": (0, 1, 2, 3), b"eXIf": (0, 1), b"abCd": (0, 1), b"fdAT": (0, 3, 4, 5)}
    for name, make in kinds.items():
        for kind, sizes in lengths.items():
            for size in sizes:
                for place in ("before", "after"):
                    yield f"png-{name}-{kind.decode()}-{size}-{place}", make(**{place: [(kind, bytes(size))]})
    make = kinds["gray"]
    control = lambda number: (b"fcTL", struct.pack(">IIIIIHHBB", number, 3, 2, 0, 0, 1, 10, 0, 0))
    # An error behind the image data only keeps Pillow from reading on, so a
    # color that becomes transparent there shows how far it came.
    clear = (b"tRNS", bytes([0, gray[0, 0, 0]]))
    for lead in (0, 1):  # with a frame in front of the image data, that image is part of the animation
        number = struct.pack(">I", lead)
        ends = {"clear": [clear], "control": [control(lead), clear], "control-wrong": [control(7), clear], "data": [(b"fdAT", number + b"ab"), clear],
                "data-empty": [(b"fdAT", number), clear], "data-short": [(b"fdAT", number[:3]), clear], "strange": [(b"abCd", b"xyz"), clear],
                "gamma": [(b"gAMA", bytes(4)), clear], "gamma-short": [(b"gAMA", bytes(3)), clear]}
        for frames in (None, 0, 1, 2, 256, 0x80000000, 0x80000001):
            for text in (None, b"", b"x", b"xy"):
                before = [] if frames is None else [(b"acTL", struct.pack(">II", frames, 0))]
                before += [control(0)] * lead + ([] if text is None else [(b"tEXt", b"default_image\0" + text)])
                for name, after in ends.items():
                    yield f"png-frames-{lead}-{frames}-{'no' if text is None else len(text)}-{name}", make(before=before, after=after)
    # All rows are there, but the stream goes on or has no end.
    rows = b"".join(b"\0" + row.tobytes() for row in gray)
    for flush in ("sync", "end", "more"):
        packer = zlib.compressobj(6)
        data = packer.compress(rows + b"\0abc" * (flush == "more")) + packer.flush(zlib.Z_SYNC_FLUSH if flush == "sync" else zlib.Z_FINISH)
        for cut in range(12):
            for name, after in (("clear", [clear]), ("gamma-short", [(b"gAMA", bytes(3)), clear]), ("strange", [(b"abCd", b"xyz"), clear])):
                yield (f"png-stream-{flush}-{cut}-{name}", b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 3, 2, 8, 0, 0, 0, 0)) + chunk(b"IDAT", data[: len(data) - cut])
                       + b"".join(chunk(*piece) for piece in after) + chunk(b"IEND", b""))
    whole = random_pixels(40, 30, 1, 91)
    for name, between in {"text": (b"tEXt", b"a\0b"), "strange": (b"abCd", b"xyz"), "empty": (b"abCd", b""), "gamma": (b"gAMA", bytes(4)), "gamma-short": (b"gAMA", bytes(3)), "end": (b"IEND", b""),
                          "clear": (b"tRNS", bytes([0, whole[0, 0, 0]]))}.items():
        for after in (0, 1, 2, 3):
            parts = png(whole, 8, 0, split=300).split(b"IDAT")
            cut = b"IDAT".join(parts[: after + 1])
            yield f"png-between-{name}-{after}", cut[:-4] + chunk(*between) + cut[-4:] + b"IDAT" + b"IDAT".join(parts[after + 1:])
    digits = exif(6, prefix=b"").hex()
    for blank in (*range(8, 16), *range(28, 34), 0x85, 0xA0):
        for at in (0, 1, 2, len(digits)):
            text = digits[:at] + chr(blank) + digits[at:]
            yield f"png-digits-{blank}-{at}", make(before=[(b"tEXt", b"Raw profile type exif\0\nexif\n  34\n" + text.encode("latin-1"))])
    for prefix in (b"", b"Exif\0\0", b"Exif\0\0Exif\0\0", b"Exif"):
        for size in range(12):
            yield f"png-exif-{len(prefix)}-{size}", make(before=[(b"eXIf", prefix + exif(6, prefix=b"")[:size])])
    # Without a tag, the orientation comes from the XMP data.
    text = b"<x tiff:Orientation='6' tiff:Orientation=\"6\"/>"
    for size in (0, 1, 5, 6, 7, 14, 20):
        block = exif(3, prefix=b"")[:size]
        yield f"png-xmp-{size}", make(before=[(b"eXIf", block), (b"iTXt", b"XML:com.adobe.xmp\0\0\0\0\0" + text)])
        yield f"png-xmp-prefix-{size}", make(before=[(b"eXIf", b"Exif\0\0" + block), (b"iTXt", b"XML:com.adobe.xmp\0\0\0\0\0" + text)])
        photo = with_segment(saved(pil(color), "JPEG"), 0xE1, b"http://ns.adobe.com/xap/1.0/\0" + text)
        yield f"jpeg-xmp-{size}", with_segment(photo, 0xE1, b"Exif\0\0" + block)
    head = lambda w, h: b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 1, 0, 0, 0, 0))
    for w, h in ((178956970, 1), (178956971, 1), (1, 178956970), (1, 178956971), (13377, 13378)):
        yield f"png-large-{w}-{h}", head(w, h) + chunk(b"IDAT", b"") + chunk(b"IEND", b"")


class Bits:
    """A stream of deflate, written bit by bit."""

    def __init__(self):
        self.value = self.count = 0

    def put(self, value, count):
        self.value |= value << self.count
        self.count += count

    def code(self, lengths, symbol):
        code, codes = 0, {}
        for length in range(1, 16):
            for s, l in enumerate(lengths):
                if l == length:
                    codes[s] = code
                    code += 1
            code <<= 1
        self.put(int(f"{codes[symbol]:0{lengths[symbol]}b}"[::-1], 2), lengths[symbol])

    def block(self, literals, distances, symbols):
        """The last block, with its own codes; every length in four bits."""
        self.put(1, 1)
        self.put(2, 2)
        for value, count in ((len(literals) - 257, 5), (len(distances) - 1, 5), (15, 4)):
            self.put(value, count)
        for symbol in (16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15):
            self.put(4 if symbol < 16 else 0, 3)
        for length in (*literals, *distances):
            self.code([4] * 16, length)
        for symbol in symbols:
            if literals[symbol]:
                self.code(literals, symbol)


def edge_streams():
    raw = bytes([0, 200])
    for end in (0, 1, 2, 3):
        for others in (1, 2, 3):
            for distance in (0, 1, 2):
                literals = [0] * 257
                literals[0] = literals[200] = others
                literals[256] = end
                bits = Bits()
                bits.block(literals, [distance], [*raw, 256])
                data = b"\x78\x01" + bits.value.to_bytes((bits.count + 7) // 8, "little") + struct.pack(">I", zlib.adler32(raw))
                yield (f"png-block-{end}-{others}-{distance}",
                       b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 0, 0, 0, 0)) + chunk(b"IDAT", data) + chunk(b"IEND", b""))


def edge_gifs():
    index = np.random.default_rng(92).integers(0, 4, (5, 7), np.uint8)
    colors = bytes(range(40, 52))
    make = lambda **more: gif(index, 2, **{"palette": colors, **more})
    start = 13 + len(colors)
    for name, before in {"comment-empty": b"!\xfe\0", "comment-single": b"!\xfe\1,\3,,,\0", "text-single": b"!\1\1,\3,,,\0", "text-empty": b"!\1\0",
                         "loop": b"!\xff\x0bNETSCAPE2.0\3\1\0\0\0", "loop-empty": b"!\xff\x0bNETSCAPE2.0\0", "loop-single": b"!\xff\x0bNETSCAPE2.0\1,\3,,,\0",
                         "other": b"!\xff\x0bXMP DataXMP\3,,,\0", "unknown": b"!\x07\2,,\0", "controls": b"!\xf9\4\x09\0\0\2\0!\xf9\4\0\0\0\1\0"}.items():
        yield f"gif-block-{name}", make(before=before)
        yield f"gif-block-{name}-transparent", make(before=before, transparent=1, dispose=2)
    for flags in range(128):
        data = bytearray(make())
        data[start + 9] = flags
        yield f"gif-flags-{flags}", bytes(data)
    for w, h in ((0, 5), (7, 0), (0, 0)):
        data = bytearray(make())
        data[start + 5: start + 9] = struct.pack("<HH", w, h)
        yield f"gif-frame-{w}-{h}", bytes(data)
        data[6:10] = struct.pack("<HH", w, h)
        yield f"gif-both-{w}-{h}", bytes(data)
    for size in range(16):
        yield f"gif-head-{size}", make()[:size]
    ramp = bytes(i for i in range(4) for _ in range(3))
    for name, tables in {"global": {}, "local": {"local": colors[::-1]}, "ramp": {"local": ramp}, "both-ramps": {"palette": ramp, "local": ramp}, "only-ramp": {"palette": None, "local": ramp}}.items():
        for transparent in (None, 1):
            data = make(transparent=transparent, **tables)
            yield f"gif-table-{name}-{transparent}", data
            yield f"gif-table-{name}-{transparent}-broken", data[:-8] + b"\xff" * 6 + b"\0;"
    # Only the frame counts for the limit, not where it is.
    for at, shape in (((65000, 0), (1500, 1)), ((0, 65000), (1, 1500)), ((30000, 0), (1500, 30000))):
        for dispose in (0, 1, 2, 3):
            data = gif(np.zeros((1, 1), np.uint8), 2, palette=colors, at=at, dispose=dispose, transparent=0)
            place = data.index(b"," + struct.pack("<HH", *at))
            yield f"gif-far-{at[0]}-{shape[1]}-{dispose}", data[: place + 5] + struct.pack("<HH", *shape[::-1]) + data[place + 9: place + 11]


def edge_bmps():
    rng = np.random.default_rng(93)
    for bits in (1, 4, 8):
        for colors in (1, 2, 3, 4, 16, 256):
            if colors > 1 << bits:
                continue
            for name, step in {"gray": 1, "ends": 255, "thirds": 85}.items():
                palette = b"".join(bytes([i * step % 256] * 3) + b"\0" for i in range(colors))
                rows = bmp_rows(rng.integers(0, min(colors, 1 << bits), (4, 9, 1), np.uint8), bits)
                yield f"bmp-colors-{bits}-{colors}-{name}", bmp(9, 4, bits, rows, palette=palette, colors=colors)
    colors = b"".join(bytes([i, 255 - i, i // 2, 0]) for i in range(256))
    for bits, kind in ((8, 1), (4, 2)):
        for ahead in range(0, 36, 5):
            for count in (3, 4, 9, 40, 255):
                size = count if bits == 8 else (count + 1) // 2
                run = bytes([0, count]) + bytes(range(1, size + 1)) + b"\0" * (size % 2)
                data = b"".join(bytes([min(5, ahead - at), 7]) for at in range(0, ahead, 5)) + run + b"\0\1"
                yield f"bmp-run-{bits}-{ahead}-{count}", bmp(9, 4, bits, data, palette=colors[: 4 << bits], compression=kind)


def edge_jpegs():
    base = saved(pil(random_pixels(9, 5, 3, 94)), "JPEG", quality=90)
    gray = saved(pil(random_pixels(9, 5, 1, 94)), "JPEG", quality=90)
    for name, data in (("color", base), ("gray", gray)):
        for size in ((0, 5), (9, 0), (0, 0)):
            yield f"jpeg-size-{name}-{size[0]}-{size[1]}", patched(data, size=size)
    for size in range(17):
        yield f"jpeg-profile-{size}", with_segment(base, 0xE2, (b"ICC_PROFILE\0\1\1" + b"abc")[:size])
        yield f"jpeg-profile-{size}-2", with_segment(with_segment(base, 0xE2, b"ICC_PROFILE\0\2\2xyz"), 0xE2, (b"ICC_PROFILE\0\1\2" + b"abc")[:size])
    bare, rng = without(base, [0xE0]), random.Random(95)
    for number in range(60):
        data = with_segment(bare, 0xE1, b"Exif\0\0" + Tiff(rng).make(number, resolution=True))
        for unit in (0, 1, 2, 3):
            for size in (11, 12, 14):
                yield f"jpeg-density-{number}-{unit}-{size}", with_segment(data, 0xE0, (b"JFIF\0\1\1" + bytes([unit, 0, 72, 0, 72, 0, 0]))[:size])
    for length in range(6):
        name = b"8BIM8BIM"[:length]
        first = b"8BIM\x03\xe9" + bytes([length]) + name + b"\0" * (~length & 1) + struct.pack(">I", 3) + b"xyz\0"
        for second in (b"", b"8BIM", b"8BIM\x03", b"8BIM\x03\xed", b"8BIM\x03\xed\0", b"8BIM\x03\xed\0\0\0\0\0"):
            yield f"jpeg-resources-{length}-{len(second)}", with_segment(base, 0xED, b"Photoshop 3.0\0" + first + second)


def edge_strips(pixels):
    """The offsets of the strips move by what Pillow writes in front of them:
    a file with the largest that still fits, and one with the next."""
    # If Pillow cannot write the tags back, the image stays as it is.
    as_it_is = hashlib.sha256(pixels.tobytes()).hexdigest()

    def accepted(tiff):
        return outcome(png(pixels, 8, 2, before=[(b"eXIf", tiff)]), io.BytesIO())["sha256"] != as_it_is

    def around(name, make):
        most = 0xFFFFFFFF
        low, high = most - 4000, most
        if accepted(make(low)):
            assert not accepted(make(high)), name
            while high - low > 1:
                middle = (low + high) // 2
                low, high = (middle, high) if accepted(make(middle)) else (low, middle)
            yield f"strips-{name}-most", png(pixels, 8, 2, before=[(b"eXIf", make(low))])
        yield f"strips-{name}-more", png(pixels, 8, 2, before=[(b"eXIf", make(high))])

    for data, name in tag_files(pixels, neighbors=True):
        tiff = data[data.index(b"eXIf") + 4:]
        tiff = tiff[: struct.unpack(">I", data[data.index(b"eXIf") - 4: data.index(b"eXIf")])[0]]
        if name.startswith(("root-273-", "root-274-", "root-34665-", "root-34853-")):
            continue
        yield from around(name, lambda strip: with_strip(tiff, strip))
    rng = random.Random(96)
    for number in range(800):
        tiff = Tiff(rng)
        tiff.end = ">"
        yield from around(f"random-{number}", lambda strip, tiff=tiff.make(1 + 5 * number): with_strip(tiff, strip))


def with_strip(tiff, strip):
    """A new first directory behind the block: the old one with tag 273."""
    at = struct.unpack(">I", tiff[4:8])[0]
    count = struct.unpack(">H", tiff[at: at + 2])[0]
    entries = [tiff[at + 2 + 12 * i: at + 14 + 12 * i] for i in range(count)]
    entries = [e for e in entries if e[:2] != b"\x01\x11"] + [struct.pack(">HHII", 273, 4, 1, strip)]
    tiff += b"\0" * (len(tiff) % 2)
    return tiff[:4] + struct.pack(">I", len(tiff)) + tiff[8:] + struct.pack(">H", len(entries)) + b"".join(entries) + bytes(4)


def part_edges(args):
    """Files at the limits that the other parts miss."""
    out = Out(args, "edges")
    for make in (edge_pngs, edge_streams, edge_gifs, edge_bmps, edge_jpegs):
        for name, data in make():
            out.put(name, data, outcome(data, out.pixels))
    out.close()


def part_strips(args):
    out, pixels = Out(args, "strips"), random_pixels(3, 2, 3, 80)
    for name, data in edge_strips(pixels):
        out.put(name, data, outcome(data, out.pixels))
    out.close()


PARTS = {"positions": part_positions, "files": part_files, "broken": part_broken, "jpeg": part_jpeg, "webp": part_webp, "exif": part_exif, "sizes": part_sizes, "resize": part_resize,
         "urls": part_urls, "fetch": part_fetch, "edges": part_edges, "strips": part_strips}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--part", required=True, choices=PARTS)
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--damages", type=int, default=12)
    args = p.parse_args()
    warnings.simplefilter("ignore")
    PARTS[args.part](args)


if __name__ == "__main__":
    main()
