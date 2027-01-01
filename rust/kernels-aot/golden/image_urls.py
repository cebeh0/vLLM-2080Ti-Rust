# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Images that come by URL (Phase 5, building block 12): the parts `urls` and
`fetch` of image.py.

The reference loads them from a small server in this file, which sends
prescribed bytes and writes down what it was asked. `{base}` in a URL or an
answer is its address, `{other}` the same one under another name, and `{tls}`
and `{tls-ip}` are the server with TLS, whose certificate has the first name
only.

  urls     OUT/urls.jsonl: ways to write a URL -> the host and the port the
           reference connects to and what it asks there, or the error. Every
           connection ends at the small server
  fetch    OUT/fetch.jsonl: answers of a server -> the outcome, and all
           requests it took

Test-time only; the Rust runtime does not use Python.
"""
import asyncio
import base64
import gzip
import hashlib
import json
import os
import random
import ssl
import struct
import subprocess
import zlib


def png(shade=200, w=3, h=2):
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (w, h), (shade, 20, 90)).save(buffer, "PNG")
    return buffer.getvalue()


class Site:
    """Answers the requests to `/<case>/...` with the case's answers, one
    after the other; the last one stays."""

    @classmethod
    async def start(cls, out):
        self = cls()
        self.answers, self.asked, self.any = {}, {}, None
        self.server = await asyncio.start_server(self.serve, "127.0.0.1", 0)
        port = self.server.sockets[0].getsockname()[1]
        self.names = {"{base}": f"127.0.0.1:{port}", "{other}": f"localhost:{port}"}
        # An authority of its own, with a certificate for `localhost`. The
        # tests of the port use both, so they stay as they are.
        root_key, root, key, cert = (out / f"tls-{name}.pem" for name in ("root-key", "root", "key", "cert"))
        if not cert.exists():
            new = ["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes", "-days", "36500"]
            subprocess.run([*new, "-subj", "/CN=golden root", "-addext", "keyUsage=critical,keyCertSign", "-keyout", root_key, "-out", root], check=True)
            subprocess.run([*new, "-subj", "/CN=localhost", "-addext", "subjectAltName=DNS:localhost", "-addext", "basicConstraints=critical,CA:FALSE",
                            "-CA", root, "-CAkey", root_key, "-keyout", key, "-out", cert], check=True)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(cert, key)
        self.tls = await asyncio.start_server(self.serve, "127.0.0.1", 0, ssl=context)
        port = self.tls.sockets[0].getsockname()[1]
        self.names |= {"{tls}": f"localhost:{port}", "{tls-ip}": f"127.0.0.1:{port}"}
        self.root = root
        return self

    def real(self, text):
        for name, address in self.names.items():
            text = text.replace(name, address)
        return text

    def named(self, text):
        for name, address in self.names.items():
            text = text.replace(address, name)
        return text

    async def serve(self, reader, writer):
        try:
            head = await reader.readexactly(1)
            if head == b"\x16":
                # As a server without TLS answers to somebody who starts it.
                writer.write(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\n\r\n")
                return
            head = (head + await reader.readuntil(b"\r\n\r\n")).decode("latin-1")
            case = head.split(" ")[1].split("/")[1] if head.count("/") > 1 else ""
            answers = self.answers.get(case, self.any)
            asked = self.asked.setdefault(case if case in self.answers else None, [])
            answer = answers[min(len(asked), len(answers) - 1)]
            asked.append(self.named(head))
            for piece in answer:
                if isinstance(piece, (int, float)):
                    await asyncio.sleep(piece)
                elif isinstance(piece, list):
                    writer.write(piece[0].encode("latin-1") * piece[1])
                    await writer.drain()
                else:
                    writer.write(self.real(piece).encode("latin-1") if "{" in piece else piece.encode("latin-1"))
                    await writer.drain()
        except (ConnectionError, asyncio.IncompleteReadError, ssl.SSLError):
            pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except (ConnectionError, ssl.SSLError, OSError):
                pass


async def outcome(site, url, domains=None, load=None):
    """What `MediaConnector` makes of a URL: an image or an error."""
    from vllm.connections import HTTPConnection
    from vllm.multimodal.media import MediaConnector
    from vllm.multimodal.media.base import MediaDecodedBudget
    from vllm.connections import MediaRequestDownloadBudget

    connector = MediaConnector(connection=HTTPConnection(reuse_client=False), allowed_media_domains=domains,
                               decoded_budget=MediaDecodedBudget(), download_budget=MediaRequestDownloadBudget())
    try:
        image = (await connector.fetch_image_async(site.real(url))).media
        return {"image": [*image.size, hashlib.sha256(image.tobytes()).hexdigest()]}
    except Exception as error:
        kinds = [kind.__name__ for kind in type(error).__mro__]
        kind = next(k for k in kinds if k in ("VLLMUnprocessableEntityError", "VLLMValidationError", "ValueError", "NotImplementedError", "Exception"))
        return {"error": type(error).__name__, "kind": kind, "text": site.named(str(error)),
                "parameter": getattr(error, "parameter", None)}


def latin(data):
    return data.decode("latin-1")


def whole(body, *headers, status="200 OK", version="1.1"):
    lines = [f"HTTP/{version} {status}", *headers, f"Content-Length: {len(body)}", "", ""]
    return "\r\n".join(lines) + latin(body)


def chunked(body, size=20, extra="", trailer=""):
    parts = [body[i:i + size] for i in range(0, len(body), size)]
    text = "".join(f"{len(part):x}{extra}\r\n{latin(part)}\r\n" for part in parts)
    return "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n" + text + "0\r\n" + trailer + "\r\n"


def fetch_cases():
    """name, answers, options"""
    ok, image = whole(png()), png()
    yield "plain", [[ok]], {}
    yield "in-pieces", [[ok[:10], 0.05, ok[10:60], 0.05, ok[60:]]], {}
    yield "until-the-end", [["HTTP/1.1 200 OK\r\n\r\n" + latin(image)]], {}
    yield "version-1.0", [[whole(image, version="1.0")]], {}
    yield "no-reason", [[whole(image, status="200")]], {}
    yield "no-reason-space", [[whole(image, status="200 ")]], {}
    yield "only-newlines", [[ok.split("\r\n\r\n")[0].replace("\r\n", "\n") + "\n\n" + latin(image)]], {}
    yield "more-than-the-length", [[ok + "more"]], {}
    yield "chunked", [[chunked(image)]], {}
    yield "chunked-extension", [[chunked(image, extra=";a=b")]], {}
    for name, extra in {"quoted": ';a="b c"', "escape": ';a="b\\"c"', "control": ';a="b\x01c"', "tab": ';a="b\tc"', "delete": ';a="b\x7f"', "open": ';a="b', "after": ';a="b"c', "next": ';a="b";c', "nothing": ";", "no-value": ";a=",
                        "no-name": ";=b", "space": "; a=b", "space-name": ";a =b", "high": ';a="\xe4"', "high-name": ";\xe4", "twice": ";;", "twice-name": ";;a", "end": ";a;", "end-value": ";a=;", "value-next": ";a=;b=c", "token-quoted": ';a=b"c"', "token-quoted-more": ';a=b"c"d',
                        "quoted-twice": ';a="b""c"', "escaped-control": ';a="\\\x01"', "escaped-tab": ';a="\\\t"', "escaped-high": ';a="\\\xe4"', "equals": ";a=b=c", "slash": ";a=/", "empty-quoted": ';a=""', "newline": ";a\n", "newlines": ";a\n\n", "quoted-newlines": ';a="b"\n\n', "space-end": ";a "}.items():
        yield f"chunked-extension-{name}", [[chunked(image, extra=extra)]], {}
    yield "chunked-extension-no-return", [[chunked(image, extra=";a").replace(";a\r\n", ";a\n\n", 1)]], {}
    yield "chunked-trailer", [[chunked(image, trailer="X-A: b\r\n")]], {}
    yield "chunked-pieces", [[piece for part in (chunked(image)[i:i + 7] for i in range(0, 300, 7)) for piece in (part, 0.001)]], {}
    yield "chunked-and-length", [[chunked(image).replace("Transfer", "Content-Length: 5\r\nTransfer")]], {}
    yield "chunked-upper", [[chunked(image).replace("chunked", "Chunked")]], {}
    yield "chunked-unknown", [[chunked(image).replace("chunked", "gzip, chunked")]], {}
    yield "chunked-cut", [[chunked(image)[:-40]]], {}
    yield "chunked-cut-then-good", [[chunked(image)[:-40]], [ok]], {}
    yield "chunked-bad-size", [[chunked(image).replace("\r\n14\r\n", "\r\nxy\r\n")]], {}
    yield "chunked-no-newline", [[chunked(image).replace("\r\n14\r\n", "\r\n13\r\n")]], {}
    yield "length-too-long", [[ok.replace("Content-Length: ", "Content-Length: 1")]], {}
    yield "length-then-good", [[ok.replace("Content-Length: ", "Content-Length: 1")], [ok]], {}
    yield "length-zero", [["HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n" + latin(image)]], {}
    yield "length-bad", [[ok.replace("Content-Length: ", "Content-Length: x")]], {}
    yield "length-negative", [[ok.replace("Content-Length: ", "Content-Length: -")]], {}
    yield "length-plus", [[ok.replace("Content-Length: ", "Content-Length: +")]], {}
    for value in (" 78", "78 ", "78\t", "078", "78, 78", "", "7 8", "0x4e", "99999999999999999999", "18446744073709551616", "78;"):
        yield f"length-as-{value}", [[ok.replace("Content-Length: 78", f"Content-Length: {value}")]], {}
    for value in ("identity", "", "gzip", "chunked, gzip", "chunked,chunked", "x, chunked", "x,chunked", "chunked ", "chunked;a=b", "xchunked", "chunkedx"):
        yield f"transfer-{value}", [[chunked(image).replace("chunked", value)]], {}
        yield f"transfer-{value}-plain", [[f"HTTP/1.1 200 OK\r\nTransfer-Encoding: {value}\r\n\r\n" + latin(image)]], {}
        yield f"transfer-{value}-length", [[whole(image, f"Transfer-Encoding: {value}")]], {}
    yield "transfer-twice", [[chunked(image).replace("Transfer", "Transfer-Encoding: x\r\nTransfer")]], {}
    yield "transfer-twice-other", [[chunked(image).replace("\r\n\r\n", "\r\nTransfer-Encoding: x\r\n\r\n", 1)]], {}
    for name, size in {"upper": lambda n: f"{n:X}", "zeros": lambda n: f"000{n:x}", "space": lambda n: f"{n:x} ", "tab": lambda n: f"{n:x}\t", "before": lambda n: f" {n:x}", "plus": lambda n: f"+{n:x}",
                       "prefix": lambda n: f"0x{n:x}", "huge": lambda n: "fffffffffffffffff", "empty": lambda n: "", "extension": lambda n: f'{n:x};a="b;c";d', "extension-space": lambda n: f"{n:x} ; a = b",
                       "extension-odd": lambda n: f"{n:x};;=\x01", "extension-long": lambda n: f"{n:x};a=" + "b" * 9000}.items():
        yield f"chunk-size-{name}", [["HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n" + size(len(image)) + "\r\n" + latin(image) + "\r\n0\r\n\r\n"]], {}
    yield "chunked-newlines", [["HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n4e\n" + latin(image) + "\n0\n\n"]], {}
    yield "chunked-newline-size", [["HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n4e\n" + latin(image) + "\r\n0\r\n\r\n"]], {}
    yield "chunked-newline-data", [["HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n4e\r\n" + latin(image) + "\n0\r\n\r\n"]], {}
    yield "chunked-newline-end", [["HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n4e\r\n" + latin(image) + "\r\n0\r\n\n"]], {}
    yield "chunked-no-end", [["HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n4e\r\n" + latin(image) + "\r\n0\r\n"]], {}
    yield "chunked-no-last", [["HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n4e\r\n" + latin(image) + "\r\n"]], {}
    yield "chunked-more", [[chunked(image) + "more"]], {}
    yield "chunked-bad-trailer", [[chunked(image, trailer="hello\r\n")]], {}
    yield "chunked-long-trailer", [[chunked(image, trailer="a: " + "x" * 9000 + "\r\n")]], {}
    yield "more-newlines", [[ok + "\r\n\r\n"]], {}
    yield "more-later", [[ok, 0.3, "more"]], {}
    yield "more-with-close", [[whole(image, "Connection: close") + "more"]], {}
    yield "more-with-keep-alive", [[whole(image, "Connection: keep-alive") + "more"]], {}
    yield "more-with-version-1.0", [[whole(image, version="1.0") + "more"]], {}
    yield "more-is-an-answer", [[ok + ok]], {}
    yield "more-is-a-start", [[ok + "HTTP/1.1 2"]], {}
    yield "length-zero-close", [["HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: 0\r\n\r\n" + latin(image)]], {}
    yield "status-204-close", [[whole(image, "Connection: close", status="204 x")]], {}
    yield "status-101", [[whole(image, status="101 x")]], {}
    yield "status-101-upgrade", [[whole(image, "Connection: upgrade", "Upgrade: x", status="101 x")]], {}
    yield "status-102", [["HTTP/1.1 102 x\r\nContent-Length: 0\r\n\r\n" + ok]], {}
    yield "status-150-with-length", [["HTTP/1.1 150 x\r\nContent-Length: 2\r\n\r\nab" + ok]], {}
    yield "upgrade", [[whole(image, "Connection: upgrade", "Upgrade: h2c")]], {}
    yield "two-hints", [["HTTP/1.1 100 a\r\n\r\nHTTP/1.1 100 b\r\n\r\n" + ok]], {}
    yield "hints-in-pieces", [["HTTP/1.1 100 a\r\n\r\n", 0.05, ok]], {}
    for name, first in {"two-spaces": "HTTP/1.1  200 OK", "tab": "HTTP/1.1\t200 OK", "tab-reason": "HTTP/1.1 200\tOK", "lower": "http/1.1 200 OK", "short": "HTTP/1 200 OK", "long": "HTTP/1.10 200 OK", "0.9": "HTTP/0.9 200 OK",
                        "1.2": "HTTP/1.2 200 OK", "space-before": " HTTP/1.1 200 OK", "newline-before": "\r\nHTTP/1.1 200 OK", "newlines-before": "\n\r\n\r\nHTTP/1.1 200 OK", "colon": "HTTP/1.1 200: OK", "000": "HTTP/1.1 000 OK", "099": "HTTP/1.1 099 OK",
                        "600": "HTTP/1.1 600 OK", "999": "HTTP/1.1 999 OK", "4-digits": "HTTP/1.1 2000 OK", "latin": "HTTP/1.1 200 \xe4", "control": "HTTP/1.1 200 a\x01b", "nul": "HTTP/1.1 200 a\x00b", "bare-cr": "HTTP/1.1 200 a\rb",
                        "icy": "ICY 200 OK", "rtsp": "RTSP/1.0 200 OK", "none": "HTTP/1.1", "no-status": "HTTP/1.1 ", "long-reason": "HTTP/1.1 200 " + "x" * 9000}.items():
        yield f"first-line-{name}", [[ok.replace("HTTP/1.1 200 OK", first)]], {}
    for name, header in {"nul": "a: b\x00c", "bare-cr": "a: b\rc", "cr-cr": "a: b\r", "newline": "a: b\nc: d", "del": "a: \x7f", "empty": "a:", "spaces": "a:   b  ", "tab-name": "a\t: b", "latin-name": "\xe4: b", "odd-name": "a(b: c", "token-name": "!#$%&'*+-.^_`|~: c",
                         "folded-tab": "a: b\r\n\tc", "folded-newline": "a: b\n c", "folded-empty": "a:\r\n b", "long-name": "a" * 9000 + ": b", "names-8190": "a" * 4000 + ": " + "b" * 4185, "names-8195": "a" * 4000 + ": " + "b" * 4195,
                         "folded-long": "a: " + "b" * 5000 + "\r\n " + "c" * 5000}.items():
        yield f"header-is-{name}", [[whole(image, header)]], {}
    yield "header-folded-first", [["HTTP/1.1 200 OK\r\n a: b\r\n\r\n" + latin(image)]], {}
    for size in (8185, 8186, 8187, 8188, 8189, 8190, 8191, 8192):
        yield f"header-with-{size}", [[whole(image, "a: " + "x" * size)]], {}
    for count in (126, 127, 128, 129, 500, 5000):
        yield f"headers-{count}", [[whole(image, *(f"a{i}: b" for i in range(count - 1)))]], {}
    yield "length-twice", [[whole(image, f"Content-Length: {len(image)}")]], {}
    yield "length-twice-other", [[whole(image, "Content-Length: 4")]], {}
    for encoding, data in {"gzip": gzip.compress(image), "x-gzip": gzip.compress(image), "deflate": zlib.compress(image), "deflate-raw": zlib.compress(image)[2:-4],
                           "GZIP": gzip.compress(image), "identity": image, "nix": image, "gzip-plain": image, "gzip-cut": gzip.compress(image)[:-20],
                           "gzip-no-end": gzip.compress(image)[:-8], "gzip-bad": gzip.compress(image)[:30] + b"\0\1\2" + gzip.compress(image)[33:],
                           "gzip-twice": gzip.compress(image[:30]) + gzip.compress(image[30:]), "gzip-more": gzip.compress(image) + b"more", "gzip-empty": b"", "br": image,
                           "gzip-crc": gzip.compress(image)[:-8] + b"\0" * 8}.items():
        name = encoding.partition("-")[0] if encoding not in ("x-gzip",) else encoding
        yield f"encoding-{encoding}", [[whole(data, f"Content-Encoding: {name}")]], {}
    for encoding in ("zstd", "compress", "gzip, deflate", "", "gzip;q=1", "gzip ", "BR", "brotli"):
        yield f"encoding-named-{encoding}", [[whole(image, f"Content-Encoding: {encoding}")]], {}
        yield f"encoding-named-{encoding}-gzip", [[whole(gzip.compress(image), f"Content-Encoding: {encoding}")]], {}
    yield "encoding-twice", [[whole(gzip.compress(image), "Content-Encoding: gzip", "Content-Encoding: identity")]], {}
    yield "encoding-twice-other", [[whole(image, "Content-Encoding: identity", "Content-Encoding: gzip")]], {}
    yield "encoding-gzip-chunked", [[chunked(gzip.compress(image)).replace("Transfer", "Content-Encoding: gzip\r\nTransfer", 1)]], {}
    yield "encoding-gzip-chunked-empty", [["HTTP/1.1 200 OK\r\nContent-Encoding: gzip\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n"]], {}
    yield "encoding-gzip-until-the-end", [["HTTP/1.1 200 OK\r\nContent-Encoding: gzip\r\n\r\n" + latin(gzip.compress(image))]], {}
    yield "encoding-gzip-length-cut", [[whole(gzip.compress(image), "Content-Encoding: gzip")[:-9]]], {}
    for level in (1, 6, 9):
        for name, wbits in (("gzip", 31), ("deflate", 15), ("deflate", -15), ("gzip", 15), ("gzip", -15), ("deflate", 31)):
            packer = zlib.compressobj(level, zlib.DEFLATED, wbits)
            yield f"encoding-{name}-{level}-{wbits}", [[whole(packer.compress(image) + packer.flush(), f"Content-Encoding: {name}")]], {}
    raw = zlib.compress(image)[2:-4]
    member = lambda flags, fields: b"\x1f\x8b\x08" + bytes([flags]) + b"\0\0\0\0\0\3" + fields + raw + gzip.compress(image)[-8:]
    checked = lambda flags, fields: member(flags, fields + struct.pack("<H", zlib.crc32(b"\x1f\x8b\x08" + bytes([flags]) + b"\0\0\0\0\0\3" + fields) & 0xffff))
    for name, encoding, data in (
            ("deflate-cut", "deflate", zlib.compress(image)[:-20]), ("deflate-no-sum", "deflate", zlib.compress(image)[:-4]), ("deflate-raw-cut", "deflate", raw[:-10]),
            ("deflate-twice", "deflate", zlib.compress(image[:30]) + zlib.compress(image[30:])), ("deflate-more", "deflate", zlib.compress(image) + b"more"), ("deflate-raw-more", "deflate", raw + b"\xff\xff"),
            ("deflate-empty", "deflate", b""), ("deflate-dictionary", "deflate", b"\x78\xbb\0\0\0\1" + raw), ("deflate-sum", "deflate", zlib.compress(image)[:-4] + b"\0\0\0\0"),
            ("gzip-extra", "gzip", member(4, b"\3\0abc")), ("gzip-text", "gzip", member(1, b"")), ("gzip-text-name", "gzip", member(9, b"a.png\0")), ("gzip-name", "gzip", member(8, b"a.png\0")), ("gzip-comment", "gzip", member(16, b"hello\0")), ("gzip-all", "gzip", checked(31, b"\3\0abca.png\0hello\0")),
            ("gzip-check", "gzip", checked(2, b"")), ("gzip-bad-check", "gzip", member(2, b"\0\0")), ("gzip-reserved", "gzip", member(32, b"")), ("gzip-reserved-high", "gzip", member(128, b"")),
            ("gzip-method", "gzip", b"\x1f\x8b\x07" + member(0, b"")[3:]), ("gzip-length", "gzip", gzip.compress(image)[:-4] + b"\0\0\0\1"), ("gzip-1024", "gzip", gzip.compress(b"") * 1023 + gzip.compress(image)),
            ("gzip-1025", "gzip", gzip.compress(b"") * 1024 + gzip.compress(image)), ("gzip-zeros", "gzip", gzip.compress(image) + b"\0" * 9), ("gzip-newline", "gzip", gzip.compress(image) + b"\n")):
        yield f"encoded-{name}", [[whole(data, f"Content-Encoding: {encoding}")]], {}
        yield f"encoded-{name}-to-the-end", [[f"HTTP/1.1 200 OK\r\nContent-Encoding: {encoding}\r\n\r\n" + latin(data)]], {}
        size = 1 + len(data) // 40
        pieces = [part for i in range(0, len(data), size) for part in (latin(data)[i:i + size], 0.002)]
        yield f"encoded-{name}-in-pieces", [[whole(data, f"Content-Encoding: {encoding}")[:-len(data) or None], 0.05, *pieces]], {}
    yield "status-404-more", [[whole(b"no", status="404 x") + "more"]], {}
    yield "status-404-cut", [[whole(b"no", status="404 x")[:-1]]], {}
    yield "status-404-bad-chunk", [["HTTP/1.1 404 x\r\nTransfer-Encoding: chunked\r\n\r\nxy\r\n"]], {}
    yield "status-503-more", [[whole(b"no", status="503 x") + "more"], [ok]], {}
    yield "status-404-gzip", [[whole(b"no", "Content-Encoding: gzip", status="404 x")]], {}
    yield "redirect-more", [["HTTP/1.1 302 x\r\nLocation: x\r\nContent-Length: 0\r\n\r\nmore"], [ok]], {}
    yield "redirect-more-later", [["HTTP/1.1 302 x\r\nLocation: x\r\nContent-Length: 0\r\n\r\n", 0.2, "more"], [ok]], {}
    yield "redirect-bad-chunk", [["HTTP/1.1 302 x\r\nLocation: x\r\nTransfer-Encoding: chunked\r\n\r\nxy\r\n"], [ok]], {}
    yield "more-in-the-last-piece", [[ok[:-10], 0.2, ok[-10:] + "more"]], {}
    yield "bad-chunk-later", [[chunked(image)[:120], 0.2, "xy\r\n"]], {}
    for name, env in {"pixels-6": {"VLLM_MAX_IMAGE_PIXELS": "6"}, "pixels-5": {"VLLM_MAX_IMAGE_PIXELS": "5"}, "pixels-off": {"VLLM_MAX_IMAGE_PIXELS": "0"}, "decoded-24": {"VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES": "24"},
                      "decoded-23": {"VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES": "23"}, "decoded-off": {"VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES": "-1"}, "both": {"VLLM_MAX_IMAGE_PIXELS": "5", "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES": "23"}}.items():
        yield f"limit-{name}", [[ok]], {"env": env}
        yield f"limit-{name}-cut", [[whole(image[:-30])]], {"env": env}
    yield "limit-no-image", [[whole(b"<html></html>")]], {"env": {"VLLM_MAX_IMAGE_PIXELS": "5"}}
    for status in ("201 Created", "203 x", "204 No Content", "205 Reset", "206 Partial Content", "226 x", "299 x", "300 x", "304 Not Modified", "306 x", "399 x"):
        yield f"status-{status[:3]}", [[whole(image, status=status)]], {}
    yield "continue", [["HTTP/1.1 100 Continue\r\n\r\n" + ok]], {}
    yield "early-hints", [["HTTP/1.1 103 Early Hints\r\nLink: </a>\r\n\r\n" + ok]], {}
    for status in (400, 401, 403, 404, 408, 410, 418, 422, 429, 451, 499, 500, 501, 502, 503, 504, 599):
        yield f"status-{status}", [[whole(b"no", status=f"{status} x")]], {}
        yield f"status-{status}-then-good", [[whole(b"no", status=f"{status} x")], [ok]], {}
    yield "good-the-third-time", [[whole(b"no", status="503 x")], [""], [ok]], {}
    yield "good-the-fourth-time", [[whole(b"no", status="503 x")]] * 3 + [[ok]], {}
    yield "one-try", [[whole(b"no", status="503 x")], [ok]], {"env": {"VLLM_MEDIA_FETCH_MAX_RETRIES": "1"}}
    yield "no-try", [[whole(b"no", status="503 x")], [ok]], {"env": {"VLLM_MEDIA_FETCH_MAX_RETRIES": "0"}}
    yield "no-answer", [[""]], {}
    yield "no-answer-then-good", [[""], [ok]], {}
    yield "half-a-header", [["HTTP/1.1 200 OK\r\nContent-Le"]], {}
    yield "not-http", [["hello\r\n\r\n"]], {}
    yield "not-http-then-good", [["hello\r\n\r\n"], [ok]], {}
    yield "version-2", [[whole(image, version="2.0")]], {}
    yield "version-9", [[whole(image, version="9")]], {}
    yield "status-text", [[whole(image, status="abc OK")]], {}
    yield "status-two-digits", [[whole(image, status="20 OK")]], {}
    yield "status-1000", [[whole(image, status="1000 OK")]], {}
    yield "header-without-colon", [[whole(image, "hello")]], {}
    yield "header-with-space", [[whole(image, "a b: c")]], {}
    yield "header-space-before-colon", [[whole(image, "a : c")]], {}
    yield "header-folded", [[whole(image, "a: c", " more")]], {}
    yield "header-empty-name", [[whole(image, ": c")]], {}
    yield "header-latin", [[whole(image, "a: \xe4\xff")]], {}
    yield "header-control", [[whole(image, "a: b\x01c")]], {}
    for size in (8000, 8180, 8200, 9000, 20000):
        yield f"header-of-{size}", [[whole(image, "a: " + "x" * size)]], {}
    yield "many-headers", [[whole(image, *(f"a{i}: b" for i in range(100)))]], {}
    yield "too-many-headers", [[whole(image, *(f"a{i}: b" for i in range(40000)))]], {}
    yield "no-image", [[whole(b"<html></html>")]], {}
    yield "empty", [[whole(b"")]], {}

    def to(place, status="302 Found", header="Location"):
        return [f"HTTP/1.1 {status}\r\n{header}: {place}\r\nContent-Length: 0\r\n\r\n"]

    for status in (300, 301, 302, 303, 304, 305, 307, 308):
        yield f"redirect-{status}", [to("next", f"{status} x"), [ok]], {}
    for name, place in {"path": "/{case}/a/b?c=d", "absolute": "http://{base}/{case}/x", "other": "http://{other}/{case}/x", "no-scheme": "//{other}/{case}/x",
                        "up": "../{case}/x", "query": "?a=b", "fragment": "x#y", "space": "a b", "umlaut": "\xe4", "utf-8": "/{case}/\xc3\xa4", "percent": "/{case}/%c3%a4%2f%7e", "empty": "",
                        "tls": "https://{tls}/{case}/x", "ftp": "ftp://{base}/{case}/x", "data": "data:image/png;base64,AAAA", "file": "file:///etc/hosts", "no-host": "http://",
                        "bad-port": "http://127.0.0.1:99999/", "bad-host": "http://[::1/x", "user": "http://a:b@{base}/{case}/x", "upper": "HTTP://{base}/{case}/x"}.items():
        yield f"redirect-to-{name}", [to(place), [ok]], {}
        yield f"redirect-to-{name}-with-user", [to(place), [ok]], {"url": "http://us%20er:p%C3%A4ss@{base}/{case}/first"}
    for name, place in {"port-80": "http://127.0.0.1:80/", "dot": ".", "dots": "../../..", "dot-path": "/{case}/a/./b/../c", "slashes": "/{case}//a//b", "scheme-path": "http:/{case}/x", "scheme-relative": "http:x", "https-relative": "https:x",
                        "colon": "x:y", "digit-colon": "1:y", "query-odd": "/{case}/?a=[b]&c d+e%20%zz", "percent-odd": "/{case}/%zz%4", "backslash": "\\x", "backslash-host": "http://{base}\\x/{case}/", "tab": "/{case}/a\tb", "spaces": "  /{case}/x  ",
                        "number-host": "http://2130706433/", "short-host": "http://127.1/", "dot-host": "http://localhost./", "empty-user": "http://@{base}/{case}/x", "bracket": "http://[127.0.0.1]/", "zone": "http://[::1%25lo]:1/", "relative-query": "a?b#c", "question": "?",
                        "hash": "#a", "upper-relative": "HTTP:x", "nul": "/{case}/a\x01b", "many-dots": "/{case}/a/../../{case}/b", "bracket-more": "http://[::1]]/", "bracket-twice": "http://[[::1]/",
                        "control-host": "http://a\x01b.invalid/", "control-user": "http://a\x01b@{base}/{case}/x", "known-port": "http://a.invalid:80/x"}.items():
        yield f"redirect-as-{name}", [to(place), [ok]], {"url": "http://{base}/{case}/one/two?three#four"}
    yield "redirect-of-a-percent-path", [to("x"), [ok]], {"url": "http://{base}/{case}/a%20b/c%2Fd/e"}
    yield "redirect-of-a-question", [to("?x"), [ok]], {"url": "http://{base}/{case}/a%20b/c?d"}
    yield "redirect-back-to-the-user", [to("http://{other}/{case}/x"), to("http://{base}/{case}/y"), [ok]], {"url": "http://a:b@{base}/{case}/first"}
    yield "redirect-with-a-host-cookie", [["HTTP/1.1 302 Found\r\nLocation: next\r\nSet-Cookie: a=b\r\nContent-Length: 0\r\n\r\n"], [ok]], {"url": "http://{other}/{case}/first"}
    yield "redirect-twice-named", [["HTTP/1.1 302 Found\r\nLocation: next\r\nLocation: other\r\nContent-Length: 0\r\n\r\n"], [ok]], {}
    yield "redirect-cut", [["HTTP/1.1 302 Found\r\nLocation: next\r\nContent-Length: 10\r\n\r\nabc"], [ok]], {}
    yield "redirect-then-gone", [to("next"), [""], [ok]], {}
    yield "redirect-gone-twice", [[""], to("next"), [""], [ok]], {}
    yield "redirect-uri", [to("next", header="URI"), [ok]], {}
    yield "redirect-nowhere", [[whole(image, status="302 Found")]], {}
    yield "redirect-with-cookie", [["HTTP/1.1 302 Found\r\nLocation: next\r\nSet-Cookie: a=b\r\nContent-Length: 0\r\n\r\n"], [ok]], {}
    for count in (9, 10, 11):
        yield f"redirect-{count}-times", [*[to("next")] * count, [ok]], {}
    yield "redirect-to-an-error", [to("next"), [whole(b"", status="404 x")]], {}
    yield "redirect-to-an-error-then-good", [to("next"), [whole(b"", status="503 x")], [ok]], {}
    yield "redirect-off", [to("next"), [ok]], {"env": {"VLLM_MEDIA_URL_ALLOW_REDIRECTS": "0"}}
    yield "redirect-off-with-image", [[whole(image, "Location: next", status="302 x")], [ok]], {"env": {"VLLM_MEDIA_URL_ALLOW_REDIRECTS": "0"}}
    yield "redirect-body", [[whole(b"x" * 3000, "Location: next", status="302 x")], [ok]], {}
    yield "tls", [[ok]], {"url": "https://{tls}/{case}/x"}
    yield "tls-other-name", [[ok]], {"url": "https://{tls-ip}/{case}/x"}
    yield "tls-to-plain", [to("http://{base}/{case}/x"), [ok]], {"url": "https://{tls}/{case}/x"}
    yield "tls-on-plain-port", [[ok]], {"url": "https://{base}/{case}/x"}
    yield "plain-on-tls-port", [[ok]], {"url": "http://{tls}/{case}/x"}
    yield "tls-until-the-end", [["HTTP/1.1 200 OK\r\n\r\n" + latin(image)]], {"url": "https://{tls}/{case}/x"}
    yield "no-server", [[ok]], {"url": "http://127.0.0.1:1/x"}
    yield "no-name", [[ok]], {"url": "http://nix.invalid/x"}
    one = {"env": {"VLLM_IMAGE_FETCH_TIMEOUT": "1"}}
    yield "slow", [[2.5, ok]], one
    yield "slow-body", [[ok[:80], 2.5, ok[80:]]], one
    yield "slow-once", [[2.5, ok], [ok]], one
    yield "too-slow", [[30, ok]], one
    small = {"env": {"VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB": "1"}}

    def filled(size, length=True, missing=0):
        """The image with zeros behind it, up to `size` bytes."""
        head = f"HTTP/1.1 200 OK\r\nContent-Length: {size}\r\n\r\n" if length else "HTTP/1.1 200 OK\r\n\r\n"
        return [head + latin(image), ["\0", size - len(image) - missing]]

    mib = 1 << 20
    yield "large", [filled(2 * mib)], small
    yield "large-no-length", [filled(2 * mib, length=False)], small
    yield "just-fits", [filled(mib)], small
    yield "just-fits-not", [filled(mib + 1)], small
    yield "just-fits-not-no-length", [filled(mib + 1, length=False)], small
    yield "large-gzip", [[whole(gzip.compress(image + b"\0" * (2 * mib)), "Content-Encoding: gzip")]], small
    yield "large-no-limit", [filled(2 * mib)], {"env": {"VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB": "0"}}
    yield "large-for-the-request", [filled(2 * mib)], {"env": {"VLLM_MAX_MEDIA_REQUEST_DOWNLOAD_SIZE_MB": "1"}}
    yield "both-limits", [filled(2 * mib)], {"env": {"VLLM_MAX_MEDIA_REQUEST_DOWNLOAD_SIZE_MB": "1", "VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB": "1"}}
    yield "tries-count", [filled(mib, missing=9), filled(mib)], {"env": {"VLLM_MAX_MEDIA_REQUEST_DOWNLOAD_SIZE_MB": "1"}}
    yield "many-pixels", [[whole(png(w=30, h=40))]], {"env": {"VLLM_MAX_IMAGE_PIXELS": "1199"}}
    yield "not-so-many-pixels", [[whole(png(w=30, h=40))]], {"env": {"VLLM_MAX_IMAGE_PIXELS": "1200"}}
    yield "many-decoded-bytes", [[whole(png(w=30, h=40))]], {"env": {"VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES": "4799"}}
    for name, domains in {"listed": ["127.0.0.1"], "not-listed": ["a.test", "b.test"], "port-listed": ["{base}"], "empty-list": []}.items():
        yield f"domain-{name}", [[ok]], {"domains": domains}
    yield "domain-of-a-redirect", [to("http://{other}/{case}/x"), [ok]], {"domains": ["127.0.0.1"]}


def part_fetch(args):
    async def run():
        site = await Site.start(args.out)
        os.environ["SSL_CERT_FILE"] = str(site.root)
        groups = {}
        for number, (name, answers, options) in enumerate(fetch_cases()):
            case = f"c{number}"
            put = lambda text: text.replace("{case}", case) if isinstance(text, str) else text
            answers = [[put(piece) for piece in answer] for answer in answers]
            site.answers[case] = answers
            env = options.get("env", {})
            made = {"name": name, "case": case, "url": put(options.get("url", "http://{base}/{case}/first")), "env": env, "domains": options.get("domains"),
                    "answers": answers}
            groups.setdefault(json.dumps(env), []).append(made)
        # One process has one environment; without retries that is quick.
        cases = []
        for env, group in groups.items():
            env = json.loads(env)
            os.environ.update(env)
            made = await asyncio.gather(*(outcome(site, case["url"], case["domains"] and [site.real(d) for d in case["domains"]]) for case in group))
            for case, result in zip(group, made):
                cases.append({**case, **result, "asked": site.asked.get(case["case"], [])})
            for name in env:
                del os.environ[name]
        with open(args.out / "fetch.jsonl", "w") as out:
            for case in cases:
                print(json.dumps(case), file=out)
                print(case["name"], case.get("image", [case.get("error"), case.get("text")])[:2], len(case["asked"]))
        print("fetch:", len(cases), "cases")

    asyncio.run(run())


def url_cases(rng):
    data = base64.b64encode(png()).decode()
    yield from ("http://{base}", "http://{base}/", "http://{base}?a=b", "http://{base}/?", "http://{base}/a?#x", "http://{base}/a#x?y", "HTTP://{base}/a", "Http://{other}/a",
                "http://LOCALHOST:{port}/a", "http://localhost.:{port}/a", "http://127.1:{port}/a", "http://2130706433:{port}/a", "http://0x7f.1:{port}/a", "http://[::1]:{port}/a",
                "http://{base}:/a", "http://127.0.0.1:0{port}/a", "http://127.0.0.1:/a", "http://127.0.0.1:99999/a", "http://127.0.0.1:x/a", "http://127.0.0.1:-1/a", "http://127.0.0.1:0/a",
                "http:/{base}/a", "http:{base}/a", "http:///{base}/a", "http://", "http:", "http", "httpx://{base}/a", "https+x://{base}/a", "ftp://{base}/a", "{base}/a", "{other}/a", "//{base}/a", "/a",
                "", " ", " http://{base}/a", "http://{base}/a ", "\thttp://{base}/a", "http://{base}/a\n", "http://{base}/a\nb", "http://{base}/a\tb", "http://{base}/a\x00b", "http://{base}/a\x7f",
                "http://a b/c", "http://a\nb/c", "http://a%20b/c", "http://local%68ost:{port}/a", "http://%zz/a", "http://a_b.invalid/", "http://-a.invalid/", "http://a..b/", "http://.a/",
                "http://\xe4.invalid/x", "http://\u2603.invalid", "http://xn--4ca.invalid/x", "http://a@{base}/x", "http://a:@{base}/x", "http://:b@{base}/x", "http://:@{base}/x", "http://@{base}/x", "http://a:b:c@{base}/x",
                "http://a%3Ab:c%40@{base}/x", "http://\xe4:\u20ac@{base}/x", "http://a@b@{base}/x", "http://a b:c d@{base}/x", "http://{base}\\a", "http://{base}/a\\b", "http://{base}/a/../b", "http://{base}/../../b",
                "http://{base}/a/./b/.", "http://{base}/a/..", "http://{base}/.", "http://{base}/..", "http://{base}//a//b", "http://{base}/a/%2e%2e/b", "http://{base}/a%2Fb", "http://{base}/a%2fb%7e%7E", "http://{base}/%41%5a",
                "http://{base}/a%", "http://{base}/a%2", "http://{base}/a%zz", "http://{base}/a%20%", "http://{base}/\xe4\u20ac\U0001f600", "http://{base}/a b?c d", "http://{base}/a+b?c+d", "http://{base}/a%2Bb?c%2Bd",
                "http://{base}/?a=b&c=d;e=f", "http://{base}/?a=%26%3D%3B%2B%25", "http://{base}/?\xe4=\u20ac", "http://{base}/?a=[b]&c={d}", "http://{base}/[a]{b}|c^d`e", "http://{base}/!$&'()*+,;=:@", "http://{base}/?!$&'()*+,;=:@/?",
                "http://{base}/\"<>", "http://{base}/?\"<>'", "http://{base}/?a??b", "file:///etc/hosts", "file://localhost/etc/hosts", "FILE:///x", "file:x", "blob:http://{base}/a", "about:blank", "javascript:1", "C:\\a.png", "/tmp/a.png",
                "a.png", "data", "data:", "data:,", "data:,x", "data:x", "data;x,y", "data:image/png", "data:image/png,", "data:image/png;base64", "data:image/png;base64,",
                f"data:image/png;base64,{data}", f"data:;base64,{data}", f"DATA:image/png;base64,{data}", f"DaTa:image/png;base64,{data}", f"data:image/png;charset=x;base64,{data}", f"data:text/html;base64,{data}",
                f"data:image/png;BASE64,{data}", f"data:image/png;base64 ,{data}", f"data:image/png; base64,{data}", f"data:base64,{data}", f"data:image/png;base64;x=y,{data}", f"data:image/png,{data}",
                f"data:image/png;base64, {data}", f"data:image/png;base64,{data} ", f"data:image/png;base64,{data}\n", f"data:image/png;base64,{data[:20]}\n{data[20:]}", f"data:image/png;base64,{data[:20]} {data[20:]}",
                f"data:image/png;base64,{data}=", f"data:image/png;base64,{data}====", f"data:image/png;base64,{data}AAAA", f"data:image/png;base64,{data},x", f"data:image/png;base64,{data[:-1]}", f"data:image/png;base64,{data[:-2]}",
                f"data:image/png;base64,{data[:-3]}", f"data:image/png;base64,{data[:-4]}", f"data:image/png;base64,{data.rstrip('=')}", f"data:image/png;base64,{data.replace('/', '_').replace('+', '-')}",
                f"data:image/png;base64,{data}\xe4", f"data:image/png;base64,\u20ac{data}", f"data:image/png;base64,{data.replace('A', '%41', 1)}", f" data:image/png;base64,{data}",
                "data:image/png;base64,=", "data:image/png;base64,==", "data:image/png;base64,A", "data:image/png;base64,AA", "data:image/png;base64,AAA", "data:image/png;base64,AAAA", "data:image/png;base64,A===", "data:image/png;base64,AA==",
                "data:image/png;base64,AA=A", "data:image/png;base64,AB==", "data:image/png;base64,AAB=", "data:image/png;base64,AA==AAAA", "data:image/png;base64,AA=", "data:image/png;base64,AAA=AAA=", "data:image/png;base64,*", "data:image/png;base64,AA*A",
                "data:\U0001f600'\n;base64", "data:it's", "data:\"x\"", "data:it's \"x\"", "data:" + "x" * 60)
    # Ports, zones and names that are nearly right
    yield from ("http://127.0.0.1:100000/a", "http://127.0.0.1:655360/a", "http://127.0.0.1:65536/a", "http://127.0.0.1:65535/a", "http://127.0.0.1:0000080/a", "http://127.0.0.1:000000/a", "http://a.invalid:80/a", "http://a.invalid:81/a",
                "http://a.invalid:443/a", "http://a.invalid:444/a", "https://a.invalid:443/a", "https://a.invalid:444/a", "https://a.invalid:80/a", "http://[::1]:80/a", "https://[::1]:443/a", "http://a.invalid.:80/a",
                "http://[::1%25a%41]/a", "http://[::1%25%41%zz]/a", "http://[::1%25a!]/a", "http://[::1%25!a]/a", "http://[::1%25a!b]/a", "http://[::1%25ab!]/a", "http://[::1%a%41b]/a", "http://[::1%]/a", "http://[::1%25]/a", "http://[::1%2]/a",
                "http://0x1g/a", "http://0xg1/a", "http://0x/a", "http://1.0x1g/a", "http://1.a/a", "http://a.1/a", "http://1.2.3.4.5/a", "http://1.2.3/a", "http://0x1.2.3.a/a", "http://1..2/a", "http://1.2.3.4./a", "http://999.1.1.1/a",
                "http://0x1G/a", "http://0xG1/a", "http://0xAb/a", "http://0XaB.1/a", "http://1.A/a", "http://A.1/a", "http://1.2.3.4.0xAB/a", "http://1.2.3.0xAB/a", "http://1.0xAG/a")
    pieces = ["a", "B", "7", "/", "/", "?", "#", "%", "%2", "%41", "%2F", "%2f", "%7e", "%c3%a4", "%C3", "%25", "%2B", "%26", "%3d", "%3B", "%23", "%3F", "%20", "%00", "%5B", "+", "&", "=", ";", ":", "@", "!", "$", "'", "(", ")", "*", ",", "~", "-", "_", ".",
              "..", "/../", "/./", "[", "]", "{", "}", "|", "\\", "^", "`", "\"", "<", ">", " ", "\t", "\x01", "\x7f", "\xe4", "\u20ac", "\U0001f600", "\ud7ff"]
    for _ in range(3000):
        yield "http://{base}/" + "".join(rng.choices(pieces, k=rng.randrange(1, 12)))
    hosts = ["a", "B", "1", "0", "0x1", ".", "-", "_", "%", "%41", "%2e", "%7f", "%c3", ":", ":1", "@", "[", "]", "::", "[::1]", "[::1%25a]", "[fe80::1%eth0]", " ", "\xe4", "!", "*", "~", "+", ",", "=", "&", "\\", "|", "\"", "<", "'", "(", ";"]
    for _ in range(1500):
        yield rng.choice(("http://", "http://", "https://", "HTTP://", "", "//", "ftp://", "file://")) + "".join(rng.choices(hosts, k=rng.randrange(1, 7))) + rng.choice((".invalid", "", ".invalid/x", "/", "?x", "#x"))


def part_urls(args):
    async def run():
        import aiohappyeyeballs
        import aiohttp.resolver
        import socket

        site = await Site.start(args.out)
        site.any = [[whole(png())]]
        os.environ["VLLM_MEDIA_FETCH_MAX_RETRIES"] = "1"
        os.environ["SSL_CERT_FILE"] = str(site.root)
        # Names are not looked up, and all addresses lead to the server.
        connected, connect, made_with_tls = [], aiohappyeyeballs.start_connection, False

        async def resolve(self, host, port=0, family=0):
            connected.append([host, str(port)])
            return [{"hostname": host, "host": "127.0.0.1", "port": port, "family": socket.AF_INET, "proto": 0, "flags": 0}]

        async def start_connection(addr_infos, **kwargs):
            if not connected:
                connected.append([str(part) for part in addr_infos[0][4][:2]])
            address = site.names["{tls}" if made_with_tls else "{base}"].split(":")
            return await connect([(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", int(address[1])))], **kwargs)

        aiohttp.resolver.ThreadedResolver.resolve = resolve
        if hasattr(aiohttp.resolver, "AsyncResolver"):
            aiohttp.resolver.AsyncResolver.resolve = resolve
        aiohappyeyeballs.start_connection = start_connection
        kinds = {}
        with open(args.out / "urls.jsonl", "w") as out:
            port = site.names["{base}"].split(":")[1]
            for url in url_cases(random.Random(int(os.environ.get("GOLDEN_SEED", 130)))):
                url = url.replace("{port}", port)
                site.asked.clear()
                connected.clear()
                made_with_tls = url[:5].lower() == "https"
                made = await outcome(site, url)
                asked = site.asked.get(None, [])
                if made.get("error") == "ClientConnectorCertificateError":
                    # The server is none of these hosts. What it would have
                    # been asked is as without TLS.
                    made = {"error": "certificate"}
                case = {"url": url, **made, "connected": connected, "asked": asked}
                kinds[made.get("error", "ok")] = kinds.get(made.get("error", "ok"), 0) + 1
                print(json.dumps(case).replace(port, "{port}"), file=out)
        print("urls:", kinds, sum(kinds.values()), "cases")

    asyncio.run(run())
