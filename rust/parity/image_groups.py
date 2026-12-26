# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Chats with images that the engine serves several at a time (Phase 5,
building block 14), in the record format of image_set.py.

Which requests share a step decides the bits of all of them, and over HTTP
that depends on when they arrive. So each group waits until requests that
take every slot of the scheduler end:
  1. a prompt that fills one step and ends with its first token;
  2. while it runs, as many short prompts as there are slots. They start in
     the next step and all end in the same one, AHEAD / slots tokens later:
     the fewer slots, the sooner a token of each of them is there;
  3. in the meantime the chats of the group, in their order.
From there on the scheduler decides, and the steps are the same in every run
on the same route. The client fails if the slots come free less than MARGIN
seconds after the last chat was sent.
(One long prefill does not keep the chats waiting: with prefix caching it
gets one KV block of 2,112 tokens per step, with speculative decoding 2,304,
and they join it.)
With speculative decoding the short prompts end apart, each in the step its
accepted drafts take it to. That step is the same in every run, too. They
also end sooner: 160 tokens were not enough for the ten chats of a group.
The bits also depend on the pictures the encoder cache holds before the first
group: compare only runs that did the same before (http_report.sh sees to it).

Groups:
  formats   ten chats with small pictures and different lengths: as many as
            there are slots start in one step, the others while those answer
  same      the same pictures in several chats: one run of the vision tower
            serves all that need it
  big       eight chats with a picture of 1,024 tokens each: more than the
            encoder's budget for a step and than its cache holds
  mixed     chats with and without images, greedy and sampled with a seed
  long      chats above the QSA indexer budget of 2,048 tokens that share
            their first pictures: the prefix cache with several requests

Usage: image_groups.py --model-dir DIR --served-name NAME --out FILE
                       --image-limit N --slots N [--port 8000]
                       [--only GROUP,...]
"""
import argparse
import json
import sys
import threading
import time

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import image_set  # noqa: E402
import reference  # noqa: E402
from image_set import QUIET, user  # noqa: E402

FILLING = 2_000
AHEAD = 1_920
GAP = 0.15
MARGIN = 0.5


def groups():
    """name -> [(messages, max_tokens, further fields)]"""
    describe = "Describe this picture."
    yield "formats", [([user(name, describe)], 12 + 7 * i, QUIET) for i, name in enumerate((
        "gray.jpg", "chart.png", "animated.gif", "tall.png", "lossy.webp", "tiny.png", "plain.bmp", "alpha.png",
        "wide.png", "turned.jpg"))]
    sign, chart = "sign-koeln.png", "chart.png"
    yield "same", [
        ([user(sign, "Which city is this?")], 24, QUIET),
        ([user(sign, "What colour is the background?")], 32, QUIET),
        ([user("Two pictures.", chart, sign, "What do they show?")], 40, QUIET),
        ([user(sign, sign, "Are these the same?")], 24, QUIET),
        ([user(chart, "Which bar is the tallest?")], 40, QUIET),
        ([user(sign, "Which city is this?")], 24, QUIET)]
    big = [f"big-{x}.png" for x in "abcd"]
    yield "big", [([user(name, f"Name {i + 2} things you see.")], 24 + 6 * i, QUIET)
                  for i, name in enumerate([*big, "huge.jpg", big[0], "simulate.png", big[3]])]
    seeded = {**QUIET, "temperature": 0.8, "top_p": 0.95}
    yield "mixed", [
        ([user("Nenne drei deutsche Städte am Rhein.")], 48, QUIET),
        ([user("palette.png", describe)], 40, {**seeded, "seed": 3}),
        ([user("What is 17 * 23? Think briefly.")], 96, {}),
        ([user("mid-3.png", "mid-4.png", "What do both pictures have in common?")], 32, QUIET),
        ([user("Write a haiku about rain.")], 32, {**seeded, "seed": 4}),
        ([user("workflow.jpg", "What is this diagram about?")], 64, {}),
        ([user("cmyk.jpg", describe)], 40, {**seeded, "seed": 5, "top_k": 20}),
        ([user("Say yes.")], 4, QUIET)]
    shared = [*big[:2], "mid-0.png"]
    yield "long", [([user(*shared, more, question)], 32, {**QUIET, "ignore_eos": True}) for more, question in (
        ("mid-1.png", "What is in the first picture?"), ("mid-1.png", "What is in the last picture?"),
        ("mid-2.png", "What is in the first picture?"), (big[2], "Which picture is the largest?"),
        ("mid-1.png", "What is in the first picture?"))]


def run_group(base: str, served: str, number: int, slots: int, chats: list) -> list[dict]:
    """The answers of a group's chats, in order."""
    answers = [None] * len(chats)
    ends = []

    def complete(first: int, length: int, max_tokens: int):
        ids = [1000 + first] + [1000 + (7 * i + 13 * first) % 6000 for i in range(length - 1)]
        reference.post(f"{base}/v1/completions", {"model": served, "prompt": ids, "max_tokens": max_tokens,
                                                  "ignore_eos": True, "temperature": 0})
        ends.append(time.perf_counter())

    def one(i: int):
        start = time.perf_counter()
        answers[i] = image_set.ask(base, served, *chats[i])
        answers[i]["wall_s"] = round(time.perf_counter() - start, 3)

    first = 10 * number
    threads = []
    # (what, its arguments, seconds until the next one)
    for target, args, gap in [(complete, (first, FILLING, 1), 0.1),
                              *((complete, (first + i, 40, AHEAD // slots), 0.01) for i in range(1, slots + 1)),
                              *((one, (i,), GAP) for i in range(len(chats)))]:
        threads.append(threading.Thread(target=target, args=args))
        threads[-1].start()
        time.sleep(gap)
    sent = time.perf_counter() - GAP
    for thread in threads:
        thread.join()
    if len(ends) != 1 + slots or None in answers:
        raise RuntimeError("a request of the group failed")
    margin = sorted(ends)[1] - sent
    if margin < MARGIN:
        raise RuntimeError(f"a slot came free {margin:.2f} s after the last chat was sent")
    print(f"  all sent {margin:.1f} s before a slot came free", flush=True)
    return answers


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", help="taken for the common client arguments, not read")
    ap.add_argument("--served-name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--image-limit", type=int, required=True)
    ap.add_argument("--slots", type=int, required=True, help="the route's max_num_seqs")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    base = f"http://127.0.0.1:{a.port}"
    only = set(filter(None, a.only.split(",")))
    with open(a.out, "w", encoding="utf-8") as out:
        for number, (group, chats) in enumerate(groups()):
            if only and group not in only:
                continue
            chats = [chat for chat in chats if image_set.pictures_of(chat[0]) <= a.image_limit]
            for messages, _, _ in chats:
                image_set.images_of(messages)  # draws them before the clock runs
            print(f"{group}: {len(chats)} chats", flush=True)
            for i, answer in enumerate(run_group(base, a.served_name, number, a.slots, chats)):
                messages, _, more = chats[i]
                record = {"id": f"{group}-{i}", "kind": "image-group", **answer, "images": image_set.images_of(messages),
                          "body": {"temperature": 0.0, **more}}
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                print(image_set.line(record), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
