# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Compares a recording of http_answers.py with one or more of the reference,
and the counters of their /metrics pages.

Two answers are equal when status, headers and body are, but for what differs
between any two runs: the ids a server makes up, "created", the value of
"system_fingerprint" (the port hashes its own settings) and the headers
"date" and "server" (the port does not call itself uvicorn). A stream whose
events differ is compared once more with neighbouring events put together:
both servers put the tokens of two steps in one event when the second step's
arrive before the first event is on its way. Most often these are the last
two, whose steps end close together. Such an answer counts as equal and is
named.

The reference may not repeat every answer: the logits depend on the requests
that share a step, and with several requests at a time on their arrival.
With several reference recordings an answer has to equal one of them. If it
equals none and the recordings differ among themselves too, the answer is
"unsteady": it still has to have the status, the headers (but for the length)
and the fields of one of them, with values of the same types.

Of the metrics it compares the counters all pages have, but for *_created; a
counter the reference recordings do not agree on is only shown. Servers started
with --disable-log-stats have none of the engine: then no page may have any.

Usage: http_compare.py A.jsonl REF.jsonl [REF.jsonl ...]
       http_compare.py --metrics A.txt REF.txt [REF.txt ...]
Exit status 0 when every answer or counter is equal or unsteady.
"""
import json
import re
import sys

# The families --disable-log-stats takes from the page. The reference keeps a
# few counters of its API server, which the port does not have.
OF_THE_ENGINE = re.compile(
    r"vllm:(prefix_cache|num_preemptions|prompt_tokens|generation_tokens|request_success|spec_decode)_"
)

MASKS = [
    (re.compile(r'"created":( ?)\d{10}'), r'"created":\g<1>0'),
    (re.compile(r"\b(cmpl|chatcmpl|chatcmpl-tool|modelperm)-[0-9a-f]{16}\b"), r"\1-R"),
    (re.compile(r'"system_fingerprint":( ?)"vllm-[^"]*"'), r'"system_fingerprint":\1"F"'),
]


def masked(text: str) -> str:
    for pattern, by in MASKS:
        text = pattern.sub(by, text)
    return text


def headers(record: dict) -> list:
    """In the order of their names: the order on the wire has no meaning."""
    return sorted([k.lower(), v] for k, v in record["headers"] if k.lower() not in ("date", "server"))


def joined(a, b):
    """Two values of a stream's events put together, as the reference does:
    text and lists one after the other, else the later value."""
    if isinstance(a, dict) and isinstance(b, dict):
        return {k: joined(a[k], b[k]) if k in a and k in b else a.get(k, b.get(k)) for k in {**a, **b}}
    if isinstance(a, str) and isinstance(b, str):
        return a + b
    if isinstance(a, list) and isinstance(b, list):
        return a + b
    return a if b is None else b


def merged_stream(body: str) -> list | None:
    """What a stream says in all, per choice; None if the body is none."""
    if not body.startswith("data: "):
        return None
    choices, rest, last_usage = {}, [], None
    for event in body.split("\n\n"):
        data = event.removeprefix("data: ")
        if not data or data == "[DONE]":
            rest.append(data)
            continue
        chunk = json.loads(data)
        for choice in chunk.pop("choices", []):
            index = choice.pop("index")
            choices[index] = joined(choices[index], choice) if index in choices else choice
        last_usage = chunk.pop("usage", None)
        if chunk not in rest:
            rest.append(chunk)
    return [sorted(choices.items()), rest, last_usage]


def first_difference(a: str, b: str) -> str:
    at = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    start = max(0, at - 60)
    return f"at character {at}:\n      {a[start:at + 100]!r}\n      {b[start:at + 100]!r}"


def compare(a: dict, b: dict) -> tuple[str, str]:
    """("equal" | "merged" | "differs", what)"""
    if a["status"] != b["status"]:
        return "differs", f"status {a['status']} and {b['status']}: {a['body'][:200]!r} and {b['body'][:200]!r}"
    if headers(a) != headers(b):
        return "differs", f"headers {headers(a)} and {headers(b)}"
    x, y = masked(a["body"]), masked(b["body"])
    if x == y:
        return "equal", ""
    streams = merged_stream(x), merged_stream(y)
    if streams[0] is not None and streams[0] == streams[1]:
        return "merged", f"{x.count('data: ')} and {y.count('data: ')} events"
    return "differs", "body " + first_difference(x, y)


def shape(value):
    """The fields of a JSON value with the types of their values; a list
    counts as the kinds of its elements, and so does an object with tokens as
    its keys (`top_logprobs` of a completion, `prompt_logprobs`)."""
    if isinstance(value, dict):
        if value and (all(isinstance(v, float) for v in value.values()) or all(k.isdigit() for k in value)):
            return {"<token>": kinds(value.values())}
        return {k: shape(v) for k, v in value.items()}
    if isinstance(value, list):
        return kinds(value)
    return type(value).__name__


def kinds(values) -> list:
    found = []
    for kind in map(shape, values):
        if kind not in found:
            found.append(kind)
    return sorted(found, key=repr)


def same_shape(a: dict, b: dict) -> bool:
    def without_length(record):
        return [h for h in headers(record) if h[0] != "content-length"]

    def parts(body):
        if not body.startswith("data: "):
            return shape(json.loads(body))
        data = [e.removeprefix("data: ") for e in body.split("\n\n")]
        return shape([json.loads(d) if d and d != "[DONE]" else {d: None} for d in data])

    return (a["status"] == b["status"] and without_length(a) == without_length(b)
            and parts(a["body"]) == parts(b["body"]))


def load(path: str) -> dict[str, dict]:
    with open(path, encoding="utf-8") as f:
        return {r["id"]: r for r in map(json.loads, f)}


def judge(own: dict, refs: list[dict]) -> tuple[str, str]:
    """The best result over the reference recordings, see the module doc."""
    if any((own["request"], own.get("behind")) != (ref["request"], ref.get("behind")) for ref in refs):
        return "differs", "the requests are not the same"
    results = [compare(own, ref) for ref in refs]
    for wanted in ("equal", "merged"):
        if hit := next((r for r in results if r[0] == wanted), None):
            return hit
    steady = all(compare(refs[0], ref)[0] != "differs" for ref in refs[1:])
    if not steady and any(same_shape(own, ref) for ref in refs):
        return "unsteady", f"as the {len(refs)} reference recordings among themselves"
    return results[0]


def answers(path: str, ref_paths: list[str]) -> int:
    a, refs = load(path), [load(p) for p in ref_paths]
    counts = {"equal": 0, "merged": 0, "unsteady": 0, "differs": 0}
    for name in [*a, *(n for n in refs[0] if n not in a)]:
        if name not in a or any(name not in ref for ref in refs):
            result, what = "differs", "not in every recording"
        else:
            result, what = judge(a[name], [ref[name] for ref in refs])
        counts[result] += 1
        if result != "equal":
            print(f"{name:>24}: {result}, {what}")
    print(f"answers: {len(a)}, " + ", ".join(f"{n} {k}" for k, n in counts.items()))
    return 1 if counts["differs"] else 0


def counters(path: str) -> dict[str, float]:
    found = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            series, _, value = line.strip().rpartition(" ")
            name = series.split("{")[0]
            if line.startswith("vllm:") and name.endswith("_total"):
                found[series] = float(value)
    return found


def metrics(path: str, ref_paths: list[str]) -> int:
    a, refs = counters(path), [counters(p) for p in ref_paths]
    if not any(OF_THE_ENGINE.match(series) for page in [a, *refs] for series in page):
        print("counters: none of the engine on any side")
        return 0
    common = [s for s in a if all(s in ref for ref in refs)]
    different = 0
    for series in common:
        values = [ref[series] for ref in refs]
        mark = ""
        if a[series] not in values:
            steady = len(set(values)) == 1
            different += steady
            mark = f"  {'DIFFERS' if steady else 'unsteady'}: {', '.join(f'{v:.0f}' for v in values)}"
        print(f"  {series} {a[series]:.0f}{mark}")
    print(f"counters: {len(common)} in all, {different} different")
    return 1 if different or not common else 0


if __name__ == "__main__":
    pages = sys.argv[1:2] == ["--metrics"]
    paths = sys.argv[2:] if pages else sys.argv[1:]
    if len(paths) < 2:
        sys.exit(__doc__)
    sys.exit((metrics if pages else answers)(paths[0], paths[1:]))
