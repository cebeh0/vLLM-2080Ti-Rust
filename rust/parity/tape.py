# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Client of run_tape.sh: records op tapes of selected parity prompts.

For each entry of the plan it arms the tape hook through <trace-dir>/TAPE,
sends the prompt (same tokenization and greedy settings as reference.py, with
the plan's max_tokens) and disarms the hook. Each worker then holds the tape
of the steps the plan names (tape/sitecustomize.py).

Plan entries: ID[:max_tokens[:skip[:steps[:flags]]]], comma separated; flags
is a string of d (dump module outputs and QSA block selections), k (dump only
the QSA block selections, small enough for long prompts), l (dump only what
some layers of Muse Glimmer's text model return, likewise), v (values of small
integer GPU tensors) and w (weight manifest and module list,
tape/sitecustomize.py). The default plan covers a short prefill with decode
steps (dumped, with the weight manifest), a single-chunk prefill above the
QSA indexer budget, a three-chunk prefill and the last chunk plus decode
steps of a 64K prompt; all above the budget with their block selections.

Usage: tape.py --model-dir DIR --served-name NAME --trace-dir DIR --out FILE
               [--plan PLAN] [--port 8000]
"""
import argparse
import json
import os
import sys
import time

from transformers import AutoTokenizer

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import prompts  # noqa: E402
import reference  # noqa: E402

DEFAULT_PLAN = ("short-sky-blue:4:0:4:dvw,"
                "medium-04:4:0:4:vk,"
                "raw-repeat-9k:3:0:5:vk,"
                "very-long-64k:3:14:5:vk")

# "" is the whole model, which returns what its text model does.
MUSE_LAYERS = [*(f"model.layers.{l}" for l in (0, 1, 12, 25, 51)), "", "logits_processor"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--served-name", required=True)
    ap.add_argument("--trace-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--plan", default=DEFAULT_PLAN)
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    base = f"http://127.0.0.1:{a.port}"
    tok = AutoTokenizer.from_pretrained(a.model_dir, trust_remote_code=True)
    by_id = {p["id"]: p for p in prompts.build(tok)}
    control = os.path.join(a.trace_dir, "TAPE")
    with open(a.out, "w", encoding="utf-8") as out:
        for entry in a.plan.split(","):
            fields = entry.split(":")
            pid = fields[0]
            p = dict(by_id[pid])
            p["max_tokens"] = int(fields[1]) if len(fields) > 1 else 4
            skip = int(fields[2]) if len(fields) > 2 else 0
            steps = int(fields[3]) if len(fields) > 3 else 4
            flags = fields[4] if len(fields) > 4 else ""
            ids = reference.tokenize(base, a.served_name, p)
            label = f"{pid}"
            with open(control, "w") as f:
                json.dump({"label": label, "skip": skip, "steps": steps, "weights": "w" in flags,
                           "dump": "d" in flags, "dump_topk": "k" in flags,
                           "dump_only": MUSE_LAYERS if "l" in flags else [],
                           "values": "v" in flags}, f)
            time.sleep(0.5)
            start = time.perf_counter()
            res = reference.generate(base, a.served_name, p, ids)
            with open(control, "w") as f:
                json.dump({"label": ""}, f)
            rec = {"id": pid, "label": label, "skip": skip, "steps": steps, "flags": flags,
                   "prompt_token_ids": ids, **res, "wall_s": round(time.perf_counter() - start, 3)}
            out.write(json.dumps(rec) + "\n")
            out.flush()
            print(f"{label:>22}: {len(ids):>7} + {len(res['output_token_ids'])} "
                  f"skip={skip} steps={steps} {rec['wall_s']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
