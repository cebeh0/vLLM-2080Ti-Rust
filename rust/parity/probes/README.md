<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

# Probes for reference runs (Phases 5, 6 and 10)

Python modules that run along inside the reference's processes. `rp_schedule`,
`rp_image`, `rp_topk` and `rp_spec` only record; they change neither the
scheduling nor the image processing nor the block selection nor the drafts.
Three can intervene: `rp_arrivals` determines when a request enters the
scheduler, `rp_topk` on request gives the reference the block selection of
an earlier run instead of its own (see below), and `rp_keep_sent` keeps the
memory of a product until the other card has it. An error while recording
schedule or images is written as an error line and does not reach the
reference; `rp_topk` and `rp_spec`, by contrast, abort, because a tape with a
gap is not a reference.

| Module | Hooks into | Writes to `$RUSTPORT_TRACE_DIR/` |
|---|---|---|
| `rp_schedule.py` | `Scheduler.add_request`, `schedule`, `update_from_output`, `finish_requests` from `vllm.v1.core.sched.scheduler` | `schedule/<pid>.jsonl`: the schedule tape, one line per event |
| `rp_image.py` | `TorchvisionBackend.resize` and `PilBackend.resize` from `transformers.image_processing_backends` | `image/<pid>.jsonl`: every scaling with backend, processor class, input, target size, filter and output |
| `rp_arrivals.py` | `EngineCore.add_request`, `EngineCoreProc._process_input_queue` from `vllm.v1.engine.core` | nothing; reads `ARRIVALS.json` and holds back every request until the run has as many schedules and outputs behind it as the earlier run had at its arrival. An arrival that had to be forced before that is listed in `arrivals-forced.jsonl` |
| `rp_topk.py` | `_topk` from `vllm.models.qwen4_exp.nvidia.ops.qsa_indexer`, in every worker | `topk/rank<r>.bin`: every block selection of the QSA indexer, from the moment `TOPK` is in the directory (after the server's warmup); since Phase 6 also the selection in CUDA graphs. If `replay/rank<r>.bin` is there, it reads this tape and writes nothing |
| `rp_spec.py` | `GPUModelRunner.sample` and `sample_tokens` from `vllm.v1.worker.gpu.model_runner`, in every worker | `spec/rank<r>.jsonl`: the tape of speculative decoding, one line per step with sampling, from the moment `SPEC` is in the directory |
| `rp_keep_sent.py` | `PeerAllReduce.run` and `run_fused` from `vllm_sm75_muse.w4a8` (Muse Glimmer with INT4 weights), in every worker | `keep-sent/<pid>.txt`: the 1st and the 1,000th call. With `COUNT_ONLY` in the directory it only counts |

Every line of the JSONL files carries time, PID and the phase from `$RUSTPORT_TRACE_DIR/PHASE`.

## Loading

The modules install themselves as soon as they are imported and
`RUSTPORT_TRACE_DIR` is set: an import hook waits until the reference has
executed the respective module itself, and then replaces the methods. The
import order of the reference stays as it is.

- **Recording** (`kernels-aot/capture/capture.sh`): copies the modules next to
  `capture/sitecustomize.py` to `trace/site/`. That `sitecustomize` imports
  `rp_schedule`, `rp_image` and `rp_spec` of them.
- **Parity runs of the engine** (`run_engine.sh`, Phase 5, building block 6):
  copy `rp_schedule`, `rp_arrivals` and `rp_topk` next to
  `engine/sitecustomize.py`, with speculative decoding also `rp_spec`.
- **Repeatability** (`run_repeat.sh`, Phase 6, building block 1): copies the
  modules named in `RUSTPORT_PROBES` next to `sitecustomize.py` from this
  directory, which imports every `rp_*.py` next to itself.
- **Kept products** (Phase 10): copy `rp_keep_sent` and `sitecustomize.py` from
  this directory to `<dir>/site/` and start `run_http.sh reference` with
  `RUSTPORT_TRACE_DIR=<dir>`.

## Schedule tape

Events in `schedule/<pid>.jsonl` (only the engine core process writes):

- `config`: once at the beginning, block count of the pool, size of the whole
  KV cache in bytes (`kv_bytes`), per KV group block size, layer count and
  kind (`kv_groups`) and the settings of the scheduler.
- `add`: request ID, number of `schedule()` calls (`step`) and of
  `update_from_output()` calls (`updates`) before it, prompt length,
  `max_tokens`, whether it carries images, the prompt token IDs.
- `schedule`: step number; new requests with computed tokens (prefix hits) and
  block IDs per KV cache group; running requests with computed and output
  tokens and new blocks; `num_scheduled_tokens` in the order of the dict;
  finished and preempted requests; blocks to zero and block copies; length of
  the running and waiting queue after the step. With speculative decoding
  additionally `spec`, the number of drafts per request in the step, and
  `spec_next`, how many the step proposes for the next one.
- `output`: the step whose output is processed, and per request the new
  tokens, finish reason and stop reason.
- `finish`: requests finished from outside (abort, stop string) with status.
- `error`: a record that could not be formed.

With asynchronous scheduling, `output` for step *k* follows only after
`schedule` for step *k* + 1. The field `at` of `output` states how many steps
had already been scheduled at that time.

## Tape of speculative decoding

One line per step in `spec/rank<r>.jsonl`; the header of `rp_spec.py`
describes the fields. Input, checked drafts, accepted tokens, rejected drafts
and the new drafts are in it per request. `graphs` counts the replayed CUDA
graphs before and after sampling: `[0, 0]` is a step without a graph, `[1, 1]`
one with one full graph each for target model and draft, an interrupted graph
counts its parts. `topk` names the range that the block selection of the step
occupies in `topk/rank<r>.bin`.

A replayed graph executes no Python. Therefore `rp_topk`, while the graph is
being captured, puts copies of the selection into the graph along with it and
reads them after every replay. `tape_check.py <trace directory>` checks both
tapes against each other: a query at position p sees p // 4 or p // 4 + 1
compressed blocks; copies from another step stand out this way.

## Parity runs of the engine

`run_engine.sh <run> main` sends the load set from `engine_set.py` with
natural arrivals and writes what every request received to `requests.jsonl`.
`run_engine.sh <run2> repeat <run>` sends the same requests to a new server
and lets them enter at the same places via `rp_arrivals`. The program
`rustport-engine` does the same with the port's engine; with `--topk` it plays
back the block selection from `rp_topk` while doing so.
`engine_compare.py CANDIDATE REFERENCE` compares two such runs: schedules and
outputs event by event, then every request.

With `RUSTPORT_REF_DRAFT=1` and `RUSTPORT_REF_MODE=<mode>` the reference runs
with DFlash2 in the chosen mode of the launcher. `engine_compare.py` then also
compares the tape of speculative decoding step by step.

`RUSTPORT_TOPK=replay run_engine.sh <run2> repeat <run>` gives the reference
back the block selection that `<run>` recorded with `RUSTPORT_TOPK=1`. This
allows the spread of the selection (deviation A6) to be separated from every
other one. In a CUDA graph, a copy from host memory runs behind every
selection for this, which a switch makes effective only on playback. If the
visible blocks of a call do not match the tape, the run aborts: from there on
it is no longer the recorded one.

The load set `short` contains only those requests from `main` that stay within
the indexer budget of 2 048 tokens and whose samples do not depend on the
global random generator.
