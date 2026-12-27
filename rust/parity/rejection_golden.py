# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Golden data of the rejection sampler of Phase 6, building block 7
(docs/rust-port/FINDINGS-PHASE6.md).

Drives the reference's own RejectionSampler
(vllm.v1.worker.gpu.spec_decode.rejection_sampler) on top of its Sampler and
RequestState through steps in which each request verifies up to seven one-hot
drafts, as with DFlash2. Batches hold one to four requests with different
numbers of drafts, prompts in prefill and first steps whose draft slots are
placeholders. Further cases take every width of the logprobs, whose kernels
come in one variant per width. Between steps the runner's own post_update commits the accepted
tokens, so penalties, bad words, min_tokens and the thinking budget see them.

The logits are float16 rows of a small bank of random rows, rotated, with a few
tokens raised so that drafts are accepted, rejected and partly accepted; the
Rust test builds the same rows from cases.json. Recorded per step: the gathered
draft tokens and positions, per row the SHA-256 of the processed logits, the
sampled tokens, num_sampled and num_rejected, the logprobs, and whether the
sampler may have masked logits. Tokens behind num_sampled are uninitialized
memory in the reference and are stored as -1.

Runs in the reference image on one GPU (rust/parity/run_rejection_golden.sh):

  python3 rejection_golden.py OUT_DIR
"""
import collections
import hashlib
import json
import random
import sys
import types

import numpy as np
import torch
from safetensors.torch import save_file

from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu.input_batch import expand_idx_mapping, post_update
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.spec_decode import rejection_sampler as rs
from vllm.v1.worker.gpu.states import RequestState

OUT = sys.argv[1]
DEV = torch.device("cuda:0")
VOCAB = 248320
MAX_NUM_REQS = 4
MAX_MODEL_LEN = 4096
NUM_SPEC = 7
BANK_ROWS = 8
EOS = 248046
GENERATION_CONFIG = {"eos_token_id": [248046, 248044]}
THINK_START, THINK_END = 248068, 248069

# The fake tokenizer of the bad-words cases: text -> token ids. The spelling
# with a space counts only if it has as many tokens as the one without.
BAD_WORD_TOKENS = {
    "w1": [1111],
    " w1": [2222],
    "w2": [3333, 4444],
    " w2": [9004, 9005],
    "w3": [5555, 6666, 7777],
    " w3": [9001, 9002, 9003],
}
# The tokens the scripted steps raise; few, so drafts repeat tokens.
POOL = [EOS, 1010, 1020, 1030, 3333, 4444, 5555, 6666, 7777, 1111, 220000]

# What the route's generation config adds to a request that sets neither.
GC = dict(top_k=20, top_p=0.95)
OFF = dict(top_k=0, top_p=1.0)

GREEDY = dict(temperature=0.0)
SEED = dict(temperature=0.8, seed=42, **GC)

# How a step raises tokens and picks drafts:
#   raise    logit of the row's favourite; the random rest reaches about 13.5
#   hit      probability that a draft is the favourite of its row
#   script   favourite tokens of the rows, instead of random ones
#   gap      how far below the favourite the row's other raised tokens start
#   stop     the only draft that is not its row's favourite
EASY = dict(raise_=30.0, hit=1.0)
HARD = dict(raise_=17.0, hit=0.9)
MIXED = dict(raise_=20.0, hit=0.85)


def stop(k):
    """Exactly k drafts are accepted."""
    return dict(raise_=30.0, hit=1.0, gap=12.0, stop=k)


def plan(*steps):
    """Per step the requests' (drafts, style); drafts None: a chunk of the
    prompt that does not end it; "first": the prompt's last token with seven
    placeholder slots; "prefill": the prompt's end without drafts."""
    return list(steps)


def one(params, styles=None, drafts=None):
    """One request that ends its prompt and then verifies drafts."""
    styles = styles or [MIXED, EASY, HARD, MIXED, MIXED, HARD]
    drafts = drafts or [7] * len(styles)
    return dict(
        requests=[params],
        steps=[[("first", MIXED)]] + [[(d, s)] for d, s in zip(drafts, styles)],
    )


def scripted(params, *scripts):
    """One request whose rows favour the scripted tokens, all drafted."""
    steps = [[("first", MIXED)]]
    for s in scripts:
        steps.append([(len(s) - 1, dict(raise_=25.0, hit=1.0, gap=3.0, script=s))])
    return dict(requests=[params], steps=steps)


CASES = {
    # Raw float16 logits: nothing to process.
    "greedy": one(GREEDY, drafts=[7, 7, 7, 3, 1, 7]),
    "temp-1": one(dict(temperature=1.0, seed=1, **OFF)),
    "temp-1-unseeded": one(dict(temperature=1.0, **OFF)),
    # Every number of accepted drafts.
    "every-count-greedy": one(GREEDY, styles=[stop(k) for k in (3, 0, 7, 5, 1, 6, 2, 4)]),
    "every-count": one(dict(SEED, seed=21), styles=[stop(k) for k in (6, 2, 0, 4, 7, 1, 5, 3)]),
    # Processed, but nothing masked.
    "temp-0.7-unfiltered": one(dict(temperature=0.7, seed=2, **OFF)),
    # Top-k and top-p, alone and together, seeded and not.
    "seed-42": one(SEED, drafts=[7, 7, 7, 5, 2, 7]),
    "unseeded": one(dict(temperature=0.7, **GC)),
    "top-k-top-p": one(dict(temperature=0.6, top_k=50, top_p=0.95, seed=3)),
    "top-k-only": one(dict(temperature=1.0, top_k=20, top_p=1.0, seed=6)),
    "top-p-only": one(dict(temperature=1.0, top_p=0.9, top_k=0, seed=5)),
    "min-p": one(dict(temperature=1.0, min_p=0.05, seed=4, **GC)),
    "allowed-token-ids": scripted(
        dict(temperature=0.8, allowed_token_ids=POOL[1:9] + list(range(1040, 1100)), seed=8, **GC),
        [1010, 1020, 1030, 3333, 4444, 5555, 6666, 7777],
        [1010, 1020, 220000, 1030, 1030, 1030, 1030, 1030],
        [1111, 1020, 1020],
    ),
    "logit-bias": one(dict(temperature=1.0, logit_bias={1010: 5.0, 1020: -2.5}, seed=7, **GC)),
    # Tokens drafted earlier in the step count as output of the later rows.
    "rep-penalty": scripted(
        dict(temperature=0.0, repetition_penalty=1.9),
        [1010, 1010, 1020, 1010, 1030, 1030, 1020, 1010],
        [1020, 3333, 3333, 3333, 4444, 1010, 5555, 6666],
        [7777, 1111, 7777, 1111, 1010],
    ),
    # A repeated token still wins, until its counts add up.
    "rep-penalty-weak": scripted(
        dict(temperature=0.0, repetition_penalty=1.1),
        [1010, 1010, 1020, 1010, 1030, 1030, 1020, 1010],
        [1010, 1010, 1020, 1010, 1030, 1030, 1020, 1010],
    ),
    "pres-freq-greedy": scripted(
        dict(temperature=0.0, presence_penalty=0.5, frequency_penalty=0.75),
        [1010, 1010, 1010, 1010, 1010, 1010, 1010, 1010],
        [1020, 1020, 1030, 1020, 1030, 1020, 1030, 1020],
        [1010, 1010, 1010],
        [1030, 1040, 1040, 1040, 1040, 1040, 1040, 1040],
    ),
    "pres-freq": one(dict(temperature=0.8, presence_penalty=0.5, frequency_penalty=0.5, seed=10, **GC)),
    "penalties-all": one(dict(temperature=0.9, presence_penalty=0.3, frequency_penalty=0.2,
                              repetition_penalty=1.1, seed=11, **GC)),
    # The end token stays masked until min_tokens are out, within the drafts.
    "min-tokens": scripted(
        dict(temperature=0.7, min_tokens=12, seed=9, **GC),
        [1010, 1020, 1030, 1010, 1020, 1030, 1010, 1020],
        [1010, EOS, 1020, 1030, 1010, 1020, 1030, 1010],
        [1010, EOS, EOS, 1020, EOS, 1010, EOS, EOS],
        [EOS, EOS, 1020, EOS, 1010, EOS, EOS, EOS],
    ),
    "min-tokens-greedy": scripted(
        dict(temperature=0.0, min_tokens=6),
        [1010, 1020, 1030, 1010, 1020, EOS, EOS, 1010],
        [EOS, 1010, EOS, 1020, 1030, 1010, 1020, 1030],
    ),
    # A bad word of several tokens that starts in the drafts, or in the step
    # before.
    "bad-words": scripted(
        dict(temperature=0.0, bad_words=["w1", "w2", "w3"]),
        [1010, 3333, 4444, 1020, 1030, 1010, 1020, 1030],
        [5555, 6666, 7777, 1010, 1020, 1030, 1010, 3333],
        [1010, 1020, 1010, 1020, 1010, 5555, 6666, 1020],
        [1010, 1020, 1010, 1020, 1010, 1020, 1010, 3333],
        [4444, 1111, 1010, 1020, 1030, 3333, 1010, 4444],
        [1010, 1020, 1030, 1010, 1020, 1030, 5555, 6666],
        [7777, 1020, 1030, 1010, 1020, 1030, 1010, 1020],
    ),
    "bad-words-seed": scripted(
        dict(temperature=0.8, bad_words=["w1", "w2", "w3"], seed=12, **GC),
        [1010, 5555, 6666, 7777, 1030, 1010, 1020, 1030],
        [3333, 4444, 1010, 1020, 1030, 2222, 1010, 1020],
    ),
    # The budget runs out within the drafts; the request opened its thinking
    # in the prompt.
    "thinking-budget": scripted(
        dict(temperature=0.0, thinking_token_budget=11),
        [1010, 1020, 1030, 1010, 1020, 1030, 1010, 1020],
        [1010, 1020, 1030, 1010, 1020, 1030, 1010, 1020],
        [1010, THINK_START, 1030, 1010, 1020, 1030, 1010, 1020],
    ),
    # It ends its thinking itself, within the drafts, and starts again.
    "thinking-budget-ends": scripted(
        dict(temperature=0.7, thinking_token_budget=5, seed=13, **GC),
        [1010, 1020, THINK_END, 1030, 1010, 1020, 1030, 1010],
        [1010, 1020, THINK_START, 1030, 1010, 1020, 1030, 1010],
        [1010, 1020, 1030, 1010, 1020, 1030, 1010, 1020],
        [1010, 1020, 1030, 1010, 1020, 1030, 1010, 1020],
    ),
    "thinking-budget-0": scripted(
        dict(temperature=0.0, thinking_token_budget=0),
        [1010, 1020, 1030],
        [1010, 1020, 1030, 1010, 1020, 1030, 1010, 1020],
    ),
    # Logprobs of every row.
    "logprobs-0": one(dict(temperature=0.0, logprobs=0)),
    "logprobs-1": one(dict(temperature=0.0, logprobs=1)),
    "logprobs-2": one(dict(temperature=0.8, logprobs=2, seed=14, **GC)),
    "logprobs-5": one(dict(temperature=0.0, logprobs=5), drafts=[7, 3, 1, 7, 7, 7]),
    "logprobs-10": one(dict(temperature=0.0, logprobs=10, repetition_penalty=1.1)),
    "logprobs-20": one(dict(temperature=1.0, logprobs=20, seed=15, **GC)),
    "logprob-token-ids": one(dict(temperature=0.0, logprob_token_ids=[10, 20, 30, 1010])),
    # Several requests.
    "two": dict(
        requests=[GREEDY, SEED],
        steps=plan(
            [("prefill", MIXED), ("first", MIXED)],
            [(7, EASY), (7, MIXED)],
            [(7, MIXED), (7, HARD)],
            [(3, MIXED), (7, MIXED)],
            [(0, MIXED), (7, MIXED)],
            [(7, MIXED), (0, MIXED)],
            [(1, EASY), (2, EASY)],
        ),
    ),
    # Chunks of a prompt beside drafts, a top-k request beside a top-p-only one.
    "three": dict(
        requests=[
            dict(temperature=0.7, top_k=20, top_p=0.95, seed=16, logprobs=5),
            dict(temperature=1.0, top_k=0, top_p=0.9, seed=17),
            dict(temperature=0.0, repetition_penalty=1.2, logprobs=2),
        ],
        steps=plan(
            [("first", MIXED), ("prefill", MIXED), (None, MIXED)],
            [(7, MIXED), (7, MIXED), (None, MIXED)],
            [(7, HARD), (2, MIXED), ("prefill", MIXED)],
            [(7, MIXED), (7, HARD), (7, MIXED)],
            [(5, EASY), (7, MIXED), (7, MIXED)],
            [(7, EASY), (0, MIXED), (7, EASY)],
        ),
    ),
    # A request that needs processing beside ones that do not.
    "four": dict(
        requests=[
            GREEDY,
            dict(temperature=0.9, min_tokens=20, seed=18, frequency_penalty=0.4, logprobs=3, **GC),
            dict(temperature=1.0, seed=19, **OFF),
            dict(temperature=0.0, thinking_token_budget=9, logprob_token_ids=[7, 8]),
        ],
        steps=plan(
            [("first", MIXED)] * 4,
            [(7, EASY), (7, MIXED), (7, MIXED), (7, EASY)],
            [(7, MIXED), (7, HARD), (7, HARD), (7, EASY)],
            [(7, HARD), (4, MIXED), (0, MIXED), (7, MIXED)],
            [(1, MIXED), (7, MIXED), (7, EASY), (7, MIXED)],
        ),
    ),
    "four-greedy": dict(
        requests=[GREEDY] * 4,
        steps=plan(
            [("prefill", MIXED), ("prefill", MIXED), ("first", MIXED), (None, MIXED)],
            [(7, EASY), (7, HARD), (7, MIXED), ("prefill", MIXED)],
            [(7, MIXED), (7, MIXED), (7, MIXED), (7, MIXED)],
            [(6, MIXED), (5, EASY), (4, EASY), (3, EASY)],
        ),
    ),
    # Raw logits of a sampled and a greedy request.
    "raw-mix": dict(
        requests=[dict(temperature=1.0, seed=20, logprobs=1, **OFF), GREEDY],
        steps=plan(
            [("first", MIXED), ("first", MIXED)],
            [(7, MIXED), (7, MIXED)],
            [(7, HARD), (7, HARD)],
            [(7, EASY), (3, EASY)],
        ),
    ),
}


def token_ids(n):
    """n ids for logprob_token_ids."""
    return list(range(100, 100 + 7 * n, 7))


def widths(k):
    """Numbers of logprob_token_ids beside a request with k logprobs, one for
    each variant of the logprob kernels: they are built for the power of two
    that holds the columns, and tell rows divisible by 16 from others."""
    found = {}
    for n in range(1, 129):
        columns = max(k, n)
        found.setdefault(((columns - 1).bit_length(), (1 + columns) % 16 == 0), n)
    return found.values()


# Every width of the logprobs: the token and 15 others make a row of 16, ids of
# one request, and ids of one beside the top logprobs of another.
CASES["logprobs-15"] = one(dict(temperature=0.0, logprobs=15), drafts=[7], styles=[MIXED])
for n in [*widths(0), 128]:
    CASES[f"token-ids-{n}"] = one(
        dict(temperature=0.0, logprob_token_ids=token_ids(n)), drafts=[7], styles=[MIXED]
    )
for k in range(21):
    for n in widths(k):
        CASES[f"top-{k}-beside-ids-{n}"] = dict(
            requests=[
                dict(temperature=0.0, logprobs=k),
                dict(temperature=0.0, logprob_token_ids=token_ids(n)),
            ],
            steps=plan([("prefill", MIXED), ("prefill", MIXED)]),
        )


class FakeTokenizer:
    max_token_id = VOCAB - 1

    def encode(self, text, add_special_tokens=False):
        return list(BAD_WORD_TOKENS[text])


def sha(row: torch.Tensor) -> str:
    return hashlib.sha256(row.contiguous().cpu().numpy().tobytes()).hexdigest()


def build_row(bank, rng, style, index):
    """One logits row and its favourite token."""
    fav = style["script"][index] if "script" in style else rng.choice(POOL[1:])
    source, roll = rng.randrange(BANK_ROWS), rng.randrange(VOCAB)
    others = rng.sample([t for t in POOL if t != fav], 3)
    # Exact float16 values.
    below = style["raise_"] - style.get("gap", 1.0)
    raised = [(fav, style["raise_"])] + [(t, below - i / 2) for i, t in enumerate(others)]
    row = np.roll(bank[source], roll)
    sets = []
    for token, value in raised:
        value = np.float16(value)
        row[token] = value
        sets.append([token, int(value.view(np.uint16))])
    return row, fav, dict(bank=source, roll=roll, set=sets)


def run_case(index, label, case, bank, tensors, seen):
    rng = random.Random(5000 + index)
    np.random.seed(6000 + index)
    req_states = RequestState(MAX_NUM_REQS, MAX_MODEL_LEN, 4096, NUM_SPEC, VOCAB, DEV)
    reasoning = types.SimpleNamespace(
        reasoning_start_token_ids=[THINK_START],
        reasoning_end_token_ids=[THINK_END],
        natural_reasoning_end_token_ids=[THINK_END],
    )
    config = types.SimpleNamespace(reasoning_config=reasoning)
    sampler = Sampler(config, MAX_NUM_REQS, VOCAB, DEV, req_states)
    # SpeculativeConfig's defaults, which the route keeps.
    spec_config = types.SimpleNamespace(
        num_speculative_tokens=NUM_SPEC,
        enable_adaptive_verification=False,
        rejection_sample_method="standard",
        fly_window_size=None,
        fly_entropy_threshold=0.3,
        fly_entropy_top_k=3,
    )
    rejection = rs.RejectionSampler(sampler, spec_config, DEV)

    # The masked-blocks switch and the processed logits, as rejection_sample
    # receives them.
    inner = {}
    original = rs.rejection_sample

    def recording(target_logits, *args, **kwargs):
        inner["processed"] = target_logits
        inner["draft_sampled"] = args[1].clone()
        inner["pos"] = args[3].clone()
        inner["skip"] = kwargs["skip_masked_vocab_blocks"]
        return original(target_logits, *args, **kwargs)

    rs.rejection_sample = recording

    requests, records = [], []
    for r, kwargs in enumerate(case["requests"]):
        params = SamplingParams(**kwargs, max_tokens=200)
        params.update_from_generation_config(GENERATION_CONFIG, EOS)
        params.update_from_tokenizer(FakeTokenizer())
        prompt = [rng.randrange(1000, 200000) for _ in range(20 + 7 * r)]
        if "thinking_token_budget" in kwargs:
            prompt[-1] = THINK_START
        name = f"{label}-{r}"
        # The prompt's chunks before its last step are computed already.
        first = case["steps"][0][r][0]
        computed = {"first": len(prompt) - 1, "prefill": len(prompt) - 5, None: 0}[first]
        req_states.add_request(name, len(prompt), prompt, computed, 200)
        slot = req_states.req_id_to_index[name]
        sampler.add_request(slot, params)
        requests.append(dict(slot=slot, tokens=list(prompt), prefill=len(prompt), computed=computed))
        records.append(dict(
            params=kwargs, max_tokens=200, slot=slot, prompt=prompt,
            seed=int(sampler.sampling_states.seeds.np[slot]),
            bad_words_token_ids=params.bad_words_token_ids,
        ))
    req_states.apply_staged_writes()
    sampler.apply_staged_writes()

    steps = []
    for number, step in enumerate(case["steps"]):
        input_ids, positions, logits_indices = [], [], []
        query_start, cu_num_logits, seq_lens = [0], [0], []
        rows, row_records, drafts_per_req = [], [], []
        for request, (what, style) in zip(requests, step):
            tokens, computed, prefill = request["tokens"], request["computed"], request["prefill"]
            if what is None:
                query, drafts = tokens[computed : computed + 6], 0
            elif what == "prefill":
                query, drafts = tokens[computed:prefill], 0
            else:
                drafts = NUM_SPEC if what == "first" else what
                query = tokens[computed:]
                assert len(query) == 1
            made = [build_row(bank, rng, style, j) for j in range(drafts + 1)]
            # A draft is what the row before it favours, or another token.
            # Placeholders get the favourite too: only their position tells
            # that they must be rejected.
            proposed = [
                fav
                if rng.random() < style["hit"] and j != style.get("stop")
                else rng.choice([t for t in POOL if t != fav])
                for j, (_, fav, _) in enumerate(made[:-1])
            ]
            query = query + proposed
            start = len(input_ids)
            input_ids += query
            positions += range(computed, computed + len(query))
            logits_indices += range(start + len(query) - drafts - 1, start + len(query))
            query_start.append(len(input_ids))
            cu_num_logits.append(len(logits_indices))
            seq_lens.append(computed + len(query))
            rows += [m[0] for m in made]
            row_records += [m[2] for m in made]
            drafts_per_req.append(drafts)
            request["query_len"] = len(query)
        logits = torch.from_numpy(np.stack(rows)).to(DEV)
        slots = [q["slot"] for q in requests]
        idx_mapping = torch.tensor(slots, dtype=torch.int64, device=DEV)
        cu = torch.tensor(cu_num_logits, dtype=torch.int32, device=DEV)
        expanded, local_pos = expand_idx_mapping(idx_mapping, len(logits_indices), cu, NUM_SPEC + 1)
        batch = types.SimpleNamespace(
            num_reqs=len(slots),
            idx_mapping=idx_mapping,
            idx_mapping_np=np.array(slots, dtype=np.intp),
            expanded_idx_mapping=expanded,
            expanded_local_pos=local_pos,
            cu_num_logits=cu,
            cu_num_logits_np=np.array(cu_num_logits, dtype=np.int32),
            input_ids=torch.tensor(input_ids, dtype=torch.int32, device=DEV),
            positions=torch.tensor(positions, dtype=torch.int64, device=DEV),
            logits_indices=torch.tensor(logits_indices, dtype=torch.int64, device=DEV),
            seq_lens=torch.tensor(seq_lens, dtype=torch.int32, device=DEV),
            seq_lens_cpu_upper_bound=torch.tensor(seq_lens, dtype=torch.int32),
        )
        raw = logits.clone()
        out = rejection(logits, batch, None)
        torch.cuda.synchronize()
        assert torch.equal(raw, logits), "the raw logits changed"

        num_sampled = out.num_sampled.tolist()
        sampled = out.sampled_token_ids.clone()
        for r, n in enumerate(num_sampled):
            sampled[r, n:] = -1
        key = f"{label}.{number}"
        tensors[f"{key}.draft_sampled"] = inner["draft_sampled"]
        tensors[f"{key}.pos"] = inner["pos"]
        tensors[f"{key}.sampled"] = sampled
        tensors[f"{key}.num_sampled"] = out.num_sampled
        tensors[f"{key}.num_rejected"] = out.num_rejected
        if out.logprobs_tensors is not None:
            lp = out.logprobs_tensors
            tensors[f"{key}.lp_token_ids"] = lp.logprob_token_ids
            tensors[f"{key}.lp"] = lp.logprobs
            tensors[f"{key}.lp_ranks"] = lp.selected_token_ranks
        steps.append(dict(
            rows=row_records,
            input_ids=input_ids,
            positions=positions,
            logits_indices=logits_indices,
            query_start=query_start,
            cu_num_logits=cu_num_logits,
            seq_lens=seq_lens,
            may_mask=inner["skip"],
            processed_dtype=str(inner["processed"].dtype).removeprefix("torch."),
            processed=[sha(row) for row in inner["processed"]],
        ))
        post_update(
            idx_mapping,
            req_states.num_computed_tokens.gpu,
            req_states.last_sampled_tokens,
            sampler.penalties_state.output_bin_counts,
            out.sampled_token_ids,
            out.num_sampled,
            out.num_rejected,
            torch.tensor(query_start, dtype=torch.int32, device=DEV),
            req_states.all_token_ids.gpu,
            req_states.total_len.gpu,
        )
        torch.cuda.synchronize()
        for r, (request, (what, _)) in enumerate(zip(requests, step)):
            n = num_sampled[r]
            request["tokens"] += sampled[r, :n].tolist()
            request["computed"] += request["query_len"] - out.num_rejected[r].item()
            assert request["computed"] == req_states.num_computed_tokens.gpu[request["slot"]].item()
            assert len(request["tokens"]) == req_states.total_len.gpu[request["slot"]].item()
            greedy = case["requests"][r]["temperature"] == 0.0
            seen["greedy" if greedy else "sampled"][(what, n)] += 1
    rs.rejection_sample = original
    return dict(label=label, requests=records, steps=steps)


def main():
    gen = np.random.default_rng(99)
    bank = (gen.standard_normal((BANK_ROWS, VOCAB), dtype=np.float32) * 3).astype(np.float16)
    tensors = {"bank": torch.from_numpy(bank)}
    seen = {"greedy": collections.Counter(), "sampled": collections.Counter()}
    cases = [
        run_case(i, label, case, bank, tensors, seen) for i, (label, case) in enumerate(CASES.items())
    ]
    for kind, counts in seen.items():
        print(kind, {f"{w}:{n}": c for (w, n), c in sorted(counts.items(), key=str)})
        # Every outcome of seven drafts, a chunk without a token, and
        # placeholders that yield exactly one.
        missing = [n for n in range(1, NUM_SPEC + 2) if not counts[(NUM_SPEC, n)]]
        assert not missing, f"{kind}: no step with {missing} tokens out of seven drafts"
        assert {n for w, n in counts if w == "first"} == {1}
        assert {n for w, n in counts if w is None} <= {0}
    save_file({k: v.contiguous().cpu() for k, v in tensors.items()}, f"{OUT}/golden.safetensors")
    with open(f"{OUT}/cases.json", "w") as f:
        json.dump(
            dict(
                vocab_size=VOCAB,
                max_num_reqs=MAX_NUM_REQS,
                max_model_len=MAX_MODEL_LEN,
                num_speculative_tokens=NUM_SPEC,
                eos=EOS,
                generation_config=GENERATION_CONFIG,
                thinking=[THINK_START, THINK_END],
                cases=cases,
            ),
            f,
        )
    print(f"{len(cases)} cases, {sum(len(c['steps']) for c in cases)} steps, {len(tensors)} tensors")


if __name__ == "__main__":
    main()
