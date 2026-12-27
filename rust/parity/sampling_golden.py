# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Golden data of the sampler stages of Phase 3 (docs/rust-port/FINDINGS-PHASE3.md).

Drives the reference's own GPU model runner sampler
(vllm.v1.worker.gpu.sample.sampler.Sampler with a RequestState) through a few
decode steps per case, on seeded random float16 logits of the route's
vocabulary, and records per step: the logits, the logits after processing
(before top-k/top-p), the logits the token was drawn from, the sampled token,
the logprobs, and the CUDA generator state FlashInfer reads. Between steps the
runner's own post_update commits the token. The cases follow the sampling
cases of the c4 capture (rust/kernels-aot/capture/workload.py), so every
kernel specialization they need is part of the route's Triton recipe.

Also records prompt logprobs over two chunks (compute_prompt_logprobs_with_
chunking with logits = hidden * base) and get_prompt_logprobs_token_ids.

Unseeded requests draw their Gumbel seed from numpy; the seed is recorded so
the Rust test can use the same one. Runs in the reference image on one GPU:

  docker run --rm --runtime nvidia -e NVIDIA_VISIBLE_DEVICES=0 -e HOME=/tmp \
    --user "$(id -u):$(id -g)" -v $PWD/sampling_golden.py:/g.py:ro \
    -v $OUT:/out --entrypoint python3 vllm-2080ti:0.3.5-post8-vllm0.34.0 /g.py /out
"""
import json
import sys
import types

import numpy as np
import torch
from safetensors.torch import save_file

from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu.input_batch import post_update
from vllm.v1.worker.gpu.sample.prompt_logprob import (
    compute_prompt_logprobs_with_chunking,
    get_prompt_logprobs_token_ids,
)
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.states import RequestState

OUT = sys.argv[1]
DEV = torch.device("cuda:0")
VOCAB = 248320
MAX_NUM_REQS = 4
MAX_MODEL_LEN = 4096
STEPS = 5
EOS = 248046
GENERATION_CONFIG = {"eos_token_id": [248046, 248044]}
THINK_START, THINK_END = 248068, 248069
PROMPT_LEN = 24

# The fake tokenizer of the bad-words case: text -> token ids.
BAD_WORD_TOKENS = {
    "w1": [1111],
    " w1": [2222],
    "w2": [3333, 4444],
    " w2": [5555, 6666],
}

# (label, SamplingParams keyword arguments, use_flashinfer). Every case
# spells out what the route's generation config would add (top_k 20,
# top_p 0.95) so the Rust test builds the same parameters.
GC = dict(top_k=20, top_p=0.95)
CASES = [
    ("greedy-logprobs-5", dict(temperature=0.0, logprobs=5), False),
    ("greedy-logprobs-20", dict(temperature=0.0, logprobs=20), False),
    ("rep-penalty", dict(temperature=0.0, repetition_penalty=1.1), False),
    ("pres-freq", dict(temperature=0.8, presence_penalty=0.5, frequency_penalty=0.5, **GC), False),
    ("pres-freq-fi", dict(temperature=0.8, presence_penalty=0.5, frequency_penalty=0.5, **GC), True),
    ("temp-0.7", dict(temperature=0.7, **GC), False),
    ("temp-0.7-fi", dict(temperature=0.7, **GC), True),
    ("top-p-only", dict(temperature=1.0, top_p=0.9, top_k=0), False),
    ("top-p-only-fi", dict(temperature=1.0, top_p=0.9, top_k=0), True),
    ("top-k-only", dict(temperature=1.0, top_k=20, top_p=1.0), False),
    ("top-k-only-fi", dict(temperature=1.0, top_k=20, top_p=1.0), True),
    ("seed-top-k-top-p", dict(temperature=0.6, top_k=50, top_p=0.95, seed=3), True),
    ("seed-top-p-only", dict(temperature=1.0, top_p=0.9, top_k=0, seed=5), True),
    ("seed-top-k-only", dict(temperature=1.0, top_k=20, top_p=1.0, seed=6), True),
    ("seed-min-p", dict(temperature=1.0, min_p=0.05, seed=4, **GC), True),
    ("seed-42", dict(temperature=0.8, seed=42, **GC), True),
    ("logit-bias", dict(temperature=1.0, logit_bias={1234: 5.0, 4321: -2.5}, seed=7, **GC), True),
    ("allowed-token-ids", dict(temperature=0.8, allowed_token_ids=list(range(1000, 1064)), seed=8, **GC), True),
    ("min-tokens", dict(temperature=0.7, min_tokens=32, seed=9, **GC), True),
    ("bad-words", dict(temperature=0.0, bad_words=["w1", "w2"]), False),
    ("thinking-budget", dict(temperature=0.0, thinking_token_budget=2), False),
    ("logprob-token-ids", dict(temperature=0.0, logprob_token_ids=[10, 20, 30, 40]), False),
    ("logprobs-20-temp-fi", dict(temperature=1.0, logprobs=20, **GC), True),
]


class FakeTokenizer:
    max_token_id = VOCAB - 1

    def encode(self, text, add_special_tokens=False):
        return list(BAD_WORD_TOKENS[text])


def prompt_tokens(label: str, gen: torch.Generator) -> list[int]:
    tokens = torch.randint(1000, 200000, (PROMPT_LEN,), generator=gen).tolist()
    if label == "thinking-budget":
        tokens[-1] = THINK_START
    return tokens


def run_case(index, label, kwargs, use_flashinfer, tensors):
    gen = torch.Generator().manual_seed(1000 + index)
    np.random.seed(2000 + index)
    req_states = RequestState(
        MAX_NUM_REQS, MAX_MODEL_LEN, 4096, 0, VOCAB, DEV
    )
    reasoning = types.SimpleNamespace(
        reasoning_start_token_ids=[THINK_START],
        reasoning_end_token_ids=[THINK_END],
        natural_reasoning_end_token_ids=[THINK_END],
    )
    config = types.SimpleNamespace(reasoning_config=reasoning)
    sampler = Sampler(config, MAX_NUM_REQS, VOCAB, DEV, req_states)
    sampler.use_flashinfer = use_flashinfer

    max_tokens = max(STEPS, kwargs.get("min_tokens", 0))
    params = SamplingParams(**kwargs, max_tokens=max_tokens)
    params.update_from_generation_config(GENERATION_CONFIG, EOS)
    params.update_from_tokenizer(FakeTokenizer())

    prompt = prompt_tokens(label, gen)
    req_states.add_request(label, len(prompt), prompt, len(prompt), max_tokens)
    slot = req_states.req_id_to_index[label]
    sampler.add_request(slot, params)
    req_states.apply_staged_writes()
    sampler.apply_staged_writes()
    seed = int(sampler.sampling_states.seeds.np[slot])

    # Record what goes into and comes out of the token selection.
    seen = {}
    original = sampler._sample_random

    def recording(processed_logits, *args):
        seen["processed"] = processed_logits.clone()
        sampled, drawn_from = original(processed_logits, *args)
        seen["drawn_from"] = drawn_from.clone()
        return sampled, drawn_from

    sampler._sample_random = recording

    idx_mapping = torch.tensor([slot], dtype=torch.int64, device=DEV)
    steps = []
    last = prompt[-1]
    cuda_gen = torch.cuda.default_generators[0]
    for step in range(STEPS):
        torch.cuda.manual_seed(3000 + 10 * index + step)
        logits = torch.randn(1, VOCAB, generator=gen) * 3
        if label == "bad-words" and step == 0:
            # The first output token starts the two-token bad word, so the
            # next step must ban its second token (the kernel matches
            # prefixes in the output only).
            logits[0, BAD_WORD_TOKENS["w2"][0]] = 30.0
        logits = logits.to(torch.float16).to(DEV)
        pos = len(prompt) - 1 + step
        batch = types.SimpleNamespace(
            expanded_idx_mapping=idx_mapping,
            idx_mapping=idx_mapping,
            idx_mapping_np=np.array([slot], dtype=np.int32),
            cu_num_logits_np=np.array([0, 1], dtype=np.int32),
            cu_num_logits=torch.tensor([0, 1], dtype=torch.int32, device=DEV),
            expanded_local_pos=torch.zeros(1, dtype=torch.int32, device=DEV),
            positions=torch.tensor([pos], dtype=torch.int64, device=DEV),
            logits_indices=torch.tensor([0], dtype=torch.int64, device=DEV),
            input_ids=torch.tensor([last], dtype=torch.int32, device=DEV),
            seq_lens_cpu_upper_bound=torch.tensor([pos + 1], dtype=torch.int32),
            seq_lens=torch.tensor([pos + 1], dtype=torch.int32, device=DEV),
            num_reqs=1,
        )
        generator_before = [cuda_gen.initial_seed(), cuda_gen.get_offset()]
        seen.clear()
        out = sampler(logits, batch)
        torch.cuda.synchronize()
        generator_after = [cuda_gen.initial_seed(), cuda_gen.get_offset()]
        sampled = out.sampled_token_ids.view(-1)
        key = f"{label}.{step}"
        tensors[f"{key}.logits"] = logits
        tensors[f"{key}.processed"] = seen["processed"]
        tensors[f"{key}.drawn_from"] = seen["drawn_from"]
        tensors[f"{key}.sampled"] = sampled
        if out.logprobs_tensors is not None:
            lp = out.logprobs_tensors
            tensors[f"{key}.lp_token_ids"] = lp.logprob_token_ids
            tensors[f"{key}.lp"] = lp.logprobs
            tensors[f"{key}.lp_ranks"] = lp.selected_token_ranks
        steps.append(
            dict(
                pos=pos,
                input_id=last,
                generator_before=generator_before,
                generator_after=generator_after,
            )
        )
        # The model runner's commit of the token.
        post_update(
            idx_mapping,
            req_states.num_computed_tokens.gpu,
            req_states.last_sampled_tokens,
            sampler.penalties_state.output_bin_counts,
            sampled.view(1, 1),
            torch.ones(1, dtype=torch.int32, device=DEV),
            torch.zeros(1, dtype=torch.int32, device=DEV),
            torch.tensor([0, 1], dtype=torch.int32, device=DEV),
            req_states.all_token_ids.gpu,
            req_states.total_len.gpu,
        )
        last = int(sampled.item())
    return dict(
        label=label,
        params=kwargs,
        max_tokens=max_tokens,
        use_flashinfer=use_flashinfer,
        slot=slot,
        seed=seed,
        prompt=prompt,
        steps=steps,
        bad_words_token_ids=params.bad_words_token_ids,
    )


def prompt_logprobs(tensors):
    gen = torch.Generator().manual_seed(77)
    num_tokens = 1100
    hidden = (torch.rand(num_tokens, 1, generator=gen) * 1.5 + 0.5).to(torch.float16).to(DEV)
    base = (torch.randn(VOCAB, generator=gen) * 3).to(torch.float16).to(DEV)
    targets = torch.randint(0, VOCAB, (num_tokens,), generator=gen).to(DEV)
    token_ids, scores, ranks = compute_prompt_logprobs_with_chunking(
        targets, hidden, lambda h: h * base, 20
    )
    tensors["prompt.hidden"] = hidden
    tensors["prompt.base"] = base
    tensors["prompt.targets"] = targets
    tensors["prompt.token_ids"] = token_ids
    tensors["prompt.logprobs"] = scores
    tensors["prompt.ranks"] = ranks

    # The next prompt token of each scheduled position.
    req_states = RequestState(MAX_NUM_REQS, MAX_MODEL_LEN, 4096, 0, VOCAB, DEV)
    prompt = torch.randint(1000, 200000, (40,), generator=gen).tolist()
    req_states.add_request("p", len(prompt), prompt, 8, 1)
    req_states.apply_staged_writes()
    slot = req_states.req_id_to_index["p"]
    query_start_loc = torch.tensor([0, 31], dtype=torch.int32, device=DEV)
    next_ids = get_prompt_logprobs_token_ids(
        31,
        query_start_loc,
        torch.tensor([slot], dtype=torch.int64, device=DEV),
        req_states.num_computed_tokens.gpu,
        req_states.all_token_ids.gpu,
    )
    tensors["prompt.next_ids"] = next_ids
    return dict(prompt=prompt, slot=slot, num_computed_tokens=8, num_tokens=31)


def main():
    tensors = {}
    cases = [run_case(i, *case, tensors) for i, case in enumerate(CASES)]
    prompt = prompt_logprobs(tensors)
    save_file({k: v.contiguous().cpu() for k, v in tensors.items()}, f"{OUT}/golden.safetensors")
    with open(f"{OUT}/cases.json", "w") as f:
        json.dump(
            dict(
                vocab_size=VOCAB,
                max_num_reqs=MAX_NUM_REQS,
                max_model_len=MAX_MODEL_LEN,
                eos=EOS,
                generation_config=GENERATION_CONFIG,
                bad_word_tokens=BAD_WORD_TOKENS,
                thinking=[THINK_START, THINK_END],
                cases=cases,
                prompt_logprobs=prompt,
            ),
            f,
            indent=1,
        )
    print(f"{len(cases)} cases, {len(tensors)} tensors")


if __name__ == "__main__":
    main()
