<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

## The parts

<!-- include ../../../.github/README.md "How it is built" -->

## From a request to its answer

1. **The server** checks the request, writes the chat in the model's format and turns it into tokens. Images are decoded and cut into patches.
2. **The scheduler** gives the request a place in the KV cache. If the beginning of the text is still there from an earlier request, that part is not computed again.
3. **The cards read the prompt** in steps of a few thousand tokens. Each card holds one half of the model, and after every part of a layer they add up their halves over the bridge.
4. **The draft model guesses** the next seven tokens, and the large model checks all of them in one step. The right ones are kept, and with them comes one more token of its own. This is why the speed depends on the text: what is easy to guess goes faster.
5. **The server turns the tokens back into text,** separates thinking, tool calls and the answer, and sends them.

## Against memory that is short

Two cards have 44 GB, and a context of a million tokens has to fit beside the model. Three things make it possible: weights with 4 bits (NVFP4, for Muse Glimmer also INT4), a KV cache with 8 bits instead of 16, and nothing else on the cards. That is why the profiles name exact lengths, and why another program on a card can prevent the start.

## The way of a model into the port

<!-- include ../../../.github/README.md "Models" -->

## More

| | |
|---|---|
| [`ARCHITECTURE.md`](../ARCHITECTURE.md) | the design at the beginning, and why it is so |
| [`FINDINGS-KERNELS.md`](../FINDINGS-KERNELS.md) | the new kernels: where the time goes, what they do, how their quality was tested |
| [`FINDINGS-PHASE6.md`](../FINDINGS-PHASE6.md), [`FINDINGS-MUSE.md`](../FINDINGS-MUSE.md) | the modes, the draft models and the measurements of both models |
| [`PHASE-PLAN.md`](../PHASE-PLAN.md) | what was done in which order, and what comes next |
