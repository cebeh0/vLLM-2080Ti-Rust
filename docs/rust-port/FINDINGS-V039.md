<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

# Findings on release v0.3.9 of the original

v0.3.9 came out on 2026-12-31. It is merged here since 2027-01-01, without a conflict, and every file of the original is unchanged. This page says what the release changes for the port's two models, what the port has taken over, and what is still missing.

**State:** taken over is what can be built and checked with the images at hand. The port has **not** been compared with v0.3.9 itself yet, and nothing was measured against it. That needs the release's image (section 6). All comparisons and speeds on the other pages are against v0.3.8 or v0.3.5-post8, as each page says.

## 1. What the release changes for the port's models

| Change in v0.3.9 | Concerns | In the port |
|---|---|---|
| The block selection of the sparse attention is put into one fixed order | Qwen4, above 2 048 tokens | taken over, section 2 |
| New kernel for products with INT4 weights | Muse Glimmer, INT4 | taken over, section 3 |
| Scales for the FP8 KV cache from a file | Qwen4 with FP8 KV | taken over, section 4 |
| Rejection sampling works out probabilities more exactly (from [vllm-project/vllm#65176](https://github.com/vllm-project/vllm/pull/65176)) | both, with drafts and a temperature | missing: its Triton kernels have to be built anew. The mistake it fixes needs drafts drawn at random; on the port's profiles the draft model always proposes its best token, so only last bits change |
| The fixed order of Humming's partial sums is in the image of every model | both | the port's kernels for Muse have it already. Those for Qwen4 with INT4 weights do not; their only profile is for T10, which is no longer a focus |
| The attention kernel for short steps is built without `--use_fast_math` | Qwen4 with FP8 KV | missing: changes the last bits, so the switch comes together with the new reference |
| `MODE` is a name for a set of four new settings (`SAFETY_DIAGNOSTICS`, `GRAPH_POLICY`, `QWEN4_SM75_TUNING`, `QWEN4_HC_SP`) | launcher | `MODE` works as before; the settings are taken over as far as the port has modes for them, section 5 |

Of no effect on the port's profiles: FP16 KV cache for Qwen4, attention kernels for long prompts on four cards, INT8 kernels, the prefix cache on disk, and the faster sums over PCIe, for which the port has its own way.

The release has 127 profiles. Those the port runs are the same as in v0.3.8.

## 2. A repeatable block selection for Qwen4

Above 2 048 tokens Qwen4's sparse attention picks the blocks of the context a token looks at. PyTorch's `persistent_topk` picks them, and it fills the rows in the order in which its threads finish. So the same prompt could give another answer from one run to the next, in the original and in the port alike ([PHASE-PLAN](PHASE-PLAN.md), deviation A6).

v0.3.9 adds a second kernel behind it, `qsa_det_topk.cu`. It puts the chosen blocks in ascending order, and of blocks with the same score it takes those with the lowest numbers. The port builds it from the original's unchanged source and calls it at the same place, after `persistent_topk`.

`vllm-sys/tests/det_topk.rs` checks it:

- **Machine code:** the same as that of the extension built by the original's recipe.
- **Results:** in 15 cases the same as that extension's, among them equal scores, scores of minus infinity, and rows that see fewer blocks than are picked. They also agree with the definition, worked out on the CPU.
- **Repeatable:** 50 runs over the same scores give one result with the second kernel. Without it they do not.

**Whole answers repeat now.** The server was started twice, in `fast` with drafts, and answered the same 50 prompts of the parity set each time. Compared were the tokens, their probabilities, and how many drafts were accepted:

| Two starts compared | up to 2 048 tokens | above, up to 256 036 tokens |
|---|---:|---:|
| FP8 KV (`fp8kv1x`) without the second kernel (2026-12-29) | 32 of 32 equal | 0 of 18 equal |
| the same with it | 32 of 32 | 18 of 18 |
| the same with the original's kernels (`NEW_KERNELS=none`) | 32 of 32 | 18 of 18 |
| 17 of these prompts sent once more, from the prefix cache | | 17 of 17 |
| NVFP4 KV (`nvfp4kv1x`) | 33 of 33 | 17 of 17 |
| the same, chats with images | 40 of 40 | 12 of 12 |

**Up to 2 048 tokens nothing has changed.** The 32 short answers are bit for bit those from before the merge, with the original's kernels (run `p12t-fp8kv1x-port`) and with the port's (`v39-fp8kv1x-before`, from the runtime image built before). Above, the 18 answers differ from the earlier ones, as they did among those before.

This was not tried on the profiles for several requests at a time. There the answers also depend on which requests share a step.

So the comparison with the original no longer needs deviation A6 once its reference is v0.3.9. With v0.3.8 and older as reference it stays as it was, because there the original still picks another way each time. The tests that replay a recorded selection do not call the second kernel.

## 3. The INT4 kernel of Muse Glimmer

`w4a8.cu` is new in v0.3.9: for few rows it splits the work another way, and it checks more of what it is given. The port builds it unchanged. `vllm-sys/tests/muse_ops.rs` checks it:

- **Machine code:** all 17 kernels are the same as in the library built by the original's recipe.
- **Results:** for 1 to 65, 129 and 300 rows the same bits as the library of v0.3.8. So the comparisons of [FINDINGS-MUSE-INT4](FINDINGS-MUSE-INT4.md) still hold for the products.

**Adding the two cards' parts.** v0.3.8 adds them inside the norm that follows. v0.3.9 no longer does so by default and adds them in a kernel of their own first. Both ways give the same bits, which the same test checks. The port keeps the first way. The new kernel refuses it unless `VLLM_MUSE_W4A8_PEER_TRUST_INITIALIZED=1` is set, so the port sets the variable itself. It can, because it keeps what it sends until the copy is done. The original lacked that wait ([FINDINGS-MUSE-INT4](FINDINGS-MUSE-INT4.md) §9).

The speed was not measured again.

## 4. Scales for the FP8 KV cache

Qwen4's checkpoints hold no scales for an FP8 KV cache. Keys and values go into it as they are, and FP8 keeps few digits of small numbers. v0.3.9 warns of this and can read scales from a file, one pair per layer of sparse attention.

The port reads the same file through the same variables, `VLLM_SM75_KV_SCALE_FILE` and `VLLM_SM75_KV_SCALE_EXPECT_LAYERS`. The launcher hands them on, except in the mode `safe`, like the original's. A file that is damaged, lacks a layer, or is given for a route without an FP8 KV cache of Qwen4 is refused with a message. Without the variables nothing changes.

Checked are the reading of the file, and that after loading every layer of both cards holds its scales and every other tensor is as before (`vllm-model/tests/weights.rs`). **Not checked** is what scales do to the answers: there is no file for the checkpoint in use here. The scales belong to one checkpoint each. Files for three checkpoints are announced for `v0.3.9-post1` ([weicj/vLLM-2080Ti-Definitive#401](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/401)).

## 5. The launcher's new fields

v0.3.9 takes the modes apart into `SAFETY_DIAGNOSTICS`, `GRAPH_POLICY`, `QWEN4_SM75_TUNING` and `QWEN4_HC_SP`; `MODE` remains as a name for a value of each. Its launcher was asked for the server's command line with the profiles 1×1M of Qwen4 and 1×900K of Muse Glimmer (`--print-config`, which starts nothing):

| Given | Qwen4: graphs, `--enable-hc-sp` | Muse Glimmer: graphs |
|---|---|---|
| `MODE=fast`, or nothing | `FULL_DECODE_ONLY`, yes | `FULL_DECODE_ONLY` |
| `MODE=aggressive` | `FULL_DECODE_ONLY`, yes | error |
| `MODE=normal` | `PIECEWISE`, no | `FULL_DECODE_ONLY` |
| `MODE=safe` | none, no | none |
| `GRAPH_POLICY=full_decode_only` | `FULL_DECODE_ONLY`, yes | `FULL_DECODE_ONLY` |
| `GRAPH_POLICY=default` | `PIECEWISE`, yes | `FULL_DECODE_ONLY` |
| `GRAPH_POLICY=piecewise` | `PIECEWISE`, yes | `PIECEWISE` |
| `GRAPH_POLICY=eager` | none, yes | none |

The port translates the fields into its modes and refuses combinations for which it has none ([LAUNCHER](LAUNCHER.md#the-fields-of-v039)). `SAFETY_DIAGNOSTICS=1` needs an FP16 KV cache, which the port does not have, and is refused. `LIVE_METRICS`, a fifth new field, is the opposite of `DISABLE_LOG_STATS`. Two consequences for the comparison with v0.3.9:

- **`aggressive` has no reference there any more.** Its full and broken graphs together exist up to v0.3.8 only, and the port's `aggressive` stays compared with that.
- **`safe` is another thing there:** an FP16 KV cache and no drafts. The port's `safe` corresponds to `GRAPH_POLICY=eager QWEN4_SM75_TUNING=0 QWEN4_HC_SP=0`.

`runtime_policy` in `vllm-launcher/tests/reference.rs` checks the translation.

## 6. What is still missing

It needs the image of the release, as reference and to build Triton's kernels from. weicj has announced a `v0.3.9-post1` that contains #401, so the image is to be made from that.

1. Build the kernels of rejection sampling anew, and hand them their sums as two numbers per request instead of one.
2. Build the attention kernel for short steps without `--use_fast_math`.
3. Compare every profile with the release over HTTP, now above 2 048 tokens bit by bit as well.
4. Record the original's new launcher and compare it with the port's in all combinations of options, as was done for v0.3.8.
5. Measure the speed against the release at 260 W.
