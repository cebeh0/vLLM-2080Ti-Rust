<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

# Findings on Qwen4 against release v0.3.8 of the original

Six of the eight Qwen4 profiles that run on two cards were compared with v0.3.5-post8 only. On 2026-12-31 they were compared with v0.3.8 as well: `fp8kv1x`, `fp8kv2x`, `fp8kv3x`, `fp8kv4x`, and the T10 profiles `int4align` and `nvfp4kv`, both on 2080 Ti. The other two came with v0.3.8 and have it as reference already ([FINDINGS-NVFP4KV](FINDINGS-NVFP4KV.md)).

**Result:** v0.3.8 gives the same answers as v0.3.5-post8 on these profiles, and the port gives the same answers as v0.3.8. One request at a time, both releases are equally fast, and the port writes 1.12 to 1.26 times as fast. What did change is the order of work when several requests run at a time: v0.3.8 reads a long prompt in small pieces beside other answers. The port can do that too, but does not by default (section 5).

## 1. What the release changes for Qwen4

Compared were the two images file by file, and what the two launchers pass to the server for the six profiles in every mode.

- **The kernels** are the same. Their sources are identical, and so is the code of the five compiled libraries, which were only built again.
- **The draft model** replaces scores that are not finite before it picks its tokens. With finite scores nothing changes.
- **The pace of long prompts.** The launcher sets `--long-prefill-token-threshold 128 --prefill-schedule-interval 4` for every profile: while another request is being answered, a prompt gets 128 tokens in a step, and only in every fourth step. v0.3.5-post8 gave 2 560 tokens in every step if the profile has several requests and drafts. The original's changelog names the reason: fewer interruptions of answers that are being written ([weicj/vLLM-2080Ti-Definitive#323](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/323)). With one request at a time neither value acts.
- **Prefix caching on `nvfp4kv`**, the T10 profile, is on instead of off. The port still has it off there (section 7).
- **Browser requests** from other origins are no longer allowed by default (`[]` instead of `["*"]`).
- **New and off by default:** activation steering, `VLLM_SWA_NEXT_TURN_RETENTION`, `VLLM_DFLASH_PREP_SEQ_LENS`. The port does not have them.

## 2. How it was compared

As for the acceptance of the six profiles ([FINDINGS-PHASE6](FINDINGS-PHASE6.md)): in `fast` with DFlash2, the port with the original's kernels (`--new-kernels none`), a fixed number of KV blocks on both sides. `RUSTPORT_REF_RELEASE=0.3.8` picks the release for every script under `rust/parity/`, and the port then runs at that release's pace.

One thing had to be fixed first. The longer prompts of the parity set quote source files of vLLM, taken from the image that also runs the client. So two releases got different prompts. `RUSTPORT_CLIENT_IMAGE` now names the image the prompts come from.

The criterion is that of [FINDINGS-PHASE5](FINDINGS-PHASE5.md): up to 2 048 tokens of context everything is bitwise equal, above that, and with INT4 at every length, the port lies within the spread of several runs of the original.

## 3. The same requests over HTTP

| Set | `fp8kv1x`, `2x`, `3x`, `4x` | `nvfp4kv` | `int4align` |
|---|---|---|---|
| Prompts up to 2 048 tokens | 32/32 bitwise equal, each | 32/32 bitwise equal | within the spread |
| Longer prompts, and these again | within the spread | within the spread | within the spread |
| 25 prompts with sampling and seed | 25/25 bitwise equal, each | 25/25 bitwise equal | within the spread |
| Chats with images up to 2 048 tokens | 37/37 bitwise equal, each | 40/40 bitwise equal | within the spread |
| Single requests: stop criteria, tools, reasoning, streams, errors | 61 and 27 with images, all equal | 61 and 27, all equal | equal but for two streams, see below |

- **INT4:** in two streams the port and this run of the original differ in whether the last event still carries text. Both forms occur in runs of the original itself; this is known from [FINDINGS-PHASE6](FINDINGS-PHASE6.md).
- **The two releases against each other:** on `fp8kv1x`, `fp8kv4x` and `nvfp4kv` the runs of v0.3.8 were also compared with the older ones of v0.3.5-post8. They are bitwise equal up to 2 048 tokens and within the spread above that. Only where several requests run at a time do they differ, which is the new pace.

## 4. Several requests at a time

The requests of a set arrive while others run, once through the original and then, over the same arrivals, through the port's engine. For prompts over 2 048 tokens the port takes the block selection that the original recorded, because the original's own order of equal scores changes from run to run ([PHASE-PLAN](PHASE-PLAN.md), deviation A6):

| Route | Requests | Longest prompt | Steps | Drafts | Answers |
|---|---|---:|---|---|---|
| `fp8kv2x`, two at once | 44 | 1 912 | 1 850, all equal | 7 103 of 23 457 accepted, equal in every step | 44/44 bitwise equal |
| | 84, 11 with a cached prefix | 256 036 | 5 564, all equal | 9 603 of 31 787 accepted, equal in every step | 82/82 bitwise equal |
| `fp8kv3x`, three at once | 44 | 1 912 | 1 234, all equal | 7 107 of 22 904 accepted, equal in every step | 44/44 bitwise equal |
| | 84, 9 with a cached prefix | 256 036 | 3 809, all equal | 9 628 of 31 010 accepted, equal in every step | 82/82 bitwise equal |
| `fp8kv4x`, four at once | 44 | 1 912 | 988, all equal | 6 925 of 23 254 accepted, equal in every step | 44/44 bitwise equal |
| | 84, 7 with a cached prefix | 256 036 | 2 921, all equal | 9 534 of 31 269 accepted, equal in every step | 82/82 bitwise equal |

The two missing requests of the larger set have a temperature and no seed; there both sides draw different numbers by design.

**Chats with images in groups,** over HTTP, two, three or four at a time, one run of the port against three of v0.3.8: on each of the three routes 32 of 32 are bitwise equal up to 2 048 tokens, and the five longer ones lie within the spread.

**No kernel is missing at the new pace.** The first recipe of `nvfp4kv2x` lacked variants that only this pace needs ([FINDINGS-NVFP4KV](FINDINGS-NVFP4KV.md) §5). So `rust/parity/random_requests.py` ran again for a minute each, now at the pace of v0.3.8, one request more at a time than the profile takes:

| Route | Answered, the original's kernels | Answered, the port's kernels | failed |
|---|---:|---:|---:|
| `fp8kv2x` | 91 | 111 | 0 |
| `fp8kv3x` | 114 | 124 | 0 |
| `fp8kv4x` | 132 | 135 | 0 |

Another 142 requests were dropped on purpose in the middle of the answer. The counts say nothing about speed.

**The prefix cache at the new pace.** After a long prompt that was read beside another answer, the usage of v0.3.8 and of the port at its pace names no cached tokens (`created_cache_tokens` is 0). They are in the cache all the same. Tried on `fp8kv3x` with a chat of 14 700 tokens, whose first turn is read while another answer runs:

| | First turn alone, s | First turn beside the answer, s | Found by the second turn |
|---|---:|---:|---|
| v0.3.8 | 3.0 | 17.8 | 13 824 of 14 712 tokens |
| Port, pace of v0.3.8 | 3.0 | 12.3 | 13 824 of 14 712 tokens |
| Port, own pace | 2.9 | 2.9 | 13 824 of 14 712 tokens |

The times are of one try each and stand here because they show what the pace means for a long chat. The benchmark is in section 5.

## 5. The pace of long prompts

Measured at 260 W with the port as it is shipped, once at its own pace, which is that of v0.3.5-post8, and once at that of v0.3.8. Prompts of 4 096 tokens with 128 tokens of answer, two or three at a time; medians of four rounds:

| | | Output of all, tokens/s | First token, ms | Speed of one answer, tokens/s |
|---|---|---:|---:|---:|
| 3 × 300K, three at a time | v0.3.5-post8 | 153.6 | 1 419 | 117 |
| | v0.3.8 | 103.8 | 3 085 | 234 |
| | port, own pace | **158.6** | **1 419** | 126 |
| | port, pace of v0.3.8 | 129.1 | 2 580 | **309** |
| 2 × 524K, two at a time | v0.3.8 | 93.3 | 2 282 | 235 |
| | port, own pace | **158.1** | **1 161** | 314 |
| | port, pace of v0.3.8 | 124.9 | 1 761 | **446** |

- **The new pace** makes an answer that is being written steadier and 1.4 to 2.5 times as fast while others wait for their prompts. In return a new prompt waits 1.5 to 1.8 times as long for its first token, and all requests together get about a fifth less output.
- **Short chats** of a few dozen tokens do not notice: 397.6 and 398.6 tokens/s with three at a time, 325.2 and 325.8 with two.
- **The port keeps its own pace**, because it gives more output in all and an earlier first token (the user's decision of 2026-12-31). Whoever wants the other one sets `LONG_PREFILL_TOKEN_THRESHOLD=128 PREFILL_SCHEDULE_INTERVAL=4` ([LAUNCHER.md](LAUNCHER.md)). The two profiles with NVFP4 KV cache for 2 × 22 GB follow v0.3.8 in this, too.

## 6. Speed at 260 W

Measured in the night to 2026-12-31 with `run_bench.sh`: four rounds in changing order, `fast`, DFlash2 with 7 draft tokens, the table of n-grams in RAM on every side, the port through launcher and image `rustport:0.1.0` with its own kernels. Medians, no failed request.

Tokens per second of the launcher's benchmark:

| | | v0.3.5-post8 | v0.3.8 | Port | Port against v0.3.8 |
|---|---|---:|---:|---:|---:|
| 1 × 1M | prefill 4K | 6,202 | 6,237 | 6,228 | 0.999 |
| | decode 4K | 422.2 | 421.8 | 527.8 | **1.251** |
| | prefill 32K | 5,629 | 5,631 | 5,678 | 1.008 |
| | decode 32K | 411.1 | 410.4 | 514.1 | **1.253** |
| 2 × 524K ¹ | prefill 4K | – | 6,180 | 6,208 | 1.005 |
| | decode 4K | – | 426.2 | 532.8 | **1.250** |
| | prefill 32K | – | 5,627 | 5,638 | 1.002 |
| | decode 32K | – | 420.8 | 524.1 | **1.245** |
| 3 × 300K | prefill 4K | 6,168 | 6,185 | 6,235 | 1.008 |
| | decode 4K | 427.3 | 426.9 | 536.1 | **1.256** |
| | prefill 32K | 5,620 | 5,627 | 5,654 | 1.005 |
| | decode 32K | 422.2 | 424.3 | 526.3 | **1.240** |
| INT4, 1 × 420K | prefill 4K | – | 6,083 | 6,146 | 1.010 |
| | decode 4K | – | 473.0 | 558.5 | **1.181** |
| | prefill 32K | – | 5,534 | 5,570 | 1.006 |
| | decode 32K | – | 467.7 | 550.6 | **1.177** |
| NVFP4 KV cache, 1 × 208K | prefill 4K | – | 6,311 | 6,289 | 0.996 |
| | decode 4K | – | 409.8 | 462.1 | **1.128** |
| | prefill 32K | – | 5,998 | 6,056 | 1.010 |
| | decode 32K | – | 400.9 | 449.7 | **1.122** |

¹ As shipped the original does not start this profile with drafts on the test machine: its KV cache holds 1 033 098 of the 1 048 576 tokens it wants. For the benchmark its check was taken out. The port starts as shipped. 4 × 262K starts on neither side and was left out.

- **v0.3.8 is as fast as v0.3.5-post8** with one request at a time: 0.998 to 1.006 in all eight values. Numbers against the older release stay valid.
- **Three short chats at a time** on 3 × 300K: 326.0 tokens/s of all together with v0.3.5-post8, 324.0 with v0.3.8, 397.6 with the port (1.23 times). Two on 2 × 524K: 264.2 and 325.2 (1.23 times).

The other targets, port against v0.3.8:

| | Target | 1 × 1M | 2 × 524K | 3 × 300K | INT4 | NVFP4 KV, 1 × 208K |
|---|---:|---:|---:|---:|---:|---:|
| First token, 4 096 tokens | ≤ 1.0 | 0.993 | 0.992 | 0.994 | 0.993 | 0.991 |
| First token after an image | ≤ 0.8 | 0.682 | 0.689 | 0.690 | 0.661 | 0.610 |
| CPU time per token | ≤ 0.5 | 0.052 | 0.052 | 0.052 | 0.061 | 0.056 |
| Start | ≤ 0.8 | 0.312 | 0.308 | 0.311 | 0.400 | 0.411 |
| KV cache | ≥ 1.0 | 1.022 | 1.022 | 1.023 | 1.003 | 1.000 |
| Memory of a card at its peak | ≤ 1.0 | 0.976 | 0.984 | 0.982 | 0.976 | 0.948 |
| RAM of all processes | ≤ 1.0 | 1.194 | 1.414 | 1.076 | 0.958 | 1.253 |

**The last line does not measure what it should.** It compares the RSS, what the processes have in RAM at the end. The port has 21.3 to 22.7 GiB in all runs. The original has 12 to 28 GiB, depending on the run. In three of the four checks below a part of it lay in the swap area, and what lies there the RSS does not count. Why the system moves it there was not traced.

So it was checked in another way on two profiles, twice each and in turns: how much RAM and swap the system could give away before the start, and how much it no longer can after some requests.

| | v0.3.8 | of that in swap | Port | in swap | Port against v0.3.8 |
|---|---:|---:|---:|---:|---:|
| 1 × 1M | 27.4 / 26.6 GiB | 2.4 / 0 GiB | 22.4 / 22.5 GiB | 0 / 0 GiB | 0.83 |
| NVFP4 KV, 1 × 208K | 27.8 / 27.4 GiB | 4.1 / 3.2 GiB | 22.4 / 22.4 GiB | 0 / 0 GiB | 0.81 |

**The port takes about 5 GiB less, and the target is met on these two.** 19 GiB of it are the table on both sides; the rest is 3.3 to 3.4 GiB in the port and 7.4 to 8.6 GiB in the original. The other profiles were not checked like this. `run_bench.sh` records this value from now on, and `bench_report.py` shows it as "RAM" beside the RSS.

## 7. What stays different

Nothing of this comparison is open. Two defaults of v0.3.8 the port does not take over, both decided by the user on 2026-12-31:

- **The pace of long prompts** on the profiles with FP8 KV cache: the port keeps its own (section 5).
- **Prefix caching on `nvfp4kv`**, the T10 profile. v0.3.8 turns it on, the port keeps it off, so a second turn reads the whole chat again there. The comparison above ran without the cache on both sides. The T10 profiles are no longer a focus: the two that run stay as they are.
