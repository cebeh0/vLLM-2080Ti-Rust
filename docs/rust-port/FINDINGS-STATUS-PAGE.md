<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

# Findings on the status page

The page `/dashboard` of the server, a building block of its own after Phase 7. The plan is in [PHASE-PLAN.md](PHASE-PLAN.md), the use in [LAUNCHER.md](LAUNCHER.md#the-status-page). As of 2026-12-28: built and tried on 2 × 2080 Ti on the route `fp8kv1x` in `fast`. **An open page costs no measurable speed** (section 4).

## 1. What was built

- **Sensors** (`vllm-sys`, `nvml.rs`): through the driver's NVML library, which the server loads anyway to check the direct access between the cards. A value that a card or driver does not have is missing on the page and is not an error.
- **Counters** (`vllm-core`, `vllm-runner`): the prompt tokens that finished steps have computed, and the time spent in steps, on its own for the steps that brought a prompt forward. The reference has neither; `/metrics` stays as it was.
- **Page and data** (`vllm-server`, `dashboard.html` and `dashboard.rs`): `/dashboard` is one file compiled into the server, `/dashboard/data` the numbers as JSON. The history is kept in the browser only.
- **Switches:** `--disable-dashboard` of the server, `DASHBOARD=0` of the launcher. Both addresses then answer 404.

## 2. Decisions

- **Speed is tokens over the time spent in steps,** not over the clock. Else a pause between two requests would look like a slow server. After the last token of a request one planned step still runs out; it counts as work.
- **Memory is what `nvidia-smi` shows.** NVML's older call adds what the driver keeps for itself, 532 MiB per card here. The page uses `nvmlDeviceGetMemoryInfo_v2`.
- **Reading the sensors takes about 30 ms for both cards,** most of it for the reasons for throttling (15 ms per card at rest). So it happens on a thread of its own, only when a page asks, and pages that ask within half a second share a reading.
- **No hot-spot temperature:** NVML does not give it for the 2080 Ti.
- **The page is public, its data is not.** With an API key only `/dashboard/data` needs it, because a browser cannot send the key when it opens an address. The page asks for the key and keeps it for the tab. A content security policy forbids it everything but its own data.

## 3. Checks

- **Tests:** the sensors of both cards, page and data with and without key, the switch in server and launcher, and the counters over whole requests including the prefix cache. All 507 tests of the workspace are green, those that need the cards on the cards; format and clippy likewise.
- **In the runtime image, started with the launcher:** six chats of 3 000 tokens. Generated tokens, prompt tokens and cached tokens on the page equal the sums of the `usage` fields plus the launcher's test chat. Temperature, fan, power, clock, load and memory equal those of `nvidia-smi` read at the same moment.
- **In the browser:** light and dark, wide and 390 pixels wide, tooltip with mouse and keyboard, table, wrong and right key, a server that goes away.
- **Throttling:** with prompts of 32K tokens one after another both cards ran into their limit of 260 W. In 25 of 25 readings per card the data said `power limit`, and `nvidia-smi` gave the same reason. The other reasons did not occur on the cards; they were seen with made-up data only.
- **Not checked:** the page in the runtime image on other routes and modes.

## 4. Cost in speed

Measured on 2026-12-28 with `rust/parity/dashboard_cost.py`, through launcher and runtime image: NVFP4 checkpoint, profile `2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-1x1M-text-image` in `fast` with DFlash2, FP8 KV, both cards at 260 W, one request at a time. Prompts of 4 096 tokens with 768 generated ones and of 32 768 with 512, nothing from the prefix cache. Every round sends the same request with a page open, without, and without once more as a control, in changing order. Nine rounds.

**Criterion, fixed before the run:** in the median of the rounds at most 1 % slower with the page open. **Met in all four values:**

| Prompt | | Closed, tok/s | Open, tok/s | Open / closed | Range | Control / closed | Range |
|---|---|---:|---:|---:|---|---:|---|
| 4K | prefill | 6527.8 | 6557.9 | 0.9997 | 0.969–1.032 | 1.0025 | 0.968–1.031 |
| 4K | decode | 208.5 | 208.6 | 0.9999 | 0.972–1.877 | 0.9998 | 0.812–1.690 |
| 32K | prefill | 5577.5 | 5574.8 | 0.9999 | 0.998–1.003 | 1.0000 | 0.998–1.002 |
| 32K | decode | 161.2 | 160.2 | 1.0126 | 0.982–1.130 | 1.0000 | 0.978–1.109 |

- **The page is not faster either:** 1.0126 at 32K is spread. Single rounds of the decode differ by several percent without a page, too.
- **The large outliers come from other texts.** Above 2 048 tokens the port, like the reference, does not always give the same text twice, and the accepted drafts depend on the text. With the page the text differed from the first run in 2 of 9 rounds at 4K and 1 of 9 at 32K, without it in 3 and 1.
- **How fine this is:** for the prefill at 32K about 0.1 %, for the decode about 1 %. A smaller cost of the decode would not show.
- The prompts are random tokens that repeat every 256. Their speed is no benchmark; compare it with nothing but this table.
- 127 answers of `/dashboard/data` took 29 ms in the median. The runs are in `~/rustport/bench/status-page-1` on ki-rig.
