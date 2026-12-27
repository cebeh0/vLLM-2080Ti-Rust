<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

# Findings on the status page

The page `/dashboard` of the server, a building block of its own after Phase 7. The plan is in [PHASE-PLAN.md](PHASE-PLAN.md), the use in [LAUNCHER.md](LAUNCHER.md#the-status-page). As of 2026-12-27: built and tried on 2 × 2080 Ti on the route `fp8kv1x` in `fast`. **What an open page costs in speed is not measured yet** (section 4).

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

- **Tests:** the sensors of both cards, page and data with and without key, the switch in server and launcher, and the counters over whole requests including the prefix cache. The tests of `vllm-core`, `vllm-runner`, `vllm-server` and `vllm-launcher` are green, those of `vllm-runner` on the cards.
- **In the runtime image, started with the launcher:** six chats of 3 000 tokens. Generated tokens, prompt tokens and cached tokens on the page equal the sums of the `usage` fields plus the launcher's test chat. Temperature, fan, power, clock, load and memory equal those of `nvidia-smi` read at the same moment.
- **In the browser:** light and dark, wide and 390 pixels wide, tooltip with mouse and keyboard, table, wrong and right key, a server that goes away.
- **Not checked:** a display of throttling on the real cards, since none occurred. It was seen with made-up data only.

## 4. Cost in speed

Open. `rust/parity/dashboard_cost.py` sends the same request with a page open, without, and without once more as a control, in changing order. Criterion, fixed before the run: in the median of nine rounds, prefill and decode with 4K and 32K tokens of prompt are at most 1 % slower with the page open. It needs both cards at 260 W for about ten minutes.
