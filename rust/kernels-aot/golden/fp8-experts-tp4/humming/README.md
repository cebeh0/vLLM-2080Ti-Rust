<!-- SPDX-License-Identifier: Apache-2.0
     Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
     based on upstream vLLM (github.com/vllm-project/vllm). -->

# Humming-Kernel des FP8-Golden-Laufs

Die Dateien `kernels/<hash>/kernel.cu` und `shims/*` hat humming-kernels 0.1.20
(Humming contributors, github.com/vllm-project/humming, Apache-2.0) im
Referenz-Image `vllm-2080ti:0.3.5-post8-vllm0.34.0` erzeugt. Sie stammen aus
dem Golden-Lauf `fp8-experts-tp4` (`kernels-aot/golden/fp8_moe.py`, Modus
`golden`), nicht aus einer Route: Für FP8-Gewichte gibt es keinen
Checkpoint auf dem Testrechner. Aufbau und Bedeutung der Dateien wie in den
Routen (`cmdline.json`, `patches.json`, `runtime.json`, `expected.jsonl`).

Der Lauf rechnet die gerouteten Experten eines TP4-Rangs der FP8-Route
(4 × T10): 256 Experten, H = 2048, I = 128 je Rang, Top-8, auf einer
RTX 2080 Ti. Die 25 Kernel:
- 20 GEMM-Kernel mit float8e4m3-Gewichten, FP16-Aktivierungen und
  FP16-Gruppenskalen über 128 Eingänge (W8A16), 10 davon mit Stream-K;
- 4 `process_input`-Kernel (SiLU und Multiplikation);
- `weight_repack_nk<8, 16, 1, 0, 0, 0, 0, 0, 0>`, das Umpacken der
  FP8-Gewichte.

`moe-tables.json` hat `kernels-aot/humming/moe_tables.py` aus den Op-Tapes
des Laufs gelesen: 13 Fälle von 1 bis 4 096 Token, 39 Aufrufe; w13 mit 10
Zeilen, w2 mit 12, process_input mit 4. Die Spalte `num_sms` ist 68, die
SM-Zahl der RTX 2080 Ti. Hummings Tuner liest SM-Zahl und L2-Größe des
Geräts, auf dem er läuft (`humming/tune/base.py`, `tune/process_input.py`).
Diese Tabellen gelten daher nur für den Golden-Test auf ki-rig, nicht für
die Route. Die Tabellen der T10 entstehen erst auf der Hardware (Phase 4,
Baustein 9).
