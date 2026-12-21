<!-- SPDX-License-Identifier: Apache-2.0
     Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
     based on upstream vLLM (github.com/vllm-project/vllm). -->

# Humming-Kernel des NVFP4-Golden-Laufs in TP4-Form

humming-kernels 0.1.20 (Humming contributors, github.com/vllm-project/humming,
Apache-2.0) hat die Dateien `kernels/<hash>/kernel.cu` und `shims/*` im
Referenz-Image `vllm-2080ti:0.3.5-post8-vllm0.34.0` erzeugt. Sie stammen aus
dem Golden-Lauf `nvfp4-moe-tp4` (`kernels-aot/golden/nvfp4_moe.py`, Modus
`golden`), nicht aus einer Route. Ein Server mit vier Rängen läuft auf dem
Testrechner nicht. Aufbau und Bedeutung der Dateien sind wie in den Routen
(`cmdline.json`, `patches.json`, `runtime.json`, `expected.jsonl`).

Für den Lauf baut die Referenz das Modell aus dem NVFP4-Checkpoint als
Rang 0 von TP4 mit DCP2 (gefälschte Gruppen wie in `tp_weights.py`). Dann
rechnet sie die gerouteten Experten der Schicht 0 mit 256 Experten,
H = 2048, I = 128 je Rang und Top-8, auf einer RTX 2080 Ti. Die 25 Kernel:
- 20 GEMM-Kernel mit float4e2m1-Gewichten und FP16-Aktivierungen, alle ohne
  Stream-K (das NVFP4-Orakel schaltet es ab);
- 4 `process_input`-Kernel (SiLU und Multiplikation);
- `weight_repack_nk<4, 16, 1, 0, 0, 0, 0, 0, 0>`, das Umpacken der
  NVFP4-Gewichte.

`kernels-aot/humming/moe_tables.py` hat `moe-tables.json` aus den Op-Tapes
des Laufs gelesen. Grundlage sind 13 Fälle von 1 bis 4 096 Token mit 39
Aufrufen. w13 hat 10 Zeilen, w2 hat 12, process_input hat 4. Gegenüber TP2
verschiebt sich die Kernelwahl der w13-GEMM bei kleinen Batches: Die
Grenzen liegen bei 16, 32, 64 und 1 840 statt bei 8, 16, 32 und 1 840.

Das Verfahren ist gegen die Route geprüft. Dasselbe Skript liefert als Rang 0
von TP2 genau die Tabellen und die 25 Kernel der Route
`2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-1x1M-text-image`, die aus 4 080
Aufrufen des Paritätslaufs stammen.

Die Spalte `num_sms` ist 68, die SM-Zahl der RTX 2080 Ti. Hummings Tuner
liest SM-Zahl und L2-Größe des Geräts, auf dem er läuft
(`humming/tune/base.py`, `tune/process_input.py`). Diese Tabellen gelten
daher nur für den Golden-Test und das simulierte TP4 auf ki-rig, nicht für
die Routen auf 4 × T10. Deren Tabellen entstehen erst auf der Hardware
(Phase 4, Baustein 9).
