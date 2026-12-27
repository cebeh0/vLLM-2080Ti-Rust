<!--
SPDX-License-Identifier: Apache-2.0
Rust-Port von vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
basierend auf Upstream-vLLM (github.com/vllm-project/vllm, Apache-2.0).
-->

# Phasenplan (freigegeben am 2026-12-19)

Stand: 2026-12-19. Grundlage: [INVENTORY.md](INVENTORY.md), [ARCHITECTURE.md](ARCHITECTURE.md),
[BASELINE.md](BASELINE.md). Der Plan folgt den Phasen des Auftrags. Wo die Messung eine Phase so
nicht zulässt, ist die Abweichung begründet und als Freigabefrage markiert.

## Abweichungen vom Auftrag, die der Befund erzwingt

| # | Auftrag | Befund | Vorschlag |
|---|---|---|---|
| A1 | Phase 2: Single-GPU, Greedy | Qwen4-35B-A3B NVFP4 belegt bei TP2 12,85 GiB je GPU (Ziel plus Draft), zusammen rund 25,7 GiB. Das passt nicht auf eine 22-GB-Karte. Eine kleinere Qwen4-Variante gibt es in den Profilen nicht; andere Modellfamilien sind außerhalb des Umfangs | **Phase 2 läuft direkt mit TP2 auf beiden Karten.** TP4/DCP2 bleibt Phase 4 |
| A2 | Parität zur Referenz in Phase 2, Spec-Decode erst in Phase 6 | Die validierte Route nutzt DFlash2 (n=7). Mit Spec-Decode prüft das Zielmodell 8 Token pro Forward. Andere GEMM-Formen bedeuten andere cuBLAS-Algorithmen, also können sich Logits und damit Token unterscheiden | **Paritätsreferenz für Phase 2–5:** dieselbe Route im selben Image, ohne Spec-Decode, im Modus `safe` (eager). Ab Phase 6 ist die Referenz die validierte Route mit DFlash2 im jeweiligen Modus. Die abgeleitete Referenz ist keine validierte Route und wird nicht als solche geführt |
| A3 | Host-Zielwerte nach `nsys` | `nsys`/`ncu` fehlen im Image und auf dem Host. Gemessen wurde mit dem Torch-Profiler (CUPTI) und `/proc` | Zielwerte unten aus dieser Messung. Eine `nsys`-Nachmessung ist optional und braucht eine Installation auf `ki-rig` |
| A4 | Triton-Kernel je Kernel vorkompilieren oder nachbauen | Zwei Fork-Kernel haben Kontextlänge als `constexpr` (bis 4096 Varianten) | Vorkompilieren mit Aufzählung; Nachbau nur nach eigener Freigabe je Kernel |
| A5 | Keine Python-Laufzeitabhängigkeit | Der Vorab-Build der Triton- und Humming-Kernel braucht Python, Triton 3.8.0 und NVRTC 13.0 | Python nur als **Build**-Abhängigkeit (Container-Build), nicht zur Laufzeit |
| A6 | Phase 2: Token-IDs exakt über 50 Prompts | Die Paritätsreferenz ist gegen sich selbst nur bis 2 048 Token Kontext bitgleich. Darüber wählt `torch.ops._C.persistent_topk` die QSA-Blöcke auf SM75 nicht deterministisch. Mit fester Auswahl ist sie über alle 50 Prompts bitgleich ([BEFUND-PHASE2.md](BEFUND-PHASE2.md), Abschnitt 1) | **Gewählt am 2026-12-19 (Option A):** Bis 2 048 Token Kontext bleibt das Kriterium unverändert. Darüber prüft ein Wiedergabetest je Modul mit der aufgezeichneten Blockauswahl der Referenz, dazu ein Ende-zu-Ende-Vergleich gegen die gemessene Streuung Referenz gegen Referenz. Referenz und Port behalten `persistent_topk`. **INT4 (entschieden am 2026-12-23):** Die Streuung gilt bei jeder Länge, weil die Referenz sich dort auch unter 2 048 Token nicht wiederholt |

## Host-Zielwerte (Vorschlag)

Grundlage ist die Referenz `fast` auf `ki-rig` bei 260 W (Lauf `r1-baseline-fast`). Die Ziele gelten je Route und Modus. Für den Durchsatz ist der Maßstab seit dem 2026-12-23 die Referenz vom selben Tag, abwechselnd gemessen, mit höchstens 1 % Abstand im Median ([PLAN-PHASE6.md](PLAN-PHASE6.md) §9, Frage 5).

`ki-rig` bleibt bei 16 GB RAM (15 GiB nutzbar, Entscheidung vom 2026-12-19). Die Zahlen unten gelten deshalb für diese Hardware. Nachtrag vom 2026-12-27: Seit dem 2026-12-19 abends sind es 64 GB. Port und Referenz sind darauf neu gemessen, auch der kalte Start ohne Trace, und der Vergleich mit den Zielen steht in [BEFUND-PHASE6.md](BEFUND-PHASE6.md) §24.

| Größe | Referenz | Ziel |
|---|---|---|
| Decode tok/s (4K/128, 32K/512) | 416,5 / 408,8 | ≥ Referenz |
| Prefill tok/s (4K/128, 32K/512) | 6 545 / 5 769 | ≥ Referenz |
| TTFT Text (4K) | 0,626 s | ≤ Referenz |
| TTFT Bild (448 × 224) | 0,406 s (`r1`) / 0,532 s (`r6`), n = 1 je Lauf | ≤ 0,8 × Referenz, gemessen als Median über mehrere Wiederholungen beider Seiten |
| Server-CPU je erzeugtem Token (128/2048) | 7,04 ms (≈ 3 Kerne dauerhaft belegt) | ≤ 0,5 × Referenz |
| Startzeit bis `/health`, warmer Cache | 167 s | ≤ 0,8 × Referenz |
| Startzeit bis `/health`, kalter Cache | 387 s (nur mit Python-Trace gemessen, Lauf `r2`; ohne Trace neu messen) | gleich dem warmen Wert, weil kein JIT |
| KV-Kapazität bei `gpu_memory_utilization 0.95` | 1 130 528 Token | ≥ Referenz |
| VRAM-Peak je GPU | 21 380 MiB | ≤ Referenz |
| Host-RAM (RSS), Summe aller Serverprozesse | 5 934 MiB im Betrieb, 12 273 MiB Summe der Einzelspitzen (Lauf `r6`) | ≤ Referenz |

Obergrenze für Durchsatzgewinne bei gleichen Kerneln, gemessen:
- Decode ≈ 1,09×
- Prefill ≤ 1,1×

Ziele darüber sind nicht ohne andere Kernel erreichbar und deshalb nicht Teil des Plans.

## Phasen

Jede Phase endet grün:
- `cargo clippy -- -D warnings`, `cargo fmt --check`, `cargo test`
- kein `todo!`/`unimplemented!`/Stub
- Paritäts- bzw. Benchmark-Nachweis mit denselben Skripten wie die Referenz

Es gibt kleine Commits je Arbeitsschritt auf eigenem Branch.

### Phase 1 – Fundament: Workspace, Build, FFI

- Cargo-Workspace unter `rust/`, Crates wie in [ARCHITECTURE.md](ARCHITECTURE.md) Abschnitt 4.
- `vllm-sys`: `build.rs` ruft CMake. Gelinkt wird gegen libtorch 2.14.0+cu130 aus dem Referenz-Wheel.
- **Aus dem Image geladen**, nicht neu gebaut (Entscheidung vom 2026-12-19): vLLM `_C` und `_moe_C` (inkl. Custom-All-Reduce) sowie der Humming-Launcher.
  - Diese Bibliotheken brauchen kein Python. Ihr einziges Python-Symbol `PyModule_Create2` wird nie aufgerufen.
  - Die Kernel sind damit bitgleich zur Referenz.
- Ebenfalls aus dem Image geladen (Präzisierung vom 2026-12-19, nach Prüfung der Symboltabellen): die Fork-Bibliotheken `qwen4_sm75_qsa_wmma`, `qwen4_sm75_dcp_direct_fp32` und `_vllm_sm75_nvfp4_marlin`. Sie registrieren ihre Operatoren über `TORCH_LIBRARY` und haben kein einziges Python-Symbol.
- Aus Quelltext gebaut werden:
  - Fork-Erweiterungen GDN (`gdn_checkpoints.cu`) und QSA paged (`qsa_sm75_paged.cu`), ohne pybind-Block. Nur diese beiden Image-Fassungen sind pybind11-Module und brauchen Python.
  - FlashInfer-0.7.3-Module `norm`, `sampling`, `topk`, `pcie_ipc_comm` als AOT
  - Cubin-Lader über die Treiber-API
- NCCL kommt als `libnccl.so.2` aus dem Image.
- `kernels-aot`: Build-Rezept für alle Triton-Varianten der Route (Variantenraum je Kernel aufgezählt) und die Humming-Cubins, mit Manifest.
- Nachweise:
  - SHA-256 der geladenen Image-Bibliotheken gleich den Dateien im Image
  - Maschinencode-Vergleich der selbst gebauten Bibliotheken gegen die des Images. Das Image enthält kein `nvdisasm`, `cuobjdump -sass` geht daher nicht. Verglichen werden stattdessen die mit `cuobjdump -xelf` extrahierten Cubins byteweise.
  - Cubin-Hashes gegen die Triton- und Humming-Caches der Referenz
  - Ladetest aller Kernel aus einem Rust-Testbinary
- Ausgabe: Liste der Triton-Kernel, die nicht vollständig vorkompilierbar sind, mit Größen- und Zeitmessung → **Freigabe** je Kernel.

### Phase 2 – Greedy mit TP2, eager (Abweichung A1, A2, A6)

Abgeschlossen am 2026-12-20. Ergebnis, Abweichung beim Wiedergabetest und Übertrag in spätere Phasen: [BEFUND-PHASE2.md](BEFUND-PHASE2.md), Abschnitt 8.

- Lader (safetensors NVFP4/FP8 mit derselben Umformung wie die Referenz), Qwen4-Forward in Rust: GDN, QSA, HC, MoE/Humming, PLE/Engram mit `disk_offload`, Draft vorerst ohne.
- TP2 über Custom-All-Reduce, FlashInfer-PCIe-IPC und NCCL wie in der Referenz.
- Parität über 50 Prompts gegen die abgeleitete Referenz (`safe`, ohne Spec-Decode, ohne Prefix-Caching):
  - Bis 2 048 Token Kontext: Token-IDs exakt unter Greedy, Logits innerhalb der FP16-Toleranz
  - Darüber (A6): Wiedergabetest je Modul mit der aufgezeichneten Blockauswahl, exakt gegen die Modulausgaben der Referenz; Ende-zu-Ende nicht weiter abweichend als Referenz gegen Referenz
- Vorher: Referenz gegen Referenz prüfen (Determinismus). Weicht die Referenz von sich selbst ab, halte ich an und dokumentiere das. Geprüft am 2026-12-19, Ergebnis und Entscheidung in [BEFUND-PHASE2.md](BEFUND-PHASE2.md), Abschnitt 1.

### Phase 3 – Sampling, KV-Varianten, Quant-Routen

Abgeschlossen am 2026-12-21. Ergebnis, offene Bestätigungen und Übertrag in spätere Phasen: [BEFUND-PHASE3.md](BEFUND-PHASE3.md), Abschnitt 8.

- Sampling-Parameter und Stoppkriterien wie in der Referenz, inklusive Gumbel-/Top-k/Top-p-Kernelpfad.
- FP8-KV (diese Route). Gebaut, aber nur bei vorhandener Hardware validiert:
  - NVFP4-KV (2 × T10)
  - INT4 W4A16 (2 × T10)
  - FP8-Gewichte (4 × T10)
- Routen ohne Zielhardware behalten den Status „nicht validiert“.

### Phase 4 – TP4 / DCP2

Abgeschlossen am 2026-12-21 mit dem Status „gebaut, nicht validiert“. Ergebnis, offene Punkte und Übertrag in spätere Phasen: [BEFUND-PHASE4.md](BEFUND-PHASE4.md), Abschnitt 10.

Plan freigegeben am 2026-12-21: [PLAN-PHASE4.md](PLAN-PHASE4.md). Ohne vier GPUs werden die Bausteine 1 bis 8 und 10 gebaut; Baustein 9 (Parität auf 4 × T10) folgt mit der Hardware. Befund: [BEFUND-PHASE4.md](BEFUND-PHASE4.md). Stand je Profil, über alle Phasen: [STATUS.md](STATUS.md).

- Nur mit Zugang zu 4 × T10. Ohne diese Hardware wird die Phase gebaut und als „nicht validiert“ geführt.

### Phase 5 – Scheduler und HTTP-Server

Abgeschlossen am 2026-12-23; der Vorbehalt für INT4 ist seit dem 2026-12-23 aufgehoben ([PLAN-PHASE6.md](PLAN-PHASE6.md) §9, Frage 6). Ergebnis und offene Punkte: [BEFUND-PHASE5.md](BEFUND-PHASE5.md), Abschnitt 24; Kriterien und Übertrag in spätere Phasen: Abschnitt 22.

Plan freigegeben am 2026-12-21, mit allen Vorschlägen: [PLAN-PHASE5.md](PLAN-PHASE5.md). Teil A (Engine), Teil B (Text-Frontend), Teil C (Bilder und Vision-Turm). Befund: [BEFUND-PHASE5.md](BEFUND-PHASE5.md).

- Continuous Batching, KV-Block-Manager mit Prefix-Caching und GDN-Zustandscache (`align`), `max_num_seqs`/`max_num_batched_tokens` aus den Profilen.
- OpenAI-Server (tokio/axum) auf Basis `vllm-frontend-rs`, Qwen4-Parser, Bildvorverarbeitung pixelgleich zu PIL.
- Benchmarks mit `tools/profile_request.py` (Methode des Launchers).

### Phase 6 – Spec-Decode, CUDA-Graphen, Startmodi

Plan freigegeben am 2026-12-23, mit allen Vorschlägen: [PLAN-PHASE6.md](PLAN-PHASE6.md). Teil A (DFlash2 in `safe`), Teil B (`fast`), Teil C (`normal`, `aggressive`), Teil D (Abschluss für zwei Karten), Teil E (TP4 mit DCP2, nur auf eigenen Wunsch). Befund: [BEFUND-PHASE6.md](BEFUND-PHASE6.md), Teil A (Baustein 1 bis 9) und die Bausteine 10 bis 14 und 16 sind erledigt.

- DFlash2 (n=7), Graphen über `at::cuda::CUDAGraph`:
  - `fast`: FULL_DECODE_ONLY
  - `normal`: PIECEWISE
  - `aggressive`: FULL_AND_PIECEWISE (Upstream-Default)
  - `safe`: eager
- Parität und Durchsatz gegen die validierte Route je Modus.
- Host-Zielwerte nachweisen.

### Phase 7 – Launcher, Profile, Doku

- Launcher mit `MODEL_DIR`, `PROFILE`, `MODE`, `GPU_DEVICES`, `TP_SIZE`, `NON_INTERACTIVE`. Liest `profiles/` unverändert.
- Doku Englisch und vereinfachtes Chinesisch, wie im Repo üblich. Benchmark-Zahlen mit Modell, KV, MTP, Kontext und Methode.

## Freigabefragen

1. Tensor-Schicht (a): libtorch 2.14.0+cu130 über eine eigene C-ABI-Schicht, kein tch-rs, kein cudarc.
2. Abweichungen A1–A5, insbesondere die abgeleitete Paritätsreferenz ohne Spec-Decode für Phase 2–5.
3. Host-Zielwerte wie vorgeschlagen.
4. Vorgehen für Laufzeit-Kernel: Vorab-Build mit dem Referenz-Compiler; Nachbau nur nach Einzelfreigabe.
5. Frontend: `vllm-frontend-rs` aus Upstream wiederverwenden, Qwen4-Parser portieren.
