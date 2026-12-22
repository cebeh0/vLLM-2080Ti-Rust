<!--
SPDX-License-Identifier: Apache-2.0
Rust-Port von vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
basierend auf Upstream-vLLM (github.com/vllm-project/vllm, Apache-2.0).
-->

# Architektur des Rust-Ports (Phase 0, Entwurf zur Freigabe)

Stand: 2026-12-19. Grundlage sind die getracten Läufe auf `ki-rig` (2× RTX 2080 Ti 22 GB, NVLink).
Die Referenz ist das Image `vllm-2080ti:0.3.5-post8-vllm0.34.0` auf der Route
`2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-1x1M-text-image.env`.
Alle Zahlen stammen aus [INVENTORY.md](INVENTORY.md) und [BASELINE.md](BASELINE.md).
Dieses Dokument enthält noch keinen Port-Code.

## 1. Was der Befund für die Architektur bedeutet

1. **Die GPU-Arbeit ist fremder Code.** Im Modus `fast`, dem Standardmodus des Launchers, verteilt sich die GPU-Zeit je Fenster so:
   - 28–49 % cuBLAS/cuBLASLt (FP16-GEMM, über `aten::mm`/`aten::linear` aufgerufen)
   - 15–18 % Humming (NVFP4-MoE, zur Laufzeit per NVRTC erzeugt)
   - 11–16 % handgeschriebene Triton-Kernel
   - 0,2–31 % Fork-CUDA-Erweiterungen (GDN 0,2–13,5 %, QSA-WMMA 0–17,2 %)
   - 4–7 % ATen-Elementarkernel
   - Rest: vLLM `_C`/`_moe_C`, Custom-All-Reduce, NCCL, FlashInfer

   Rust schreibt davon nichts neu. Rust muss alle diese Kernel mit identischen Eingaben, Formen und Ausrichtungen aufrufen.
2. **Der Host-Anteil ist klein.** Gemessen unter Profiler: Im Decode-Fenster ist die GPU zu 83,8 % belegt. 8,4 % der Wandzeit sind Lücken über 200 µs zwischen zwei Forward-Schritten, also Host-Arbeit. Weitere 7,8 % sind Mikrolücken unter 200 µs zwischen Kernels innerhalb eines CUDA-Graphen; sie sind eine GPU-Eigenschaft. Prefill ist zu 91–97 % belegt.

   Daraus folgen diese Obergrenzen für einen schnelleren Host bei gleichen Kernels:

   | Phase | Obergrenze | Begründung |
   |---|---|---|
   | Decode | ≈ 1,09× | Host-Lücken vollständig entfernt |
   | Prefill | ≤ 1,1× | GPU zu 91–97 % belegt |
   | Bild-Anfragen | deutlich darüber | GPU im Fenster nur zu 21 % belegt |

   Bei Bild-Anfragen dominiert die CPU-Vorverarbeitung im API-Server.
3. **Laufzeit-Codeerzeugung ist der eigentliche Python-Ballast.** Auf der Route laufen vier Klassen erzeugter Kernel:
   - 63 handgeschriebene Triton-Kernel mit `constexpr`-Spezialisierungen, 27 davon aus Fork-Dateien
   - 25 Humming-Cubins, bei jedem Start per NVRTC gebaut
   - vier FlashInfer-JIT-Module
   - Inductor: kein Kernel, weil torch.compile in keinem Modus aktiv ist (`CompilationMode.NONE`)

   Zwei QSA-Prefill-Kernel des Forks werden pro Kontextlänge neu kompiliert, auch während laufender Anfragen.
   Ein Python-freier Port braucht für alle Klassen einen Vorab-Build mit identischem Compiler, siehe Abschnitt 5.
4. **Die Bitgleichheit hängt an ATen und cuBLAS.** Greedy-Parität auf Token-Ebene über 50 Prompts duldet praktisch keine Abweichung in den Logits. Bei knappen Top-2 kippt sonst das argmax. Deshalb müssen gleich bleiben:
   - die cuBLAS-Algorithmuswahl (Aufrufart, Compute-Typ, Workspace, Math-Mode)
   - die ATen-Elementarkernel
   - die Reduktionsreihenfolgen

## 2. Tensor-Schicht: Vergleich

Die Kriterien stammen aus dem Auftrag. Parität und Host-Ziele sind ergänzt, weil sie Abnahmekriterien sind.

| Kriterium | (a) libtorch (tch-rs oder eigene Schicht) | (b) cudarc + eigene dünne Tensorschicht | (c) candle |
|---|---|---|---|
| **SM75** | libtorch 2.14.0+cu130 ist genau die Referenz-Laufzeit, SM75 läuft dort produktiv | Treiber-/Runtime-API ohne Einschränkung | CUDA-Kernel für SM75 baubar, FP16 ok |
| **CUDA-Graphen** | `at::cuda::CUDAGraph` mit Graph-Speicherpools des Caching-Allocators, derselbe Mechanismus wie `torch.cuda.graph` in der Referenz | Roh-Capture per `cuStreamBeginCapture`, sicher nur ohne Allokation während des Capture | keine Graph-Unterstützung, allokiert pro Op |
| **Bestehende Kernel anbinden** | Fork-Erweiterungen (pybind11/`TORCH_LIBRARY`) und vLLM-Ops (stabile ABI) nehmen `at::Tensor` bzw. `torch::stable::Tensor`. Sie werden direkt gelinkt, nur eine C-ABI-Schicht kommt dazu | Alle Launcher müssen auf rohe Zeiger umgebaut werden. Für die stabile ABI müsste die `aoti_torch_*`-Shim-Schicht nachgebaut werden. ~40 rechnende ATen-Ops (Elementar, Reduktion, Sortierung, Indizierung) bräuchten eigene Kernel | wie (b), zusätzlich gegen candles Tensormodell |
| **Speicher bei 22 GB/Karte** | gleicher Caching-Allocator wie die Referenz (Peak 21 380 MiB/GPU bei `gpu_memory_utilization=0.95`), steuerbar | volle Kontrolle (Arena), kleinster Overhead | Allokation pro Op, keine feste Arena |
| **Parität (Greedy exakt)** | ATen- und cuBLAS-Pfad sind identisch, wenn dieselbe libtorch-Version gelinkt wird | Elementar-Ops reproduzierbar. ATen-Reduktionen und die cuBLAS-Aufrufparameter (Lt vs. GemmEx, Workspace, Heuristik) müssten exakt nachgebildet werden. Hohes Risiko | eigene Kernel, Parität praktisch ausgeschlossen |
| **Host-Overhead** | ATen-Dispatch einige µs/Op: im Decode durch Graphen verdeckt, im Prefill bei 91–97 % GPU-Last unkritisch | minimal | gering |
| **Start/Binärgröße** | libtorch_cuda + Abhängigkeiten (mehrere GB, lazy geladen) | klein | klein |
| **Wartung** | Kopplung an die libtorch-Version der Referenz. tch-rs pinnt jede Version auf genau eine libtorch-Version: ob es eine passende für 2.14 gibt, ist zu prüfen; sonst Patch von `torch-sys` | Nachbau und Pflege eigener Kernel für ATen-Ops (in CUDA/C++, nicht Rust), Nachziehen bei jedem Referenz-Update | candle-Releases plus eigene Kernel |

## 3. Entscheidung (Vorschlag)

**Gewählt wird (a): libtorch in genau der Version der Referenz (torch 2.14.0+cu130).** Angebunden wird es über eine eigene, schmale C-ABI-Schicht, nicht über tch-rs.

Begründung:

1. **Parität:** Im Modus `fast` laufen 32–56 % der GPU-Zeit über ATen und das von ATen aufgerufene cuBLAS. Nur (a) macht diese Pfade identisch, ohne sie nachzubilden. Bei (b) wäre jede ATen-Reduktion und jede cuBLAS-Aufrufvariante ein eigenes Paritätsrisiko.
2. **Ertrag von (b) ist gedeckelt:** Der Vorteil von (b) ist geringer Host-Overhead. Der Host-Anteil ist aber auf ≈ 9 % (Decode) bzw. ≤ 10 % (Prefill) begrenzt. Die Host-Ziele (CPU/Token, Startzeit, TTFT) entscheiden sich an anderer Stelle:
   - keine JIT-Kompilierung beim Start
   - schnelleres Laden der safetensors
   - Bildvorverarbeitung in Rust

   Das gilt unabhängig von der Tensor-Schicht.
3. **Anbindung ohne Umbau:** Die bestehenden Erweiterungen werden ohne Änderung gelinkt. Das entspricht der Vorgabe „Kernel bleiben CUDA/C++, Anbindung per FFI“.
4. **Graphen gleich wie in der Referenz:** CUDA-Graphen laufen über `at::cuda::CUDAGraph` und dieselben Allocator-Pools. Eine Python-Laufzeit ist dafür nicht nötig.
5. **Warum eigene Schicht statt tch-rs:** Die Version muss exakt der Referenz-Wheel entsprechen. Gebraucht werden Graph- und Allocator-APIs, die tch-rs nicht anbietet. Die Op-Menge ist mit 106 ATen-Ops überschaubar und vollständig bekannt.

(b) und (c) werden nicht weiterverfolgt. cudarc wird nicht benötigt: Treiberaufrufe für vorkompilierte Cubins und NCCL laufen ebenfalls durch die C-ABI-Schicht. So bleibt `unsafe` in einer Crate gebündelt.

Kosten der Entscheidung (offen benannt):
- Die Auslieferung enthält libtorch_cuda und die CUDA-Bibliotheken aus dem Referenz-Wheel.
- Die Startzeit enthält das Laden von libtorch, rund 1–2 s; das wird in Phase 6 gemessen.

## 4. Zielbild

```
rust/
  Cargo.toml                    Workspace
  crates/
    vllm-sys/                   FFI: build.rs → CMake; C-ABI-Schicht (C++) über
                                libtorch, vLLM-_C/_moe_C/custom_ar, Fork-Erweiterungen
                                (GDN, QSA, Marlin), FlashInfer-AOT-Module, Humming-Launcher,
                                Triton-/Humming-Cubin-Launcher (Treiber-API), NCCL.
                                Einziger Ort für `unsafe`, jeder Block mit SAFETY-Kommentar.
    vllm-cuda/                  sichere Hüllen: Tensor-Handle, Stream, Event, Graph, Allocator-Statistik
    vllm-kernels/               typisierte Aufrufe je Kernel inkl. Grid-/Spezialisierungslogik
                                der Python-Wrapper (Triton-Spezialisierung auf Ausrichtung 16 / ==1)
    vllm-model-qwen4/           Qwen4-35B-A3B (qwen4_exp/nvidia): GDN, QSA, HC, MoE (Humming),
                                PLE/Engram (disk_offload), Vision-Encoder, DFlash2-Draft
    vllm-engine/                Scheduler, KV-Block-Manager inkl. Prefix-Caching und
                                Mamba-/GDN-Zustandscache („align“), Spec-Decode, Sampling, Stopp
    vllm-loader/                safetensors (NVFP4/FP8/INT4), Gewichts-Umformung wie Referenz
    vllm-server/                OpenAI-HTTP (axum/tokio), Chat-Templates, Tokenizer, Detokenizer,
                                Reasoning-/Tool-Parser (qwen4), Bild-Vorverarbeitung
    vllm-launcher/              Modi normal/fast/aggressive/safe, Env MODEL_DIR, PROFILE, MODE,
                                GPU_DEVICES, TP_SIZE, NON_INTERACTIVE; liest profiles/
  kernels-aot/                  Build-Rezept + Manifest der vorkompilierten Triton-/Humming-Cubins
```

Prozessmodell: ein Prozess je GPU-Rang, wie die Worker-Prozesse der Referenz. Der Nutzer hat das am 2026-12-20 entschieden ([BEFUND-PHASE2.md](BEFUND-PHASE2.md), Abschnitt 7). Damit ist die frühere Entscheidung für einen Prozess mit einem Thread je Rang vom selben Tag ersetzt.
- **Grund:** Mit Threads teilten sich die Ränge die Sperren des CUDA-Treibers. Ein Rang, der beim ersten Gebrauch ein Modul lud, während sein All-Reduce auf die andere GPU wartete, blockierte den anderen Rang. Daraus entstand ein Deadlock.
- **Start:** `vllm_sys::dist::run_ranks` macht den aufrufenden Prozess zu Rang 0. Die übrigen Ränge startet er als Kopien des eigenen Programms. Die Ränge tauschen Host-Werte blockierend über einen Unix-Socket aus, an Stelle der Gloo-Gruppe.
- **Leerlauf:** Das Warten über Shared-Memory-Broadcast entfällt. In der Referenz belegt es drei Kerne vollständig, auch im Leerlauf zwischen Schritten (Server-CPU ≈ 3,0 Kerne bei 443 tok/s). Den Nachrichtenweg vom Scheduler zu den Rängen legt Phase 5 fest, ebenfalls ohne aktives Warten.

Die TP-Kommunikation läuft wie in der Referenz über:
- vLLM-Custom-All-Reduce
- FlashInfer-PCIe-IPC (`VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC`, nur TP2)
- NCCL (AllGather; in der Paritätsreferenz im Modus `safe` auch das All-Reduce ab 8 MiB, siehe [BEFUND-PHASE2.md](BEFUND-PHASE2.md), Abschnitt 4)

Die Puffer des Custom-All-Reduce teilen die Ränge wie die Referenz über CUDA-IPC-Handles (`allocate_shared_buffer_and_handle`, `open_mem_handle`).

Frontend: Wiederverwendet wird `vllm-frontend-rs` aus Upstream-vLLM (Zweig `0.2.x` dieses Forks unter `rust/`, Apache-2.0).
- Übernommen werden Struktur und Bausteine: axum-Server, minijinja-Templates, Tokenizer/Detokenizer.
- Die Qwen4-spezifischen Parser des Forks werden portiert: `vllm/parser/qwen4.py`, `reasoning/qwen4_engine_reasoning_parser.py`, `tool_parsers/qwen4_engine_tool_parser.py`.
- Entfernt wird der ZMQ/MessagePack-Pfad zur Python-EngineCore.

Stand Phase 5: Der Server ist ein eigener auf axum und tokio (Entscheidung 1 in [PLAN-PHASE5.md](PLAN-PHASE5.md) §8). Aus `vllm-frontend-rs` ist nichts übernommen, die Antworten sind aus der Python-Referenz abgeleitet ([BEFUND-PHASE5.md](BEFUND-PHASE5.md) §16.2).

## 5. Laufzeit-erzeugte Kernel: Vorschlag je Klasse

Die Vorgabe lautet: nicht stillschweigend ersetzen. Grundsatz: **vorkompilieren mit genau dem Compiler der Referenz.** Ein Nachbau in CUDA/C++ kommt nur in Frage, wenn der Variantenraum nicht beherrschbar ist, und nur nach Freigabe. Die Einzelliste mit Vorschlag je Kernel steht in [INVENTORY.md](INVENTORY.md), Abschnitt 7.

| Klasse | Auf der Route | Vorschlag | Paritätsnachweis |
|---|---|---|---|
| Triton, handgeschrieben | 63 Kernel, 3–55 % GPU-Zeit je Modus/Fenster | Build-Schritt mit Triton 3.8.0 und den Kernelquellen aus dem Image. Erzeugt Cubin + Metadaten (Signatur, `constexpr`, num_warps/stages, Shared Memory) je Variante. Rust startet sie per `cuLaunchKernel` auf dem Torch-Stream und übernimmt Grid-Berechnung und Spezialisierungsschlüssel (Ausrichtung 16, Wert 1) aus den Python-Wrappern | Hash-Vergleich der Cubins mit dem Triton-Cache der Referenz |
| davon: formabhängige `constexpr` | z. B. `_masked_softmax`/`_fill_selection_mask` (CTX/CONTEXT bis 4096), `_store_qsa_rows_kernel` (21 Varianten beobachtet) | Variantenraum je Kernel aus den Routen-Grenzen aufzählen und vollständig vorkompilieren, Größe und Build-Zeit messen. Nur wenn nicht tragbar: Nachbau mit Laufzeitparameter, mit eigener Freigabe und Paritätstest | wie oben |
| Humming (NVRTC) | 25 Cubins, 15–18 % GPU-Zeit in `fast` (4–19 % über alle Modi); Konfiguration per Heuristik (`get_heuristics_config`), nicht per Benchmark | Build-Schritt mit Hummings `nvrtc_compile` (NVRTC 13.0) für die Konfigurationen der Route. Start über den Humming-Launcher (C++) | Cubin-Hash gegen `/tmp/.humming/cache` eines Referenzlaufs |
| FlashInfer-JIT | `norm`, `sampling`, `topk`, `pcie_ipc_comm` (FlashInfer 0.7.3, TVM-FFI) | AOT-Build derselben Quellen und Flags per CMake | Kernelnamen und Ergebnisse gleich |
| TorchInductor | in keinem der vier Modi ein Kernel, Cache leer | entfällt auf dieser Route | — |

Offene Entscheidung: Für den Build-Schritt wird Python mit Triton gebraucht. Das ist eine Build-Abhängigkeit, keine Laufzeitabhängigkeit, und muss freigegeben werden.

## 6. Parität und Messung

- Referenzdaten:
  - Token-IDs und Logits per `return_token_ids`/Logprobs.
  - Zwischen-Tensoren per Hook am selben Image, für die Fehlersuche.
- Cubin-Gleichheit (Triton, Humming) gegen die Caches der Referenz. Damit lassen sich Kernel-Abweichungen von Host-Abweichungen trennen.
- Benchmarks:
  - dieselben Skripte (`tools/profile_request.py`) und dieselben Prompts (`--repeat-text " 1 2 3 4"`, `--ignore-eos`)
  - dieselbe Messung der Host-CPU (`/proc/<pid>/stat`)
  - Skripte: `docs/rust-port/phase0/`
- Die Modi bleiben getrennt prüfbar: `fast` (`VLLM_QWEN4_SM75_TUNING=1`, `--enable-hc-sp`) wählt andere Kernel als `aggressive`. Beispiel: QSA-Prefill per Fork-WMMA-CUDA statt per Triton. Parität gilt deshalb je Modus.

## 7. Risiken

| Risiko | Wirkung | Gegenmaßnahme |
|---|---|---|
| Bildvorverarbeitung (PIL-Resampling) nicht pixelgleich | Bild-Embeddings und Token weichen ab | Pillows Resampling exakt nachbilden und gegen PIL-Ausgaben testen. Alternative per Freigabe: Pillow-C-Kern per FFI |
| Formabhängige Triton-Spezialisierungen zu zahlreich | Build-Zeit/Größe | Aufzählen und messen; Entscheidung je Kernel nach Freigabe |
| Nichtdeterminismus der Referenz selbst (Split-K, atomare Reduktionen) | Token-Parität nicht erreichbar | Phase 2 prüft zuerst Referenz gegen Referenz. Bei Abweichung: anhalten, mit Messwerten dokumentieren, nachfragen |
| libtorch-Version | ABI-Bruch bei Referenz-Update | Version an Referenz-Wheel gekoppelt, Prüfung im Build |
| Routen ohne Zielhardware (4×T10, DCP2, TP4) | Nicht vor Ort messbar | Status „nicht validiert“ behalten; braucht Zugang zu 4×T10 |
