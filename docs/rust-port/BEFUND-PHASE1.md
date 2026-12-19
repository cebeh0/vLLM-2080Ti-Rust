# Befund Phase 1 – Fundament: Workspace, Build, FFI

Rust-Port von vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
basierend auf Upstream-vLLM. Lizenz: Apache-2.0.

Stand: 2026-12-19. Laufender Bericht, wird je Arbeitsschritt ergänzt.
Referenz: v0.3.5-post8, Image `vllm-2080ti:0.3.5-post8-vllm0.34.0`, Host ki-rig, 2 × RTX 2080 Ti bei 260 W.

## 1. Build- und Testumgebung

- `cargo` läuft im Referenz-Container (`rust/scripts/cargo-in-reference.sh`). Damit sind libtorch, CUDA und Compiler dieselben wie in der Referenz: torch 2.14.0+cu130, nvcc 13.0.88, gcc 13.3.
- Rust 1.100.1 und CMake 3.31.10 liegen außerhalb des Images in `~/rustport/toolchain` und werden eingebunden.
- Gates bei jedem Commit: `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings` und `cargo test`. Zuletzt waren alle drei grün, mit 34 Tests.

## 2. Native Bibliotheken der Route

| Bibliothek | Weg | Nachweis |
|---|---|---|
| vLLM `_C`, `_moe_C`, Humming-Launcher | aus dem Image geladen, mit SHA-256-Prüfung | 20 Operator-Schemata gleich der Python-Ausgabe; `rms_norm` gegen Host-Rechnung, max. Abweichung 1,95e-3 (1 f16-ULP) |
| `qwen4_sm75_qsa_wmma`, `qwen4_sm75_dcp_direct_fp32`, `_vllm_sm75_nvfp4_marlin` | aus dem Image geladen, mit SHA-256-Prüfung (0 Python-Symbole) | 3 Schemata gleich der Python-Ausgabe; kein `libpython` im Prozess |
| `qwen4_sm75_gdn`, `qwen4_sm75_qsa_paged` | selbst gebaut als `libvllm_sm75_fork.so`, ohne pybind11-Block | siehe Abschnitt 3 |

## 3. GDN und QSA paged ohne pybind11

Quellen: `docker/sm75/qwen4/gdn_checkpoints.cu` (MIT) und `qsa_sm75_paged.cu` (Apache-2.0, Kernel von cghgoe in weicj/vLLM-2080Ti-Definitive#279).

- Beide Dateien sind bei v0.3.5-post8 und HEAD identisch. CMake prüft beim Build ihre SHA-256.
- Übersetzt werden sie unverändert, abgeschnitten vor `PYBIND11_MODULE(`. Die Flags sind dieselben, die `torch.utils.cpp_extension` im Image laut `build.ninja` verwendet.
- Registriert werden sie als `TORCH_LIBRARY(sm75_fork)` mit denselben Parametern in derselben Reihenfolge. Schreibzugriffe sind annotiert, zum Beispiel `Tensor(a!)? initial_state`: Der GDN-Kernel schreibt den Endzustand in `initial_state`.
- Gelinkt wird mit `-Wl,--no-undefined`. Die fertige Bibliothek hat 0 Python-Symbole.

**Maschinencode.** `nvdisasm` fehlt im Image, deshalb geht `cuobjdump -sass` nicht. Verglichen werden stattdessen die Cubins, die `cuobjdump -xelf all` extrahiert:

| Cubin | Größe eigen / Image | `.text`-Sektionen roh bytegleich | Unterschiede |
|---|---|---|---|
| GDN | 1 362 080 / 1 362 080 B | 108 von 108 | nur die Modul-ID `9021df6e` statt `4fe788ad`, in `.strtab`/`.shstrtab` (9 736 Bytes) |
| QSA paged | 185 952 / 185 952 B | 6 von 6 | nur die Modul-ID `3da133f8` statt `9b193354` (570 Bytes) |

Die Modul-ID ist die 8-stellige Hex-Kennung, die nvcc für anonyme Namespaces (`_GLOBAL__N__<id>_`) und interne Symbole (`_INTERNAL_<id>_`) vergibt. Sie hängt vom Pfad der Quelldatei ab. Werden diese IDs normalisiert, sind beide Cubins vollständig bytegleich mit dem Image. Der Test `fork_kernels_are_identical_to_the_image` prüft das bei jedem Lauf.

**Ergebnisse.** `fork_ops_match_the_image_pybind_modules_bitwise` vergleicht 8 Fälle mit denselben Eingaben gegen die pybind11-Module des Images. Verglichen wird bitweise: jedes Tensor-Argument nach dem Aufruf und jeder Rückgabewert.

| Fall | Operator | Merkmale |
|---|---|---|
| gdn_forward_with_state | gdn_forward | D = 128, fp16 q/k/v, fp32 gate/beta/state, B = 2, T = 3 |
| gdn_forward_without_state | gdn_forward | ohne Anfangszustand |
| gdn_forward_varlen | gdn_forward_varlen | cu_seqlens [0, 3, 7] |
| gdn_forward_varlen_checkpoints | gdn_forward_varlen_checkpoints | Intervall 2, 8 Checkpoint-Slots |
| qsa_fp8_one_split | qsa_attn_wmma_launch | uint8-Cache mit LUT, fp16-Ausgabe |
| qsa_fp8_one_split_lse | qsa_attn_wmma_launch | fp32-Ausgabe mit LSE |
| qsa_fp8_two_splits_lse | qsa_attn_wmma_launch | 2 Splits; leerer Split liefert LSE −inf (wie Referenz) |
| qsa_fp16_one_split | qsa_attn_wmma_launch | fp16-Cache |

Alle 8 Fälle sind bitgleich. Zusätzlich prüft der Test zwei Dinge: Jeder Referenzaufruf hat etwas bewirkt, also Rückgabewerte geliefert oder ein Argument verändert. Und kein Ergebnis enthält NaN oder +Inf.

Die Golden-Daten erzeugt `tests/golden/fork_ops_reference.py` zur Testzeit im Container. Die Rust-Laufzeit selbst nutzt kein Python.

## 4. Streams und Events

`vllm_sys::{Stream, StreamGuard, Event}` bilden genau die `torch.cuda`-Funktionen nach, die die Referenz nutzt. Gefunden wurden sie in `v1/worker/gpu/*` und `spec_decode/*` des Images:

| Funktion in torch.cuda | Rust |
|---|---|
| `Stream(device)` | `Stream::from_pool`, aus dem libtorch-Pool, Priorität wird geklemmt |
| `current_stream` / `set_stream` | `Stream::current` / `set_current` |
| `with torch.cuda.stream(s)` | `Stream::guard`, entspricht `CUDAStreamGuard` |
| `wait_event` / `wait_stream` | `Stream::wait_event` / `wait_stream` |
| `Event(enable_timing, blocking)` | `Event::new` mit denselben Flags |
| `tensor.record_stream(s)` | `aten::record_stream` mit `Arg::Stream` |

`tests/cuda_stream.rs` prüft mit 9 Tests:

- Der aktuelle Stream ist pro Thread getrennt.
- Ein Guard stellt den vorherigen Stream wieder her.
- Die Reihenfolge zwischen Streams wird über Event und über `wait_stream` eingehalten. Der Seiten-Stream ist dabei nachweislich noch beschäftigt.
- Zeitmessung über Events funktioniert.
- Eine Aufnahme auf einem fremden Gerät wird abgelehnt.

Kernel auf dem Default-Stream starten auf dem Legacy-Stream 0, wie `torch.cuda.default_stream().cuda_stream == 0`.

**Beobachtung: lazy Modulladen.** `CUDA_MODULE_LOADING` setzt weder der Fork noch torch 2.14. CUDA 13 lädt Kernel-Module daher lazy. Der erste Start eines Kernels wartete im Test auf die gesamte Arbeit des Geräts: Das erste `fill_` auf dem Seiten-Stream wartete auf den 0,1-s-Sleep-Kernel davor, und ein Event direkt danach war schon erfüllt. Nach einem Warm-up aller beteiligten Kernel trat der Effekt in 4 Läufen nicht mehr auf. Das ist relevant für die Warmup-Reihenfolge vor CUDA-Graph-Capture in Phase 6.

## 5. Offen in Phase 1

- Cubin-Lader über die Treiber-API mit der Startkonvention von Triton 3.8
- FlashInfer-0.7.3-Module `norm`, `sampling`, `topk`, `pcie_ipc_comm` ohne JIT
- `kernels-aot`: Triton-Varianten und Humming-Cubins vorkompilieren, mit Manifest
- Liste der nicht vorkompilierbaren Triton-Kernel → Freigabe je Kernel
