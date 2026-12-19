# Befund Phase 1 – Fundament: Workspace, Build, FFI

Rust-Port von vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
basierend auf Upstream-vLLM. Lizenz: Apache-2.0.

Stand: 2026-12-19. Laufender Bericht, wird je Arbeitsschritt ergänzt.
Referenz: v0.3.5-post8, Image `vllm-2080ti:0.3.5-post8-vllm0.34.0`, Host ki-rig, 2 × RTX 2080 Ti bei 260 W.

## 1. Build- und Testumgebung

- `cargo` läuft im Referenz-Container (`rust/scripts/cargo-in-reference.sh`). Damit sind libtorch, CUDA und Compiler dieselben wie in der Referenz: torch 2.14.0+cu130, nvcc 13.0.88, gcc 13.3.
- Rust 1.100.1 und CMake 3.31.10 liegen außerhalb des Images in `~/rustport/toolchain` und werden eingebunden.
- Gates bei jedem Commit: `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings` und `cargo test`. Zuletzt waren alle drei grün, mit 43 Tests.

## 2. Native Bibliotheken der Route

| Bibliothek | Weg | Nachweis |
|---|---|---|
| vLLM `_C`, `_moe_C`, Humming-Launcher | aus dem Image geladen, mit SHA-256-Prüfung | 20 Operator-Schemata gleich der Python-Ausgabe; `rms_norm` gegen Host-Rechnung, max. Abweichung 1,95e-3 (1 f16-ULP) |
| `qwen4_sm75_qsa_wmma`, `qwen4_sm75_dcp_direct_fp32`, `_vllm_sm75_nvfp4_marlin` | aus dem Image geladen, mit SHA-256-Prüfung (0 Python-Symbole) | 3 Schemata gleich der Python-Ausgabe; kein `libpython` im Prozess |
| `qwen4_sm75_gdn`, `qwen4_sm75_qsa_paged` | selbst gebaut als `libvllm_sm75_fork.so`, ohne pybind11-Block | siehe Abschnitt 3 |
| FlashInfer `norm`, `sampling`, `topk`, `pcie_ipc_comm` | selbst gebaut als `libflashinfer_<modul>.so` (statt JIT), Aufruf über TVM-FFI | siehe Abschnitt 6 |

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

## 5. Cubin-Lader und Triton-Startkonvention

`vllm_sys::cubin` lädt Cubins über die CUDA-Treiber-API.

- Die Einstiegspunkte werden mit `cudaGetDriverEntryPointByVersion` aufgelöst, jeweils mit der ABI-Version der PFN-Typedefs. Der Shim linkt deshalb nicht gegen `libcuda`.
- Angenommen werden nur vollständige ELF-Cubins. PTX und Fatbins lehnt der Lader ab, weil der Treiber sie zur Laufzeit JIT-kompilieren könnte.
- Vor jedem Start prüft der Lader Anzahl und Größe der Argumente gegen `cuFuncGetParamInfo`, außerdem Gerät und Stream.

`vllm_sys::triton` setzt die Startkonvention von `triton/backends/nvidia/driver.{py,c}` 3.8.0 aus dem Image um:

- Shared-Memory-Setup wie `loadBinary`.
- Start auf dem aktuellen Stream des Geräts; ein leeres Grid wird übersprungen.
- Grid `(x · num_ctas, y, z)`, Block `32 · num_warps`, dynamisches Shared Memory `metadata.shared`.
- An die Kernel-Argumente werden zwei Scratch-Zeiger angehängt, global und profile, die `NULL` sind, wenn die Größe 0 ist.
- Global Scratch wird bei Größe > 0 wie in vLLMs `set_triton_allocator` über den Caching-Allocator angelegt.
- Abgelehnt werden `num_ctas > 1`, PDL (beide erst ab sm_90), Proton-Profiling-Scratch und Code für eine andere Architektur als sm_75.

**Metadaten der Referenz.** Alle 178 Kernel-Varianten im Triton-Cache des Laufs (Fork-Cache `vllm-docker-cu130-0.34.0/triton`) haben:

- `num_ctas = 1`, keinen Scratch, kein PDL, keinen kooperativen Start
- Shared Memory ≤ 48 KB
- `num_warps` aus {1, 2, 4, 8, 16}

**Nachweise.**

`tests/triton_launch.rs` hat 4 Tests:

- Ein im Container von Triton 3.8 JIT-kompilierter Kernel hat die Argumente `*fp32`, `*fp16`, `*fp32`, `i32`, `fp32`, `fp16`, `i64` und ein constexpr. Über den Rust-Lader gestartet, ist er bitgleich mit Tritons eigenem Start.
- Die Parametergrößen sind [8, 8, 8, 4, 4, 2, 8, 8, 8], also 7 Argumente plus 2 Scratch-Zeiger, wie in der `.param`-Liste der PTX.
- Der Kernel läuft nachweislich auf dem aktuellen Stream: Hinter einem 0,1-s-Sleep auf dem Seiten-Stream hat er noch nicht geschrieben.
- Fehlerfälle: falsche Anzahl oder Größe der Argumente, ein CPU-Tensor, PTX, ein abgeschnittenes Cubin und fremde Metadaten.

Das Beispiel `examples/load_triton_cache.rs` lud alle 178 Varianten des Referenz-Caches auf GPU 0, nur lesend eingehängt. Bei allen stimmt die Parameterzahl mit der PTX überein, und alle enthalten sm_75-Code. 5 Varianten haben Spills, wie in der Referenz.

## 6. FlashInfer-Module ohne JIT

FlashInfer 0.7.3 kompiliert seine CUDA-Module in der Referenz beim ersten Aufruf mit ninja nach `<cache>/flashinfer/0.7.3/75/cached_ops/<modul>/`. Der Referenzlauf (r6, `/proc/<pid>/maps` beider Worker) lädt vier davon: `norm`, `sampling`, `topk` und `pcie_ipc_comm`. Das ebenfalls gebaute `trtllm_utils` wird nicht geladen.

**Was die Route aufruft** (Python-Traces r2, Worker-Prozesse):

| Modul | Funktion | Aufrufer in der Referenz |
|---|---|---|
| `norm` | `gemma_rmsnorm` | QSA-Indexer (`qwen4_exp/nvidia/qsa_indexer.py`), im heißen Pfad |
| `topk` | `radix_topk` | `flashinfer.top_k(sorted=True, deterministic=True)` im Logits-Prozessor; beim Start in die Decode-CUDA-Graphen aufgenommen, im heißen Pfad als Graph-Replay (`RadixTopKKernel_Unified`, `StableSortTopKByValueKernel`) |
| `sampling` | `top_k_mask_logits`, `top_p_sampling_from_probs`, `top_k_top_p_sampling_from_logits` | FlashInfer-Sampler von vLLM, beim Start aufgewärmt; im gemessenen Lauf nicht im heißen Pfad |
| `pcie_ipc_comm` | `pcie_ipc_all_reduce` u. a. | TP2-All-Reduce (`flashinfer.comm.pcie_ipc_ar`) |

**Bau.** `cpp/CMakeLists.txt` übersetzt dieselben Quellen des Images (`flashinfer/data/csrc`, SHA-256 je Datei geprüft) mit den Flags der `build.ninja`-Dateien der Referenz, in derselben Reihenfolge. Pro Modul gibt es nur diese Unterschiede zur Referenz:

- `-isystem` auf `$cuda_home/include` statt der CMake-Liste `CUDAToolkit_INCLUDE_DIRS`. Der Fork-Build verwendet jetzt ebenfalls diesen Pfad.
- Die Module linken `libtvm_ffi` explizit und mit `-Wl,--no-undefined`. Im Python-Prozess der Referenz ist `libtvm_ffi` bereits geladen.

**Maschinencode.** Alle 10 Cubins der vier Module sind byteidentisch mit den Modulen des Referenzlaufs, ohne Normalisierung der Modul-IDs (gleicher Quellpfad wie beim JIT):

| Modul | Cubins | Größe (B) |
|---|---|---|
| `norm` | 2 | 2 365 696 + 1 464 |
| `sampling` | 3 | 8 194 976 + 3 238 496 + 1 464 |
| `topk` | 4 | 66 700 128 + 10 517 984 + 2 680 + 1 944 |
| `pcie_ipc_comm` | 1 | 489 320 |

**Aufruf ohne Python.** `vllm_sys::tvm` lädt die Module mit `tvm::ffi::Module::LoadFromFile`, wie `tvm_ffi.load_module`. Ein Aufruf übergibt Tensoren als `ffi::Tensor` aus DLPack (`at::toDLPackVersioned`). Während des Aufrufs steht der TVM-FFI-Umgebungs-Stream des Geräts des ersten CUDA-Tensors auf torchs aktuellem Stream; danach wird er zurückgesetzt. Das entspricht `TVMFFIPyFuncCall` von apache-tvm-ffi 0.1.11 für torch-Tensoren. `vllm_sys::flashinfer` prüft vor dem Laden den SHA-256 der eigenen Bibliothek. `enable_pdl` ist auf SM75 `false`, weil `device_support_pdl` Compute Capability ≥ 9 verlangt.

**Nachweise.** `tests/flashinfer_ops.rs` hat 5 Tests:

- Maschinencode wie oben. Zusätzlich sind die SHA-256 der Referenzmodule festgeschrieben.
- Alle 42 exportierten Funktionen der Referenzmodule sind abrufbar. `libpython` ist nicht geladen.
- Bitgleichheit in 13 Fällen gegen die Referenzmodule, aufgerufen über die Python-Bindung von tvm_ffi im Image (`tests/golden/flashinfer_reference.py`):
  - `gemma_rmsnorm`: 64×128 und 7×256 (f16)
  - `radix_topk`, sortiert und deterministisch: 1×131072 mit k = 8, 4×32000 mit k = 64, 2×131072 mit k = 256 (f16), also Ein-CTA- und Mehr-CTA-Pfad
  - `top_k_mask_logits`: ein k für alle Zeilen und k pro Zeile
  - `top_p_`, `top_k_` und `top_k_top_p_sampling_from_probs` mit festem Philox-Seed und -Offset
  - `pcie_ipc_memop_supported` und `pcie_ipc_workspace_size` für TP2 und TP4
- Der Aufruf läuft auf dem aktuellen Stream: Hinter einem 0,1-s-Sleep auf dem Seiten-Stream hat `gemma_rmsnorm` noch nicht geschrieben.
- Fehler der Modulfunktionen kommen als `Error` zurück: falsche Argumentzahl, falscher Typ und `TVM_FFI_ICHECK`. Das Modul bleibt danach benutzbar.

**Nicht in Phase 1 geprüft:** die All-Reduce selbst (`pcie_ipc_init`/`pcie_ipc_all_reduce`). Sie braucht zwei Ranks mit IPC-Puffern und wird in Phase 4 (TP2) gegen die Referenz verglichen. Die Python-Hüllen um die Modulfunktionen werden mit ihren Aufrufern portiert:

- Puffer-Cache pro Stream für `row_states`
- Philox-Offsets aus dem torch-Generator (`get_seed_and_offset`)
- Backend-Auswahl in `flashinfer.top_k`

`rust/scripts/cargo-in-reference.sh` hängt dafür das Cache-Verzeichnis des Referenzlaufs schreibgeschützt unter `/reference-cache` ein (`RUSTPORT_REFERENCE_CACHE`).

## 7. Offen in Phase 1

- `kernels-aot`: Triton-Varianten und Humming-Cubins vorkompilieren, mit Manifest
- Liste der nicht vorkompilierbaren Triton-Kernel → Freigabe je Kernel
