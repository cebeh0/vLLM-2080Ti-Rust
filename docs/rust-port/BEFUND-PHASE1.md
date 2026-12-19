# Befund Phase 1 – Fundament: Workspace, Build, FFI

Rust-Port von vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
basierend auf Upstream-vLLM. Lizenz: Apache-2.0.

Stand: 2026-12-19. Laufender Bericht, wird je Arbeitsschritt ergänzt.
Referenz: v0.3.5-post8, Image `vllm-2080ti:0.3.5-post8-vllm0.34.0`, Host ki-rig, 2 × RTX 2080 Ti bei 260 W.

## 1. Build- und Testumgebung

- `cargo` läuft im Referenz-Container (`rust/scripts/cargo-in-reference.sh`). Damit sind libtorch, CUDA und Compiler dieselben wie in der Referenz: torch 2.14.0+cu130, nvcc 13.0.88, gcc 13.3.
- Rust 1.100.1 und CMake 3.31.10 liegen außerhalb des Images in `~/rustport/toolchain` und werden eingebunden.
- Gates bei jedem Commit: `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings` und `cargo test`. Zuletzt waren alle drei grün, mit 45 Tests.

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

## 7. Laufzeit-Kernel vorkompiliert (`rust/kernels-aot`)

**Was die Referenz zur Laufzeit erzeugt.**

- Triton 3.8.0 kompiliert jeden Kernel je Spezialisierung beim ersten Aufruf (`JITFunction`).
- Humming (humming-kernels 0.1.20) erzeugt beim Start CUDA-Quelltext für die MoE-GEMMs und übersetzt ihn mit NVRTC 13.0.
- FlashInfer-JIT: siehe Abschnitt 6.
- Kein `torch.compile`: In allen vier Modi steht die Kompilierung auf `CompilationMode.NONE`, und der Inductor-Cache bleibt leer.
- vLLMs eigenes JIT-Warmup schaltet der Launcher für qwen4 ab (`--kernel-config.enable_jit_warmup=false`, `launcher.sh`). Es würde die QSA-Varianten vorab kompilieren (`qwen4_exp_qsa_triton_warmup`). So kompiliert die Referenz sie erst beim ersten Aufruf.
- Die Modi wählen verschiedene Kernel, nicht nur verschiedene CUDA-Graphen:

  | Modus | CUDA-Graphen | Besonderheit |
  |---|---|---|
  | `safe` | keine (`enforce_eager`) | |
  | `fast` | `FULL_DECODE_ONLY` | setzt `QWEN4_SM75_TUNING` und `--enable-hc-sp` |
  | `normal` | `PIECEWISE` | |
  | `aggressive` | `FULL_AND_PIECEWISE` | |

  Mit `QWEN4_SM75_TUNING` nimmt `fast` für Prefills bis 4096 Token den SM75-Kurz-Prefill (`qsa.py`: `0 < prefill_max_seq_len <= 4096` und `num_tokens > 32`). Deshalb wird jeder Modus erfasst.

**Erfassung.** `capture/capture.sh` startete die Route am 2026-12-19 je Modus einmal (Läufe `c1-safe` und `c2-fast/normal/aggressive`).
- `capture/workload.py` schickte 86 Anfragen im `safe`-Lauf (eine ältere Fassung des Workloads) und je 99 in den übrigen Läufen.
- Abgedeckt sind:
  - Prompt-Längen 1–17 und die Grenzen um 16, 32 und 4096;
  - Dekodieren;
  - Präfix-Cache-Treffer;
  - die Sampling-Parameter;
  - Chat mit und ohne Denken sowie mit Werkzeugaufruf;
  - sechs Bildgrößen und zwei Bilder in einer Anfrage;
  - Langkontext 131 072, 262 144 und 1 048 512 Token.
- `sitecustomize.py` schneidet jede Triton-Spezialisierung (`jit_cache_hook`), jedes vorbereitete Humming-Kernelobjekt und jeden `patch_cubin`-Aufruf mit.

Übernommener Status der Referenz: `min_p` und `logit_bias` lehnt die Route zusammen mit spekulativem Dekodieren ab, mit HTTP 400 („not yet supported with speculative decoding“). Das gilt in allen vier Läufen. Phase 3 und 5 übernehmen dieses Verhalten.

**Triton.** Die vier Läufe ergeben 249 Spezialisierungen von 77 Kernels:

| Modi | Spezialisierungen |
|---|---:|
| alle vier | 131 |
| nur `fast` | 86 |
| `fast`, `normal`, `aggressive` | 13 |
| `normal`, `aggressive` | 9 |
| `safe`, `normal`, `aggressive` | 6 |
| `fast`, `aggressive` | 2 |
| `safe`, `normal` | 2 |

`triton/build.py` hat alle 249 im Referenz-Image ohne GPU-Gerät nachgebaut. Cache-Schlüssel und Bytes sind identisch mit dem Triton-Cache der Referenz. Das ergibt 11,5 MB Cubins. `routes/…/triton/specs.jsonl` hält die Spezialisierungen mit Schlüssel und SHA-256 der Referenz-Cubin. Spätere Bauten prüfen dagegen, ohne den Referenz-Cache.

**Ergänzung über die Erfassung hinaus.** Eine Erfassung trifft nur die Varianten, die ihre Anfragen erreichen. `triton/enumerate.py` ergänzt deshalb zwei Arten:

1. *Laufzeitspezialisierte Argumente.* Ein Argument zählt dazu, wenn es an derselben Aufrufstelle (gleiche Constexpr-Werte, Zeigertypen und Startoptionen) in mehreren Zuständen vorkam. Triton spezialisiert eine Ganzzahl auf 1, auf teilbar durch 16 oder auf keins von beiden, einen Zeiger auf 16-Byte-Ausrichtung. Ergänzt werden alle Kombinationen.
   - Den Wert 1 nimmt die Ergänzung nur dort auf, wo ihn ein Lauf übergab. Ein Bildraster mit `H = W = 1` ist nicht erreichbar, und `_bilinear_pos_embed_kernel` kompiliert dafür nicht: `W // M_SIZE` wird eine Division durch 0.
   - Dass die Kombinationen nötig sind, zeigen die Läufe selbst: `num_blocks = 1` kommt nur beim Start vor (Durchläufe mit einem Cache-Block), kombiniert mit verschiedenen Zuständen von `num_rows`.
2. *Constexpr-Werte aus Laufzeitgrößen.* `routes/…/triton/rules.json` gibt jeden Wert mit seiner Quellstelle an:

   | Kernel | Werte |
   |---|---|
   | `_qsa_mqa_paged_uniform_kernel` | `DECODE_QUERY_LEN` 1–8 mit `BLOCK_N`/`num_warps` aus `_decode_kernel_launch` |
   | `_topk_log_softmax_kernel` | `TOPK_BLOCK_SIZE` für 0–20 Logprobs |
   | `_masked_softmax` | Kontextlängen 33–4096 |
   | `_fill_selection_mask` | Kontextlängen 33–4096 |

`kernels-aot/build.sh` baut die Route aus dem eingecheckten Rezept: 8345 Triton-Varianten, nämlich 249 erfasste und 8096 ergänzte.

| Teil | Varianten | Cubins | CPU-Zeit |
|---|---:|---:|---:|
| erfasst (alle Kernel) | 249 | 11,5 MB | 72 s |
| ergänzt: `_masked_softmax` | 4021 | 122,0 MB | 720 s |
| ergänzt: `_fill_selection_mask` | 4021 | 90,5 MB | 407 s |
| ergänzt: übrige 12 Kernel | 54 | 6,6 MB | 44 s |
| **zusammen** | **8345** | **230,5 MB** | **1243 s** |

Von den beiden Kurz-Prefill-Kerneln wurden je 43 Kontextlängen erfasst. Mit den ergänzten sind es je 4064.

Mit 10 Jobs auf ki-rig (12 Kerne, inzwischen 64 GB RAM) dauerte der Bau 137 s. Unter dem Lastvergleich sind die CPU-Zeiten je Variante höher als beim Einzelbau, im Mittel 0,1–0,2 s. Gespeichert werden nur Cubin und Metadaten. Mit Triton-Zwischenformaten wären es 1,1 GB.

**Humming.** Alle vier Modi bereiten dieselben 25 Kernel vor: Gewichts-Repack, Eingabeaufbereitung und die MoE-GEMMs. `patch_cubin` wird auf dieser NVFP4-Route nicht aufgerufen. `humming/collect.py` prüft den Cache-Hash jedes Kernels und legt Quelltext, Compiler-Aufruf und erwarteten SHA-256 unter `routes/…/humming/` ab. Die Quelltexte sind von Humming erzeugt und bleiben unverändert (Apache-2.0, Humming contributors). `humming/build.py` spielt Hummings `nvrtc_compile` an denselben Pfaden nach. Alle 25 Cubins sind byteidentisch: 7,6 MB, 25 s CPU-Zeit.

**Bauen ohne GPU.** Die Bauten laufen im Referenz-Image mit `--runtime nvidia -e NVIDIA_VISIBLE_DEVICES=none`. Der Container hat also die Treiberbibliothek, aber kein GPU-Gerät. Die Bibliothek braucht der Import von `vllm.vllm_flash_attn`, der seine CUDA-Erweiterung lädt (betrifft `rotary_kernel`). Mit leerem `CUDA_VISIBLE_DEVICES` lässt vLLMs Triton-Prüfung den Prozess ohne Gerät zu.

**Laden auf sm_75.**
- `examples/load_triton_cache.rs` lud alle 8345 Triton-Varianten auf GPU 0, ohne Fehler. 21 davon nutzen lokalen Speicher (Spills). Bei den erfassten Varianten ist das der Code der Referenz.
- `examples/load_humming_kernels.rs` lud alle 25 Humming-Cubins. Es löste jedes Kernelobjekt wie `KernelRuntime.load_cubin` über `vllm_sys::cubin::kernel_names` auf: der einzige Einstiegspunkt, der den Namen des Objekts enthält.
- Zwei neue Tests vergleichen `kernel_names` mit Hummings eigenem Parser: für eine Triton-Cubin und für alle Cubins der Fork-Bibliothek.

**Grenzen.**
- Vollständig ist der Satz so weit, wie Erfassung, Ergänzung und `rules.json` reichen. Eine Ganzzahl, die in allen Läufen nur einen Zustand hatte, wird nicht ergänzt.
- Der Rust-Port muss beim Start eines Triton-Kernels den Spezialisierungsschlüssel aus den Argumenten bilden, wie Tritons Binder. Fehlt die Variante, ist das ein harter Fehler mit Kernel und Schlüssel. Es gibt keinen stillen Ersatz. Das wird mit den ersten Kernel-Aufrufen in Phase 2 gebaut.
- FlashInfer legt beim TP2-All-Reduce Ergebnisse seines Autotunings ab (`flashinfer_autotune_cache/0.7.3/75/…/pcie_ipc_allreduce_tp_0-1.json`). Das ist eine Konfigurationswahl, kein erzeugter Code. Sie gehört zu Phase 4.

## 8. Nicht vorkompilierbare Kernel

Keiner. Jeder Kernel, den die Route zur Laufzeit erzeugt, lässt sich mit den Compilern der Referenz vorab bauen und ist byteidentisch. Damit muss kein Kernel nachgebaut werden, und es fällt keine Freigabe je Kernel an.

Teuer sind nur die beiden SM75-Kurz-Prefill-Kernel aus `qwen4_exp/nvidia/qsa_sm75_prefill.py`, die nur in `fast` laufen.
- Sie spezialisieren die Kontextlänge als Constexpr: `CTX`, `MASK_STRIDE`, `WIDTH` und `CONTEXT`.
- Das sind je 4064 Varianten, zusammen rund 214 MB Cubins und etwa 19 min CPU-Zeit. Mit 10 Jobs bleibt der ganze Routenbau bei gut 2 Minuten.
- Zur Laufzeit wird nur die Variante der jeweiligen Länge geladen.

Die Alternative wäre ein CUDA-Nachbau mit der Kontextlänge als Laufzeitparameter. Der wäre nicht mehr byteidentisch zur Referenz und bräuchte die Freigabe. Vorgesehen ist das Vorkompilieren.
