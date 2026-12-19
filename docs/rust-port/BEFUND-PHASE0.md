# Rust-Port – Phase 0: Befund und Freigabefragen

Stand: 2026-12-19 · Branch `rust-port/phase0-inventory` · Checkout: Tag `v0.3.6`
(`9417cabcc7`, Default-Branch `0.3.x`) · Referenz für Messung und Trace:
`v0.3.5-post8` (Abschnitt 7)

Grundlage dieses Vorhabens sind vLLM (Apache-2.0) und
`vLLM 2080 Ti Definitive Edition` von `github.com/weicj`. Lizenz- und
Urheberhinweise beider bleiben in allen abgeleiteten Dateien erhalten.

## Status

Die Freigabefragen sind beantwortet (Abschnitt 7). Phase 0 war zunächst
**angehalten**, gemäß der Arbeitsregel „wenn ein Abnahmekriterium nicht
erreichbar ist: anhalten, Befund mit Messwerten dokumentieren, nachfragen“.
Nach den Entscheidungen lief die Messung auf `ki-rig` (Abschnitt 9).

| Phase-0-Schritt | Status | Ergebnis |
| --- | --- | --- |
| 1. Doku, Profile, Skripte lesen | erledigt | – |
| 2. `INVENTORY.md` per Trace | erledigt | [INVENTORY.md](INVENTORY.md) |
| 3. `ARCHITECTURE.md` | erledigt, freigegeben | [ARCHITECTURE.md](ARCHITECTURE.md) |
| 4. Baseline messen | erledigt (Route 2 × 2080 Ti) | [BASELINE.md](BASELINE.md) |
| 5. Vorlage zur Freigabe | freigegeben am 2026-12-19 | [PHASENPLAN.md](PHASENPLAN.md) |

## 1. Ausgangslage im Arbeitsordner

`D:\vllm-rust` war leer (nur `.claude`), kein Git-Checkout. Ich habe den Fork
dort ausgecheckt: Remote `origin` = `github.com/weicj/vLLM-2080Ti-Definitive`,
Default-Branch `0.3.x`, HEAD = Tag `v0.3.6` vom 2026-12-18. Gearbeitet wird auf
`rust-port/phase0-inventory`.

## 2. Abweichung 1: Die Repo-Struktur aus dem Auftrag gibt es nur auf `0.2.x`

| Im Auftrag genannt | `0.3.x` / v0.3.6 (Default, aktuell) | `0.2.x` / v0.2.2-post3 und `dev` |
| --- | --- | --- |
| `vllm/` | fehlt | vorhanden, 3 082 Dateien |
| `csrc/`, `cmake/`, `CMakeLists.txt` | fehlen | vorhanden, `csrc/` 238 Dateien |
| `rust/`, `build_rust.sh`, `rust-toolchain.toml` | fehlen | vorhanden, `rust/` 458 Dateien |
| `benchmarks/` | fehlt | vorhanden |
| Build | Docker-Overlay | nativer Build |
| Letzter Commit | 2026-12-18 | 2026-10-01 (`dev`: 2026-09-27) |

**Wie `0.3.x` gebaut wird.** `build.sh` ruft nur `docker build` auf.
`docker/sm75/Dockerfile` nimmt das offizielle Image
`vllm/vllm-openai` Nightly `0.36.0rc1.dev217` (Digest in
`PROJECT_RELEASE.env` gepinnt, Upstream-Commit `124544149d`) und patcht dessen
`site-packages`:

- 17 nummerierte Patches in `docker/sm75/patches/` (FlashQLA, FlashInfer,
  TurboQuant, Marlin-FP8-W8A16, DFlash, Humming-NVFP4 und weitere),
- modellspezifische Overlays `qwen4/`, `nemo/`, `inkling/`, `qwen-flash/`,
  `deepseek-v41/`, `marlin/`,
- FlashQLA-SM75 (`tools/flashqla_sm75_patches/gdn_forward.cu`), zur Build-Zeit
  über `torch.utils.cpp_extension` kompiliert,
- Inkling-Quellen aus `lvb-s/vllm-inkling-sm75` und das GGUF-Plugin werden zur
  Build-Zeit heruntergeladen.

Insgesamt umfassen `docker/sm75/` und `tools/flashqla_sm75_patches/` rund
21 000 Zeilen. Der eigentliche Python- und C++-Quelltext der Referenz liegt
für `0.3.x` also **nicht im Repo**, sondern im Image: Upstream-Commit plus
diese Overlays. Ein Inventar für `0.3.x` muss gegen den Image-Inhalt erstellt
werden.

**`rust/` auf `0.2.x` gehört nicht zum Fork.** Es ist Upstream-vLLMs
`vllm-frontend-rs` (Apache-2.0): ein OpenAI-kompatibler axum-Server mit
Chat-Templates (minijinja), Tokenizer und inkrementellem Detokenizer sowie
Reasoning- und Tool-Parsern. Er spricht per ZMQ und MessagePack mit der
Python-Engine-Core und wird mit `VLLM_USE_RUST_FRONTEND=1` aktiviert. Damit
existiert für den Umfangspunkt „HTTP-Server, Tokenizer, Chat-Templates“
bereits eine Rust-Implementierung, die sich übernehmen lässt. Ob das
v0.3.6-Image `vllm-rs` mitliefert, habe ich nicht geprüft.

## 3. Abweichung 2: Die vorhandene Hardware ist keine Zielhardware

Gemessen am 2026-12-19 mit `nvidia-smi`, `wsl` und `Get-Command`:

| Merkmal | Vorhanden | Gefordert (README, Profile) |
| --- | --- | --- |
| GPU | 1 × GeForce RTX 3080 | 2/4/8 × Turing: 2080 Ti 22G, T10 16G, … |
| Compute Capability | 8.6 (Ampere) | 7.5 (Turing) |
| VRAM | 10 240 MiB | 16 oder 22 GiB je Karte |
| Treiber | 621.47, CUDA-UMD 13.5, WDDM | mit CUDA 13.2 kompatibel |
| Betriebssystem | Windows 11 Pro 26300; WSL2 Ubuntu (Kernel 5.15.167.4) sieht dieselbe GPU | Linux, Docker, NVIDIA Container Toolkit |
| Software | nvcc 12.9 (Windows), Docker Desktop (gestoppt); kein cargo/rustc, cmake, ninja; kein PyTorch in WSL | Image liefert PyTorch und CUDA 13.2 |

Was daraus folgt:

- **Keine dokumentierte Route passt in 10 GiB.** Die kleinste Konfiguration
  ist 2 × T10 mit zusammen 32 GiB.
- **SM86 ist nicht SM75.** Die SM75-Patches sind laut `AGENTS.md` auf SM75
  begrenzt. Auf SM86 wählt vLLM andere Kernel und Backends. Ein Trace dort
  zeigt nicht den heißen Pfad der dokumentierten Routen. Er wäre eine
  Vermutung, die nur nach Messung aussieht.
- **TP2 und TP4 sind mit einer GPU nicht möglich.**
- Damit sind der Trace für `INVENTORY.md`, die Baseline und später die
  Paritätstests auf diesem Rechner nicht durchführbar.

## 4. Abweichung 3: Das 300-%-Ziel liegt über der physikalischen Grenze

**Prinzip.** Laut Umfang bleiben die Kernel (Marlin, CUTLASS, FlashInfer,
FlashQLA, SM75-Patches) unverändert, und die Ergebnisse müssen identisch sein.
Pro Schritt bleibt die GPU-Arbeit also gleich. Ein Rust-Host kann nur die
Lücken zwischen Kernels verkleinern. Daraus folgt:

> Speedup ≤ Wandzeit / GPU-Busy-Zeit der Referenz. Für 300 % müsste die GPU
> in der Referenz mindestens 2/3 der Zeit untätig sein.

Im Decode nutzt die Referenz bereits FULL_AND_PIECEWISE-CUDA-Graphs (README,
v0.3.6). Diese entfernen den größten Teil des Host-Overheads schon heute.

**Decode-Obergrenze für Qwen3.8-27B (dicht).** Die Annahmen sind absichtlich
zugunsten des Ports gewählt:

- gezählt werden nur Gewichtslesezugriffe: kein FP16-`lm_head`, kein KV-Cache,
  kein Draft-Modell, kein All-Reduce;
- theoretische Bandbreite laut README;
- 100 % Akzeptanz, also 8 Token je Target-Forward bei DFlash2 mit `n=7`.

NVFP4 rechnet mit 4,5 bit je Gewicht (E2M1 plus eine FP8-Skala je 16 Werte).
Das 2 × 2080-Ti-Profil `qwen38-27b/w4a16/dflash2-fp8kv-1x262K-text-image.env`
setzt `MODEL_VARIANT=nvfp4`, passend zur README.

| Route (README) | Referenz Decode | Bytes je Forward ≥ | Bandbreite | Forwards/s ≤ | Obergrenze tok/s | Obergrenze / Referenz | 3 × Referenz |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 × 2080 Ti, NVFP4, 1 × 262K | 220 | 15,19 GB | 1 232 GB/s | 81,1 | 649 | **2,95 ×** | 660 |
| 4 × T10, NVFP4, Concurrency 1 | 304 | 15,19 GB | 1 613 GB/s | 106,2 | 850 | **2,80 ×** | 912 |
| 4 × T10, FP8, 1 × 262K | 211 | 27,00 GB | 1 613 GB/s | 59,7 | 478 | **2,27 ×** | 633 |

Selbst unter diesen unrealistisch günstigen Annahmen liegt 3 × auf allen drei
dichten Routen über der Bandbreitengrenze. Reale Effekte wie `lm_head`,
KV-Lesezugriffe, Draft-Kosten, Akzeptanz unter 100 % und erreichbare statt
theoretischer Bandbreite senken die Grenze weiter.

**Prefill.** 2 × 2080 Ti mit 1 370 tok/s bei 4K bedeutet mindestens
2 × 27 · 10⁹ FLOP je Token, also 74 TFLOPS. Das sind 32,5 % der in der README
genannten 227,7 TFLOPS, die für FP16-Akkumulation gelten. 3 × wären
222 TFLOPS, also 97,5 % des theoretischen Spitzenwerts. Akkumulieren die GEMMs
in FP32, rechnet GeForce-Turing nur mit halber Rate; 3 × läge dann bei 195 %.
Auf 4 × T10 (Tesla, ohne Halbierung) entsprächen 3 × etwa 67 % des
Spitzenwerts. Das ist rechnerisch nicht ausgeschlossen, verlangt aber, dass
die Referenz im Prefill zu zwei Dritteln untätig ist, obwohl dort große GEMMs
laufen.

**MoE-Routen** (Qwen4-35B-A3B, Qwen3.6-35B-A3B, Inkling 2 Mini, NemoChonk,
Flash Next): Aus README-Daten allein lässt sich keine Grenze ziehen, weil die
Expertenaktivierung beim Verify nicht dokumentiert ist. Der Host-Anteil ist
dort wegen der kleinen aktiven Parameterzahl vermutlich höher. Das muss mit
`nsys` auf Zielhardware gemessen werden: GPU-Busy-Anteil je Decode-Schritt.

**Fazit:** Für die dichten Qwen3.8-27B-Routen ist „mindestens 300 % Durchsatz“
bei identischen Kerneln physikalisch nicht erreichbar. Das Abnahmekriterium
ist in dieser Form nicht erfüllbar.

**Zusätzliches Risiko bei exakter Token-Parität.** Die Referenz nutzt
`torch.compile` und Inductor. Die dabei erzeugten Triton-Fusionskernel
entstehen zur Laufzeit und würden im Port ersetzt. Schon eine Abweichung um
1 ULP kann bei Greedy über lange Sequenzen den Argmax kippen. Exakte
Token-Gleichheit über 50 Prompts ist nur realistisch, wenn diese Kernel
bitgleich übernommen werden, zum Beispiel als vorab exportierte cubins. Das
gehört ins Inventar.

## 5. Umfang der validierten Routen (`0.3.x`)

Ausgezählt aus `profiles/**/*.env`:

- **71 validierte und 11 experimentelle Profile.** Hardware: 2 × 2080 Ti (29),
  2 × T10 (13), 4 × T10 (28), 8 × T10 (1).
- **6 Modellfamilien:** Inkling 2 Mini (25), Qwen3.8-27B (25),
  Qwen4-35B-A3B (12), NemoChonk-Nano-95B-A7B (6), Qwen3.6-35B-A3B (2),
  Qwen3.8-Flash-Next (1). Experimentell: DeepSeek V4.1 GGUF, Flash Next GGUF,
  Loop, DCP1, MoE-Top-K.
- **Spekulatives Decoding:** DFlash/DFlash2 (41), MTP (17), DSpark (9),
  keines (15). DSpark fehlt in der Umfangsliste des Auftrags.
- **KV-Formate:** FP8 (58), FP16 (9), NVFP4-KV (7), `fp8_ds_mla` (2),
  `nvfp4_ds_mla` (1), TurboQuant `turboquant_4bit_nc` (2) und
  `turboquant_k8v4` (3). Ein reines INT8-KV gibt es nicht; TurboQuant ist hier
  4 bit beziehungsweise K 8 bit / V 4 bit.
- **Gewichte:** NVFP4, FP8, W4A16 (INT4, AutoRound/compressed-tensors),
  W8A16, MXFP8 + MXFP4 (NemoChonk), `inkling2`-eigenes Format, GGUF
  (experimentell).
- **Parallelität:** TP2, TP4, TP8 (Flash Next), PP4 (alle NemoChonk-Profile),
  DCP (Qwen4). Der Auftrag nennt nur TP2 und TP4. Damit fielen Flash Next und
  NemoChonk heraus.
- **Multimodal:** 59 von 82 Profilen haben Text und Bild als Eingabe. Die
  Vision-Encoder gehören also zum heißen Pfad.
- **Laufzeit-Codegenerierung:** rund 80 `@triton.jit`-Kernel in den
  Fork-Overlays (22 Dateien), etwa 643 in Upstream-vLLM (gezählt im `0.2.x`-Baum,
  237 Dateien), dazu Inductor-Kernel aus `torch.compile`. FlashInfer
  kompiliert ebenfalls zur Laufzeit per JIT. Auch das ist eine Kategorie
  „zur Laufzeit erzeugt“.
- **Startmodi** (`launcher.sh`, `apply_mode`): `normal`, `fast` und
  `aggressive` setzen `ENFORCE_EAGER=0`, `safe` setzt `ENFORCE_EAGER=1`.
  Weitere modusabhängige Schalter sind noch nicht vollständig erfasst.

## 6. Fragen zur Freigabe

1. **Referenzlinie:** Gilt `0.3.x` / v0.3.6 (aktuell, Docker-Overlay auf
   Upstream-Nightly) oder `0.2.x` / v0.2.2-post3? Die Struktur aus dem Auftrag
   passt zu `0.2.x`. Modelle und Routen unterscheiden sich zwischen den
   Linien.
2. **Zielhardware:** Über welchen Rechner bekomme ich Zugriff auf die
   dokumentierten GPUs, zum Beispiel per SSH? Ohne ihn gibt es keinen Trace,
   keine Baseline und keine Paritätstests.
3. **300-%-Kriterium:** Wie soll es neu gefasst werden? Vorschläge:
   - (a) Durchsatz mindestens gleich der Referenz. Zusätzlich messbare Ziele
     für Host-CPU je Token, Startzeit, TTFT und Speicher-Overhead, deren Werte
     nach der `nsys`-Messung festgelegt werden.
   - (b) 300 % nur für Routen, deren gemessene GPU-Leerlaufzeit mindestens
     2/3 beträgt.
   - (c) Vorhaben nicht weiterführen.
4. **Umfang:** Mit welcher Route soll begonnen werden? Vorschlag: eine Familie
   durchgehend, etwa Qwen3.8-27B NVFP4 mit TP2. Sind TP8, PP4 (und damit
   NemoChonk und Flash Next) sowie DSpark draußen? Soll der vorhandene
   Upstream-`vllm-frontend-rs` übernommen statt neu geschrieben werden?

## 7. Entscheidungen (2026-12-19)

| Frage | Entscheidung |
| --- | --- |
| Referenzlinie | zuerst `0.3.x` / v0.3.6 gewählt. Das v0.3.6-Image gibt es in der Registry nicht („manifest unknown“). Daher geändert auf `v0.3.5-post8`, das als Image `vllm-2080ti:0.3.5-post8-vllm0.34.0` auf dem Zielrechner liegt (vLLM 0.34.0, torch 2.14.0+cu130, Triton 3.8.0, CUDA 13.0) |
| Zielhardware | `ki-rig`: 2 × RTX 2080 Ti 22 GB (CC 7.5, NVLink), Treiber 580.196.07, 12 CPU-Kerne, 15 GiB RAM |
| Checkpoint | vorhandenes `Qwen4-35B-A3B-UNCENSORED-NVFP4` mit Draft `Qwen4-35B-A3B-Dflash2`, kein Download |
| Leistungsgrenze | 260 W je Karte während der Messung (Standard; im Betrieb setzt der Host 170 W) |
| Durchsatzziel | Ersetzt „≥ 300 %“: Durchsatz je Route mindestens gleich der Referenz (Parität). Dazu Ziele für Host-CPU-Zeit je Token, Startzeit, TTFT und Speicher-Overhead; deren Werte werden nach der `nsys`-Messung festgelegt |
| Erster Umfang | Qwen4-35B-A3B |
| Phasenplan | am 2026-12-19 freigegeben, alle fünf Freigabefragen wie vorgeschlagen |
| Host-RAM | `ki-rig` bleibt bei 16 GB (15 GiB nutzbar), kein Ausbau. Alle Messungen und Builds laufen mit dieser Grenze |
| Kernelbibliotheken | vLLM `_C`/`_moe_C` und der Humming-Launcher werden aus dem Image geladen statt neu gebaut (bitgleich, kein Python nötig). Rust stable und CMake dürfen in `~/rustport/toolchain` auf `ki-rig` installiert werden, Crates von crates.io |
| GPU-Nutzung | `llama-swap` läuft im Betrieb und belegt beide GPUs. Messungen und GPU-Tests nur in freigegebenen Zeitfenstern, bei 260 W und gestopptem `llama-swap` |

**Qwen4-35B-A3B-Routen** (12 Profile, alle DFlash2 mit `n=7`):

| Hardware | Gewichte | KV | Parallelität | Profile |
| --- | --- | --- | --- | ---: |
| 2 × 2080 Ti | NVFP4 (`modelopt_mixed`) | FP8 | TP2 | 4 (1 × 1M … 4 × 262K) |
| 2 × T10 | INT4 W4A16 (`compressed-tensors`) | FP8 | TP2 | 1 (1 × 420K) |
| 2 × T10 | NVFP4 (`modelopt_mixed`) | NVFP4 | TP2 | 1 (1 × 208K) |
| 4 × T10 | FP8 | FP8 | TP4, DCP2 | 3 (1 × 850K … 3 × 200K) |
| 4 × T10 | NVFP4 (`modelopt_mixed`) | FP8 | TP4, DCP2 | 3 (1 × 1M … 4 × 262K) |

Welche TP2-Route zuerst kommt, hängt von der GPU-Ausstattung des
Zielrechners ab. Die 4 × T10-Routen brauchen zusätzlich Decode Context
Parallelism (DCP2). Laut Overlay-Dateien in `docker/sm75/qwen4/` hängen an
Qwen4 außerdem QSA-Attention, die Engram-Tabelle (Platzierung im RAM oder auf
SSD), GDN/FlashQLA, Humming-NVFP4-MoE und ein Vision-Encoder. Das bestätigt
oder widerlegt erst der Trace.

Ob der Upstream-`vllm-frontend-rs` übernommen wird, ist nicht entschieden.
Der Vorschlag steht in [ARCHITECTURE.md](ARCHITECTURE.md), Abschnitt 4.
Gemessen wurde die Route 2 × 2080 Ti, NVFP4, FP8-KV, 1 × 1M. Die Trace-Ergebnisse
bestätigen QSA, Engram (`disk_offload`), GDN/FlashQLA, Humming-NVFP4-MoE und den
Vision-Encoder ([INVENTORY.md](INVENTORY.md)).

## 8. Was ohne Zielhardware möglich ist

- `ARCHITECTURE.md`: Vergleich von tch-rs, cudarc mit eigener Tensor-Schicht
  und candle nach den Kriterien des Auftrags. Wichtiger Punkt dabei: Die
  bestehenden Kernel sind PyTorch-Extensions mit `at::Tensor`-Schnittstellen
  (`TORCH_LIBRARY`). Ohne libtorch braucht jeder Kernel einen C-Shim.
- Statisches Inventar aus Quelltext und Image-Inhalt, klar gekennzeichnet als
  „nicht durch Trace bestätigt“, plus Tracing- und Messverfahren, die auf der
  Zielhardware nur noch ausgeführt werden müssen.

## 9. Nachtrag nach der Messung auf `ki-rig`

Die Messung ersetzt zwei Annahmen aus Abschnitt 4:

1. **Graph-Modus.** Im Standardmodus `fast` nutzt die Route `FULL_DECODE_ONLY`, nicht
   FULL_AND_PIECEWISE. Prefill läuft eager. Die vollständige Zuordnung von Modus zu Graphen,
   Kompilierung und SM75-Tuning steht in [INVENTORY.md](INVENTORY.md), Abschnitt 1.
2. **Referenzdurchsatz.** Gemessen sind auf 2 × 2080 Ti, NVFP4, FP8-KV, 1 × 1M, DFlash2 n=7, 260 W:
   - Decode 416,5 tok/s (4K/128), 408,8 tok/s (32K/512) und 443,8 tok/s (128/2048)
   - Prefill 6 545 tok/s (4K) und 5 769 tok/s (32K)

   Die Bandbreiten-Obergrenze aus Abschnitt 4 (649 tok/s) liegt damit nur 1,46 × über der
   Referenz, nicht 2,95 ×.

3. **torch.compile.** Die Referenz kompiliert in keinem Modus mit torch.compile. Die Engine meldet
   `CompilationMode.NONE`, und kein Lauf erzeugt Inductor-Kernel. `aggressive` nutzt
   FULL_AND_PIECEWISE-Graphen ohne Kompilierung.

   Das Paritätsrisiko durch Inductor-Fusionskernel aus Abschnitt 4 entfällt damit für diese Route.
   Für die handgeschriebenen Triton-Kernel bleibt es bestehen: 63 Kernel, Vorschlag je Kernel in
   [INVENTORY.md](INVENTORY.md), Abschnitt 7.3.

Direkt gemessen ist der Host-Anteil im Decode:
- GPU-Lücken zwischen den Forward-Schritten: 8,4 % der Wandzeit
- Bei gleichen Kerneln höchstens ≈ 1,09 × Decode-Gewinn
- Prefill: GPU zu 91–97 % belegt

Die Entscheidung für Parität plus Host-Ziele (Abschnitt 7) ist damit durch Messwerte gedeckt.
Die vorgeschlagenen Zielwerte stehen in [PHASENPLAN.md](PHASENPLAN.md).

Messbedingung: `ki-rig` hatte bei dieser Messung 15 GiB RAM. In den Modi `safe` und `normal`
beendete der Kernel beim Export des Profilfensters p3 (1 024 Decode-Token) je einen Worker per
OOM. Die Wiederholung lief mit 256 Token in p3; die abgebrochenen Läufe liegen als
`failed-*-oom` neben den gültigen.
