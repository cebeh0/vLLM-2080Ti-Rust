<!--
SPDX-License-Identifier: Apache-2.0
Rust-Port von vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
basierend auf Upstream-vLLM (github.com/vllm-project/vllm, Apache-2.0).
-->

# Python-Baseline der Referenz (Phase 0)

Stand: 2026-12-19. Gemessen auf `ki-rig` mit der Referenz `v0.3.5-post8`. Diese Werte sind die
Vergleichsbasis für den Port. Die Messung erfolgt mit denselben Skripten und derselben Last.

## 0. Bedingungen

| Punkt | Wert |
|---|---|
| Hardware | 2 × RTX 2080 Ti 22 GB (CC 7.5), NVLink NV2, Treiber 580.196.07, 12 CPU-Kerne, 15 GiB RAM, Linux 7.0.0 |
| Leistungsgrenze | 260 W je Karte (gemessen max. 265 W). `llama-swap` gestoppt, beide GPUs vor dem Start < 300 MiB belegt |
| Referenz | Produktiv-Checkout `/opt/ki-server/vLLM-2080Ti-Definitive-0.3.5-post8` (Commit `e2682f08c7`), Image `vllm-2080ti:0.3.5-post8-vllm0.34.0` (vLLM 0.34.0, torch 2.14.0+cu130) |
| Route | `2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-1x1M-text-image.env`, Modell `Qwen4-35B-A3B-UNCENSORED-NVFP4`, Draft `Qwen4-35B-A3B-Dflash2` (n=7), FP8-KV, 1 × 1 048 576 Token, TP2 |
| Start | `launcher.sh` mit `NON_INTERACTIVE=1`, Modus `fast` (Standard), wie im Produktivbetrieb |
| Last | `/v1/completions` per Streaming nach der Methode von `tools/profile_request.py`. Details: Prompt-Token-IDs mit `--repeat-text " 1 2 3 4"`, `ignore_eos`, Temperatur 0, `return_token_ids`, eindeutige Prompt-Variante je Anfrage (kein Prefix-Cache-Treffer). Bildanfrage über `/v1/chat/completions` mit 448 × 224-PNG |
| Kennzahlen | Prefill = Prompt-Token / TTFT. Decode = (Completion-Token − erstes Paket) / Lieferzeit. Server-CPU aus `/proc/<pid>/stat` aller Serverprozesse vor und nach der Anfrage |
| Skripte | `docs/rust-port/phase0/measure.sh`, `bench_client.py`, `analyze.py` |

Zur Einordnung:
- Die Messmethode erzeugt eine synthetische Fortsetzung mit hoher Draft-Akzeptanz. In echten Aufgaben liegt der Decode-Durchsatz deutlich niedriger; die Fork-Dokumentation nennt 34–46 % Akzeptanz (siehe INVENTORY.md, Abschnitt 9).
- Für den Paritätsvergleich gilt das für Referenz und Port gleichermaßen.

## 1. Referenzwerte, Modus `fast` (Lauf `r1-baseline-fast`, ohne Trace und Profiler)

| Last | Prompt / Ausgabe | n | Prefill tok/s (Median, Spanne) | Decode tok/s (Median, Spanne) | TTFT (Median) | Server-CPU je erzeugtem Token |
|---|---|---:|---|---|---:|---:|
| Aufwärmen | 4 096 / 128 | 1 | 4 142 | 382,0 | 0,989 s | 28,1 ms |
| 4K | 4 096 / 128 | 3 | **6 545** (6 497–6 547) | **416,5** (415,9–416,7) | 0,626 s | 21,9 ms |
| 32K | 32 768 / 512 | 3 | **5 769** (5 717–5 776) | **408,8** (407,3–410,9) | 5,680 s | 40,9 ms |
| kurz | 128 / 16 | 5 | 1 163 (182–1 167) | **436,8** (436,0–437,1) | 0,110 s | 38,3 ms |
| lang | 128 / 2 048 | 1 | 1 087 | **443,8** | 0,118 s | **7,04 ms** |
| Bild | 388 / 38 (EOS) | 1 | 630 | 267,5 | **0,406 s** | 38,2 ms |

- Alle Text-Antworten geben die erwartete Wiederholung „1 2 3 4 …“ zurück.
- Die Bildantwort benennt beide Formen des Testbilds korrekt.
- Die erste kurze Anfrage hat 182 tok/s Prefill; der Median lässt diesen Ausreißer außen vor.

**Wiederholung:** Lauf `r6-baseline-fast-rss` (gleiche Bedingungen, zusätzlich RSS-Abtastung) ergibt:

| Last | Prefill tok/s | Decode tok/s | Weitere Werte |
|---|---:|---:|---|
| 4K | 6 521 | 415,8 | |
| 32K | 5 747 | 408,7 | |
| kurz | | 440,3 | |
| 128 / 2 048 | | 443,0 | 7,04 ms Server-CPU je Token |
| Bild | | 206,7 | TTFT 0,532 s |

Start 172,9 s, VRAM-Spitze 21 380 / 21 382 MiB. Text-Lasten und CPU-Kosten reproduzieren `r1` innerhalb von 0,4 %. Die Bildlast schwankt dagegen deutlich: TTFT 0,406 s gegenüber 0,532 s, Decode 267,5 gegenüber 206,7 tok/s, bei n = 1 je Lauf. Für Bild-Ziele sind deshalb mehrere Wiederholungen nötig.

**Gegenprobe:** Der CHANGELOG des Forks (`v0.3.5-post4`, Community-Messung, Profil 2 × 512K NVFP4) nennt:
- 6 261 / 434 tok/s bei 4K/128
- 5 710 / 435 tok/s bei 32K/512

Die eigenen Werte (1 × 1M, 260 W) liegen im selben Bereich.

## 2. Speicher

| Größe | Wert | Quelle |
|---|---|---|
| VRAM-Spitze während der Last | 21 380 MiB (GPU 0) / 21 382 MiB (GPU 1) | `nvidia-smi`, 1-s-Abtastung |
| Gewichte je GPU | 12,85 GiB | Server-Log „Model loading took“ |
| KV-Cache je GPU | 6,66 GiB → 1 130 528 Token (1,08 × max. Kontext) | Server-Log |
| CUDA-Graph-Pool | 0,09 GiB für Ziel und DFlash2-Draft zusammen; die Schätzung vor dem Anlegen des KV-Caches waren 0,12 GiB (berichtigt am 2026-12-23: Beide Zahlen standen hier als Ziel und Draft) | Server-Log, „CUDA graph pool memory“ |
| Host-RAM (RSS), Summe der Serverprozesse | 5 932 MiB im Betrieb nach allen Lasten; Spitzen (`VmHWM`) siehe unten | Lauf `r6-baseline-fast-rss`, `/proc/<pid>/status` je Anfrage |

RSS je Serverprozess (Lauf `r6-baseline-fast-rss`, `fast`, Prozesse im Container):

| Prozess | RSS nach Aufwärmen | RSS nach allen Lasten (Bild zuletzt) | Spitze `VmHWM` |
|---|---:|---:|---:|
| API-Server | 687 MiB | 707 MiB | 1 697 MiB |
| EngineCore | 908 MiB | 913 MiB | 1 099 MiB |
| Worker_TP0 | 2 023 MiB | 2 157 MiB | 4 743 MiB |
| Worker_TP1 | 2 021 MiB | 2 155 MiB | 4 722 MiB |
| resource_tracker | 2 MiB | 2 MiB | 12 MiB |
| **Summe** | 5 641 MiB | 5 934 MiB | 12 273 MiB (Summe der Einzelspitzen) |

Die Spitzen der Worker entstehen beim Start. Das Laden der Gewichte und das Profiling laufen vor der ersten Anfrage. Der Modellordner umfasst 47,7 GB, also ein Vielfaches des RAM.

## 3. Start

| Lauf | Triton/FlashInfer-Cache | Python-Trace | Zeit bis `/health` |
|---|---|---|---:|
| `r1-baseline-fast` (Produktiv-Checkout) | warm | nein | **167,0 s** |
| `r2-trace-fast` (Kopie, erster Lauf) | leer | ja | 386,8 s |
| `r3-trace-safe` | warm | ja | 168,4 s |
| `r4-trace-aggressive` | warm | ja | 176,8 s |
| `r5-trace-normal` | warm | ja | 173,3 s |

Ein kalter Start ohne Trace ist am 2026-12-27 nachgemessen: 381, 335 und 332 s, mit 64 GB RAM ([BEFUND-PHASE6.md](BEFUND-PHASE6.md) §24.5).

Ablauf in `r1`, Zeiten ab Containerstart:

| Abschnitt | Dauer | Anmerkung |
|---|---:|---|
| Container, Python-Importe bis zur Argumentauswertung | 12 s | |
| API-Server-Konfiguration, Start von EngineCore | 11 s | |
| Start der Worker, Initialisierung von NCCL, Custom-AR und FlashInfer-IPC | 12 s | |
| Laden der Gewichte | **82,6 s** | 15 GiB RAM; die geladenen Gewichte (2 × 12,85 GiB) passen nicht vollständig in den Seitencache |
| Draft-Gewichte, Nachbearbeitung | 11 s | „Model loading took … 95,4 s“ |
| Profiling, KV-Cache, Triton-Warmup, Graph-Capture | 14,6 s | „init engine … 14,62 s“ |
| EngineCore nach der Initialisierung | 10 s | im Log nicht weiter aufgeschlüsselt; zu Beginn Warnung „Using a slow tokenizer“ |
| API-Server: Routen, Parser | 8 s | |
| bis `/health` | ≈ 4 s | |

Humming baut seine 25 NVRTC-Cubins bei jedem Start neu, weil der Cache im Container unter `/tmp`
liegt (INVENTORY.md, Abschnitt 7). Der Anteil am Start ist aus dem Log nicht abgrenzbar.

## 4. Host-CPU

Server-CPU-Zeit der Last 128 / 2 048 (4,73 s Wandzeit):

| Prozess | CPU-Zeit |
|---|---:|
| API-Server | 0,08 s |
| EngineCore | 4,75 s |
| Worker_TP0 | 4,82 s |
| Worker_TP1 | 4,76 s |
| Summe | 14,41 s = 3,05 Kerne |

EngineCore und beide Worker liegen je bei rund einem vollen Kern, obwohl die GPU den Takt vorgibt: Sie warten aktiv. Je erzeugtem
Token kostet das 7,04 ms Server-CPU. Wie viel davon die GPU tatsächlich bremst, zeigt
INVENTORY.md, Abschnitt 9: Host-Lücken machen im Decode 8,4 % der Wandzeit aus.

## 5. Modi im Vergleich (Trace-Läufe)

Gemessen in den Trace-Läufen außerhalb der Profiler-Fenster, aber mit aktivem Python-Trace
(`sys.monitoring`).

Der Trace kostet Durchsatz. In `fast` liegt `r2` gegenüber `r1` so:

| Last | `r2` gegenüber `r1` |
|---|---|
| 4K-Decode | 385,8 statt 416,5 tok/s |
| Bild-Decode | 208,1 statt 267,5 tok/s |
| 32K | gleich |
| 128 / 2 048 | gleich |

Die Tabelle eignet sich deshalb für den Vergleich der Modi untereinander, nicht als Referenzwert.

| Modus | 4K Prefill | 4K Decode | 32K Prefill | 32K Decode | 128/2048 Decode | Bild TTFT | Server-CPU je Token (128/2048) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fast` (`r2`) | 6 727 | 385,8 | 5 756 | 408,6 | 442,6 | 0,449 s | 7,07 ms |
| `aggressive` (`r4`) | 3 580 | 410,1 | 3 417 | 401,0 | 436,5 | 0,259 s | 7,14 ms |
| `normal` (`r5`) | 3 639 | 281,4 | 3 414 | 305,3 | 303,6 | 0,262 s | 10,17 ms |
| `safe` (`r3`) | 3 635 | 86,2 | 3 398 | 92,6 | 91,7 | 0,279 s | 33,26 ms |

Einordnung:
- **Prefill:** Nur `fast` erreicht den hohen Prefill-Wert. Nur dort schaltet der Launcher das SM75-Tuning ein. Damit laufen eigene QSA-Prefill-Pfade des Forks (WMMA-CUDA ab langen Kontexten, kurzer Triton-Pfad bis 4 096) und eine andere GDN-Kernelvariante. Die anderen Modi nutzen den allgemeinen Triton-QSA-Kernel (INVENTORY.md, Abschnitte 1 und 6).
- **Decode:** Die Werte folgen dem Graph-Modus:
  - volle Decode-Graphen (`fast`, `aggressive`): ≈ 400–440 tok/s
  - PIECEWISE (`normal`): ≈ 280–305 tok/s
  - eager (`safe`): ≈ 90 tok/s
- **Bild-TTFT:** `fast` ist hier am langsamsten (0,45 s gegenüber 0,26–0,28 s). Die Ursache ist nicht untersucht.

VRAM-Spitze in den Trace-Läufen (mit Profiler): 21 396–21 470 MiB, also bis 90 MiB über `r1`.

## 6. Offene Messungen

`ki-rig` bleibt bei 16 GB RAM (Entscheidung vom 2026-12-19). Die Werte oben bleiben damit die Referenz.

RSS ist gemessen (Abschnitt 2, Lauf `r6-baseline-fast-rss`).

Nachgemessen in Phase 6, Baustein 18 ([BEFUND-PHASE6.md](BEFUND-PHASE6.md) §24), inzwischen mit 64 GB RAM:
- **Kalter Start ohne Python-Trace** (leerer Triton- und FlashInfer-Cache).
- **Bildlast mit mehreren Wiederholungen**, weil n = 1 je Lauf um 30 % schwankt.

Dauerhaft nicht messbar auf dieser Hardware:
- Das Profilfenster p3 für `safe` und `normal` bleibt bei 256 statt 1 024 Decode-Token. Mit 15 GiB RAM beendet der Kernel beim Export längerer Fenster einen Worker per OOM.
- Der Checkpoint passt nicht in den Seitencache. Das Laden der Gewichte ist deshalb immer plattengebunden, bei Referenz und Port gleichermaßen.
