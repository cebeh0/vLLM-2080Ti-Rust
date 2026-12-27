<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

# Phase 6 – DFlash2, CUDA-Graphen, Startmodi: Plan

Stand: 2026-12-23. Der Nutzer hat den Plan am 2026-12-23 mit allen Vorschlägen freigegeben und am 2026-12-24 zwei Fragen aus Baustein 1 entschieden (Abschnitt 9). Der Plan entstand ohne GPU-Läufe. Grundlage sind:
- der Code der Referenz v0.3.5-post8 (Python-Quellen aus dem Image `vllm-2080ti:0.3.5-post8-vllm0.34.0`, Pfade unten relativ zum Paket `vllm/`);
- `launcher.sh`, `tools/docker_runtime.sh` und `profiles/` am Tag `v0.3.5-post8`;
- Konfiguration und Tensorliste des Draft-Checkpoints `Qwen4-35B-A3B-Dflash2`, auf ki-rig gelesen;
- die Serverlogs und Kernel-Rezepte der vier Modi aus Phase 0 und 1 (Route 1×1M).

Die Zeilenangaben stammen aus eigener Durchsicht und drei Durchsichten mit Hilfsagenten. Die tragenden Aussagen sind gegengelesen, der Rest ist in Baustein 1 nachgeprüft ([BEFUND-PHASE6.md](BEFUND-PHASE6.md), §1). Was nur erschlossen ist, steht als „erschlossen“ da.

## 1. Umfang

Laut [PHASENPLAN.md](PHASENPLAN.md):
- DFlash2 mit 7 Drafts, CUDA-Graphen über `at::cuda::CUDAGraph`, die Modi `fast`, `normal`, `aggressive` und `safe`;
- Parität und Durchsatz gegen die validierte Route je Modus;
- Nachweis der Host-Zielwerte.

Übertrag aus früheren Phasen:
- **Phase 3:** NVFP4-KV in der Einstellung, die der Launcher zulässt (`fast`, DFlash2), mit Kurz-Prefill und WMMA-Weg; Nullen beim Aufwärmen; Humming-Tabellen der übrigen Modi.
- **Phase 4:** DFlash2 mit DCP, die Decode-Teilung des Indexers über das DCP-Paar, die Einstellungen, die TP4 nur in `fast` hat.
- **Phase 5:** Nachkopie der Zustände mit Spec-Decode; Scheduler-Vergleich mit DFlash2 und der Schwelle für lange Prefills.

Nicht in Phase 6:
- der Launcher (Phase 7);
- MTP als Draft-Verfahren. Alle 12 Profile im Umfang nutzen DFlash2; die MTP-Gewichte bleiben ungeladen;
- Spielarten, die kein Profil des Zielmodells einschaltet: `draft_sample_method=probabilistic`, adaptive und blockweise Verifikation, Watermarking. Der Port weist sie ab.

**Wo der Port heute steht** (Leistungstest des Launchers, 4 096/128, 1×1M, 260 W, Prefill / Decode in Token/s, [STATUS.md](STATUS.md)):

| Einstellung | Prefill | Decode |
|---|---:|---:|
| Port, `safe` ohne Draft | 3 428 | 50,9 |
| Referenz, `safe` ohne Draft | 3 433 | 13,3 |
| Referenz, `fast` ohne Draft | 3 409 | 87,4 |
| Referenz wie ausgeliefert, `fast` mit DFlash2 | 6 144 | 412,7 |

Beide Lücken schließen sich erst in `fast` mit DFlash2: der Decode durch Graphen und Drafts zusammen, der Prefill durch Rechenwege, die der Launcher nur in dieser Kombination einschaltet (§2.6).

## 2. Was die Referenz tut

### 2.1 Modi

Der Launcher übersetzt den Modus so (`launcher.sh:507-534, 5003-5013, 5305-5333, 5490-5512`):

| Modus | Ziel | Draft | Sonderwege (`QWEN4_SM75_TUNING`, `--enable-hc-sp`) |
|---|---|---|---|
| `safe` | eager | eager | nein |
| `normal` | PIECEWISE | eager | nein |
| `fast` (Vorgabe) | FULL, nur Decode | FULL | ja |
| `aggressive` | FULL und PIECEWISE | FULL | nein |

- **Kein torch.compile in irgendeinem Modus.** Qwen4 steht in der Liste der „breakable“ Architekturen, das erzwingt `CompilationMode.NONE` (`config/vllm.py:99-137, 813-837`; in den Serverlogs aller Modi bestätigt). PIECEWISE heißt deshalb: eine gewöhnliche Aufnahme, die an markierten Stellen unterbrochen wird. Das ist ohne Python nachbaubar.
- **NVFP4-KV** lässt der Launcher nur mit `fast` und DFlash2 n = 7 zu (`launcher.sh:6634-6650`).
- **Messung aus Phase 0** (1×1M, DFlash2 in allen Modi, Läufe mit Trace, 4 096/128, Prefill / Decode in Token/s): `fast` 6 727 / 385,8, `aggressive` 3 580 / 410,1, `normal` 3 639 / 281,4, `safe` 3 635 / 86,2 ([BASELINE.md](BASELINE.md) §5). Die Prompts dieses Tests sind für den Draft fast vollständig vorhersagbar (rund 8 Token je Schritt). Auf echten Aufgaben nennt die Doku des Forks 34 bis 46 % angenommene Drafts (`docs/nvfp4-marlin-fp16-overflow.md`, 4 × T10).

### 2.2 Ein Decode-Schritt mit DFlash2

1. **Plan:** Der Scheduler plant im Dauerbetrieb 8 Token je Anfrage: das letzte Token und 7 Platzhalter für Drafts. Er kennt die Drafts nicht; sie bleiben auf der GPU (`v1/core/sched/scheduler.py:898-916`, `async_scheduler.py:18-41`).
2. **Eingaben:** Kernel setzen das letzte Token und die 7 Drafts ein. Positionen und Längen kommen aus einem Zähler auf der GPU (`v1/worker/gpu/input_batch.py:418`, `model_runner.py:1460-1665`).
3. **N-Gramm-Zeilen (PLE):** Der Host wartet auf die IDs samt Drafts, liest die Zeilen und kopiert sie auf die GPU (`models/qwen4_exp/nvidia/ngram_embedding.py:864-890`). Ein Wartepunkt je Schritt bleibt also auch in der Referenz.
4. **Forward** über 8 Zeilen je Anfrage, daraus 8 Logit-Zeilen.
5. **Verifikation** im Rejection-Sampler für den ganzen Batch, auch für Prefill-Zeilen (`model_runner.py:1751-1763`).
6. **Zustände** nachziehen (§2.4), dann erzeugt der Draft in einem einzigen Durchlauf die nächsten 7 Token.
7. **Rückweg:** Der Scheduler zieht die abgelehnten Token von berechneten Token und Platzhaltern ab (`scheduler.py:2439-2457`). Zu diesem Zeitpunkt ist der nächste Schritt schon geplant, seine Zahlen sind bis dahin Obergrenzen.

Sonderfälle: Nach dem letzten Prefill-Chunk wird sofort gedraftet. Bleibt einer wartenden Anfrage nur 1 Token zu rechnen, füllt der Scheduler auf 8 Zeilen auf, damit der volle Graph passt (`scheduler.py:1405-1428`). Token hinter einem Stopp werden verworfen.

### 2.3 Draft und Verifikation

- **Checkpoint:** eine Datei mit 790 MB in BF16, liegt auf ki-rig, kein Download nötig. 5 Schichten, Breite 2 048, 16 Köpfe mit 2 KV-Köpfen, gleitendes Fenster 2 048, Block 8, Selector mit Rang 256 und Top-16. Embedding und `lm_head` kommen vom Ziel.
- **Eingang:** die Attention-Eingänge der Zielschichten 20, 24, 28, 32 und 36 mit allen Token (`target_layer_ids` 19 bis 35 plus eins, `models/qwen4_exp/nvidia/model.py:1162-1177`), verkettet und durch `fc` auf 2 048 projiziert. Daraus entstehen die Kontext-K/V des Drafts; durch das Netz laufen nur 8 Query-Token je Anfrage.
- **SM75-Variante** (`model_executor/models/dflash2_sm75.py`): GEMMs in FP16, Residuum in FP32 mit Skalierung und BF16-Rundung per Software, Skala je Zeile im MLP mit einem All-Gather zwischen den Rängen.
- **Auswahl:** Top-16 je Vokabelhälfte, All-Gather, nochmals Top-16, Kantenwerte, gieriger Pfad über 7 Schritte. Der Draft zieht nie zufällig, auch nicht bei gesampelten Anfragen.
- **Rejection-Sampler** (`v1/worker/gpu/spec_decode/rejection_sampler_utils.py`): Gierig zählt ein Draft, wenn er das Argmax des Ziels ist. Gesampelt zählt er, wenn die Log-Wahrscheinlichkeit des Ziels über `log(u)` liegt; `u` kommt aus Philox mit Seed und Position. Nach einer Ablehnung wird aus dem Ziel ohne das abgelehnte Token gezogen. Die Sampling-Parameter gelten je Zeile und sehen die Drafts davor.
- **Abgelehnt mit HTTP 400:** `min_p` und `logit_bias` (`sampling_params.py:1188-1201`).

### 2.4 KV-Layout, Zustände und Blockvergabe

- **DFlash2 ändert auch das Layout des Ziels.** Die Blockgröße steigt von 2 112 auf 2 304 Token, der QSA-Ring von 4 auf 12 Zeilen (`platforms/interface.py:1105-1137`; im Log: Gruppen 2304, 2304, 2304, 2304, 12, 2304, 2304). Chunk-Grenzen, Hashes und Präfix-Treffer verschieben sich. Die Goldens der Phase 5 für Block-Manager und Scheduler gelten für 2 112 und müssen für 2 304 neu entstehen.
- **GDN- und PLE-Zustand:** Der Kernel legt den Zustand nach jedem der 8 Token in einen eigenen Slot; der nächste Schritt startet aus dem Slot des letzten angenommenen Tokens. Je Gruppe und Anfrage kommen 7 Blöcke dazu (`v1/core/single_type_kv_cache_manager.py:1758-1823`). Überschreitet die angenommene Folge eine Blockgrenze, kopiert ein Kernel den Zustand genau an der Grenze nach (`v1/worker/mamba_utils.py:363`, davor `_scatter_num_accepted_kernel` in `model_states/mamba_hybrid.py:489`).
  Berichtigung zu [BEFUND-PHASE5](BEFUND-PHASE5.md) §9.6: Gebraucht wird `_scatter_num_accepted_kernel`; `_fill_num_accepted_kernel` läuft nur mit Pipeline-Parallelität.
- **QSA- und Draft-KV:** keine Rücknahme. Der nächste Schritt überschreibt die Positionen.
- **Draft-KV:** FP16, eigene Gruppe mit gleitendem Fenster im gemeinsamen Blockpool. Ein Präfix-Treffer braucht auch einen gecachten Draft-Block.
- **Schwelle für lange Prefills:** 2 560 Token bei mehr als einer Anfrage (`launcher.sh:5212-5218`).

### 2.5 CUDA-Graphen

- **Größen** (aus den Aufnahmegrößen in `config/vllm.py:2338-2753` gerechnet; für eine Anfrage in den Logs bestätigt):

| Anfragen | FULL, Ziel und Draft (Token) | PIECEWISE (Token) |
|---|---|---|
| 1 | 8 | 1, 2, 4, 8, 16 |
| 2 | 8, 16 | 1, 2, 4, dann in 8er-Schritten bis 32 |
| 3 | 8, 16, 24 | 1, 2, 4, dann in 8er-Schritten bis 48 |
| 4 | 8, 16, 24, 32 | 1, 2, 4, dann in 8er-Schritten bis 64 |

- **Welcher Schritt nutzt welchen Graphen** (`v1/worker/gpu/cudagraph_utils.py:581-642`):

| Schritt | `fast` | `normal` | `aggressive` |
|---|---|---|---|
| Decode, jede Anfrage mit 8 Token | FULL | PIECEWISE | FULL |
| Decode ungleich | eager | PIECEWISE, aufgefüllt | PIECEWISE, aufgefüllt |
| kurzer Prefill oder gemischt, bis 16 Token je Anfrage-Platz | eager | PIECEWISE, aufgefüllt | PIECEWISE, aufgefüllt |
| alles Längere | eager | eager | eager |

- **Volle Graphen:** Aufwärmlauf, dann Aufnahme; ein gemeinsamer Speicherpool für Ziel und Draft. Die Wiedergabe bekommt keine Argumente, alles steht in Puffern mit fester Adresse. **Außerhalb** des Graphen liegen Token-Einbettung, Metadaten, N-Gramm-Zeilen und Zustandskopien vorher, Logits und Sampler danach.
- **Draft-Graph:** Er enthält auch den Kontextschritt für die ersten 8 Zeilen je Anfrage. Kontextzeilen darüber (nach einem Prefill) rechnet die Referenz vorher eager (`v1/worker/gpu/spec_decode/dflash/speculator.py:187-234`). Dieselbe Matrix läuft damit in anderen Stücken als in `safe`.
- **PIECEWISE** (`compilation/breakable_cudagraph.py`): Unterbrochen wird an GDN, QSA und PLE-Faltung, gemessen 42 Teile je Graph (BEFUND-PHASE6 §2).
- **Kollektive im Graphen:** Der Custom-All-Reduce liest und schreibt die Graph-Puffer direkt; dafür tauschen die Ränge nach der Aufnahme CUDA-IPC-Handles (`distributed/device_communicators/custom_all_reduce.py:470-498, 553-575`). Für Speicher, der sich so nicht teilen lässt, kopiert die Referenz stattdessen in den vorab registrierten Puffer (`register_graph_buffers=False`).
- **Speicher:** Vor der KV-Größe schätzt die Referenz den Bedarf mit einer Probeaufnahme. In `fast` waren es 0,12 GiB geschätzt und 0,09 GiB belegt, Ziel und Draft zusammen (Serverlog `r2`). Der KV-Cache sinkt mit dem Draft auf 6,66 GiB je Karte.

### 2.6 Sonderwege von `fast`

`QWEN4_SM75_TUNING=1` setzt weitere Umgebungsvariablen (`tools/docker_runtime.sh:152-172`). Auf zwei Karten wirken (Stellen mit `nvidia/` unter `models/qwen4_exp/`):

| Weg | Wann | Stelle |
|---|---|---|
| **Kurzer QSA-Prefill** über zwei Triton-Kernel und zwei `torch.mm` | eine Anfrage, mehr als 32 Token, Kontext bis 4 096 | `models/qwen4_exp/nvidia/qsa.py:323-346`, `qsa_sm75_prefill.py` |
| **WMMA-Attention** als CUDA-Kernel des Forks | übrige Prefills | `nvidia/ops/qsa.py:799-818` |
| **Indexer mit cuBLAS**, Query-Zeilen auf die Ränge verteilt | Kontext ab 16 384 | `nvidia/ops/qsa_indexer.py:738-790` |
| **HC-Sequenzparallelität:** Jeder Rang rechnet die Hälfte der Positionen | mehr als 128 Token | `nvidia/model.py:380-507, 692-694` |
| **All-Reduce über PCIe-IPC** (FlashInfer) | genau die Formen der vollen Graphen | `distributed/device_communicators/flashinfer_pcie_ipc_all_reduce.py` |

- Das PCIe-IPC-Verfahren verlangt beim Start ein Tuning, dessen Ergebnis die Referenz in einer Datei ablegt.
- Die GDN-Einstellung mit 16 Zustandsspalten greift nur bei 4 Köpfen je Rang, also bei TP4 (`third_party/flash_linear_attention/ops/fused_sigmoid_gating.py:225-245`).
- Das Indexer-Budget von 32 MB gilt auf zwei Karten in jedem Modus. Der Port hat es schon.

## 3. Was dem Port fehlt

- **Spec-Decode ist überall fest ausgeschaltet:** `NUM_SPECULATIVE_TOKENS = 0` (`vllm-runner/src/kv_cache.rs:68`), `DECODE_QUERY_LEN = 1` (`runner.rs:79`), `MAX_DECODE_QUERY_LEN = 1` (`qsa.rs:77`); GDN und PLE kennen nur ein Token je Decode-Anfrage. Der Scheduler kann schon mehrere Token je Ausgabe annehmen, Platzhalter für Drafts fehlen. (Seit Baustein 4 plant er mit Drafts, BEFUND-PHASE6 §10. Seit Baustein 5 rechnen GDN, PLE und QSA mit acht Token je Anfrage, BEFUND-PHASE6 §11.)
- **Neu zu bauen:** Draft-Modell und Speculator (seit Baustein 6 vorhanden, BEFUND-PHASE6 §12), Rejection-Sampler (seit Baustein 7 vorhanden, BEFUND-PHASE6 §13), Draft-KV mit gleitendem Fenster (Layout und Block-Manager seit Baustein 3 vorhanden, BEFUND-PHASE6 §9), Nachkopie der Zustände (seit Baustein 5 vorhanden, BEFUND-PHASE6 §11), die Ausgabefelder und Zähler für Spec-Decode (seit Baustein 8 vorhanden, BEFUND-PHASE6 §14).
- **Graphen:** Es gibt keine Anbindung in `vllm-sys` (seit Baustein 2 vorhanden, BEFUND-PHASE6 §8). Der Forward verträgt heute keine Aufnahme:
  - Er liest die N-Gramm-Zeilen mittendrin vom Host (`vllm-model/src/ngram.rs:270-288`).
  - Eingaben und Metadaten entstehen je Schritt an neuen Adressen (`Tensor::from_slice`, `runner.rs:1060-1081`).
  - Bei Speichermangel leert der Shim den Allocator-Cache und versucht es erneut (`shim.cpp:271-279`); während einer Aufnahme geht das nicht. (Seit Baustein 2 kommt dort stattdessen der Fehler zurück.)
- **Warten kostet Kerne:** Beide Rang-Prozesse belegen je einen Kern dauernd. Bei 440 Token/s wären das rund 4,5 ms CPU je Token (eigene Rechnung). Das Ziel ist die Hälfte der Referenz, also 3,52 ms.
- **Kernel-Rezepte:** Nur 1×1M hat Rezepte für die vier Modi mit DFlash2 (297 Spezialisierungen). Die fünf anderen Routen haben nur `parity`, und Humming-Tabellen gibt es für keinen der vier Modi. Zugelassen sind auf zwei Karten 21 Kombinationen aus Route und Modus (fünf FP8-KV-Routen mit je vier Modi, NVFP4-KV mit `fast`); 17 davon brauchen einen neuen Mitschnitt. (Stand des Plans. Seit Baustein 1 haben alle 21 Kombinationen Rezepte, Kernel und Tabellen, BEFUND-PHASE6 §5.)

## 4. Paritätsreferenz

- **Referenz ist dieselbe Route im selben Modus mit DFlash2** (Abweichung A2). Bitgleich vergleichbar ist nur Spec-Decode gegen Spec-Decode: Mit 8 statt 1 Zeile ändern sich GEMM-Formen und Kernel.
- **Bis 2 048 Token Kontext:** gleiche Token und bitgleiche Logprobs unter Greedy, dazu gleiche angenommene Drafts je Schritt. Mit einer Anfrage zur Zeit wiederholt sich die Referenz in allen vier Modi selbst (BEFUND-PHASE6 §3.1), INT4 ausgenommen.
- **Darüber:** Wiedergabe mit der Blockauswahl der Referenz und Streuung nach A6. Das geht in allen vier Modi: Die Sonde zeichnet die Auswahl auch in CUDA-Graphen auf (BEFUND-PHASE6 §2).
- **Gesampelt:** exakt nur mit Seed, wie in Phase 3 entschieden. Mit Seed liefert auch die Referenz andere Token als ohne Draft.
- **Mehrere Anfragen zugleich:** Mit DFlash2 streut dort auch, was kurz ist, sobald eine lange Anfrage mitläuft. Mit nachgespielter Blockauswahl ist die Referenz bitgleich (BEFUND-PHASE6 §3.4). Solche Läufe vergleiche ich deshalb im Ganzen mit Wiedergabe, und zwar exakt und bei jeder Länge. Dazu kommt ein Lauf nur mit kurzen Anfragen, exakt und ohne Eingriff (Entscheidung zu Frage 9).
- **Blockzahl:** fest auf beiden Seiten, wie in Phase 5; Werte in BEFUND-PHASE6 §6. Die Startprüfung ist in diesen Läufen auf beiden Seiten abgeschaltet (Entscheidung zu Frage 8).

Tiefe je Route und Modus (Entscheidung zu Frage 3):

| Route | `safe` | `fast` | `normal` | `aggressive` |
|---|---|---|---|---|
| 1×1M | voll | voll | voll | voll |
| 2×524K, 3×300K | kurz | voll | kurz | kurz |
| 4×262K | voll | voll | voll | voll |
| INT4 1×420K | kurz | voll | kurz | kurz |
| NVFP4-KV 1×208K | nicht zugelassen | voll | nicht zugelassen | nicht zugelassen |

- *Voll* ist der Satz aus Phase 5: 50 Prompts, Sampling mit Seed, die Einzelanfragen über HTTP, mehrere Anfragen zugleich, wo das Profil sie zulässt, und die Bild-Chats.
- *Kurz* sind die Prompts bis 2 048 Token und, wo möglich, ein Lauf mit mehreren Anfragen zugleich.

## 5. Was auf ki-rig geht

- Alles für zwei Karten. Beide GPUs müssen frei sein, llama-swap bleibt dafür aus.
- Mitschnitte, Goldens und Paritätsläufe brauchen kein 260-W-Fenster. Die Benchmarks in Baustein 18 brauchen es und starten nur nach Freigabe.
- Echtes TP4 geht nicht. Es bleibt bei Goldens und der Simulation aus Phase 4 (Entscheidung zu Frage 4).

## 6. Bausteine

**Teil A – DFlash2 ohne Graphen (`safe`)**

1. **Inventur:** Zeilenangaben dieses Plans nachprüfen. Wiederholt sich die Referenz mit DFlash2 selbst, je Modus? Hooks für Drafts, angenommene Token und Blockauswahl, auch im Graphen. Mitschnitte der 17 fehlenden Kombinationen, daraus Rezepte, AOT-Kernel und Humming-Tabellen; für 1×1M nur die Tabellen. Feste Blockzahl für die Paritätsläufe. **Erledigt am 2026-12-24**, [BEFUND-PHASE6.md](BEFUND-PHASE6.md); die zwei Entscheidungen daraus stehen in Abschnitt 9.
2. **Probe zu den Graphen:** Anbindung von `CUDAGraph` in `vllm-sys` mit Pool und eigenem Stream. Ein kleiner Test auf zwei Rängen nimmt Triton-Kernel, cuBLAS und Custom-All-Reduce auf und spielt sie ab, mit und ohne erweiterbare Segmente. Das kommt früh, weil es entscheidet, wie Teil B aussieht (Risiko 2). **Erledigt am 2026-12-24**, [BEFUND-PHASE6.md](BEFUND-PHASE6.md) §8: Pool der Graphen in einfachen Segmenten, Eingaben des All-Reduce direkt gelesen wie in der Referenz.
3. **KV-Layout und Block-Manager:** 2 304er-Blöcke, 12er-Ring, 7 Zusatzblöcke je Zustandsgruppe, Draft-Gruppe mit gleitendem Fenster und Präfix-Caching. Goldens: der Manager der Referenz auf der CPU, wie in Phase 5. **Erledigt am 2026-12-24**, [BEFUND-PHASE6.md](BEFUND-PHASE6.md) §9.
4. **Scheduler:** Platzhalter für Drafts, Rücknahme, Auffüllen auf 8, Verdrängung mit Ausgabe im Flug, Schwelle 2 560. Goldens: Schrittfolgen des Schedulers der Referenz mit vorgegebenen Annahmen. **Erledigt am 2026-12-24**, [BEFUND-PHASE6.md](BEFUND-PHASE6.md) §10.
5. **Zielmodell mit 8 Token je Anfrage:** GDN, PLE, QSA und Indexer; Zustandsslots und Nachkopie über Blockgrenzen, mit einem gezielten Test dafür; Ausgabe der fünf Zwischenzustände. **Erledigt am 2026-12-24**, [BEFUND-PHASE6.md](BEFUND-PHASE6.md) §11.
6. **Draft-Modell:** Gewichte, SM75-Variante, Attention mit gleitendem Fenster, Kontext-K/V, Kandidaten und Pfadwahl. Goldens je Modul. **Erledigt am 2026-12-25**, [BEFUND-PHASE6.md](BEFUND-PHASE6.md) §12.
7. **Rejection-Sampler:** alle Sampling-Parameter, die der Port heute kennt, je Zeile mit Draft-Präfix; Logprobs für mehrere Token je Schritt. **Erledigt am 2026-12-25**, [BEFUND-PHASE6.md](BEFUND-PHASE6.md) §13.
8. **Runner, Engine und Frontend:** Zähler auf der GPU, Drafts ohne Umweg über den Host, mehrere Token je Schritt bis zum Detokenizer, HTTP 400 für `min_p` und `logit_bias`, Zähler in `/metrics` und `metrics.speculative_decoding` in der Antwort. Dazu die Startprüfung bei mehreren Anfragen (Entscheidung zu Frage 8). **Erledigt am 2026-12-25**, [BEFUND-PHASE6.md](BEFUND-PHASE6.md) §14.
9. **Parität in `safe`** nach §4. **Erledigt am 2026-12-25**, [BEFUND-PHASE6.md](BEFUND-PHASE6.md) §15.

**Teil B – `fast`**

10. **Schritt mit festen Adressen:** Eingaben und Metadaten in feste Puffer, N-Gramm-Zeilen und Einbettung vor den Forward. Ohne Graphen gebaut und gegen Teil A bitgleich geprüft. **Erledigt am 2026-12-26**, [BEFUND-PHASE6.md](BEFUND-PHASE6.md) §16.
11. **Volle Graphen** für Ziel und Draft: Aufwärmen, Aufnahme je Anfragezahl, Auswahl je Schritt, Teilung des Kontextschritts wie in §2.5, Graph-Speicher in der Blockzahl. **Erledigt am 2026-12-26**, [BEFUND-PHASE6.md](BEFUND-PHASE6.md) §17.
12. **Prefill-Wege:** kurzer Prefill für FP8- und NVFP4-KV, WMMA-Attention, cuBLAS-Indexer mit Teilung über die Ränge, HC-Sequenzparallelität. Goldens je Weg. **Erledigt am 2026-12-26**, [BEFUND-PHASE6.md](BEFUND-PHASE6.md) §18.
13. **All-Reduce über PCIe-IPC** samt Tuning beim Start. **Erledigt am 2026-12-26**, [BEFUND-PHASE6.md](BEFUND-PHASE6.md) §19.
14. **Warten ohne Dauerlast:** blockierende Events statt Spinnen; Latenz und CPU je Token vorher und nachher. **Erledigt am 2026-12-26**, [BEFUND-PHASE6.md](BEFUND-PHASE6.md) §20.
15. **Parität in `fast`** auf allen sechs Routen nach §4. **Erledigt am 2026-12-26**, [BEFUND-PHASE6.md](BEFUND-PHASE6.md) §21.

**Teil C – `normal` und `aggressive`**

16. **Unterbrochene Graphen:** Segmente mit Bruchstellen an GDN, QSA und PLE-Faltung, Auffüllen auf die Aufnahmegröße. **Erledigt am 2026-12-26**, [BEFUND-PHASE6.md](BEFUND-PHASE6.md) §22.
17. **Parität in `normal` und `aggressive`** nach §4. **Erledigt am 2026-12-26**, [BEFUND-PHASE6.md](BEFUND-PHASE6.md) §23.

**Teil D – Abschluss für zwei Karten**

18. **Leistungstest und Host-Zielwerte** bei 260 W, nur nach Freigabe. Dazu die bisher nicht gemessenen Größen: kalter Start, Ladezeit von libtorch, Durchsatz mit mehreren Anfragen zugleich. **Erledigt am 2026-12-27**, [BEFUND-PHASE6.md](BEFUND-PHASE6.md) §24. Offen ist ein Zielwert, das erste Token nach einem Bild außerhalb von `fast` (§24.4).
19. **Doku, Status und Abnahme** je Profil und Modus.

**Teil E – TP4 mit DCP2** (nach der Abnahme für zwei Karten, nur auf eigenen Wunsch; Entscheidung zu Frage 4)

20. Draft auf vier Rängen, Decode-Teilung des Indexers über das DCP-Paar, die DCP-Zweige der Prefill-Wege, die GDN-Einstellung aus §2.6, Speicheraufteilung der Profile. Belege wie in Phase 4: Goldens und ein simulierter Lauf.

## 7. Abnahme

- `cargo clippy -- -D warnings`, `cargo fmt --check` und `cargo test` sind grün. Kein `todo!`, `unimplemented!` oder Stub.
- **Block-Manager und Scheduler:** Schrittfolgen gleich den Goldens der Referenz, mit Annahmen, Ablehnungen, Verdrängung und Präfix-Treffern.
- **Parität je Modus** nach §4: bis 2 048 Token gleiche Token, bitgleiche Logprobs und gleiche Annahmen je Schritt; darüber Wiedergabe und Streuung nach A6. Mit mehreren Anfragen zugleich gilt die Entscheidung zu Frage 9, für INT4 bei jeder Länge die Streuung der Referenz (Entscheidung zu Frage 6).
- **Graph gegen eager im Port:** bei gleichen Formen bitgleich.
- **HTTP:** Antworten gleich bis auf IDs, Zeitstempel und Messwerte; `profile_request.py` besteht unverändert.
- **Host-Zielwerte** aus [PHASENPLAN.md](PHASENPLAN.md), der Durchsatz nach der Entscheidung zu Frage 5. Was nicht erreicht wird, dokumentiere ich mit Messwerten und frage nach.
- **Kombinationen ohne Rezept** weist der Server beim Start mit einer klaren Meldung ab, ebenso Starts mit zu kleinem KV-Cache (Entscheidung zu Frage 8).

## 8. Risiken

1. **Die Referenz wiederholt sich mit DFlash2 womöglich nicht.** Eine abweichende Annahme verschiebt alle folgenden Schritte. Gemessen in Baustein 1: Mit einer Anfrage zur Zeit tritt das nicht ein, mit mehreren schon (§4).
2. **Erweiterbare Segmente gegen Graph-Puffer.** Der Server schaltet sie seit Phase 5 ein, um den Speicherrand zu schließen. Direkt teilen lassen sich solche Puffer zwischen den Karten vermutlich nicht. Auswege: Segmente nur für den Graph-Pool abschalten, oder in den registrierten Puffer kopieren wie die Referenz in solchen Fällen. Baustein 2 misst beides. Kostet jeder Ausweg spürbar Durchsatz oder KV-Blöcke, halte ich an und frage. **Geklärt in Baustein 2:** Ein Graph-Pool in einfachen Segmenten kostet keine messbare Zeit und in der Probe weniger als einen KV-Block; Kopieren kostet rund 0,15 ms je Schritt.
3. **Stille Fehler in den Zuständen.** Ein falscher Slot nach einer Teilannahme verdirbt GDN oder PLE, ohne dass etwas abbricht. Blockgrenzen trifft es selten, deshalb der gezielte Test in Baustein 5.
4. **Obergrenze gegen echte Zählung:** Scheduler und GPU zählen verschieden, bis das Ergebnis zurück ist. Verdrängung in diesem Fenster ist der schwierigste Fall.
5. **Eingefrorene Entscheidungen:** Jede Verzweigung im Host-Code, die von Daten abhängt, steht nach der Aufnahme fest. Späte Modul-Ladevorgänge während der Aufnahme können hängen, wie in Phase 2. In der Probe von Baustein 2 trat das nicht ein (BEFUND-PHASE6 §8.4).
6. **Gleichstände im Top-16** hängen an der Reihenfolge, zweimal hintereinander.
7. **Durchsatzziele:** Mit denselben Kerneln ist höchstens das 1,09-Fache im Decode und das 1,1-Fache im Prefill drin. Der Port muss fast jeden Verlust am Host vermeiden, um „≥ Referenz“ zu erreichen.
8. **Umfang der Mitschnitte:** Fehlt eine Kernel-Variante, etwa bei gemischten Schritten mit vier Anfragen, fällt das erst im Lauf auf. Der Server meldet sie dann, statt falsch zu rechnen.

## 9. Freigabefragen und Entscheidungen

Der Nutzer hat am 2026-12-23 alle sieben Fragen wie vorgeschlagen entschieden:

- **Zu 1:** Teil A, dann B, C und D. DFlash2 wird zuerst in `safe` bitgleich.
- **Zu 2:** Referenz ist dieselbe Route im selben Modus mit DFlash2. Bis 2 048 Token exakt, darüber A6. Wiederholt sich die Referenz in einem Modus nicht, halte ich nach Baustein 1 an und lege die Messwerte vor.
- **Zu 3:** Tiefe nach der Tabelle in §4, mit allen 17 Mitschnitten.
- **Zu 4:** TP4 mit DCP2 ist Teil E nach der Abnahme für zwei Karten. Ob er gebaut wird, entscheidet der Nutzer dann.
- **Zu 5:** Port und Referenz werden am selben Tag abwechselnd gemessen, je mindestens drei Läufe. Das Durchsatzziel ist erreicht, wenn der Median des Ports höchstens 1 % unter dem der Referenz liegt, je Route in `fast`.
- **Zu 6:** Für INT4 sind `GPU_UTIL` 0,95 in den Paritätsläufen und die Streuung der Referenz als Kriterium bei jeder Länge bestätigt. Damit entfällt der Vorbehalt aus Phase 3 und 5.
- **Zu 7:** Branch `rust-port/phase6-spec-decode`, ab `1b3e5a207e`, dem Abschluss von Phase 5 (`1cbbbc9f99`) plus diesem Planentwurf. Jeder Baustein startet auf ausdrücklichen Wunsch. Seit dem 2026-12-26 laufen die Bausteine auf Wunsch ohne diese Rückfrage weiter; der Leistungstest (Baustein 18) und Teil E brauchen weiter eine eigene Freigabe.

Am 2026-12-24 kamen nach Baustein 1 zwei Entscheidungen dazu, beide wie vorgeschlagen. Vorschläge und Alternativen stehen in [BEFUND-PHASE6.md](BEFUND-PHASE6.md) §7.

- **Zu 8, Startprüfung:** Mit mehr als einer Anfrage prüft der Port wie der Launcher der Referenz, ob der KV-Cache alle Anfragen in voller Länge fasst. Er rechnet mit seiner eigenen Blockzahl und lehnt den Start ab, wenn sie nicht reicht. Die Paritätsläufe nach der Tabelle in §4 bleiben vollständig. Sie laufen mit fester Blockzahl und abgeschalteter Prüfung.
- **Zu 9, Parität mit mehreren Anfragen zugleich:** Der ganze Lauf wird mit nachgespielter Blockauswahl exakt verglichen: Schedules, Drafts, Annahmen, Token und Logprobs, bei jeder Länge. Dazu kommt ein Lauf nur mit kurzen Anfragen, exakt und ohne Eingriff. Für eine Anfrage zur Zeit bleibt es bei der Entscheidung zu Frage 2.

Die Fragen 1 bis 7 im Wortlaut:

1. **Reihenfolge.** Vorschlag: A, B, C, D wie oben, also zuerst DFlash2 bitgleich in `safe`, dann `fast`, dann die beiden übrigen Modi. Alternative: Graphen zuerst, ohne Draft. Das brächte früher mehr Tempo, aber in einer Einstellung, die kein Profil ausliefert.
2. **Paritätskriterium.** Vorschlag: wie in §4, also Referenz im selben Modus mit DFlash2, bis 2 048 Token exakt, darüber A6. Wiederholt sich die Referenz in einem Modus nicht, halte ich nach Baustein 1 an und lege die Messwerte vor.
3. **Tiefe je Route und Modus.** Vorschlag: die Tabelle in §4 mit allen 17 Mitschnitten. Alternative: `normal` und `aggressive` nur auf 1×1M; auf den anderen Routen wiese der Server sie ab.
4. **TP4 mit DCP2.** Vorschlag: als Teil E nach der Abnahme für zwei Karten. Phase 6 lässt sich dann für zwei Karten abschließen, und du entscheidest danach, ob Teil E ohne Zielhardware noch lohnt. Alternative: gleich mitbauen; das verlängert Teil A und B, ohne dass es sich auf ki-rig prüfen ließe.
5. **Maßstab für die Durchsatzziele.** Die festen Zahlen stammen vom 19.12. (Prefill 6 545). Dieselbe Referenz kam im Vergleich für Phase 5 auf 6 144. Vorschlag: Port und Referenz am selben Tag abwechselnd messen, je mindestens drei Läufe; das Ziel gilt als erreicht, wenn der Median des Ports höchstens 1 % unter dem der Referenz liegt. Das gilt je Route in `fast`. Alternative: die festen Zahlen.
6. **INT4, offen seit Phase 3.** Vorschlag: beide Punkte bestätigen. Die Paritätsläufe nutzen `GPU_UTIL` 0,95 statt 0,9685, weil die Referenz mit dem Profilwert auf 2 × 2080 Ti ohne Draft an Speichermangel abbrach. Und weil sie sich dort auch unter 2 048 Token nicht wiederholt, genügt für INT4 bei jeder Länge, dass der Port in ihrer Streuung liegt.
7. **Branch.** Vorschlag: `rust-port/phase6-spec-decode`, ab dem Commit dieses Entwurfs. Jeder Baustein startet wie bisher auf ausdrücklichen Wunsch.
