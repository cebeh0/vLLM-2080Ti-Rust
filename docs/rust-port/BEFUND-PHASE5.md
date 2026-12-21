# Befund Phase 5 – Scheduler und HTTP-Server

Rust-Port von vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
basierend auf Upstream-vLLM. Lizenz: Apache-2.0.

Stand: 2026-12-21. Baustein 1 (Inventur) ist erledigt: §1 bis §7. Baustein 2 (mehrere Anfragen je Schritt) steht in §8. Plan und Entscheidungen stehen in [PLAN-PHASE5.md](PLAN-PHASE5.md).

## 1. Zeilenangaben des Plans (Baustein 1)

- **Vorgehen:**
  - Ein Hilfsagent hat jede Zeilenangabe des Plans gegen die Quellen geöffnet. Quellen waren die Python-Quellen von vLLM aus dem Image `vllm-2080ti:0.3.5-post8-vllm0.34.0` sowie `launcher.sh` und `tools/profile_request.py` am Tag `v0.3.5-post8`.
  - Die Befunde, die den Plan ändern, habe ich selbst nachgelesen.
- **Ergebnis:**
  - Von 59 Angaben stimmen 51, keine fehlt. Acht weichen ab:
    - fünfmal Zeilen oder Datei (§2.3 zweimal, §2.5, §2.7, §2.8);
    - dreimal der Inhalt: die Ordnung der Werkzeugergebnisse und `error` als `finish_reason` (§2.7), die Blockzahl auf TP2 (§2.4, unten Punkt 1).
  - Die fünf ausdrücklich geprüften Aussagen halten:
    - `scheduler_reserve_full_isl` ist ohne Angabe an;
    - die Schwelle für lange Prefills gilt nur mit mehr als einer Anfrage;
    - der langsame Detokenizer arbeitet mit dem Fenster von 7 Token und Versatz 5;
    - die untere Grenze der Logprobs ist −9999;
    - der Multiproc-Executor unterstützt asynchrones Scheduling.
  - Die Korrekturen stehen im Plan. Der `Qwen4Renderer` ordnet Werkzeugergebnisse nach der Stelle ihres Aufrufs, nicht nach `tool_call_id`. `error` erreicht den Client nicht als `finish_reason`; die Referenz antwortet dann mit HTTP 500 oder einem Fehler im Stream.
- **Drei Befunde ändern den Plan inhaltlich:**
  1. **Blockzahl auf TP2 (§2.4):** Der Entwurf nannte den erweiterbaren KV-Cache. Den hatte der Agent als richtig bestätigt. Der Launcher schaltet ihn aber für Qwen4 mit TP2 ab (`launcher.sh:5365-5369`, schon in [BEFUND-PHASE4.md](BEFUND-PHASE4.md), §1.2). Auf allen Profilen für 2 × 2080 Ti kommt die Blockzahl aus dem klassischen Speicherprofil (`v1/worker/gpu_worker.py:678-801`). Für Entscheidung 5 ändert das nichts: Für Parität ist die Zahl fest, sonst misst der Port selbst.
  2. **Schwelle für lange Prefills (§2.1):**
     - Der Launcher setzt `--long-prefill-token-threshold` 2 560 (ab TP4: 512) nur mit DFlash und `MAX_NUM_SEQS` > 1 (`launcher.sh:5212-5217`). Ohne Angabe ist der Wert 0 (`config/scheduler.py:90`).
     - Die Paritätsreferenz läuft ohne Spec-Decode und damit ohne Schwelle. Die ausgelieferten Profile mit mehreren Anfragen laufen mit Schwelle.
     - Die Scheduler-Goldens in Baustein 4 decken deshalb beide Einstellungen ab. Die Kernel-Spezialisierungen für Chunks von 2 560 Token gehören zu den DFlash2-Modi (Phase 6).
  3. **Routen (§2.7, Baustein 10):**
     - Das Paritätsprogramm `rust/parity/reference.py` braucht `POST /tokenize`. Baustein 11 lässt es unverändert gegen den Port laufen.
     - Dazu braucht es in `/v1/completions` die Logprobs im Completions-Format mit `return_tokens_as_token_ids` sowie `prompt_token_ids` in der Antwort.
     - Beides ist im Plan ergänzt.
- **Entscheidung 7 präzisiert:**
  - Mit `ENABLE_AUTO_TOOL_CHOICE=1` setzt der Launcher `VLLM_ENFORCE_STRICT_TOOL_CALLING=1` (`launcher.sh:6662-6676`).
  - Grammatik bekommt eine Anfrage trotzdem nur in drei Fällen:
    - mit `tool_choice` `required`;
    - mit einer benannten Funktion;
    - mit einem Werkzeug mit `strict: true`.
  - Für `tool_choice` `auto` ohne `strict` gibt es keine Grammatik: Die Stufe `AUTO` des Qwen4-Parsers baut dann keinen Structural Tag (`parser/beam.py:156-172`; `tool_parsers/structural_tag_registry.py:175-197`).
  - Nur die drei Fälle mit Grammatik bekommen im Port einen Fehler. Das steht als Nachtrag bei Entscheidung 7.

## 2. Sonden in der Referenz

Zwei Module unter `rust/parity/probes/` zeichnen in den Prozessen der Referenz auf und ändern nichts ([README](../../rust/parity/probes/README.md)):

- **`rp_schedule.py`, Schedule-Tape:**
  - Der Hook umschließt im Engine-Core vier Methoden des Schedulers: `add_request`, `schedule`, `update_from_output` und `finish_requests`.
  - Je Schritt hält er fest:
    - die Anfragen mit Tokenzahl;
    - die berechneten Token, also Präfix-Treffer bei neuen Anfragen;
    - die Block-IDs je KV-Cache-Gruppe;
    - Verdrängungen, Abschlüsse, zu nullende Blöcke und Blockkopien;
    - die Länge beider Warteschlangen.
  - Je Ausgabe hält er die neuen Token und den Abschlussgrund fest.
  - Er läuft auch für `AsyncScheduler`, weil die Klasse diese Methoden erbt.
- **`rp_image.py`, Bildsonde:** Sie umschließt die Skalierung beider Bild-Backends von transformers (`TorchvisionBackend.resize`, `PilBackend.resize`). Je Aufruf schreibt sie:
  - das Backend und die Prozessorklasse;
  - die Eingabe (Form, Typ, Gerät);
  - Zielgröße und Filter;
  - die Ausgabe.
- **Laden:** `kernels-aot/capture/capture.sh` kopiert beide Module neben sein `sitecustomize.py`, das sie lädt. Jedes hängt sich erst an, wenn die Referenz das Zielmodul selbst ausgeführt hat. Ein Datensatz, der sich nicht bilden lässt, wird als Fehlerzeile geschrieben und erreicht die Referenz nicht.
- **Prüfung:**
  - Im Image auf der CPU, ohne GPU und ohne Code aus dem Checkpoint, sind alle sechs Methoden ersetzt.
  - Der Prozessor aus transformers skaliert dort ein Testbild von 300 × 300 auf 288 × 288.
  - Im Mitschnitt c7 (§4) schrieben beide Sonden ohne Fehlerzeile.
- **Auswertung:** `rust/parity/probes/schedule_summary.py` fasst ein Tape je Lastphase zusammen:
  - Batchgrößen und gemischte Schritte;
  - Prefills je Schritt und Chunk-Größen;
  - Präfix-Treffer und Verdrängungen.

## 3. Bild-Backend der Vorverarbeitung

Gemessen mit der Bildsonde im Mitschnitt c7 (§4). Alle Datensätze der Lastphasen stammen aus dem API-Server-Prozess, beim Start schreiben auch die beiden Worker je einen.

- **Klasse:** `transformers.models.qwen2_vl.image_processing_qwen2_vl.Qwen2VLImageProcessor` aus transformers 5.22.2. Sie erbt von `TorchvisionBackend`. Code aus dem Checkpoint ist an dieser Stelle nicht beteiligt, PIL skaliert nicht.
- **Skalierung:**
  - Eingabe ist ein uint8-Tensor `[1, 3, H, W]` auf der CPU.
  - Skaliert wird über `tvF.resize` von torchvision 0.29.0, bikubisch, mit `antialias=True`; das ist die Vorgabe von `TorchvisionBackend.resize` (`transformers/image_processing_backends.py:230-283` im Image).
  - Den Weg `_compile_friendly_resize` mit Umweg über float nimmt transformers nur unter `torch.compile` auf ROCm.
- **Zielgrößen:** `smart_resize` mit Faktor 32 und den Grenzen 65 536 bis 1 048 576 Pixel aus `--mm-processor-kwargs`:

  | Bild (B × H) | nach der Skalierung (B × H) |
  |---|---|
  | 300 × 300 | 288 × 288 |
  | 2000 × 500 | 1984 × 512 |
  | 800 × 600 | 800 × 608 |
  | 256 × 256, 512 × 384, 1024 × 1024, 640 × 1600, 256 × 320 | unverändert; `resize` wird trotzdem aufgerufen |

- **Folge für Baustein 12:**
  - Der Port muss die bikubische uint8-Skalierung von torchvision mit Antialiasing auf der CPU bitgleich nachbilden, auch für den Fall gleicher Größe.
  - Ob torchvision bei gleicher Größe die Eingabe unverändert zurückgibt, ist nicht gelesen. Das klärt Baustein 12 mit Pixel-Goldens aus dem Image.
  - Die Normierung danach läuft auf der GPU (Plan §2.8).

## 4. Mitschnitt c7: Profil 4×262K mit mehreren Anfragen

- **Lauf:** `c7-multi4` am 2026-12-21 auf ki-rig, Route `fp8kv4x` aus `rust/parity/routes.sh`, Modus `parity`:
  - Modus `safe` ohne Spec-Decode;
  - Präfix-Caching wie im Launcher. Die Referenz startet mit `--enable-prefix-caching`, `--mamba-cache-mode align`, `--max-num-seqs 4`, `--max-num-batched-tokens 4096`, `--no-enable-extensible-kv-cache` und `--enforce-eager`.
  - Last: alle Phasen von `kernels-aot/capture/workload.py` mit der neuen Phase `multi`.
  - 189 Anfragen, keine mit Fehler; das Tape zählt 190, weil eine Anfrage mit `n` = 2 zwei Kinder hat. Der längste Prompt hat 262 080 Token.
- **Blockgröße 2 112 Token:**
  - Die Referenz setzt die Aufmerksamkeitsblöcke auf 2 112 Token, damit eine Seite mindestens so groß ist wie die Seite eines Mamba-Zustands; die Mamba-Seite wird um 0,76 % aufgefüllt.
  - Das galt schon in c3. Dort war das kleinste gemeinsame Vielfache der Blockgrößen aber 34 603 008. Erst mit `align` ist es 2 112.
  - **Folgen:**
    - Ein Prefill-Chunk endet auf einer Blockgrenze. Mit dem Budget von 4 096 Token ist ein Chunk, der den Prompt nicht abschließt, deshalb 2 112 Token lang, nicht 4 096 wie in den Paritätsläufen der Phasen 2 bis 4.
    - Präfix-Treffer haben Vielfache von 2 112 Token.
  - Der KV-Cache fasst 1 302 894 Token, 7,56 GiB auf Rang 0.
- **Schedule-Tape (`schedule_summary.py`):**

  | Phase | Anfragen | Schritte (leer) | Anfragen je Schritt | gemischt | Prefills je Schritt | Präfix-Treffer |
  |---|---:|---:|---|---:|---|---|
  | `lengths` | 59 | 665 (118) | 1 | 0 | 0–1 | – |
  | `decode` | 2 | 1 805 (4) | 1 | 0 | 0–1 | – |
  | `prefix` | 6 | 64 (12) | 1 | 0 | 0–1 | 3 × 4 224 |
  | `sampling` | 30 | 1 914 (58) | 1–2 | 0 | 0–2 | – |
  | `chat` | 5 | 402 (7) | 1 | 0 | 0–1 | – |
  | `image` | 7 | 227 (12) | 1 | 0 | 0–1 | – |
  | `multi` | 79 | 4 375 (25) | 1: 945, 2: 159, 3: 2 807, 4: 439 | 71 | bis 4 | 3 × 2 112, 4 × 4 224 |
  | `long` | 2 | 238 (4) | 1 | 0 | 0–1 | – |

  - Neben laufenden Decodes kamen 44 verschiedene Chunk-Größen vor, von 1 bis 2 112 Token.
  - Verdrängt wurde keine Anfrage; dafür ist der KV-Cache zu groß.
  - Mit asynchronem Scheduling plant die Referenz je beendeter Anfrage bis zu zwei leere Schritte.
  - `kv_cache_block_copies` blieb leer. Den Zustand zwischen Blöcken kopiert in `align` der Worker selbst (`precopy_mamba_align_fused_kernel`).
  - **Blöcke zum Nullen** (`new_block_ids_to_zero`):
    - Die Referenz meldet sie in jedem Schritt, der neue Blöcke belegt, und nur dann: 464 Schritte im ganzen Lauf.
    - Gemeldet werden nur Blöcke der KV-Cache-Gruppe mit Index 5. Nach `v1/core/single_type_kv_cache_manager.py:115-121` zeichnen nur Gruppen mit `AttentionSpec` neue Blöcke zum Nullen auf, Mamba-Gruppen nicht.
    - In 457 Schritten sind es alle neuen Blöcke dieser Gruppe, in 7 Schritten nur ein Teil. Warum, klärt Baustein 4 mit den Scheduler-Goldens.
- **Abdeckung:** Die Phase `multi` erreicht:
  - Decode-Batches von 2 bis 4;
  - Prefills aller Längen der Phase `lengths` neben einem laufenden Decode;
  - Chunks neben drei Decodes;
  - Präfix-Treffer im Batch, auch auf Blöcke, die eine kurz zuvor eingetroffene Anfrage berechnet hat;
  - verschiedene Sampling-Parameter in einem Batch;
  - Prompt-Logprobs neben Decodes;
  - Anfragen, die zu verschiedenen Zeitpunkten auf EOS enden;
  - ein Bild neben Text-Decodes;
  - einen Prefill von 65 537 Token neben drei Decodes.

  Welche Schritte zusammen liefen, bestimmt das Timing über HTTP. Das Tape hält fest, was tatsächlich lief.

## 5. Kernel-Rezept 4×262K

Das Rezept liegt unter `rust/kernels-aot/routes/2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-4x262K-text-image/` ([README](../../rust/kernels-aot/routes/2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-4x262K-text-image/README.md)).

- **Triton:**
  - c7 ergibt 131 Spezialisierungen in 65 Kerneln. Alle 131 lagen im Referenz-Cache und waren nachgebaut byte-identisch.
  - Gegenüber dem Modus `parity` der Route 1×1M kommen 27 Spezialisierungen dazu, 12 fallen weg. Neue Kernel gibt es nicht.
  - **Ursachen der Unterschiede:**
    - `max_model_len`: Die QSA-Kernel rechnen mit 126 statt 498 Spalten der Blocktabelle. Der Split-K-Kernel nutzt 129 statt 65 Kacheln mit `BLOCK_N` 16 statt 32.
    - `max_num_seqs` = 4: Ganzzahlen, die bei einer Sequenz 1 sind (`max_num_reqs`, `num_blocks_stride`, `next_prefill_tokens_stride`), macht Triton in 1×1M zur Konstante, hier nicht. `REQUEST_SCAN_SIZE` ist 4 statt 1.
    - `align`: Die Kernel für Blocktabelle, Zustandsindizes sowie Vor- und Nachbereitung der Mamba-Zustände liefen bisher nur in den DFlash2-Modi.
  - **Konstanten, die von der Batch-Zusammensetzung abhängen** (`kernels-aot/triton/analyze.py`):
    - `ROWS_PER_BLOCK` von `layer_norm_fwd_kernel`: 1, 2 oder 4;
    - `NUM_SPLITS` von `_qsa_sparse_paged_gqa_splitk_kernel`: 1, 4, 8, 16 oder 64;
    - `BATCH_SIZE` von `_topk_topp_kernel`: 1 oder Laufzeitwert.

    Ob c7 alle Zusammensetzungen abdeckt, die der Port erzeugen kann, zeigt erst Baustein 2: `TritonCache` meldet eine fehlende Variante als Fehler und weicht nicht aus.
- **Humming:** dieselben 25 Kernel wie in 1×1M, byte-identisch. Nur die Modusliste in `runtime.json` unterscheidet sich. `moe-tables.json` fehlt noch. Die Tabellen folgen aus den Tapes von Baustein 2.
- **Vollbau** mit `kernels-aot/build.sh` auf ki-rig ohne GPU:
  - 173 Triton-Varianten: 131 erfasste, 42 ergänzte in 11 Kerneln;
  - 25 Humming-Kernel, alle identisch mit dem Mitschnitt.
- **Fehler im Port gefunden:**
  - `TritonCache` verweigerte das Öffnen des Vollbaus: Zwei Varianten von `_causal_conv1d_update_kernel` hätten denselben Schlüssel.
  - Ursache: Triton 3.8 behält bei einer typ-annotierten Ganzzahl mit dem Wert 1 die 1 im Schlüssel (`("i32", 1)`), übersetzt das Argument aber als Laufzeitwert. In den Spezialisierungsdaten steht dafür kein Attribut. Beide Varianten haben dieselbe Cubin, aber verschiedene Cache-Einträge.
  - In 1×1M ist `batch` stets 1. Dort gab es deshalb nur eine der beiden Varianten.
  - Behoben in f5e432688b. Danach wählt `TritonCache` 169 der 173 Varianten über ihre eigenen Argumente (Test `triton_cache`). Die übrigen 4 kann Triton nicht erreichen. Auf der Route 1×1M besteht der Test weiter: 8 430 Varianten, 3 nicht erreichbar.
- **Folge:** Jedes Profil mit eigenem `max_model_len` und eigenem `max_num_seqs` braucht einen eigenen Mitschnitt. Deshalb liefen c8 (3×300K) und c9 (2×524K), §6.

## 6. Mitschnitte c8 und c9: Profile 3×300K und 2×524K

Beide Läufe wie c7 (§4), Routen `fp8kv3x` und `fp8kv2x` aus `rust/parity/routes.sh`.

| Lauf | Profil | Anfragen (Fehler) | KV-Cache (Rang 0) | `multi`: Anfragen je Schritt | gemischt | Präfix-Treffer | längster Prompt |
|---|---|---:|---|---|---:|---|---:|
| c7 | 4 × 262 144 | 189 (0) | 1 302 894 Token, 7,56 GiB | 1: 945, 2: 159, 3: 2 807, 4: 439 | 71 | 10 | 262 080 |
| c8 | 3 × 300 000 | 166 (0) | 1 318 421 Token, 7,58 GiB | 1: 930, 2: 2 806, 3: 451 | 61 | 8 | 299 936 |
| c9 | 2 × 524 288 | 143 (0) | 1 357 458 Token, 7,58 GiB | 1: 3 604, 2: 462 | 55 | 6 | 524 224 |
| c9b | 2 × 524 288 | 147 (0) | 1 357 458 Token, 7,58 GiB | 1: 3 700, 2: 654 | 55 | 6 | 524 224 |

In keinem Lauf wurde eine Anfrage verdrängt. Blöcke zum Nullen und leere Schritte verhalten sich wie in c7.

- **c9 und c9b:**
  - c9 schickte in `multi` nur die ersten zwei Einträge der Sampling-Mischung zusammen, beide mit `top_k` 20.
  - Dem Rezept fehlten deshalb die vier Varianten der Top-p-Kernel (`_topp_sb_*`) mit `HAS_K=true`. Sie entstehen erst, wenn ein Top-k-Request neben einem reinen Top-p-Request läuft.
  - Seit 8961150000 läuft die ganze Mischung in Gruppen zu `max_num_seqs`. c9b fand die vier Varianten und sonst dieselben wie c9.
- **Rezepte:** Alle Spezialisierungen lagen im Referenz-Cache und waren nachgebaut byte-identisch. Die Humming-Kernel sind auf allen drei Routen dieselben 25.

  | Route | Spezialisierungen | gegenüber 4×262K | Spalten der Blocktabelle | `REQUEST_SCAN_SIZE` | Zeiger auf Zustandsindizes | Vollbau | davon wählbar |
  |---|---:|---|---:|---:|---|---:|---:|
  | 4×262K (c7) | 131 | – | 126 | 4 | ausgerichtet | 173 | 169 |
  | 3×300K (c8) | 136 | +18 / −13 | 144 | 4 | auch nicht ausgerichtet | 174 | 170 |
  | 2×524K (c9b) | 136 | +16 / −11 | 250 | 2 | auch nicht ausgerichtet | 178 | 174 |

  - Die Spaltenzahl passt in allen drei Läufen zu cdiv(`max_model_len`, 2 112) + 1. `REQUEST_SCAN_SIZE` passt zur nächsten Zweierpotenz von `max_num_seqs`. Beides ist aus den Läufen abgelesen, nicht aus dem Code.
  - 144 ist durch 16 teilbar. Auf 3×300K tragen die Strides der QSA-Kernel deshalb das Teilbarkeitsattribut.
  - **Nicht ausgerichtete Zeiger:** `aligned_state_indices` hat die Form [Gruppen, `max_num_seqs`, 1] (`v1/worker/mamba_utils.py:1086-1117`). Die Zeile der Gruppe g beginnt bei g · `max_num_seqs` · 4 Byte.
    - Mit vier Sequenzen ist das immer durch 16 teilbar, mit drei oder zwei nicht für jede Gruppe.
    - Betroffen sind schon beim Start die Conv-Kernel und beide Kernel der Delta-Regel.
    - Der Port muss die Indizes genauso ablegen, sonst wählt `TritonCache` andere Varianten.
  - Gewählt heißt: `TritonCache` wählt die Variante über ihre eigenen Argumente (Test `triton_cache`). Je Route bleiben 4 Varianten aus `enumerate.py`, die Triton nicht erreichen kann.

## 7. Offene Punkte aus Baustein 1

| Punkt | Wohin |
|---|---|
| `moe-tables.json` für die drei Routen mit mehreren Anfragen. Die Humming-Tabellen kommen aus Op-Tapes mit mehreren Anfragen je Schritt. | Baustein 2, erledigt (§8.3) |
| Vollständigkeit der Triton-Varianten für alle Batch-Zusammensetzungen, die der Port erzeugt (§5). `TritonCache` meldet eine fehlende Variante als Fehler. | Baustein 2, erledigt für die Zusammensetzungen des Runners (§8.4); längere Kontexte, Chunks und Präfix-Treffer mit Baustein 3 |
| c7 und c8 liefen noch mit dem ersten Teil der Sampling-Mischung (§6). Ihre Rezepte bekommen die übrigen Gruppen mit den Läufen von Baustein 2. | Baustein 2, erledigt: c7b und c8b ändern die Rezepte nicht (§8.5) |
| Asynchrones Scheduling: Platzhalter und bis zu zwei leere Schritte je beendeter Anfrage (§4) nachbilden (Entscheidung 3). | Bausteine 3 und 4 |
| Scheduler-Goldens mit und ohne Schwelle für lange Prefills (§1, Punkt 2). | Baustein 4 |
| In 7 Schritten von c7 meldet die Referenz nur einen Teil der neuen Blöcke zum Nullen (§4). | Baustein 4 |
| Ob torchvision bei gleicher Größe die Eingabe unverändert zurückgibt (§3). | Baustein 12 |
| `STATUS.md` führt die Profile mit mehreren Anfragen weiter als „noch nicht gebaut“. Die Rezepte allein ändern daran nichts; nachgeführt wird zum Abschluss der Phase. | Abschluss Phase 5 |

## 8. Mehrere Anfragen je Schritt (Baustein 2)

### 8.1 Tape mit mehreren Anfragen

- **Hook** (`rust/parity/tape/sitecustomize.py`, e877e6757d): Je Schritt kommen zwei Ereignisse dazu.
  - `plan`, der Plan des Schedulers: neue Anfragen mit Prompt, Blöcken je Gruppe und Sampling-Parametern; laufende Anfragen mit berechneten Token und neuen Blöcken; geplante Token in der Reihenfolge des Plans; beendete Anfragen; Blöcke zum Nullen.
  - `slots`: die Plätze der geplanten Anfragen.
  - `dump_only` begrenzt die Modul-Dumps auf benannte Module.
- **Client** `rust/parity/tape_multi.py`; `run_tape.sh` wählt ihn mit `RUSTPORT_TAPE_CLIENT`. Zwei Szenarien:
  - `multi-short`: fünf kurze Prompts (28 bis 49 Token) mit Greedy, Seed, Top-k/Top-p, Min-p und Strafen. Alle Module jedes Schritts werden gedumpt.
  - `multi-medium`: ein kurzer Prompt, dann drei Prompts zu 1 500 Token bei seinem ersten Token. Gedumpt werden nur die Ausgabe des Textmodells und die Logits.
  - Alle Anfragen fordern 5 Logprobs mit Token-IDs.
- **Lauf** `p5-b2-tape4x` am 2026-12-21 auf ki-rig, Route `fp8kv4x` wie ausgeliefert:
  - Modus `safe` ohne Spec-Decode, Präfix-Caching mit `align`, `max_num_seqs` 4, Budget 4 096 Token, `enforce_eager`, KV-Cache FP8, `GPU_UTIL` 0,95;
  - 667 Blöcke („GPU KV cache size: 1,304,851 tokens“, 667 / 134 Blöcke je Anfrage × 262 144). c7 hatte 666.
- **Was das Tape zeigt:**

  | Szenario | Anfragen | Schritte (leer) | Zusammensetzungen |
  |---|---:|---:|---|
  | `multi-short` | 5 | 18 (1) | 1 Prefill; 1 Decode + 2 Prefills; 1 bis 4 Decodes; 3 Decodes + 1 Prefill; 1 Decode + 1 Prefill auf einem frei gewordenen Platz |
  | `multi-medium` | 4 | 25 (1) | 1 Prefill; 1 bis 4 Decodes; 1 Decode + 2 Prefills zu 1 500; 3 Decodes + 1 Prefill zu 1 500 |

  - Die dritte Anfrage zu 1 500 Token wartet einen Schritt: Mit `align` endet ein Chunk auf einer Blockgrenze (2 112 Token), und 1 + 2 × 1 500 + 1 500 passt nicht ins Budget.
  - Plätze: Die erste Anfrage bekommt Platz 3, freie Plätze kommen in LIFO-Folge zurück, beendete Anfragen in sortierter Reihenfolge.
  - Die `computed`-Werte laufender Anfragen sind immer die Zählung des Runners.
  - Der Client schaltet den Hook ab, sobald alle Anfragen eines Szenarios fertig sind. Den Abschluss der letzten Anfrage von `multi-short` meldet der Scheduler erst im nächsten Plan, und den zeichnet das Tape nicht mehr auf. Der Test beendet sie zwischen den Szenarien; danach stimmen die Plätze von `multi-medium` wieder mit dem Tape überein.
- **Grenzen des Tapes, bewusst gewählt:** Jede Anfrage bleibt unter 2 112 Token. So verschiebt `align` keinen Zustand, es gibt keine Präfix-Treffer, und jede Anfrage bleibt unter dem Indexer-Budget von 2 048 Token, unter dem die Blockauswahl deterministisch ist (A6). Zustandsverschiebung, Präfix-Treffer und Chunks in Schritten mit mehreren Anfragen gehören zu Baustein 3.

### 8.2 Modell

`vllm-model` nimmt die Anfragen eines Schritts mit den Decodes vorn, so wie die Referenz sie aufteilt (a3fd4aaee0):

- **GDN, gemischter Pfad:**
  - `causal_conv1d` über alle Token, `fused_post_conv` nur auf dem Prefill-Teil;
  - die Decodes über `rearrange_mixed_qkv` und `fused_sigmoid_gating_delta_rule_update`;
  - FlashQLA dicht bei einem Prefill, varlen bei mehreren; danach `cat` aus Decode- und Prefill-Ausgabe.
  - Wer Decode ist, folgt `split_decodes_and_prefills`: die Anfragen vor dem ersten Prefill, keine, wenn die erste Anfrage mehr als ein Token hat. Ein ganzer Prompt aus einem Token ist ein Prefill.
- **PLE:** Decode- und Prefill-Zeilen in getrennten Aufrufen, jeweils mit ihrer Sicht der Zustandsindizes.
- **QSA:**
  - Metadaten für mehrere Anfragen;
  - der Indexer teilt in Decodes mit einheitlicher Query-Länge und Prefills; `query_start_loc` des Prefill-Teils wird nicht neu basiert, wie in der Referenz.
- **N-Gramm:**
  - `query_start_loc` hat `max_num_seqs + 1` Einträge, nach den Anfragen des Schritts aufgefüllt mit der Tokenzahl.
  - Der Kontext hat `max_num_seqs` Zeilen: je Anfrage die zwei Token vor `num_computed_tokens`, sonst EOS.
  - Beides ist im Tape abgelesen und in `model_state.py` nachgelesen.

### 8.3 Runner

`Runner::step` führt einen Plan des Schedulers aus (5211fee79c), wie `execute_model` und `sample_tokens` des Modell-Runners v2:

1. Beendete Anfragen in sortierter Reihenfolge entfernen, ihre Plätze freigeben.
2. Neue Anfragen nehmen den letzten freien Platz (`free_indices.pop()`).
3. Laufende Anfragen bekommen ihre neuen Blöcke.
4. Den Batch ordnen wie `sort_batch_req_ids`: Decodes vorn, dann nach Tokenzahl, stabil.
5. Die neuen Seiten der Aufmerksamkeitsgruppe nullen.
6. Forward, Logits der letzten Token, Sampling aller Zeilen.

- **`align`:** Die Zustandsindizes aller Zustandsgruppen liegen in einem Puffer `[Gruppen, max_num_seqs]`. Die GDN-Gruppen lesen Sichten ab g · `max_num_seqs`; damit sind die Zeiger so ausgerichtet wie in der Referenz (§6). Der Zustand einer Anfrage liegt im ersten Block ihrer Gruppe. Eine Anfrage über ihren ersten Block hinaus und eine neue Anfrage mit berechneten Token lehnt der Runner ab; beides kommt mit Baustein 3.
- **Sampling jeder Zeile:** Auch Prompt-Chunks, die den Prompt nicht abschließen, werden gesampelt und verworfen, wie in der Referenz (`get_num_sampled_and_rejected`; im Tape `p2-tape`, `raw-repeat-9k`, Schritt 1, hat der Chunk eine volle Sample-Spur). Bis Phase 4 übersprang der Runner diese Zeilen. Mit mehreren Anfragen geht das nicht mehr: Die Zeilen eines Batches bestimmen den Pfad des Samplers (eine Greedy- oder Seed-Zeile führt zu Gumbel) und die Breite der Logprobs.
- **`generate()`** für eine Anfrage allein läuft jetzt über `step()`.
- **Routen** (`vllm-runner/src/route.rs`), alle mit `align`:

  | Route | Profil | `max_num_seqs` | Blöcke der Referenz | Quelle |
  |---|---|---:|---:|---|
  | `fp8kv4x` | 4 × 262 144 | 4 | 667 | Tape-Lauf `p5-b2-tape4x`, 134 Blöcke je Anfrage |
  | `fp8kv3x` | 3 × 300 000 | 3 | 668 | Mitschnitt c8, 152 Blöcke je Anfrage |
  | `fp8kv2x` | 2 × 524 288 | 2 | 668 | Mitschnitt c9b, 258 Blöcke je Anfrage |

  Die Blockzahl folgt aus dem Serverlog: Die Referenz meldet int(Blöcke / Blöcke je Anfrage × `max_model_len`) Token (`get_max_concurrency_for_kv_cache_config` und `get_kv_cache_capacity`, `v1/core/kv_cache_utils.py:1082-1163`). Für Baustein 2 brauchte es Entscheidung 5 (feste KV-Größe) nicht: Die Block-IDs kommen aus dem Plan des Tapes.
- **MoE-Tabellen** (f8d4738175): `moe-tables.json` aus den Op-Tapes `p5-b2-tape4x`, `p5-b2-moe-fp8kv3x` und `p5-b2-moe-fp8kv2x`. Die Tabellen (`w13`, `w2`, `process_input`) sind auf allen drei Routen dieselben wie auf der Route 1×1M.

### 8.4 Tests

- **Wiedergabe** `vllm-runner/tests/multi.rs`:
  - Der Test fährt `multi-short` und `multi-medium` nacheinander auf einem Runner, jeden Schritt mit dem Plan aus dem Tape. Die Block-IDs kommen aus dem Plan, der Runner verteilt sie nicht selbst.
  - Geprüft je Schritt und Rang:
    - der Platz jeder geplanten Anfrage gegen das Ereignis `slots`;
    - jede Modulausgabe bitgleich mit ihrem Dump, beim Schreiben verglichen (in `multi-short` 748 Module je Schritt mit Prefill, 718 bei reinen Decodes; in `multi-medium` Textmodell und Logits);
    - dass jeder Dump verglichen wurde;
    - die Sampling-Parameter, die die Route aus dem Body macht, gegen die des Schedulers.
  - Je Anfrage: Der Runner übernimmt die servierten Token (Teacher Forcing). Seine eigenen Samples müssen ihnen gleichen, die Top-5-Logprobs müssen den Client-Aufzeichnungen bitgleich gleichen.
  - API-Felder der Bodies (`stream`, `return_token_ids`, `return_tokens_as_token_ids`) entfernt der Test; sie liest erst der Server (Baustein 10).
  - **Ergebnis auf ki-rig: grün.** 17 Schritte mit Token in `multi-short`, 24 in `multi-medium`, alle neun Anfragen mit gleichen Token und Logprobs. Keine Triton-Variante fehlte.
- **Variantenabdeckung** `vllm-runner/tests/compositions.rs` (offener Punkt aus §5):
  - Auf jeder Route teilt der Test 1 bis `max_num_seqs` Anfragen auf jede Weise in Decodes und Prompts. Je Aufteilung drei Schritte: die späteren Decodes starten; sie decodieren neben den neuen Prompts; dann decodieren alle.
  - Drei Muster variieren:
    - die Prompt-Längen, von 1 bis 2 047 Token. Sie bestimmen `ROWS_PER_BLOCK` der Layer-Norm, die QSA-Konfiguration und die Ausrichtung von Sichten bei einem Token-Versatz.
    - die Sampling-Parameter im Batch: die Mischung der Phase `multi` aus `workload.py`; nur ungeseedete Zufallsanfragen (FlashInfer-Pfad); Greedy neben geseedeten Filtern und Logprobs.
  - Verglichen wird nichts mit der Referenz. `TritonCache` meldet eine fehlende Variante als Fehler; jede Zeile muss ein Token des Vokabulars und endliche Logprobs geben.
  - **Ergebnis auf ki-rig: grün** mit den Kernel-Builds aus c7, c8 und c9b:

    | Route | Zusammensetzungen | Schritte | Zeilen |
    |---|---:|---:|---:|
    | `fp8kv4x` | 42 | 114 | 300 |
    | `fp8kv3x` | 27 | 72 | 150 |
    | `fp8kv2x` | 15 | 39 | 60 |

  - Nicht abgedeckt, weil der Runner es noch nicht erzeugt: Kontexte über einen Block hinaus (die Split-Zahl der QSA hängt an der Kontextlänge), Chunks und Präfix-Treffer. Das prüft der Sweep mit Baustein 3 nach.
- **Regression der Einzelanfrage-Tests** nach dem Umbau des Runners, alle grün auf ki-rig:
  - `kv_dcp` (4), `modules` (2: NVFP4 und INT4 bitgleich je Modul), `replay` (2), `runner` (5);
  - `vllm-model`, `text_model_matches_reference_on_both_ranks`: 748 und 718 Module bitgleich, die Greedy-Token wie im Tape.

### 8.5 Mitschnitte c7b und c8b

c7 und c8 liefen in Baustein 1 noch mit den ersten `max_num_seqs` Einträgen der Sampling-Mischung (§6). c7b und c8b wiederholen beide Läufe mit der ganzen Mischung in Gruppen zu `max_num_seqs`, sonst unverändert (Routen `fp8kv4x` und `fp8kv3x`, Modus `parity`).

| Lauf | Anfragen (Fehler) | KV-Cache (Rang 0) | `multi`: Anfragen je Schritt | gemischt | Spezialisierungen | gegenüber c7 / c8 |
|---|---:|---|---|---:|---:|---|
| c7b | 191 (0) | 1 302 894 Token | 1: 943, 2: 161, 3: 2 901, 4: 440 | 70 | 131 | gleich |
| c8b | 169 (0) | 1 318 421 Token | 1: 1 024, 2: 2 810, 3: 545 | 62 | 136 | gleich |

- Alle Spezialisierungen lagen im Referenz-Cache und waren nachgebaut byte-identisch. Die 25 Humming-Kernel sind dieselben.
- Die Rezepte und Vollbauten bleiben deshalb unverändert. Die READMEs der beiden Rezepte nennen c7b und c8b als Bestätigung.
- Erwartet war das: Schon die erste Gruppe enthält einen Top-k-Request neben einem reinen Top-p-Request, der die Varianten mit `HAS_K=true` auslöst (c9 fehlten sie, weil seine erste Gruppe nur zwei Einträge hatte).

### 8.6 Offene Punkte aus Baustein 2

| Punkt | Wohin |
|---|---|
| `align` über den ersten Block hinaus: Zustand in den nächsten Block verschieben (`precopy_mamba_align_fused_kernel`), Präfix-Treffer, Chunks in Schritten mit mehreren Anfragen, neue Anfragen mit berechneten Token. Der Runner lehnt all das bisher ausdrücklich ab. | Baustein 3 |
| Der Sweep über die Batch-Zusammensetzungen (§8.4) mit langen Kontexten, Chunks und Präfix-Treffern, sobald der Runner sie bildet. | Baustein 3 |
| Die Blockzahl schwankt zwischen Läufen derselben Route um einen Block (c7: 666, `p5-b2-tape4x`: 667). Für Paritätsläufe gilt deshalb Entscheidung 5, feste KV-Größe auf beiden Seiten. | Baustein 5 |
| Abschlüsse, die erst im nächsten Plan gemeldet werden (§8.1), erzeugt der Scheduler mit asynchronem Scheduling selbst. | Baustein 4 |
| API-Felder der Anfrage (`stream`, `return_token_ids`, `return_tokens_as_token_ids`) liest der Server, nicht die Sampling-Parameter. | Baustein 10 |
