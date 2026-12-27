# Befund Phase 5 – Scheduler und HTTP-Server

Rust-Port von vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
basierend auf Upstream-vLLM. Lizenz: Apache-2.0.

Stand: 2026-12-23. **Phase 5 ist abgeschlossen** (§24). Der Vorbehalt für INT4 ist seit dem 2026-12-23 aufgehoben ([PLAN-PHASE6](PLAN-PHASE6.md) §9, Frage 6). Baustein 1 (Inventur) ist erledigt: §1 bis §7. Baustein 2 (mehrere Anfragen je Schritt) steht in §8, Baustein 3 (KV-Block-Manager) in §9, Baustein 4 (Scheduler) in §10, Baustein 5 (Engine-Schleife und Ränge) in §11, Baustein 6 (Parität der Engine) in §12, Baustein 7 (Tokenizer und Chat-Kodierung) in §13, Baustein 8 (Detokenizer und Ausgabe) in §14, Baustein 9 in §15, Baustein 10 (HTTP-Server) in §16, Baustein 11 (Parität über HTTP) in §17, Baustein 12 (Bilder laden und vorverarbeiten) in §18, Baustein 13 (Vision-Turm) in §19, Baustein 14 (Parität mit Bildern über HTTP) in §20, Baustein 15 (Benchmarks) in §21, Baustein 16 (Status und Abnahme) in §22, der Nachtrag zum Speicherrand des Servers in §23, der Abschluss in §24. Plan und Entscheidungen stehen in [PLAN-PHASE5.md](PLAN-PHASE5.md).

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
| Asynchrones Scheduling: Platzhalter und bis zu zwei leere Schritte je beendeter Anfrage (§4) nachbilden (Entscheidung 3). | Bausteine 3 und 4, erledigt (§10.2) |
| Scheduler-Goldens mit und ohne Schwelle für lange Prefills (§1, Punkt 2). | Baustein 4, erledigt (§10.1) |
| In 7 Schritten von c7 meldet die Referenz nur einen Teil der neuen Blöcke zum Nullen (§4). | Baustein 4, erledigt (§10.4) |
| Ob torchvision bei gleicher Größe die Eingabe unverändert zurückgibt (§3). | Baustein 12, erledigt: ja (§18.2) |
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
| Die Blockzahl schwankt zwischen Läufen derselben Route um einen Block (c7: 666, `p5-b2-tape4x`: 667). Für Paritätsläufe gilt deshalb Entscheidung 5, feste KV-Größe auf beiden Seiten. | Baustein 5, erledigt: feste und gemessene Zahl (§11.3); Paritätsläufe mit fester Zahl in Baustein 6 |
| Abschlüsse, die erst im nächsten Plan gemeldet werden (§8.1), erzeugt der Scheduler mit asynchronem Scheduling selbst. | Baustein 4, erledigt (§10.2) |
| API-Felder der Anfrage (`stream`, `return_token_ids`, `return_tokens_as_token_ids`) liest der Server, nicht die Sampling-Parameter. | Baustein 10 |

## 9. KV-Block-Manager (Baustein 3)

### 9.1 Goldens der Referenz

- **Generator** `rust/kernels-aot/golden/kv_manager.py` mit `kv_manager.sh` (5a71c9c91b):
  - baut das Referenzmodell als Rang 0 von zwei auf einer GPU, mit Dummy-Gewichten und den Serverargumenten des Launchers (Präfix-Caching, `mamba_cache_mode`);
  - plant den KV-Cache wie `EngineCore._initialize_kv_caches`, die Blockzahl fest über `num_gpu_blocks_override` (Entscheidung 5);
  - treibt dann je Szenario einen frischen `AsyncScheduler` mit Batch-Queue zwei gegen einen Schein-Worker, nur auf der CPU. Eine Zeile sampelt ein Token, außer sie ist ein Prefill-Chunk.
  - Protokolliert wird jeder Aufruf des Schedulers am `KVCacheManager`: Zustand der Anfrage davor, Argumente, Ergebnis (Block-IDs je Gruppe), freie Blöcke danach. Dazu jedes Ausgabetoken und zu jedem Schrittbeginn der Pool (Reihenfolge der Freiliste, Referenzzähler, gehashte Blöcke) und der Zustand jedes Managers je Anfrage.
- **Lauf** `p5-kv-manager` am 2026-12-21 auf ki-rig: Routen 4×262K (667 Blöcke), 3×300K (668), 2×524K (668), 1×1M (668), jeweils mit Präfix-Caching, und 4×262K ohne Präfix-Caching (667). Die Blockzahlen sind die der Tape- und Mitschnittläufe (§8.3).
- **Acht Szenarien:**

  | Szenario | Inhalt |
  |---|---|
  | `chunks_and_decode` | Chunks 2 112 / 2 112 / 776, Zustand an der Replay-Grenze gecacht, ein Decode über eine Blockgrenze |
  | `repeat_and_salt` | derselbe Prompt noch einmal (Treffer), mit Cache-Salt (kein Treffer, dann Treffer), ein Prompt, der ihn verlängert |
  | `twins_same_step` | gleiche Prompts im selben Schritt: der zweite wartet auf den Zustand, den der erste im Schritt cacht (aufgeschobener Treffer) |
  | `junction` | gemeinsamer Präfix, den die Zustandsgruppen nicht gecacht haben: die Abzweigung wird festgehalten, die nächste Anfrage trifft sie |
  | `edges` | Prompt-Längen um Blockgrenzen (2 111 bis 6 336), jede zweimal |
  | `concurrent` | mehr Anfragen als Plätze, über die Zeit, mit gemeinsamen Präfixen, frühen Stopps und Prefills, die sich das Budget teilen |
  | `lru` | Pool von 30 Blöcken: gecachte Blöcke fallen vom Kopf der Freiliste, ungehashte zuerst |
  | `preempt` | Pool von 46 Blöcken, den die laufenden Anfragen im Decode über eine Blockgrenze sprengen: Verdrängung, Wiederaufnahme mit Treffern |

- **Konfiguration der FP8-Routen** aus `config.json` des Laufs:
  - `HybridKVCacheCoordinator` mit sechs Gruppen: 0 bis 2 GDN (`MambaSpec`, `align`, Block 2 112), 3 PLE (`MambaSpec`), 4 Rohschlüssel-Ring der QSA (Ringpuffer, Block 4, nicht cachebar), 5 QSA (`FullAttention`, Block 2 112, meldet neue Blöcke zum Nullen);
  - Block des Schedulers, Hash-Block und Ausrichtung 2 112; Retention 0; keine Teiltreffer, kein Eagle; Watermark 0.
- **Ohne Präfix-Caching:** `KVCacheCoordinatorNoPrefixCache`, Scheduler- und Hash-Block 8 650 752; die Mamba-Gruppen haben Blöcke von `max_model_len` (Modus `none`).

### 9.2 Crate `vllm-core`

Neues Crate (8de5887a8c), ohne GPU und ohne FFI. Es hängt nur von `sha2` ab, das der Workspace seit Phase 1 nutzt; kein neues Crate:

- **`kv/block_pool.rs`:** Freiliste als doppelt verkettete Liste wie `FreeKVCacheBlockQueue` (`popleft_n`, `prepend_n`, `append_n`, Entfernen aus der Mitte), Hash-zu-Block-Tabelle mit Duplikaten in Einfügereihenfolge, Referenzzähler, Freigabe vorn oder hinten (`evict_first`), `gpu_block_limit`.
- **`kv/hash.rs`:** eigene Hash-Kette, SHA-256 über Elternhash, Blockgröße, Token und beim ersten Block den Salt. Die Werte sind die des Ports (PLAN §2.3); verglichen werden Trefferlängen und Blocklisten.
- **`kv/single_type.rs`:** die Manager je Gruppe: volle Aufmerksamkeit, Ringpuffer und Mamba mit `align`. Dazu gehören Null-Lücken, die letzte Zustandsspalte, ausgemusterte Blöcke, aufgeschobene Treffer, Zustände an der Replay-Grenze und an der Abzweigung sowie `take_boundary_state_offloads`.
- **`kv/coordinator.rs`:** hybrider Koordinator mit der Trefferschleife der Referenz (Kürzung der vollen Aufmerksamkeit auf die Mamba-Länge), ohne Präfix-Cache die einfache Variante.
- **`kv/manager.rs`:** `KvCacheManager` mit der API, die der Scheduler aufruft: `get_computed_blocks`, `allocate_slots`, `free`, `remove_skipped_blocks`, `cache_blocks`, `take_new_block_ids`, `new_step_starts` und weitere, dazu Schnappschüsse für die Tests.
- **`request.rs`:** die Anfrage, wie der Manager sie sieht: Token, berechnete und laufende Token, Platzhalter, Abzweigung, Hashes.
- **Abgelehnt mit Fehler statt still nachgebildet:** Teiltreffer innerhalb eines Blocks und Copy-on-Write (Hash-Block ungleich Mamba-Block), der unitäre Koordinator und Mamba-Caching ohne `align`. Keine Route nutzt sie.

### 9.3 Runner: Zustände über Blockgrenzen

`vllm-runner/src/align.rs` (d5cd7e8f01) bildet `MambaHybridModelState` und `MambaSpecDecodeGPUContext` nach (`v1/worker/gpu/model_states/mamba_hybrid.py`, `v1/worker/mamba_utils.py`):

- **Puffer je Platz auf dem Gerät:** die Spalte des Zustands (`_mamba_state_idx_gpu`), Quellspalte und Token-Versatz für die Kopie, akzeptierte Token (immer 1), berechnete Token. Dazu je Zustandsgruppe eine Blocktabelle `[max_num_seqs, cdiv(max_model_len, 2112)]`. Die Breiten 125, 143 und 249 sind nicht durch 16 teilbar, wie die AOT-Variante es verlangt.
- **Kopier-Metadaten** wie `_populate_metadata`: die Gruppen in Reihenfolge, je Gruppe die Schichten, je Schicht die Zustände. GDN hat Faltungs- und SSM-Zustand (`gated_delta_net_state_copy_func`), PLE nur den Faltungszustand (`short_conv_state_copy_func`). Die Faltungszustände liegen im Layout SD.
- **Je Schritt vor dem Forward:**
  - `preprocess_mamba_align_fused_kernel` (Grid `cdiv(n, 256)`, `MAMBA_BLOCK_SIZE` 2 112) rückt die Spalte jeder Anfrage des Batches auf die ihres letzten Tokens nach dem Schritt und merkt sich die alte als Quelle;
  - `precopy_mamba_align_fused_kernel` (Grid `(n, Zustände, 16)`) kopiert den Zustand jeder GDN- und PLE-Schicht vom Quellblock in den Zielblock, wenn die Spalte wechselt.
  - Beide Kernel kommen aus den AOT-Builds der Routen (c7, c8, c9b).
  - Den Zustandsindex des Forwards, `block_table[g][(seq_len − 1) // 2112]`, rechnet der Port wie in Phase 4 auf der CPU.
- **Neue Anfragen mit Präfix-Treffer:** nur ganze Blöcke und nur in `align`. Die Spalte startet bei `(num_computed_tokens − 1) // 2112`. Die Aufmerksamkeitsblöcke des Treffers werden nicht genullt, nur die neuen (wie `take_new_block_ids`).
- **Nicht gestartet:** `_fill_num_accepted_kernel` und `postprocess_mamba_fused_kernel` nach dem Sampling. Ohne Spec-Decode bleiben die akzeptierten Token 1. Die Nachbearbeitung kopiert nur, wenn der laufende Zustand vor der ausgerichteten Position endet; dazu braucht es akzeptierte Entwurfstoken (`mamba_state_copy_boundary`, `v1/worker/replayssm_utils.py`). Mit Spec-Decode kämen beide zurück.
- **`Runner::generate`** plant ohne Präfix-Caching und gibt jeder Zustandsgruppe einen Block. In `align` läuft es deshalb nur innerhalb des ersten Blocks und meldet sonst einen Fehler. Die Engine (Baustein 5) plant über Scheduler und `KvCacheManager`.

### 9.4 Tests

- **Wiedergabe der Manager-Goldens** `vllm-core/tests/kv_manager.rs` (67da30f955):
  - Je Route und Szenario baut der Test die Prompts aus den Segmenten nach. Vor jedem Aufruf übernimmt er den protokollierten Zustand der Anfrage, dann ruft er den Port auf und vergleicht Ergebnis und freie Blöcke.
  - Zu jedem Schrittbeginn vergleicht er den Pool (Reihenfolge der Freiliste, Blöcke, Zustand der Manager, im Schritt gecachte Blöcke).
  - Am Ende vergleicht er Treffer, Treffertoken und Ablehnungen mit der Statistik der Referenz.
  - **Ergebnis: grün.** Alles gleich der Referenz:

    | Route | Aufrufe | Schritt-Schnappschüsse | Treffer (Token) | abgelehnte Allokationen | Verdrängungen |
    |---|---:|---:|---:|---:|---:|
    | 4×262K | 3 477 | 418 | 18 (61 248) | 2 | 1 |
    | 3×300K | 3 306 | 410 | 16 (57 024) | 2 | 1 |
    | 2×524K | 3 214 | 418 | 15 (54 912) | 1 | 0 |
    | 1×1M | 3 551 | 509 | 14 (52 800) | 0 | 0 |
    | 4×262K ohne Präfix-Caching | 3 220 | 380 | 0 | 0 | 0 |
    | **zusammen** | **16 768** | **2 135** | **63** | | |

- **Unit-Tests** in `vllm-core` (5), darunter zwei für die Abzweigung: Ein Zustand, der genau an der Abzweigung erreicht wird, wird gecacht; einer, der mitten im Block liegt, nicht. Den zweiten Fall erreichen die Goldens nicht (§9.5).
- **Mutationen des Managers**, je eine auf ki-rig gegen die Tests:

  | Mutation | erkannt |
  |---|---|
  | LRU: Blöcke mit `evict_last` vorn statt hinten in die Freiliste | ja |
  | letzte Zustandsspalte `<` statt `<=` | ja |
  | aufgeschobener Treffer entfernt | ja |
  | Trefferlänge der hybriden Suche bleibt 0 | ja |
  | Freigabe nicht in umgekehrter Reihenfolge | ja |
  | Erreichbarkeitsmaske immer wahr | ja |
  | hybride Trefferschleife mit einem Durchgang | ja |
  | eigener Block am Ende nicht übersprungen | ja |
  | Maske für Zustände mitten im Block | nur vom Unit-Test |
  | Teilblock am Ende nicht gecacht | nein |
  | ausgemusterte Blöcke: `break` statt `continue` | nein |

  Die beiden letzten Mutationen sind auf unseren Routen ohne Wirkung. Den Teilblock am Ende cacht die Erreichbarkeitsmaske ohnehin mit derselben Tokenzahl. Den letzten Zustand gibt bei `break` statt `continue` ein eigener Pfad frei.
- **Tape `p5-b3-tape-align`** (Route `fp8kv4x` wie in §8.1, 2026-12-21; aufgezeichnet werden Logits, Ausgabe des Textmodells und die Blockauswahlen der QSA):

  | Szenario | Schritte mit Token | Inhalt |
  |---|---:|---|
  | `align-chunks` | 8 | ein Prompt zu 6 334 Token ohne EOS, 6 Ausgabetoken. Chunks 2 112 / 2 112 / 2 110: der Zustand wechselt vor dem zweiten und dritten Chunk den Block, im Decode noch einmal bei Token 6 337 |
  | `align-prefix` | 9 | ein Prompt zu 4 500 Token. Danach zusammen ein Prompt mit denselben ersten 4 300 Token (Treffer 4 224 Token: Spalte 1 der Zustandsgruppen und zwei QSA-Blöcke der ersten Anfrage) und ein frischer Prompt zu 2 200 Token, den `align` in 2 112 und 88 Token teilt |

  - Die Chunk-Grenzen zeigen die Regel von `_mamba_block_aligned_split`: Ein Chunk, der den Prompt nicht abschließt, endet auf einer Blockgrenze. Er endet auch an der letzten ganzen Blockgrenze vor dem letzten Prompt-Token, selbst wenn der Rest ins Budget passte (2 200 → 2 112 + 88).
  - Die Kontexte liegen über dem Indexer-Budget. Die Referenz wählt die Blöcke dort nichtdeterministisch (A6). Ein erster Lauf desselben Szenarios ergab andere Ausgaben (`align-chunks` endete nach 4 Token mit EOS). Der zweite Lauf mit `ignore_eos` ist der Testlauf.
- **Wiedergabe** `vllm-runner/tests/multi.rs` (2a28c82f42), jetzt für beide Tapes:
  - Bei `p5-b3-tape-align` bekommt der Runner je Schritt die aufgezeichneten Blockauswahlen und muss sie alle verbrauchen.
  - **Ergebnis auf ki-rig: grün.** In allen 17 Schritten mit Token sind Logits und Ausgabe des Textmodells auf beiden Rängen bitgleich. Die Plätze sind wie im Tape. Alle vier Anfragen haben die servierten Token und Top-5-Logprobs bitgleich.
  - `p5-b2-tape4x` bleibt grün (748 und 718 Module je Schritt in `multi-short`), obwohl die beiden align-Kernel jetzt in jedem Schritt laufen.
- **Mutationen des Runners** gegen diesen Test, alle erkannt (Vergleichsfehler, kein Laufzeitfehler):

  | Mutation | erkannt |
  |---|---|
  | Vorverarbeitung und Vorkopie nie gestartet | ja |
  | Zustand immer aus dem ersten Block | ja |
  | Blöcke des Treffers genullt | ja |
  | Spalte einer Trefferanfrage startet bei −1 | ja |

- **Langer Sweep** `vllm-runner/tests/compositions.rs` (offener Punkt aus §8.6):
  - Je Route laufen zwei Muster mit ein bis `max_num_seqs` Anfragen: Prompts von 2 113 bis 9 000 Token neben den Decodes der Anfragen, deren Prompt fertig ist.
  - Die Chunks schneidet der Test selbst nach der Regel aus dem Tape: Blockgrenzen, Schwanzgrenze, Budget 4 096.
  - Jede Anfrage dekodiert drei Token; je Muster überschreitet dabei eine Anfrage eine Blockgrenze.
  - Danach starten ebenso viele Anfragen mit Präfix-Treffern auf den Blöcken der ersten: Zustandsblock der letzten ganzen Blockgrenze vor dem Prompt-Ende, Aufmerksamkeitsblöcke davor, eigene Suffixe von 1 bis 2 111 Token.
  - Geprüft wird wie in §8.4: Jede Variante findet sich im AOT-Build der Route, und jede Zeile liefert ein gültiges Token. Ein Chunk, der den Prompt nicht abschließt, liefert keines.
  - **Ergebnis auf ki-rig: grün**, zusammen mit den drei Sweeps aus §8.4 in 259 s:

    | Route | Zusammensetzungen | Schritte | Zeilen |
    |---|---:|---:|---:|
    | 2x524K | 4 | 43 | 58 |
    | 3x300K | 6 | 71 | 116 |
    | 4x262K | 8 | 105 | 195 |

  - Die Schrittfolgen sind die des Tests, nicht die des Schedulers der Referenz. Diese prüft Baustein 4.
- **Workspace** auf ki-rig, Stand ae17a07035:
  - `cargo test --release --workspace`: 34 Testprogramme in 932 s, 164 von 165 Tests grün.
  - Der eine Fehler war `tp_collectives_match_the_reference_bitwise` (`vllm-sys/tests/tp_comm.rs`). Dort fand das Referenzskript seinen TCP-Port belegt (`EADDRINUSE`); der Test ist von Baustein 3 nicht berührt. Einzeln wiederholt war er dreimal hintereinander grün.
  - **Behoben** (§9.7): Die Referenzskripte der Tests `tp_comm` und `dcp_comm` treffen sich jetzt über einen `FileStore` statt über einen TCP-Port.
  - `cargo clippy --workspace --all-targets -- -D warnings` und `cargo fmt --all -- --check` sind sauber.

### 9.5 Befunde zum Plan

PLAN §5 nennt für Baustein 3 Prüfpunktblöcke und Zustandskopien, Risiko 2 dazu aufgeschobene Treffer. Auf den Routen sieht das so aus:

- **Keine Prüfpunktblöcke.** Alle vier Mamba-Gruppen haben `num_prefill_checkpoint_blocks` 0 (`config.json` der Goldens). Die GDN-Schicht exportiert Prüfpunkte nur mit dem Prefill-Backend `flashinfer` (`qwen_gdn_linear_attn.py:1039-1042`); die Routen nutzen `flashqla_legacy`. Damit fehlt eine gemeinsame Ausrichtung (`get_mamba_prefill_checkpoint_alignment`), und auch die PLE-Gruppe bekommt keinen Prüfpunktblock. Der Zustand entsteht nur am Ende eines Chunks; deshalb schneidet der Scheduler die Chunks an Blockgrenzen.
- **Keine Teiltreffer und kein Copy-on-Write:** Hash-Block und Mamba-Block sind beide 2 112.
- **Retention 0:** Zustände werden nur an der Replay-Grenze (`num_prompt − 1`, auf den Block abgerundet) und an der Abzweigung eines gemeinsamen Präfixes gecacht. Ältere Zustandsblöcke gibt der Manager frei.
- **Zustände mitten im Block** erreicht der Scheduler mit `align` nicht. `_cache_partial_tail_block` der Referenz übergeht sie. Auf unseren Routen spielt das keine Rolle; der Port bildet es nach.
- **Verdrängung** kommt bei den echten Blockzahlen (667, 668) mit diesen Lasten nicht vor. Das Szenario `preempt` erzwingt sie mit einem Pool von 46 Blöcken: auf 4×262K und 3×300K je eine Verdrängung, auf 2×524K und 1×1M laufen weniger Anfragen gleichzeitig, und der Pool reicht.
- **Die Nachbearbeitung nach dem Sampling** ist ohne Spec-Decode wirkungslos (§9.3).
- **Hashes** sind die des Ports; gleich sein müssen Trefferlängen und Blocklisten.

### 9.6 Offene Punkte aus Baustein 3

Die beiden Punkte aus §8.6 für Baustein 3 sind erledigt: `align` über den ersten Block hinaus (§9.3) und der Sweep mit langen Kontexten, Chunks und Präfix-Treffern (§9.4).

| Punkt | Wohin |
|---|---|
| Der Scheduler, der die Chunks schneidet (`_mamba_block_aligned_split`), Abzweigungen erkennt (`shared_prefix_boundary`), aufgeschobene Treffer wartet und asynchron plant. Bis dahin plant ein Test die Schritte selbst (Sweep) oder liest sie aus dem Tape. | Baustein 4, erledigt (§10.2) |
| `KvCacheManager` und Runner in der Engine-Schleife, die Blockzahl aus dem eigenen Speicher (Entscheidung 5); `Runner::generate` für lange Prompts in `align`. | Baustein 5, erledigt (§11.2, §11.3). Lange Prompts in `align` laufen über die Engine, deren Scheduler an Blockgrenzen schneidet (`preempt_resume`, 4 000 Token, §11.4); `Runner::generate` bleibt der Einzelpfad der Tapes |
| `_fill_num_accepted_kernel` und `postprocess_mamba_fused_kernel` mit Spec-Decode. | mit Spec-Decode |
| Die Blockzahl schwankt zwischen Läufen derselben Route um einen Block (§8.6). | Baustein 5, erledigt (§11.3) |

### 9.7 Nachtrag: Portkollision im Test `tp_comm`

- **Fehlerbild:** `tp_comm_reference.py` und `dcp_comm_reference.py` (Phase 1 und 4) wählten den Port des Rendezvous-Stores mit `bind(("127.0.0.1", 0))` und schlossen den Socket wieder. Gebunden wurde der Port erst rund 5 s später, als Rang 0 nach dem Import von vLLM seinen `TCPStore` anlegte. In diesem Fenster war der Port im Workspace-Lauf einmal belegt.
- **Ursache:** Wer den Port belegt hat, ist nicht geklärt. Der Testcontainer hat ein eigenes Netz, der Port 59517 lag im Ephemeral-Bereich (32768–60999). Eine Selbstverbindung eines wartenden Clients über diesen Port ließ sich auf ki-rig in 2 Mio. Versuchen nicht nachstellen: Linux wählt für `connect()` bevorzugt gerade Quellports, der Port war ungerade.
- **Änderung:** Beide Skripte übergeben `file://<Ausgabeverzeichnis>/rendezvous` als `distributed_init_method`. vLLM legt dafür einen `FileStore` an (`parallel_state.py:1957-1960`); mit der Standard-`VllmConfig` (ein Knoten, DP 1) greift kein Zweig, der die Methode umschreibt. Es gibt kein Zeitfenster mehr, und das Ergebnis hängt nicht davon ab, wer den Port belegt hat. Die geprüften Kollektive, die Custom-AR- und NCCL-Wege und die Goldens bleiben gleich.
- **Prüfung auf ki-rig:** `tp_comm` und `dcp_comm` je zehnmal hintereinander grün, Laufzeit wie vorher (13,5–13,8 s und 14,3–14,8 s).
- **Nicht geändert:** Die Golden-Generatoren `kernels-aot/golden/qsa_dcp.py` und `qsa_indexer_dcp.py` wählen ihren Port genauso. Sie laufen nur von Hand und nicht in `cargo test`; ein Fehlschlag dort zeigt sich sofort und lässt sich wiederholen. Die übrigen Generatoren nutzen feste Ports ab 29500, unterhalb des Ephemeral-Bereichs.

## 10. Scheduler (Baustein 4)

### 10.1 Goldens der Referenz

- **Generator** `rust/kernels-aot/golden/scheduler.py` mit `scheduler.sh` (18bde03674):
  - Er baut die Referenz wie der KV-Generator (§9.1). Den Aufbau teilen sich beide jetzt über einen Kontextmanager (9d72b99980). Die Ausgabe des KV-Generators bleibt gleich: Ein Neulauf für 4×262K ergab alle acht Szenarien byte-gleich.
  - Je Szenario treibt er einen frischen `AsyncScheduler` mit Batch-Queue zwei wie `EngineCore.step_with_batch_queue`: Plan N+1 entsteht, bevor die Ausgabe von N zurück ist.
  - Der Schein-Worker sampelt je Zeile ein Token aus Seed und Ausgabeindex, außer bei einem Prefill-Chunk. Stopp-Token, EOS und Wiederholungsmuster liegen an festen Ausgabeindizes.
  - Anfragen kommen zu festen Schleifendurchläufen an oder nach dem Ende einer anderen. Abbrüche laufen zu festen Durchläufen über `finish_requests`.
- **Protokolliert werden:**
  - jeder Plan: geplante Token in Reihenfolge; neue Anfragen mit Blöcken je Gruppe, berechneten Token und Prompt-Länge; laufende Anfragen mit neuen Blöcken und Ausgabezahl samt Platzhaltern; beendete und verdrängte Anfragen; Blöcke zum Nullen;
  - die gesampelten Token und jede Ausgabe mit `finish_reason` und `stop_reason`;
  - nach jedem Plan und jeder Ausgabe der Zustand: Warteschlangen, freie Blöcke und je Anfrage Status, Token, berechnete und laufende Token, Platzhalter, veraltete Ausgabe, Verdrängungen und ob sie im Prefill-Chunk steckt.
- **Szenarien:** die acht des KV-Generators (§9.1) und sieben neue:

  | Szenario | Inhalt |
  |---|---|
  | `stops` | jedes Kriterium von `check_stop` in seiner Reihenfolge: Stopp-Token, EOS, EOS mit `ignore_eos`, `max_tokens` 1 und 2, Wiederholung, Wiederholung hinter `min_tokens`, EOS vor `min_tokens` |
  | `aborts` | Abbrüche wartend, im Prefill, im Decode und nach dem Ende; eine Anfrage, die nach einer abgebrochenen startet |
  | `logprobs` | derselbe Prompt mit Prompt-Logprobs (kein Lesen aus dem Präfix-Cache), mit erster bewerteter Zeile 2 500 und ohne Prompt-Logprobs |
  | `full_length` | ein Prompt drei Token unter `max_model_len`, dann einer, dessen Grenze `max_tokens` ist, nach einem Treffer auf den ersten |
  | `preempt_queue` | Pool von 46 Blöcken: Verdrängung, während Anfragen hinter ihr warten und ihre Ausgabe noch im Flug ist |
  | `continuation` | Gesprächsfortsetzung: Der nächste Prompt enthält die Antwort. Deren letzte Token füllen einen Block im letzten Schritt der Anfrage, beendet durch `max_tokens` oder durch ein Stopp-Token |
  | `preempt_resume` | Pool von 20 Blöcken: Eine Anfrage mit Prompt-Logprobs (ohne Treffer) wird verdrängt, nachdem ihre Ausgabe eine Blockgrenze überschritten hat. Ihr Prefill läuft danach über die Ausgabe |

- **Prefill-Schwellen:** Sieben Szenarien laufen zusätzlich mit den Schwellen 2 560, 1 024 und 512 (§1, Punkt 2). Zusammen sind es 36 Szenarien je Route.
  - 2 560 leitet der Launcher mit DFlash und mehr als einer Sequenz ab, mit TP4 512 (`launcher.sh:5301-5306`).
  - 1 024 setzt das 4×T10-Profil `qwen4-35b-a3b/nvfp4/dflash2-fp8kv-4x262K-text-image`. Die übrigen Qwen4-Profile mit Schwelle setzen 0.
- **Lauf** `p5-scheduler` am 2026-12-21 auf ki-rig mit denselben fünf Routen und Blockzahlen wie `p5-kv-manager` (§9.1).
  - Zwei Vorläufe ohne `continuation` und `preempt_resume` bzw. ohne die Schwelle 1 024 ergaben für alle gemeinsamen Dateien denselben Inhalt.
- **Konfiguration** aus `config.json`, Abschnitt `scheduler`:
  - `AsyncScheduler`, FCFS;
  - 4 096 Token je Schritt (`max_num_batched_tokens` gleich `max_num_scheduled_tokens`), so viele aktive Plätze wie `max_num_seqs`;
  - Chunked Prefill an, `scheduler_reserve_full_isl` an, ein gesampeltes Token je Schritt, kein Spec-Decode, keine Lookahead-Token;
  - `align`-Schnitte mit Mamba-Block 2 112 auf den Routen mit Präfix-Caching, ohne Präfix-Caching keine;
  - Nullen neuer Blöcke an.

### 10.2 Port

`vllm-core/src/sched/` (dc0372cf73), dazu Felder und Typen in `request.rs` (0003580a65):

- **`Scheduler::schedule`** wie `Scheduler.schedule` mit `AsyncScheduler._update_after_schedule`:
  - **Laufende Anfragen** in Reihenfolge, mit Budget, Prefill-Schwelle (nur bei mehr als einer laufenden oder wartenden Anfrage), Kappung auf `max_model_len − 1` und `align`-Schnitt (`_mamba_block_aligned_split`). Reicht der Cache nicht, wird vom Ende der laufenden Anfragen verdrängt, bis die Anfrage passt oder selbst verdrängt ist.
  - **Wartende Anfragen** nur, wenn im Schritt niemand verdrängt wurde: vom Kopf, solange Plätze, Budget und Blöcke reichen.
    - Präfix-Treffer und Abzweigung kommen aus `get_computed_blocks`.
    - Zugelassen wird nur, wenn die ganze Sequenz in den Cache passt (`scheduler_reserve_full_isl`).
    - Eine Anfrage, deren Ausgabe aus der Zeit vor der Verdrängung noch im Flug ist, wartet an ihrem Platz.
  - Nach dem Plan zählen die geplanten Token als berechnet und im Flug. Eine Anfrage hinter ihrem letzten Chunk bekommt einen Platzhalter für das Token, das gerade gesampelt wird; der nächste Plan dekodiert es schon.
  - **Extraschritt** (Entscheidung 3): Nach einem Stopp-Token plant der Scheduler die Anfrage noch einmal, weil er den Stopp erst mit der Ausgabe erfährt. An `max_tokens` nicht: Dass das Token im Flug die Grenze erreicht, sieht der Plan voraus.
  - Beendete Anfragen meldet der nächste Plan (`finished_req_ids`), verdrängte der Plan der Verdrängung.
- **`update_from_output`:**
  - Die Token werden einzeln angehängt, nach jedem prüft `check_stop`; danach werden die Platzhalter aufgelöst.
  - Eine gestoppte Anfrage wird sofort freigegeben, in Planreihenfolge.
  - Veraltete Ausgabe einer verdrängten Anfrage wird angehängt, löst aber keine Platzhalter auf.
  - Vor der Freigabe werden die fertigen Zustände veröffentlicht: `cache_blocks` mit berechneten minus laufenden Token.
- **`check_stop`** (`sched/stop.rs`) in der Reihenfolge der Referenz:
  1. EOS;
  2. Stopp-Token;
  3. Länge (`max_model_len` oder `max_tokens`);
  4. `min_tokens`, das nur die Wiederholungsprüfung zurückhält;
  5. Wiederholung (`check_sequence_repetition`).
- **`finish_requests`** für Abbrüche: Die Referenz geht über eine Menge der IDs. Bei mehreren IDs bestimmt die Python-Menge die Reihenfolge und damit die der freigegebenen Blöcke; der Port nimmt die gegebene Reihenfolge.
- **Prompt-Logprobs:** Der Scheduler sorgt nur für die Trefferschranke (`prefix_cache_hit_limit`). Mit Prompt-Logprobs liest die Anfrage nicht aus dem Präfix-Cache. Setzt sie `skip_reading_prefix_cache` aus, liest sie bis zur ersten bewerteten Zeile. Die Logprobs selbst rechnet der Runner (Phase 3).
- **Konfiguration** wie `verify_max_model_len`. Fehler sind:
  - ein Budget unter `max_model_len` ohne Chunked Prefill;
  - ein Budget unter `max_num_seqs`;
  - mehr aktive Plätze als vorhandene;
  - eine Schwelle über `max_model_len`.

  Mamba-Gruppen in verschiedenen Cache-Modi lehnt der Port ab.
- **Ohne Schalter**, weil keine Route sie nutzt:
  - Spec-Decode und Lookahead-Token;
  - KV- und Encoder-Connectoren, LoRA, Encoder-Eingaben (Bilder kommen mit Teil C);
  - strukturierte Ausgabe, Streaming-Eingaben, Pausen;
  - DP-Drosselung, Prefill-Intervall, cache-bewusste Zulassung, adaptive Schwelle;
  - Prioritäten und synchrones Scheduling.

### 10.3 Tests

- **Wiedergabe** `vllm-core/tests/scheduler.rs` (a14a8021b3):
  - Je Route und Szenario fährt der Test dieselbe Schleife wie der Generator: Ankünfte, Abbrüche, Plan, Schein-Token, zwei Schritte im Flug, Ausgabe. Aus dem Golden kommen nur die Lasten; jeden Plan rechnet der Port selbst.
  - Verglichen werden nach jedem Plan und jeder Ausgabe Plan, Ausgaben und Zustand. Dazu kommen je Anfrage Trefferschranke, Ende und Verdrängungen.
  - Der Test prüft außerdem, dass in der Konfiguration des Generators alle nicht portierten Schalter aus sind.
  - **Ergebnis auf ki-rig: grün.** Alles gleich der Referenz:

    | Route | Szenarien | Schritte | Ereignisse | Verdrängungen | Enden: Länge / Stopp / Wiederholung / Abbruch |
    |---|---:|---:|---:|---:|---|
    | 4×262K | 36 | 4 542 | 9 462 | 58 | 152 / 21 / 8 / 5 |
    | 3×300K | 36 | 4 575 | 9 520 | 44 | 148 / 21 / 8 / 5 |
    | 2×524K | 36 | 4 971 | 10 304 | 34 | 144 / 21 / 8 / 5 |
    | 1×1M | 36 | 6 654 | 13 662 | 0 | 140 / 21 / 8 / 5 |
    | 4×262K ohne Präfix-Caching | 36 | 4 142 | 8 662 | 3 | 152 / 21 / 8 / 5 |
    | **zusammen** | **180** | **24 884** | **51 610** | **139** | |

- Die Hilfen beider Wiedergaben (Goldens, Prompts, KV-Konfiguration) liegen in `tests/common`. Die Wiedergabe des KV-Managers (§9.4) bleibt grün.
- **Unit-Tests** in `vllm-core`: 7, davon zwei neue für `check_stop` (Reihenfolge der Kriterien, Wiederholung).
- **Mutationen des Schedulers**, je eine auf ki-rig gegen die Wiedergabe. Erkannt hat sie 23 von 30:
  - **Plan:**
    - Extraschritt an `max_tokens` nicht ausgelassen oder um eins verschoben;
    - Verdrängung vom Kopf statt vom Ende;
    - wartende Anfragen trotz Verdrängung zugelassen;
    - ganze Sequenz muss nicht in den Cache passen;
    - Treffer nur für Anfragen ohne Verdrängung;
    - Kappung um eins verschoben.
  - **Schwelle und `align`-Schnitt:**
    - Schwelle auch bei einer einzigen Anfrage;
    - kein Schnitt an der letzten Cache-Position;
    - kein Schnitt mitten im Block;
    - Schwelle im Schnitt nicht beachtet;
    - Prefill-Ende ohne die Ausgabe einer wiederaufgenommenen Anfrage.
  - **Ausgabe, Abschlüsse und Verdrängung:**
    - kein Platzhalter;
    - Abschlüsse nicht gemeldet;
    - leere neue Blöcke als Liste statt `None` gemeldet;
    - veraltete Ausgabe nach einer Verdrängung auf 0 gesetzt;
    - keine Veröffentlichung der fertigen Zustände nach der Ausgabe;
    - Abbruch lässt die Anfrage in der Warteschlange.
  - **Stoppkriterien und Trefferschranke:**
    - Länge vor Stopp-Token geprüft;
    - Längengrenze `>` statt `>=`;
    - `min_tokens` hält EOS zurück;
    - `min_tokens` ohne Wirkung;
    - Trefferschranke mit Prompt-Logprobs fehlt.

  Zwei Mutationen erkannte die Wiedergabe erst mit den Szenarien `continuation` und `preempt_resume`, die dafür hinzukamen: das Prefill-Ende ohne die Ausgabe einer wiederaufgenommenen Anfrage und das fehlende Veröffentlichen der Zustände. Sieben Mutationen sind auf unseren Routen ohne Wirkung:

  | Mutation | warum ohne Wirkung |
  |---|---|
  | Anfrage mit veralteter Ausgabe wartet nicht; übersprungene Anfragen kommen in umgekehrter Reihenfolge zurück | Mit zwei Schritten im Flug trifft eine Verdrängung in Plan N nur Token aus Plan N−1, denn eine im selben Plan schon geplante Anfrage wird nie verdrängt. Deren Ausgabe kommt vor Plan N+1 zurück. Beim nächsten Plan ist die veraltete Ausgabe also immer verarbeitet. Den Zähler vergleicht der Test, er stimmt |
  | veraltete Ausgabe löst Platzhalter auf | Die Verdrängung setzt die Platzhalter auf 0 |
  | Zustände auch ohne Platzhalter veröffentlicht | Mit asynchronem Scheduling hat jede Zeile, die sampelt, einen Platzhalter |
  | kein Schnitt an der Abzweigung | Der Schnitt läge mindestens 2 112 Token hinter dem Anfang des Chunks. Mit 4 096 < 2 × 2 112 Token je Schritt endet jeder Chunk vorher an einer Blockgrenze oder an der letzten Cache-Position. Kein Qwen4-Profil plant mehr als 4 096 Token je Schritt |
  | `skip_reading_prefix_cache` nicht aus den Prompt-Logprobs abgeleitet | Gleichwertig: Ohne erste bewertete Zeile ergibt auch der andere Zweig die Schranke 0. Die Mutation „Schranke fehlt“ ist erkannt |
  | Watermark-Merker immer gesetzt | Watermark 0 auf allen Routen |

- **Workspace** auf ki-rig, Stand a14a8021b3:
  - `cargo test --release --workspace`: 37 Testprogramme, alle 174 Tests grün.
  - `cargo clippy --workspace --all-targets -- -D warnings` und `cargo fmt --all -- --check` sind sauber.

### 10.4 Befunde

- **Blöcke zum Nullen** (offener Punkt aus §4):
  - Gemeldet werden genau die neu belegten Blöcke der Gruppe 5. Die Blockliste einer neuen Anfrage in `NewRequestData` enthält dagegen alle ihre Blöcke, auch die eines Präfix-Treffers. Diese sind schon berechnet und werden nicht genullt.
  - Geprüft am Schedule-Tape von c7 und c7b: In beiden Läufen sind es 7 Schritte, jeweils mit einer neuen Anfrage mit Treffer (2 112 oder 4 224 Token). Die fehlenden Blöcke sind genau deren Trefferblöcke. Die übrigen 457 Schritte melden alle neuen Blöcke.
  - In den Goldens gilt dasselbe: 4 826 Schritte melden alle neuen Blöcke, 133 nur einen Teil, und dort fehlen genau die Trefferblöcke.
  - Im Port liefert `take_new_block_ids` (Baustein 3) die Blöcke, der Runner nullt nur sie (§9.3).
- **Von der Ausgabe gefüllte Blöcke** (`continuation`):
  - Die Folgeanfrage trifft nur den Block aus dem Prompt (2 112 Token), nicht den, den die Antwort gefüllt hat (4 224). Einen Mamba-Zustand hält der Manager nur an der Replay-Grenze des Prompts und an einer Abzweigung (Retention 0, §9.5).
  - Das Veröffentlichen der fertigen Zustände in `update_from_output` ist trotzdem sichtbar: Es hasht den Block, und ein gehashter Block kommt später aus der Freiliste als ein ungehashter. Ohne das Veröffentlichen bekäme die Folgeanfrage auf 4×262K in Gruppe 5 Block 7 statt 28.
  - Gemessen mit einer Sonde im Port: Das Veröffentlichen ändert den Zustand des Managers in den Goldens genau einmal je Route mit Präfix-Caching, beim Ende von t0 an `max_tokens`. Nach einem Stopp-Token hat der Extraschritt den Block schon gecacht.
- **Wiederaufnahme unter Speicherdruck** (`preempt_resume`):
  - Auf den Routen mit mehreren Plätzen und Präfix-Caching wird u1 34-mal verdrängt.
  - Die Referenz lässt u1 wieder zu, sobald seine ganze Sequenz in den Pool passt. Im Prefill belegt u1 aber mehr Zustandsblöcke als im Decode, und beim nächsten Schritt über eine Blockgrenze fehlt u0 ein Block. Das wiederholt sich alle drei Schritte, bis u0 endet.
  - Das ist Verhalten der Referenz; der Port bildet es nach und ändert nichts daran. Auf 1×1M (ein Platz) und ohne Präfix-Caching kommt es nicht dazu.
  - Der Prefill der wiederaufgenommenen Anfrage läuft über ihre Ausgabe. Die Chunks sind 2 112, 2 112 und 74 Token, denn das Prefill-Ende ist `max(num_prompt, num_tokens − 1)`. Mit dem Ende des Prompts allein wäre der erste Chunk 4 096 Token lang.
- **Prefill-Schwellen**, Schritte je Szenario gegen die Schwelle 0:
  - Auf den Routen mit `align` ist die Schwelle 2 560 in jedem Ereignis gleich der Schwelle 0. Die Chunks enden dort ohnehin spätestens nach 2 112 Token.
  - 1 024 und 512 schneiden kleinere Chunks und ändern die Schrittfolgen. In den kleinen Pools ändern sie auch die Verdrängungen: `preempt_queue` auf 4×262K hat 3 Verdrängungen, mit 1 024 sind es 8 und mit 512 5.
  - Ohne Präfix-Caching wirkt auch 2 560, denn die Chunks reichen dort bis 4 096 Token.
- **Prompt-Logprobs mit erster bewerteter Zeile 2 500** (`logprobs`, g2): kein Treffer. Den Zustand bei 2 112 hält der Manager nicht, nur den an der Replay-Grenze 4 224; die Schranke 2 500 lässt diesen nicht zu. g3 ohne Prompt-Logprobs trifft 4 224 Token.

### 10.5 Offene Punkte aus Baustein 4

Die Punkte für Baustein 4 aus §7, §8.6 und §9.6 sind erledigt: Schwellen-Goldens (§10.1), Blöcke zum Nullen (§10.4), Abschlüsse im nächsten Plan und der Scheduler selbst (§10.2).

| Punkt | Wohin |
|---|---|
| Scheduler in Rang 0 der Engine-Schleife, `ModelRunnerOutput` aus dem Runner, Pläne an die Ränge. Die Stoppprüfung des Runners (`vllm-runner/src/stop.rs`, seit Phase 2) entfällt dann zugunsten von `check_stop` in `vllm-core`. | Baustein 5, erledigt (§11.1, §11.2) |
| Prompt-Logprobs des Runners in `EngineCoreOutput` durchreichen. Die Referenz liefert sie nur zusammen mit einem Ausgabetoken, nie für einen Chunk davor (Invariante in `update_from_output`). | Baustein 5, erledigt (§11.1, §11.4) |
| Stopp-Strings: Das Frontend bricht die Anfrage über `finish_requests` ab (PLAN §2.8). | Baustein 8 |
| Die Goldens decken die Blocklayouts der Routen auf TP2 ab, wie in §9. Für die TP4-Routen auf 4 × T10 ist das Layout nicht geprüft; Mamba-Block und Gruppen übernimmt der Scheduler aus der KV-Konfiguration. | Lauf auf 4 × T10 |

## 11. Engine-Schleife und Ränge (Baustein 5)

### 11.1 Runner

- **Pläne an die Ränge** (0ef6b3e9b4): `ProcessGroup::broadcast` von Rang 0 schreibt den Plan direkt in die Verbindungen. Rang 0 wartet auf keinen anderen Rang; die übrigen blockieren im Lesen, bis der Plan kommt. Es gibt kein aktives Warten. vllm-sys bekommt dazu `cuda::mem_get_info` und `cuda::empty_cache`.
- **Runner** (ab8b239066):
  - Eine neue Anfrage trägt `prefill_token_ids` und `prompt_len`. Eine verdrängte Anfrage kommt so mit ihren bisherigen Ausgaben zurück. Der Plan trägt die verdrängten Anfragen und die Nullungsliste des Schedulers.
  - Prompt-Logprobs rechnet der Runner wie `PromptLogprobsWorker`: Zeilen über alle Chunks, zurückgegeben mit dem ersten Ausgabetoken. Eine wiederaufgenommene Anfrage liefert keine zweiten.
  - Die Stoppprüfung läuft über `check_stop` aus `vllm-core`. `stop.rs` leitet nur noch die `StopParams` aus den Sampling-Parametern ab.
  - Block-IDs aus Plänen prüft der Runner gegen seinen Pool (ad094a3834). Eine ID außerhalb des Pools ist ein Fehler und kein Schreibzugriff hinter den KV-Puffer.

### 11.2 Engine-Kern und Eingangsschleife

`vllm-runner/src/engine.rs` und `plan.rs` (581862415f):

- `EngineCore::step` entspricht `step_with_batch_queue` (`v1/engine/core.py:758-870`) mit der Queue von zwei Schritten. Frühe Abbrüche greifen vor `update_from_output`.
- Der Port rechnet einen Schritt in der Schleife selbst, nicht neben ihr. Die Queue ändert daher, wann die Engine wartet, nicht was sie plant. Anfragen, die in dieser Zeit eintreffen, behandelt sie seit Baustein 11 wie die Referenz (§17.5).
- `kv_cache_config` und `scheduler_config` leiten die Einstellungen des Schedulers aus dem KV-Layout des Runners und der Route ab.
- `RankExecutor` schickt jeden Plan an die übrigen Ränge, die ihn in `serve_plans` ausführen. Die Pläne sind binär kodiert (`plan.rs`).
- `run_engine` ist die Schleife von `run_busy_loop` über Kanäle: Ohne Arbeit wartet sie auf Anfragen, vor jedem Schritt nimmt sie die neuen auf, nach jedem Schritt schickt sie die Ausgaben weiter.
- Die Engine fährt nur Routen mit einem gemeinsamen Blockpool. Die NVFP4-KV-Route mit einem Pool je Gruppe (`KvPlan::Compact`) lehnte sie ab (§11.6), bis Baustein 11 (§17.2).

### 11.3 Blockzahl aus dem eigenen Speicher

`vllm-runner/src/rank.rs` (ad094a3834). Der Pool eines Rangs hat eine von drei Größen:

- die Zahl der Route, wie bisher;
- eine feste Zahl, gleich auf allen Rängen. Das ist der Weg für Paritätsläufe; die Referenz fixiert ihre Zahl dort über `--kv-cache-memory-bytes`;
- eine gemessene Zahl. Sie folgt der Rechnung der Referenz:
  - `determine_available_memory` (`v1/worker/gpu_worker.py:678-801`), `memory_profiling` (`utils/mem_utils.py:245-345`) und `request_memory` (`v1/worker/utils.py:843`);
  - Startpunkt ist der freie Speicher nach den Kommunikatoren, mit geleertem Cache;
  - danach laden Gewichte und Kernel, und ein Probelauf rechnet einen Schritt;
  - verbraucht ist, was danach weniger frei ist; dazu kommt die Spitze des Probelaufs über dem, was belegt bleibt;
  - verfügbar ist `ceil(total × gpu_memory_utilization)` abzüglich beider. Die Blöcke sind verfügbar ÷ Seitengröße, das Minimum über die Ränge;
  - eine CUDA-Graph-Schätzung entfällt, denn die Routen laufen eager.

**Abweichungen des Probelaufs von der Referenz:**

| Punkt | Referenz | Port |
|---|---|---|
| Anfragen | `_dummy_run(max_num_tokens, is_profile=True)`: 4 096 Token über `max_num_seqs` Anfragen, der Rest je ein Token auf den letzten (`gpu/input_batch.py:135-162`) | gleich. In `align` höchstens ein Mamba-Block je Anfrage, wie der Scheduler schneidet; auf keiner heutigen Route wirksam |
| Attention | `skip_attn=True` | ein echter Schritt mit Attention auf einem kleinen Pool. Dessen Bytes zieht der Port von der Spitze ab |
| Sampler | zwei Durchgänge, der zweite mit `SamplingParams.for_sampler_warmup()` (`sampling_params.py:1480-1496`, `gpu/model_runner.py:1041-1064`) | ein Schritt mit Standardparametern. Bei höchstens vier Zeilen geht es um wenige MiB (erschlossen) |
| Prompt-Logprobs | nicht im Probelauf | im Probelauf, 20 je Anfrage. Ohne sie reicht die Zahl nicht (unten) |
| Allokator | `_scoped_allocator_max_split(max_split_size_mb=20)` im Probelauf | nicht nachgebildet; die Rechnung nutzt die belegte Spitze, nicht die reservierte |
| Vielfache von 16 | – | eine gemessene Zahl, die ein Vielfaches von 16 ist, wird um eins kleiner. Die AOT-Kernel sind auf die Blockzahl spezialisiert wie Triton per JIT (`_compress_qsa_groups_kernel`, Ringseiten), und die Rezepte enthalten nur die Variante der Routenzahlen. Eine feste Zahl bleibt, wie sie ist; mit 256 Blöcken meldet der Kernel die fehlende Variante |
| erweiterbarer KV-Cache | auf TP4 ohne `--kv-cache-memory-bytes` an (§1) | nicht portiert; die TP2-Routen laufen mit `--no-enable-extensible-kv-cache` |

**Gemessen** auf ki-rig, beide Ränge, `GPU_UTIL` 0,95 wie in den FP8-Profilen für 2×2080 Ti:

| Route | Referenz | Port ohne Prompt-Logprobs im Probelauf | Port mit Prompt-Logprobs |
|---|---:|---:|---:|
| fp8kv (1×1M) | 668 | 725 | 659 |
| fp8kv2x (2×524K) | 668 | 726 | 660 |
| fp8kv3x (3×300K) | 668 | 726 | 660 |
| fp8kv4x (4×262K) | 667 | 726 | 660 |

Aufschlüsselung für fp8kv4x auf Rang 0:

- gesamt 21,48 GiB; frei nach den Kommunikatoren 21,03 GiB; angefordert 20,41 GiB;
- verbraucht 11,71 GiB;
- Spitze 0,46 GiB, mit Prompt-Logprobs 1,22 GiB;
- verfügbar 8,22 GiB bzw. 7,48 GiB;
- ein Block hat 11,60 MiB.

Der Port braucht ohne Prompt-Logprobs 0,66 GiB weniger als die Referenz außerhalb des KV-Cache (Referenz: 7,56 GiB verfügbar, §4). Mit ihnen liegt er 7 bis 9 Blöcke unter ihr. Auf den drei Profilen mit mehreren Anfragen hält jede gemessene Zahl weiter so viele Anfragen voller Länge, wie das Profil verspricht. Nach den Serverlogs der Referenz braucht eine solche Anfrage 134 Blöcke auf 4×262K, 152 auf 3×300K und 258 auf 2×524K (§8.3); das sind 536, 456 und 516 Blöcke.

### 11.4 Tests

- **Ohne GPU** (`vllm-runner/tests/engine.rs`):
  - Alle 180 Szenarien der fünf Routen laufen über den Engine-Kern, ereignisgleich zur Referenz. Ein Stellvertreter des Runners spiegelt den Zustand aus den Plänen, mit Kodierung und Rückweg der Pläne.
  - Geprüft werden außerdem die abgeleiteten Einstellungen gegen `config.json`, frühe Abbrüche, die Kanalschleife und die Anfragen des Probelaufs auf den vier FP8-Routen und einer `align`-Variante von 1×1M.
  - Unit-Tests für die Kodierung der Pläne, die Bereichsprüfung der Block-IDs und die Rundung um Vielfache von 16.
- **Auf den GPUs:**
  - `ranks_measure_their_kv_blocks` misst die vier FP8-Routen (§11.3). Danach rechnet der Test den Schritt des Probelaufs neben dem gemessenen Pool.
  - `ranks_run_the_engine_on_the_route` und `ranks_run_the_engine_without_prefix_caching`: Rang 0 fährt den Engine-Kern über die echten Runner beider Ränge. Der Pool hat fest 300 Blöcke. Die Szenarien kommen aus den Goldens.
  - Verglichen werden die Ereignisse wie ohne GPU. Für Anfragen mit Prompt-Logprobs ab der ersten Zeile prüft der Test außerdem den Aufbau: einmal, mit dem ersten Token, Zeilen gleich Prompt − 1, Prompt-Token und Rang ≥ 1 je Zeile, Logprob ≤ 0. Die Werte selbst sind Sache von Baustein 6.
  - **Ergebnis: grün.**

    | Lauf | Szenarien | Schritte | Ereignisse | Verdrängungen | Enden: Länge / Stopp / Wiederholung / Abbruch |
    |---|---:|---:|---:|---:|---|
    | 4×262K | 11 | 990 | 2 118 | 42 | 54 / 5 / 2 / 5 |
    | 4×262K ohne Präfix-Caching | 4 | 498 | 1 038 | 1 | 15 / 4 / 2 / 0 |

    Die 11 Szenarien sind `aborts`, `continuation`, `edges`, `junction`, `logprobs`, `lru`, `preempt_queue@1024`, `preempt_resume`, `repeat_and_salt`, `stops` und `twins_same_step@512`; ohne Präfix-Caching `junction`, `preempt_queue@1024`, `preempt_resume` und `stops`. `logprobs` läuft ohne die erste bewertete Zeile 2 500 der Goldens, denn die API kennt keinen Startpunkt.
- **Workspace** auf ki-rig: siehe §11.7.

### 11.5 Befunde zum Speicher

Die Engine-Tests liefen zuerst mit der Zahl der Route und mit gemessenen Zahlen. Vier Läufe auf 4×262K, die ersten drei ohne `PYTORCH_CUDA_ALLOC_CONF`, wie die Referenz auf 2×2080 Ti läuft:

| Pool | Ergebnis |
|---|---|
| 667 (Zahl der Route) | Abbruch in `preempt_resume`: libtorch bekommt die 486 MiB für einen Logits-Chunk der Prompt-Logprobs nicht (1 024 Zeilen × 248 832 × bf16). 21,08 GiB belegt, davon 19,90 GiB durch libtorch und 0,59 GiB reserviert, aber frei |
| 726 (gemessen, ohne Prompt-Logprobs im Probelauf) | Abbruch in `logprobs`, dieselbe Anforderung |
| 659 (gemessen, mit Prompt-Logprobs) | Abbruch in `preempt_queue@1024`: `cuLaunchKernelEx` für `_qsa_sparse_paged_gqa_splitk_kernel` meldet `CUDA_ERROR_OUT_OF_MEMORY` |
| 659, `expandable_segments:True` | beide Tests grün. Am Ende 0,38 GiB frei, ohne Präfix-Caching 0,21 GiB |

Die Speicherwerte nach jedem Szenario mit festen 300 Blöcken erklären den dritten Lauf:

- Belegt bleiben 15,01 GiB, davon 3,40 GiB KV-Cache. Die belegte Spitze liegt 1,21 GiB darüber, genau die Spitze des Probelaufs.
- Reserviert sind bis zu 17,04 GiB, also 0,82 GiB über der belegten Spitze. Das ist Fragmentierung des Caching-Allokators.
- Außerhalb von libtorch wächst der Speicher in `preempt_queue@1024` um 0,26 GiB: frei sinkt, reserviert bleibt gleich. Das ist der Treiber beim ersten Start eines Kernels, vermutlich lokaler Speicher oder ein Modul (erschlossen; geklärt in §23.5: lokaler Speicher).
- Die Rechnung der Referenz lässt über `requested` nur 21,48 − 20,41 GiB, abzüglich des Kontexts vor dem Startpunkt (0,35 bis 0,45 GiB), also rund 0,65 GiB. Fragmentierung und Treiber brauchten zusammen 1,08 GiB.
- Mit erweiterbaren Segmenten sinkt die Fragmentierung auf 0,21 bis 0,38 GiB, und die Läufe passen knapp.

Weitere Befunde:

- Ob die Referenz bei 0,95 Prompt-Logprobs über 1 024 Zeilen und mehr ausliefert, war hier noch nicht gemessen. Baustein 6 hat es geprüft: Sie tut es nicht (§12.3).
- Läuft auf einer GPU noch ein Prozess aus, misst ein Rang zu hoch: Im letzten Lauf hatte Rang 1 am Startpunkt 0,3 GiB weniger frei und kam auf 665 Blöcke. Das Minimum über die Ränge fing das ab. Die Referenz rechnet gleich.
- Rang 0 der Tests ist der Testprozess selbst. In der ersten Workspace-Regression hielt sein Caching-Allokator nach dem Messtest dessen Speicher. Der folgende Engine-Test hing mit 21,6 GiB auf GPU 0 ohne Last, während GPU 1 voll lief; Rang 1 wartete vermutlich in einem Kollektiv (erschlossen; warum so ein Fehler zum Stillstand führte, steht in §23.6). Seit c758395210 leert `with_sized_runner` den Cache nach dem Lauf. Damit läuft `tests/engine.rs` in einem Prozess durch: Messung, dann beide Engine-Tests mit 300 Blöcken.

### 11.6 Offene Punkte aus Baustein 5

Die Punkte für Baustein 5 aus §8.6, §9.6 und §10.5 sind erledigt: Blockzahl (§11.3), Engine-Schleife und Ränge (§11.2), Stoppprüfung über `vllm-core` und Prompt-Logprobs in den Ausgaben (§11.1).

| Punkt | Wohin |
|---|---|
| Speicherrand des Servers: Mit der Rechnung der Referenz reicht der Rand nicht für Fragmentierung und Treiberspeicher (§11.5). Möglich sind erweiterbare Segmente (0,2 bis 0,4 GiB Rand gemessen), ein fester Abzug oder ein kleineres `GPU_UTIL`. Das berührt das Host-Ziel „mindestens die Kapazität der Referenz“ | untersucht in §23; offen ist nur noch, ob der Server erweiterbare Segmente selbst einschaltet |
| Paritätsläufe mit fester Blockzahl auf beiden Seiten, in der Referenz über `--kv-cache-memory-bytes` | Baustein 6 |
| Ob die Referenz bei 0,95 Prompt-Logprobs über 1 024 Zeilen ausliefert | Baustein 6 |
| NVFP4-KV-Route (Pool je Gruppe, ohne Präfix-Caching) in der Engine | vor Baustein 10 |
| Die Route `fp8kv` (1×1M) läuft im Runner ohne `align`, der Launcher schaltet für FP8-KV Präfix-Caching mit `align` ein (Entscheidung 4). Die Goldens von 1×1M laufen mit `align` | vor Baustein 10 |
| Blockzahl der TP4-Routen über den erweiterbaren KV-Cache | Lauf auf 4 × T10 |

### 11.7 Regression

Workspace auf ki-rig, Stand c758395210:

- `cargo test --release --workspace -- --test-threads=1`: 38 Testprogramme und 5 Doc-Test-Abschnitte, alle 187 Tests grün. Darunter ist `tests/engine.rs` mit Messung und beiden Engine-Läufen in einem Prozess.
- `cargo clippy --workspace --all-targets -- -D warnings` und `cargo fmt --all -- --check` sind sauber.

## 12. Parität der Engine (Baustein 6)

### 12.1 Verfahren

Über HTTP kommt eine Anfrage an, wann sie ankommt, und wer mit wem in einem Schritt rechnet, bestimmt die Bits. Der Vergleich hält deshalb die Ankünfte fest:

1. **Referenzlauf A** (`rust/parity/run_engine.sh <lauf> main`): Ein Client hält `max_num_seqs` + 2 Anfragen offen, es wartet also fast immer jemand. Das Schedule-Tape (`rp_schedule.py`) hält je Anfrage fest, nach wie vielen Plänen (`schedule()`) und wie vielen Ausgaben (`update_from_output()`) sie in den Scheduler kam. Dazu schreibt `rp_topk.py` je Rang jede Blockauswahl des QSA-Indexers mit.
2. **Referenzlauf B** (`run_engine.sh <lauf> repeat <A>`): dieselben Anfragen an einen neuen Server. `rp_arrivals.py` hält jede zurück und gibt sie an der Stelle frei, an der sie in A eintrat. Das zeigt, was die Referenz bei gleichem Schedule selbst reproduziert.
3. **Port frei** (`run_engine_port.sh <lauf> <A>`): Das Programm `rustport-engine` lässt dieselben Anfragen mit denselben IDs an denselben Stellen in seine Engine eintreten.
4. **Port mit Wiedergabe** (`--topk`): wie 3, aber jeder Rang übernimmt die Blockauswahl aus A. Dann bleibt nichts dem Zufall überlassen (Abweichung A6), und jede Anfrage muss bei jeder Länge bitgleich sein.

Die Stellen sind reproduzierbar, weil `step_with_batch_queue` in diesem Fork nicht auf die Zeit schaut: Ob die Engine plant oder eine Ausgabe abholt, hängt allein an der Länge der Queue und an den Anfragen. Die Anfragen tragen feste IDs (`X-Request-Id`), denn der Runner gibt die Plätze gleichzeitig beendeter Anfragen in der Reihenfolge der IDs frei.

`engine_compare.py` vergleicht zwei Läufe: das Schedule-Tape Ereignis für Ereignis (Ankünfte, Token je Anfrage, Präfix-Treffer, Blocklisten, Nullungslisten, Verdrängungen, Abschlüsse, Reihenfolgen), danach je Anfrage Token, Abschlussgrund, Top-Logprobs und Prompt-Logprobs.

Beide Seiten rechnen mit derselben festen Blockzahl, in der Referenz über `--kv-cache-memory-bytes` (12 165 120 Byte je Block).

### 12.2 Läufe und Ergebnisse

Der Hauptsatz (`engine_set.py`, Last `main`) hat 84 Anfragen in zwei Phasen: 58 gemischte (kurze, mittlere und lange Prompts bis 256 000 Token, Sampling mit und ohne Seed, Strafen, Prompt-Logprobs) und 26 mit gemeinsamen Präfixen (gleiche Dokumente mit anderen Fragen, ein Teil eines Dokuments, fortgesetzte Antworten, `cache_salt`, Prompts mit genau zwei Blöcken und einem Token mehr). Alle Läufe rechnen auf 2 × 2080 Ti mit dem NVFP4-Checkpoint, FP8-KV, 550 Blöcken und Präfix-Caching mit align; Spec-Decode ist aus.

43 Anfragen bleiben bis 2 048 Token Kontext, 39 liegen darüber, 2 ziehen ohne Seed. „Bitgleich“ heißt: gleiche Token, gleicher Abschlussgrund, gleiche Top-Logprobs und Prompt-Logprobs.

| Route | Vergleich | Schedule | bis 2 048 | darüber | ohne Seed |
|---|---|---|---|---|---|
| 4×262K | Port mit Wiedergabe gegen A | gleich, 3 783 Schritte | 43/43 | 39/39 | 2/2 ¹ |
| 4×262K | Port frei gegen A | gleich | 43/43 | 0/39 | 2/2 ¹ |
| 4×262K | Referenz B gegen A | gleich | 43/43 | 0/39 | 2/2 |
| 3×300K | Port mit Wiedergabe gegen A | gleich, 4 967 Schritte | 43/43 | 39/39 | 2/2 ¹ |
| 3×300K | Port frei gegen A | gleich | 43/43 | 0/39 | 2/2 ¹ |
| 3×300K | Referenz B gegen A | gleich | 43/43 | 0/39 | 2/2 |
| 2×524K | Port mit Wiedergabe gegen A | gleich, 7 343 Schritte | 43/43 | 39/39 | 2/2 ¹ |
| 2×524K | Port frei gegen A | gleich | 43/43 | 0/39 | 2/2 ¹ |
| 2×524K | Referenz B gegen A | gleich | 43/43 | 0/39 | 2/2 |

¹ Der Port zieht ohne Seed andere Token (Entscheidung aus Phase 3). Bis zu der Stelle, an der sich die Token trennen, sind die Logprobs gleich.

In jedem dieser Läufe kommen 12 Anfragen mit zusammen 111 936 Token aus dem Präfix-Cache. Trefferlängen und Blocklisten stehen im Schedule-Tape und sind gleich.

**Streuung über 2 048 Token** (`spread.py`, Port frei gegen A und B): Gezählt wird, wie oft der Port am ersten Ausgabetoken weiter von einem der beiden Referenzläufe entfernt ist als diese voneinander. Ein dritter Lauf der Referenz käme im Mittel auf zwei Drittel der Anfragen.

| Route | Port am weitesten entfernt | erwartet | P(mindestens so viele) | Port trennt sich zuerst |
|---|---|---|---|---|
| 4×262K | 26/39 | 26,0 | 0,575 | 7/39 |
| 3×300K | 28/39 | 26,0 | 0,311 | 7/39 |
| 2×524K | 25/39 | 26,0 | 0,699 | 8/39 |

Mit nur zwei Referenzläufen ist dieser Test schwach: Auffällig (P < 0,05) wären erst 32 von 39. Die exakte Aussage über 2 048 Token liefert die Wiedergabe.

**Kleiner KV-Cache** (4×262K mit 140 Blöcken, keine ausgelieferte Konfiguration):

| Last | Vergleich | Schedule | bis 2 048 | darüber |
|---|---|---|---|---|
| `tight` | Port mit Wiedergabe gegen A | gleich, 516 Schritte, Anfragen warten auf Blöcke | 4/4 | 5/5 |
| `tight` | Port frei gegen A | gleich | 4/4 | 0/5 |
| `tight` | Referenz B gegen A | gleich | 4/4 | 0/5 |
| `preempt` | Port mit Wiedergabe gegen A | gleich, 1 118 Schritte, 12 Verdrängungen | 5/5 | 6/6 |
| `preempt` | Port frei gegen A | gleich | 5/5 | 0/6 |
| `preempt` | Referenz B gegen A | gleich | 5/5 | 0/6 |

Streuung: `tight` 3/5 (erwartet 3,3), `preempt` 6/6 (erwartet 4,0; P = 0,088). Die sechs von `preempt` sind für sich nicht auffällig, und der Hauptsatz bestätigt sie nicht.

**Nahe der Kontextgrenze** (Last `long`): ein Prompt, der `max_model_len` bis auf rund 1 500 Token füllt, neben zwei kurzen Anfragen und einer mit 30 000 Token, danach dasselbe Dokument mit einer anderen Frage aus dem Präfix-Cache.

| Route | Längster Prompt | Präfix-Treffer | Vergleich | Schedule | bis 2 048 | darüber |
|---|---|---|---|---|---|---|
| 2×524K | 522 817 Token | 521 664 Token | Port mit Wiedergabe gegen A | gleich, 940 Schritte | 3/3 | 3/3 |
| 2×524K | | | Port frei gegen A | gleich | 3/3 | 0/3 |
| 2×524K | | | Referenz B gegen A | gleich | 3/3 | 0/3 |
| 3×300K | 298 526 Token | 297 792 Token | Port mit Wiedergabe gegen A | gleich, 575 Schritte | 3/3 | 3/3 |

Auf 4×262K reicht schon der Hauptsatz mit 256 000 Token nahe an die Grenze.

### 12.3 Befunde

- **Ankünfte während eines Schritts:** Die Referenz nimmt Anfragen auch auf, während sie auf die Ausgabe eines Schritts wartet (`EngineCore._wait_for_output`, `v1/engine/core.py:1928`). Der Port rechnet den Schritt zu Ende und nimmt sie danach auf. Am Plan ändert das nichts: Der nächste entsteht in beiden Fällen erst nach dieser Ausgabe. `engine_compare.py` stellt solche Ankünfte deshalb hinter die Ausgabe.
- **Fehler im Port, behoben** (a687de7887): Verlangt eine Anfrage weniger Top-Logprobs als eine andere im selben Batch, ist ihre Zeile breiter als `num_logprobs + 1`. Die Referenz schneidet die Zeile auf die Spalten der Anfrage und fasst danach doppelte Token zusammen (`append_logprobs_for_next_position`, `logprobs.py:178`). Der Port tat es umgekehrt und lieferte einen Eintrag zu viel. Token und Werte waren richtig. Allein hat eine Anfrage genau diese Spalten, daher zeigte es keiner der früheren Läufe.
- **Prompt-Logprobs bei der Cache-Größe des Profils:** Die Referenz liefert sie über 1 024 Zeilen und mehr nicht aus (Lauf `p5-b6-plp`, 4×262K, 667 Blöcke, `GPU_UTIL` 0,95). Eine einzelne Anfrage mit 4 000 Prompt-Token und `prompt_logprobs` 20 endet mit `torch.OutOfMemoryError` in `compute_prompt_logprobs`: Angefordert sind 486 MiB, frei sind 248 MiB. Der Engine-Prozess endet damit, und jede weitere Anfrage bekommt HTTP 500. Der Port zählt Prompt-Logprobs im Probelauf mit und kommt deshalb auf 7 Blöcke weniger (§11.3). An der Referenz ist nichts geändert.
- **Verdrängung auf den Profilen:** Der Launcher beendet einen Server, dessen KV-Cache nicht `MAX_NUM_SEQS` Anfragen mit `MAX_MODEL_LEN` Token fasst (`validate_configured_kv_concurrency`). Auf den Profilen gibt es deshalb praktisch keine Verdrängung. Für die Läufe `tight` und `preempt` (140 Blöcke) überspringt die Fork-Kopie diese Prüfung auf ausdrücklichen Wunsch (`allow_tight_kv.sh`, `RUSTPORT_ALLOW_TIGHT_KV=1`).
- **Verdrängung und Wiederaufnahme:** Im Lauf `preempt` verdrängt die Referenz zwölfmal: zwei Anfragen mit 82 228 Token je dreimal und zwei kurze je dreimal, eine mit Seed und Strafen, eine mit Prompt-Logprobs. Lange kommen teils mit 78 144 oder 80 256 Token aus dem Präfix-Cache zurück, teils von vorn. Der Port verdrängt in denselben Schritten und liefert mit der Blockauswahl der Referenz alle 11 Anfragen bitgleich. Im Lauf `tight` wird nichts verdrängt; dort warten Anfragen, bis genug Blöcke frei sind.

### 12.4 Was die Läufe nicht abdecken

- **Spec-Decode:** Alle Läufe rechnen ohne DFlash2 und damit ohne die Schwelle für lange Prefills (§1, Punkt 2). Mit DFlash2 folgt der Vergleich in Phase 6.
- **Blockzahl der Profile:** Beide Seiten rechnen mit 550 Blöcken statt mit den 667 des Profils, damit Prompt-Logprobs in die Referenz passen.
- **Abbrüche durch den Client:** Der Paritätssatz bricht keine Anfrage ab. Den Schedule mit Abbrüchen prüft das Szenario `aborts` aus §11.4, ohne GPU und auf beiden Rängen; die Ausgaben der übrigen Anfragen sind dabei nicht gegen die Referenz verglichen. Abbrüche über getrennte Verbindungen gehören zum HTTP-Server (Bausteine 10 und 11).
- **Text:** Die Anfragen kommen als Token-IDs. Tokenizer, Chat-Encoding, Stoppstrings und Parser folgen in den Bausteinen 7 bis 9.

Offen aus §11.6 bleiben der Speicherrand des Servers, die NVFP4-KV-Route in der Engine, `align` auf 1×1M und die Blockzahl der TP4-Routen. Die beiden Punkte für Baustein 6 sind erledigt.

### 12.5 Regression

Workspace auf ki-rig, Stand der Crates a687de7887:

- `cargo test --release`: 39 Testprogramme und 5 Doc-Test-Abschnitte, alle 192 Tests grün. `vllm-core` und `vllm-loader` liefen ohne GPU, `vllm-sys`, `vllm-model` und `vllm-runner` danach mit `--test-threads=1` auf beiden GPUs.
- `cargo clippy --workspace --all-targets -- -D warnings` und `cargo fmt --all -- --check` sind sauber.
- Der erste Port-Lauf auf 4×262K lief vor der Korrektur der Top-Logprobs (§12.3). Er ist mit dem korrigierten Port wiederholt; die Tabellen in §12.2 nennen die Wiederholung.

## 13. Tokenizer und Chat-Kodierung (Baustein 7)

### 13.1 Herkunft und Lizenz (Entscheidung 2)

Der Vergleich mit dem Upstream-Modell `Qwen/Qwen4-35B-A3B` (Revision c93e56b88723, Lizenz Apache-2.0) lief über die Prüfsummen der Dateiliste von Hugging Face. Dateiinhalte mussten dafür nicht geladen werden.

- **Gleich** mit dem NVFP4-Checkpoint: `encoding_qwen4.py`, `tokenization_qwen4.py`, `processing_qwen4.py`, `qwen4_detector.py`, `tokenizer_config.json`, `tiktoken.model`, die Konfigurationen der Bild- und Videoprozessoren, `generation_config.json`, `configuration.json` und `README-tokenizer.md`. `LICENSE.upstream` im Checkpoint ist die Lizenzdatei des Upstream-Modells („Copyright 2026 Alibaba Cloud“).
- **Verschieden**, wie bei einem quantisierten Checkpoint zu erwarten: `config.json`, README, `LICENSE`, `.gitattributes` und der Gewichtsindex.

Damit gilt der erste Zweig der Entscheidung: Der Port leitet unter Apache-2.0 aus diesen Dateien ab und nennt Alibaba Cloud und das Qwen Team in den abgeleiteten Dateien (`tokenizer.rs`, `chat/encoder.rs`).

### 13.2 Goldens der Referenz

`kernels-aot/golden/text.sh` lässt die Klassen der Referenz auf der CPU rechnen, in vier Teilen nebeneinander (rund 23 s). Der Lauf heißt `p5-text`.

| Datei | Fälle | Inhalt |
|---|---|---|
| `tokenizer.json` | 1 | Vokabular, Sondertoken, Oberflächenformen; jeder Codepoint in sechs Umgebungen (Hash je 1 024); `isspace` und `isprintable` |
| `decode.jsonl` | 6 000 | zufällige IDs, auch ungültiges UTF-8 und Sondertoken: Text, Token-Zeichenketten, Text ohne Sondertoken |
| `encode.jsonl` | 20 026 | gewählte und zufällige Texte, mit und ohne Erkennung der Sondertoken |
| `long.jsonl` | 23 | Läufe gleicher Zeichen und Texte bis 1,1 Mio. Zeichen |
| `render.jsonl` | 1 054 | ganze Anfragen über den Weg der Chat-Route und von `/tokenize`: IDs des Prompts und Reihenfolge der Bilder, oder der Fehler |
| `encoder.jsonl` | 78 | `Qwen4ChatEncoder.encode` direkt: Segmente oder der Fehler |
| `prompt.jsonl` | 2 400 | `TokenizeParams` auf Text- und ID-Prompts |
| `json.jsonl` | 8 073 | `json.loads` und `json.dumps` |

- Der Weg über Hugging Face (Text-Prompts) und der direkte Weg über tiktoken (Chat-Segmente) geben in allen 20 026 Texten dieselben IDs. Der Port hat deshalb nur einen Encoder.
- Die Anfragen decken Denken an und aus, alle Werte von `reasoning_effort`, mehrere Runden, erhaltenes und verworfenes Denken, Werkzeuge, umgeordnete Werkzeugergebnisse und Bildplatzhalter ab.

### 13.3 Crate `vllm-text`

Reine CPU-Arbeit ohne `unsafe`:

- **`tokenizer`:** Vokabular aus `tiktoken.model`, Sondertoken aus `tokenizer_config.json`, eigene BPE-Verschmelzung mit Halde. Kein Code aus tiktoken ist übernommen. Die Vortokenisierung nutzt `fancy-regex` 0.19.0, `regex-automata` 0.4.18 und `regex-syntax` 0.8.11, die Versionen aus tiktoken 0.14.0 im Referenz-Image. Unicode-Tabellen und Rücksetzgrenze sind damit dieselben.
- **`chat`:** `parse_chat_messages`, der Qwen4-Encoder und der `Qwen4Renderer` mit der Zusammenführung der `chat_template_kwargs`. Das Ergebnis sind Token-IDs und die Liste der Medien in der Reihenfolge ihrer Platzhalter.
- **`params`:** `TokenizeParams` mit Längenprüfung, Kürzen und den Meldungen der Referenz.
- **`pyjson`:** JSON-Werte mit der Semantik von Python. Werkzeugschemata und Argumente kommen über `json.dumps` in den Prompt, also hängen die Token-IDs an Einzelheiten wie `1.0`, `1e-07`, `Infinity`, beliebig langen Ganzzahlen und der Reihenfolge doppelter Schlüssel. Fehlermeldungen zeigen Werte mit `repr`.

Neue Pakete: `fancy-regex` und `base64` (Entscheidung 1), dazu als deren Abhängigkeiten `regex-automata`, `regex-syntax`, `aho-corasick`, `bit-set` und `bit-vec`.

### 13.4 Tests

`crates/vllm-text/tests/golden.rs` spielt alle Goldens ab, soweit sie zum Baustein gehören; dazu kommen fünf Unit-Tests.

| Vergleich | Ergebnis |
|---|---|
| Vokabular, Sondertoken, Oberflächenformen | gleich |
| alle Codepoints ohne Surrogate in sechs Umgebungen | gleich |
| Decodieren | 6 000/6 000 |
| Codieren, mit und ohne Sondertoken | 20 026/20 026 |
| lange Texte | 23/23, einer davon mit derselben Fehlermeldung |
| ganze Anfragen | 935/935: 885 Prompts, davon 64 mit Bildern in gleicher Reihenfolge; 50 Fehler mit gleicher Meldung und gleichem Parameter |
| Segmente des Encoders | 78/78 |
| Längenprüfung und Kürzen | 1 680/1 680 Parametersätze ohne Auffüllen, je als Text und als IDs |
| JSON | 8 073/8 073; bei Fehlern ist nur verglichen, dass beide Seiten ablehnen |

- **119 Anfragen fehlen** in dem Vergleich: Sie scheitern in der Referenz schon an der Pydantic-Prüfung. Die gehört zum HTTP-Server (Baustein 10); die Fälle liegen dafür im Golden bereit.
- **Echter Text**, einmalig und ohne Golden im Repo: 20 026 Abschnitte aus dem Quellbaum der Referenz (36,1 Mio. Zeichen, 9,56 Mio. Token) geben dieselben IDs.
- **Eingebaute Fehler:** 16 absichtliche Änderungen am Port, je eine Regel der Referenz verletzt. 14 fielen sofort auf. Für die beiden anderen (`uuid` an einem Textteil, Reihenfolge der Bilder bei umgeordneten Werkzeugergebnissen) fehlten Fälle im Golden; seit der Ergänzung fallen alle 16 auf.
- **Fehler im Port, behoben:** Liegt eine Gleitkommazahl genau in der Mitte zwischen zwei gleich kurzen Darstellungen, wählt Python die gerade Ziffer, Rust rundet auf (`-2215599002060575.25`: `.2` gegen `.3`). Das zeigte `json.jsonl`.

### 13.5 Befunde

- **Sehr lange Leerraumläufe:** 1,1 Mio. Leerzeichen vor einem Zeichen beantwortet die Referenz mit HTTP 400 und „Regex error while tokenizing: … Max stack size exceeded for backtracking“. 400 000 gehen. Der Port verhält sich gleich.
- **`reasoning_content`:** Die Prüfung der Anfrage benennt es in `reasoning` um (`chat_completion/protocol.py:600`), die Nachrichtenverarbeitung liest nur `reasoning`. Der Server in Baustein 10 muss das übernehmen, sonst ginge das Denken früherer Runden verloren.

Abweichungen des Ports:

- `padding` (außer `true`), `return_tensors`, `conversation` und `self` in `chat_template_kwargs` lehnt der Port mit einem Fehler ab. In der Referenz scheitern sie oder ändern die Form des Ergebnisses.
- `TokenizeParams` hat kein Auffüllen, keine Kleinschreibung und keine Token-Offsets. Keine Route des Ports setzt sie.
- JSON mit mehr als 1 000 Ebenen lehnt der Port ab. Python bricht an seiner eigenen Rekursionsgrenze ab; verglichen ist das nicht.
- Ein einzelnes Surrogat (`"\ud800"`) wird schon beim Lesen zu U+FFFD, in der Referenz erst in tiktoken. Die IDs sind gleich.
- Werte, die Pydantic nicht durchlässt, etwa eine Zahl als Text eines Teils, geben einen Fehler mit eigenem Wortlaut.

### 13.6 Offene Punkte aus Baustein 7

- **Baustein 10:** Prüfung der Anfragen wie Pydantic samt Umbenennung von `reasoning_content`, Werkzeuge in der Form von `model_dump()`, Übergabe der Fehler als HTTP 400.
- **Teil C:** Laden der Bilder und Auffüllen der Platzhalter. Das Golden hält für 64 Anfragen mit Bildern die Länge nach dem Auffüllen fest; geprüft sind bisher nur die IDs davor. Die Grenzen je Prompt (`--limit-mm-per-prompt`) sind gebaut und nur mit Unit-Tests geprüft. Erledigt in Baustein 12 (§18).
- Detokenizer, Stopp-Strings und Parser folgen in den Bausteinen 8 und 9.

### 13.7 Regression

Workspace auf ki-rig, Stand der Crates 4149961a7c:

- `cargo test --release`: alle 207 Tests grün. `vllm-core`, `vllm-loader` und `vllm-text` liefen ohne GPU (30 Tests), `vllm-sys`, `vllm-model` und `vllm-runner` mit `--test-threads=1` auf den GPUs (177 Tests).
- Testprogramme, die nur eine GPU brauchen, liefen in zwei Bahnen nebeneinander, je eine GPU. Alle anderen folgten einzeln auf beiden GPUs.
- Die zwei Tests des simulierten TP (`vllm-sys/tests/sim_tp.rs`) brauchen das Feature `sim-tp`. Es fehlt, wenn `vllm-sys` allein gebaut wird; sie sind deshalb nachgeholt.
- `cargo clippy --workspace --all-targets -- -D warnings` und `cargo fmt --all -- --check` sind sauber.

## 14. Detokenizer und Ausgabe (Baustein 8)

### 14.1 Goldens der Referenz

`kernels-aot/golden/output.sh` lässt auf der CPU den `OutputProcessor` der Referenz laufen, mit ihrem langsamen Detokenizer, ihrem Logprobs-Prozessor und ihrer Warteschlange je Anfrage. Dazu kommen die Funktionen der Routen, die daraus Antworten machen. Die Ausgaben der Engine sind erfunden, damit jede Tokenfolge vorkommen kann. Der Lauf heißt `p5-output`.

| Datei | Fälle | Inhalt |
|---|---:|---|
| `text.jsonl` | 6 500 | Text je Token für 124 162 Token: Zeichen über mehrere Token, ungültiges UTF-8, Sondertoken, IDs außerhalb des Vokabulars; 500 Prompts, die mitten in einem Zeichen enden |
| `stop.jsonl` | 4 000 | 7 004 Anfragen, davon 2 779 mit `n` > 1: Stopp-Strings, mehrere Token je Schritt, `min_tokens`, `stream_interval`, Abbrüche, langsame Leser; 4 600 Enden durch einen Stopp-String |
| `logprobs.jsonl` | 1 500 | Logprobs der Ausgabe und des Prompts; 5 955 Antworten in den Formaten der Completions- und der Chat-Route, 798 davon mit Echo des Prompts |
| `words.jsonl` | 3 021 | `bad_words` als Tokenfolgen, 215 davon mit Fehler |
| `format.json` | 122 | `usage`, `finish_reason` der Chat-Route, Prüfung von `stop` |

`scheduler.sh` schreibt jetzt auch die Prefill-Statistik der ersten Ausgabe mit: Prompt-Token, Treffer im Präfix-Cache, neu gecachte Token. Der neue Lauf `p5-scheduler-2` gleicht `p5-scheduler` in allen 185 Dateien bis auf diese 889 Einträge.

### 14.2 Port

- **`vllm-text::output`:** `OutputProcessor` hält je Anfrage Text, Logprobs und Zähler. Er nimmt die Ausgaben eines Schritts und gibt zwei Listen zurück: was die Leser bekommen, und welche Anfragen die Engine abbrechen muss. Kanäle und Aufgaben kennt er nicht; die gehören zum Server.
- **`detokenizer`, `logprobs`, `bad_words`:** der langsame Detokenizer mit Stopp-Strings, die Texte zu den Logprobs und die Tokenfolgen zu `bad_words`.
- **`response`:** Logprobs in beiden Formaten der API, Prompt-Logprobs, `usage`, `finish_reason`. Die Ausgabe schreibt `serde`; neue Pakete kamen nicht hinzu.
- **`vllm-core`:** `PrefillStats` je Anfrage, ausgegeben mit ihrer ersten Ausgabe.
- **`vllm-runner`:** `RouteSampling` lädt den Tokenizer und nimmt `bad_words` an, die es bisher ablehnte. `RequestOutput::into_engine_output` verbindet Engine und Textseite.

### 14.3 Tests

| Vergleich | Ergebnis |
|---|---|
| Text je Token | 6 500/6 500 |
| Stopp-Strings, Schritte, Abbrüche, Leser | 4 000/4 000 Fälle, darin 3 881 Abbrüche an die Engine |
| Logprobs und ihre Formate | 1 500/1 500, das JSON zeichengleich |
| `bad_words` | 3 021/3 021, Fehler mit gleicher Meldung und gleichem Parameter |
| `usage`, `finish_reason`, Prüfung von `stop` | 122/122 |
| Prefill-Statistik | 889/889, in den Wiedergaben des Schedulers und des Engine-Kerns |

- **Durch die Engine:** `a_stop_string_ends_its_request_in_the_engine` fährt den Engine-Kern mit dem Stellvertreter des Runners. Der Stopp-String beendet die Anfrage in der Engine vor ihrer letzten Ausgabe. Eine zweite Anfrage mit `n` = 2 und demselben Prompt bekommt ihren ganzen Text und meldet Treffer im Präfix-Cache.
- **Eine Lockerung:** Bricht ein Client eine Anfrage mit mehreren laufenden Antworten ab, geht die Referenz diese in der Reihenfolge einer Python-Menge durch. Reihenfolge und Cache-Zahlen der letzten Ausgabe sind dort Zufall. Der Test sortiert in diesem Fall und verlangt nur, dass die Zahlen zu einer der Antworten gehören.
- **Eingebaute Fehler:** 78 absichtliche Änderungen, je eine auf einmal. 68 fielen auf, zwei davon erst nach Ergänzungen im Golden: Prompts, deren letztes Zeichen durch Sondertoken zerteilt ist, und Ränge bei gleich großen Logits. Die übrigen zehn:
  - Vier trafen Code, der nichts bewirkt. Er ist gestrichen: ein doppelter Versatz für das Stopp-Token, der Abzug eines stets leeren Textes bei zerteilten Zeichen, ein Merker für die erste Ausgabe, der Vergleich der ersten Token bei `bad_words`.
  - Sechs sind gleichwertig: Fenster 4 statt 5; `<` statt `<=` bei `min_tokens`; der Rücksprung ohne neuen Text; drei statt vier Token Umgebung für ein Zeichen; Treffer mit statt ohne KV-Konnektoren, die der Port nicht hat; die Begrenzung der neu gecachten Token auf den Prompt. Letztere greift in keinem Szenario; sie bleibt wie in der Referenz.

### 14.4 Befunde

- **Text und Token laufen beim Streamen auseinander:** Mit Stopp-Strings hält der Detokenizer `max(len(stop)) - 1` Zeichen zurück, die Token-IDs gehen sofort hinaus. Ein Stück kann also Token ohne Text haben und umgekehrt.
- **Nach einem Stopp-String** rechnet die Engine weiter, bis der Abbruch ankommt. Diese Token verwirft die Textseite; sie zählen nicht in `usage`.
- **Logprobs zerteilter Zeichen:** Jedes Token vor dem letzten hat leeren Text, das letzte trägt den ganzen. Steht vor dem angefangenen Zeichen im selben Token noch Text, wandert auch der zum letzten Token.
- **Prompt-Logprobs beim Streamen:** Das erste Stück jeder Antwort trägt sie, die späteren eine leere Liste, nicht `null`.
- **`bytes` in den Chat-Logprobs:** Mit `return_tokens_as_token_ids` zeigt der Eintrag selbst die Bytes des Textes, seine `top_logprobs` dagegen die Bytes von `token_id:…`. Der Port übernimmt das.

Nicht übernommen, weil keine Route des Auftrags es ausgibt oder braucht: Rang und Summe der Logprobs der Ausgabe, Eingaben als Strom, Pooling, LoRA, Tracing, KV-Übertragung, `detokenize=False`.

### 14.5 Offene Punkte aus Baustein 8

- **Baustein 10:** eindeutige Anfrage-IDs; Warteschlange je Leser (`RequestOutput::merge` ist da); Aufbau der Antworten und SSE-Stücke, Echo; Grenze für die Zahl der Stopp-Strings; Fehler der Engine (`error`) als HTTP 500; ein gemeinsamer Tokenizer für Server und `RouteSampling`.
- **Baustein 10, Zahlenformat:** Antworten ohne Streaming schreibt die Referenz mit `json.dumps`, Stücke beim Streamen mit Pydantic. Sehr kleine Zahlen sehen verschieden aus (`1e-05` gegen `0.00001`). Die Goldens prüfen bisher die Pydantic-Form.
- **Baustein 9:** Parser für Denken und Werkzeugaufrufe; `reasoning_tokens` in `usage` kommt aus ihm.

### 14.6 Regression

Workspace auf ki-rig, Stand der Crates 9af89abe9e:

- `cargo test --release`: alle 213 Tests grün. `vllm-core`, `vllm-loader` und `vllm-text` liefen ohne GPU (36 Tests), `vllm-sys`, `vllm-model` und `vllm-runner` mit `--test-threads=1` auf den GPUs (177 Tests, einschließlich der zwei Tests mit dem Feature `sim-tp`).
- Testprogramme, die nur eine GPU brauchen, liefen in zwei Bahnen nebeneinander, je eine GPU. Alle anderen folgten einzeln auf beiden GPUs.
- `cargo clippy --workspace --all-targets -- -D warnings` und `cargo fmt --all -- --check` sind sauber.

## 15. Parser für Denken und Werkzeugaufrufe (Baustein 9)

### 15.1 Goldens der Referenz

`kernels-aot/golden/chat_parser.sh` lässt auf der CPU den Parser der Referenz laufen: `DelegatingParser` mit `Qwen4Parser`, dazu `ChatStreamProcessor` und die Funktionen, mit denen die Chat-Route eine Nachricht zusammensetzt. Aufgezeichnete Antworten des Modells enthalten fast nur wohlgeformte Aufrufe. Die Antworten sind deshalb erfunden: Aufrufe nach der Chat-Vorlage, solche mit fehlenden, doppelten und vertauschten Marken, Marken als gewöhnlicher Text, Zeichen über mehrere Token und zufällige Folgen von Marken. Der Lauf heißt `p5-parser` und dauert rund eine Minute.

| Datei | Fälle | Inhalt |
|---|---:|---|
| `full.jsonl` | 12 000 | ganze Antworten, 2 903 davon mit Aufruf, 99 mit einer Ausnahme der Referenz |
| `stream.jsonl` | 7 000 | dasselbe beim Streamen, 376 631 Schritte; die Stücke kommen aus dem Detokenizer der Referenz, auch mit Stopp-Strings und langsamen Lesern |
| `lag.jsonl` | 7 000 | 407 666 Schritte, in denen der Text bis zu 60 Zeichen hinter seinen Token zurückliegt; Abbrüche ohne Token |
| `args.jsonl` | 3 512 | 106 Texte gegen 48 Schemata, Aufrufe mit Leerraum in den Tags oder wiederholten Schlüsseln, Aufrufe als JSON; jeder Fall ganz und als Strom |
| `request-1.jsonl`, `request-0.jsonl` | je 1 176 | Anfragen mit Werkzeugen und Denk-Einstellungen, mit und ohne `VLLM_ENFORCE_STRICT_TOOL_CALLING` |

Alle Fälle verteilen sich auf vier Konfigurationen des Servers: Denken und Werkzeuge, nur Denken (die Voreinstellung des Launchers), nur Werkzeuge, keins von beiden.

### 15.2 Port

`vllm-text::parser`, rund 2 500 Zeilen ohne neue Pakete:

- **`grammar`, `lexer`, `scanner`, `events`:** die Zustandsmaschine über die Marken. `<think>`, `</think>`, `<tool_call>`, `</tool_call>` und alle übrigen Sondertoken erkennt sie an der Token-ID, die inneren Marken (`<function=`, `<parameter=`) am Text.
- **`engine`:** macht aus den Ereignissen Nachrichten und Stücke; hält Leerraum und Text nach einem Aufruf zurück, wie die Referenz.
- **`arguments`, `schema`:** Parameter zu JSON, Umwandlung in die Typen des Schemas. Statt der regulären Ausdrücke der Referenz prüft handgeschriebener Code die Tags; ein Ausdruck mit Backtracking könnte bei langen Argumenten an seine Grenze stoßen.
- **`ChatParsers`:** die Schnittstelle für den Server. `check_tools` prüft die Anfrage, `adjust_output` stellt den Detokenizer ein, `parse` zerlegt eine ganze Antwort, `stream` liefert den Parser eines Stroms.

Die Parser-Engine der Referenz kann mehr, als Qwen4 braucht: JSON-Argumente als eigenes Format, mehrere Aufrufe in einem JSON-Feld, Nachrichtenköpfe, Prüfung der Werkzeugnamen. Mit der Qwen4-Grammatik ist dieser Code nicht erreichbar. Er ist nicht portiert.

### 15.3 Tests

| Vergleich | Ergebnis |
|---|---|
| Ganze Antworten: Nachricht als JSON, `finish_reason`, Denk-Token | 12 000/12 000 |
| Streamen aus dem Detokenizer: jedes Stück als JSON, `finish_reason`, Denk-Token je Schritt | 7 000/7 000 |
| Streamen mit Text hinter seinen Token | 7 000/7 000 |
| Argumente und ihre Typen, ganz und als Strom | 3 512/3 512 |
| Anfragen: Ablehnung, Detokenizer-Einstellung, Denken an oder aus | 1 864/1 864 |

- **Ausnahmen:** Wo die Referenz scheitert, scheitert der Port an derselben Stelle mit demselben Grund. Verglichen sind Typ und Text der Ausnahme; bei einem Namen, der kein Text ist, nur der Typ und das Feld.
- **IDs der Aufrufe** sind zufällig. Der Test nummeriert sie auf beiden Seiten nach ihrem ersten Auftreten.
- **Nicht verglichen** sind 488 Anfragen, die schon an der Prüfung der Anfrage oder an der Chat-Kodierung scheitern. Die Chat-Kodierung prüft §13, die Prüfung der Anfrage folgt in Baustein 10.
- **Eingebaute Fehler:** 155 absichtliche Änderungen, je eine auf einmal; 149 fallen auf. Ein erster Durchgang ließ 34 von 154 durch. 17 davon trafen Code ohne Wirkung, der gestrichen ist, vor allem das Zurücksetzen von Engines, die nur einmal laufen. Für 12 weitere bekamen die Goldens neue Fälle. Diese Fälle fanden auch einen Fehler im Port: die falsche Meldung bei einem ungültigen Schema, und eine Meldung ohne Argumente, wo die Referenz keine hat. Die sechs verbliebenen Änderungen sind gleichwertig:
  - zwei Signale der Grammatik, die niemand liest: das Ende des Denkens durch `<tool_call>` außerhalb des Denk-Durchgangs und das Ende eines Aufrufs ohne Namen;
  - die Wahl der längsten Marke, denn keine Marke beginnt mit einer anderen;
  - ein Merker, der nur Zeit spart;
  - ein Wert aus einem einzigen Zeilenumbruch beim Fortschreiben eines offenen Parameters, der dort nie ankommt;
  - das Vorzeichen von `-0.0`, das als Ganzzahl entfällt.

### 15.4 Befunde

- **Ein vierter Fall braucht Grammatik.** Der Plan nannte `required`, eine benannte Funktion und Werkzeuge mit `strict: true`. Dazu kommt `tool_choice` `auto` mit `parallel_tool_calls: false`: Die Referenz begrenzt die Zahl der Aufrufe dann mit einer Grammatik. Nach Entscheidung 7 lehnt der Port auch das ab, mit dem Parameter in der Meldung. Ohne `VLLM_ENFORCE_STRICT_TOOL_CALLING` brauchen nur `required` und die benannte Funktion eine Grammatik; der Launcher setzt die Variable aber, sobald er Werkzeuge einschaltet.
- **Voreinstellung des Launchers:** Ohne `ENABLE_AUTO_TOOL_CHOICE=1` hat der Server keinen Parser für Werkzeuge. Jede Anfrage mit Werkzeugen und `tool_choice` `auto`, das ist auch die Vorgabe der API, bekommt einen Fehler 400. Der Port meldet dasselbe.
- **Marken als Text:** Schreibt das Modell `<tool_call>` mit gewöhnlichen Token, ist das beim Streamen Inhalt, in der ganzen Antwort aber der Anfang eines Aufrufs. Die ganze Antwort liest die Referenz ohne Token-IDs. Der Port übernimmt den Unterschied.
- **Aufrufe als JSON:** Schreibt das Modell statt der Parameter ein JSON-Objekt in den Aufruf, behält die Referenz den Namen und verliert die Argumente (`{}`). Der Weg, der sie lesen würde, greift nur, wenn der Schlüssel `name` mit einem Escape geschrieben ist. Der Port übernimmt das.
- **Argumente beim Streamen:** Nur Parameter, deren Schema allein `string` zulässt, gehen Zeichen für Zeichen hinaus. Andere kommen am Stück, sobald der nächste Parameter oder das Ende da ist. Wiederholt das Modell einen Schlüssel mit anderem Wert, bricht das gesendete JSON ab (`{"a": "eins", "b": "2`), weil der frühere Wert schon hinausging. In der ganzen Antwort gilt der letzte Wert. Der Port übernimmt beides.
- **Ungültige Schemata:** Ist `properties` eines Werkzeugs kein Objekt, nimmt die Referenz die Anfrage an und scheitert erst beim Lesen des Aufrufs. Der Port auch.
- **Eine Abweichung** (seit Baustein 10 behoben, §16.5)**:** Hat der Prompt den Denkblock schon geschlossen, zählt die Referenz beim Streamen die Denk-Token am Ende, indem sie die ganze Antwort noch einmal liest. In 6 der 14 000 Ströme scheitert sie dabei an einem kaputten Aufruf als JSON, obwohl alle Stücke schon gesendet sind. Der Port meldet dort 0 Denk-Token und beendet den Strom normal.

### 15.5 Offene Punkte aus Baustein 9

- **Baustein 10:** Prüfung der Anfrage vor `check_tools` (`tools: []` gilt als nicht gesetzt, fehlendes `tool_choice` wird `auto`); Fehler des Parsers als HTTP-Fehler, im Strom als Fehlerstück; `usage` mit `reasoning_tokens` nur mit Denk-Parser; Logprobs und Token-IDs auslassen, wenn `hides_metadata` es verlangt; der Zähler `vllm:tool_call_parser_invocations_total`.
- **Baustein 10, Formate:** Ein Antwortformat mit JSON-Schema braucht ebenfalls Grammatik und bekommt einen Fehler.

### 15.6 Regression

Workspace auf ki-rig, Stand der Crates 80c6627345:

- `cargo test --release`: alle 219 Tests grün. `vllm-core`, `vllm-loader` und `vllm-text` liefen ohne GPU (42 Tests), `vllm-sys`, `vllm-model` und `vllm-runner` mit `--test-threads=1` auf den GPUs (177 Tests, einschließlich der zwei Tests mit dem Feature `sim-tp`).
- Testprogramme, die nur eine GPU brauchen, liefen in zwei Bahnen nebeneinander, je eine GPU. Alle anderen folgten einzeln auf beiden GPUs.
- `cargo clippy --workspace --all-targets -- -D warnings` und `cargo fmt --all -- --check` sind sauber.

## 16. HTTP-Server (Baustein 10)

### 16.1 Goldens der Referenz

`kernels-aot/golden/http_server.sh` startet auf der CPU die echte Anwendung der Referenz (`build_app` mit allen Schichten) über einer erfundenen Engine. Der Generator schickt ihr Anfragen, reicht die Ausgaben der Engine in festgelegter Reihenfolge ein und schreibt mit, was die Engine bekommt und wann welches Stück der Antwort hinausgeht. Der Lauf heißt `p5-http` und dauert ein bis zwei Minuten.

| Datei | Fälle | Inhalt |
|---|---:|---|
| `schema.json` | – | die Pydantic-Schemata der vier Anfragearten, wie die Referenz sie zur Laufzeit hat |
| `numbers.jsonl` | 57 633 | als Text geschriebene Zahlen: jede bis zu fünf Zeichen lange Folge der Zeichen, aus denen Zahlen bestehen, und lange an der Grenze für die Stellen |
| `check-*.jsonl` | 26 390 | Anfragen an die vier Routen, die meisten falsch: Status und Fehlertext oder die geprüfte Anfrage |
| `serve-launcher`, `serve-tools`, `serve-plain` | je 2 500 | ganze Austausche mit und ohne Streaming, auch mehrere Prompts und Antworten je Anfrage, Clients, die gehen, und Fehler mitten im Strom, dazu was `/metrics` davon zählt; je eine Einstellung des Servers |
| `long.jsonl` | 73 | Prompts an der Grenze des Kontexts |
| `misc.jsonl` | 461 | kleine Routen, falsche Pfade und Methoden, CORS, API-Schlüssel, abgelehnte Prompts, eine gestorbene Engine |

Die drei Einstellungen: die Voreinstellung des Launchers (Denk-Parser, Angaben zu Prompt-Token), dieselbe mit Werkzeugen, und keins von beiden mit `--default-chat-template-kwargs` und zwei Modellnamen.

### 16.2 Port

Neues Crate `vllm-server` auf axum und tokio (Entscheidung 1). Der Workspace wächst damit von 48 auf 82 Pakete im Lockfile. Aus `vllm-frontend-rs` ist nichts übernommen: Die Referenz antwortet mit den Eigenheiten von Pydantic, Starlette und ihren eigenen Fehlertexten, und die ließen sich leichter aus ihr selbst ableiten.

- **`schema`, `validate`, `checks`, `body`:** Prüfung der Anfragen. Das Schema stammt aus der Referenz und liegt als JSON im Crate. Der Prüfer kennt die Knoten, die darin vorkommen, samt der Regeln von Pydantic für Umwandlungen und für die Wahl zwischen Alternativen. `checks` enthält die handgeschriebenen Prüfungen der Referenz.
- **`completion`, `chat`, `tokenize`, `service`:** die Routen und ihre Antworten, ganz oder als Strom.
- **`frontend`:** verteilt die Ausgaben der Engine auf die Antworten. Lässt ein Client die Verbindung fallen, bricht es dessen Anfragen ab.
- **`app`:** Pfade und Methoden, API-Schlüssel, CORS.
- **`metrics`:** `/metrics` mit den Werten von Scheduler und Token.
- **`args`, `run`, `rustport-server`:** das Programm. Es ist ein Prozess je Rang; in Rang 0 laufen die Engine auf dem Hauptthread, ein Thread für ihre Ausgaben und der HTTP-Server mit vier Arbeitern. Die Schalter heißen wie bei `vllm serve`; dazu kommen Route, Kernel-Verzeichnisse und Geräte.

| Route | Methode |
|---|---|
| `/v1/completions`, `/v1/chat/completions`, `/tokenize`, `/detokenize` | `POST` |
| `/v1/models`, `/health`, `/version`, `/load`, `/metrics` | `GET` |
| `/ping` | `GET`, `POST` |

### 16.3 Tests

| Vergleich | Ergebnis |
|---|---|
| Als Text geschriebene Zahlen | 57 633/57 633 |
| Prüfung der Anfragen: Status, Fehlertext oder geprüfte Anfrage | alle vergleichbaren der 26 390 |
| Austausche: Anfragen an die Engine mit allen Parametern, Status, Kopfzeilen, jedes Stück mit dem Schritt, in dem es hinausgeht, Abbrüche, Zähler für Token und Enden in `/metrics` | 7 500/7 500 |
| Dasselbe mit einem zweiten Satz anderer Zufallsfälle | 7 500/7 500 |
| Kleine Routen, CORS, Schlüssel, abgelehnte Prompts, gestorbene Engine | 461/461 |
| Prompts an der Grenze des Kontexts (262 142 bis 262 145 Token), ein Text mit mehr Zeichen, als 262 144 Token haben können | 73/73 |

- **Ausgelassen** sind bei der Prüfung der Anfragen höchstens sechs Fälle je Datei, deren Fehlertext einzelne Surrogate zitiert oder deren Feldnamen welche enthalten (§16.5). Lehnt der Port eine Anfrage ab, weil sie eine Grammatik braucht, zählt das als richtig, egal was die Referenz antwortet.
- **IDs und Zeitstempel** ersetzt der Test auf beiden Seiten durch feste Werte.
- **Der Server als Ganzes** (`tests/run.rs`) läuft über echte Sockets mit einem Ersatz für den Runner: zwölf Clients zugleich, Clients, die gehen, Beenden mit offenen Antworten, eine Engine, die scheitert, ein Client, der seine Anfrage nie zu Ende schickt, ein belegter Port.
- **Eingebaute Fehler:** 1 293 absichtliche Änderungen, je eine auf einmal; 452 davon ließen sich nicht übersetzen. Von den übrigen 841 fielen 705 beim ersten Durchgang auf. Für den Rest bekamen die Goldens neue Fälle, und Code ohne Wirkung ist gestrichen. Die neuen Fälle fanden drei Fehler im Port, alle behoben: Felder, die ihr Schema nicht kennt, blieben unbeachtet, und zwei Zähler in `/metrics` stimmten nicht (§16.5). 73 Änderungen bleiben unbemerkt:
  - Sie betreffen nur den Betrieb: Meldungen auf der Konsole, der Hilfetext, die Zahl der Arbeiter, Wartezeiten, Einstellungen der Sockets, eine Abfrage für die Tests.
  - Sie ändern Vorgaben und Zweige für Werte, die nach der Prüfung der Anfrage nicht mehr vorkommen.
  - Sie treffen Regeln von Pydantic, auf die es in den Schemata der vier Anfragearten nicht ankommt: den Vorrang genauer vor umgewandelten Werten, wo keine Alternative einen hat, und die Länge von `cache_salt`, das eine eigene Prüfung vorher ablehnt.
  - Sie entfernen eine von mehreren Prüfungen auf eine gestorbene Engine; die übrigen melden denselben Fehler.
  - Eine wird erst mit Bildern sichtbar (Teil C): Prompt-IDs in `kv_transfer_params` gelten bei `/tokenize` nicht, wenn eine Nachricht mehr als Text enthält. Seit Baustein 12 vergleicht das der Teil `images` (§18.1).
  - Eine wäre sichtbar, ist aber nicht verglichen: `echo` mit einem gekürzten Text von mehr als 33 Millionen Zeichen.

### 16.4 Lauf auf den GPUs

`rustport-server` auf 2 × 2080 Ti mit Route `fp8kv4x`. Das sind Funktionsproben. Den Paritätssatz über HTTP fährt Baustein 11, Messungen der Geschwindigkeit Baustein 15.

| Probe | Ergebnis |
|---|---|
| Start mit `--gpu-memory-utilization 0.95` | `/health` antwortet nach 22 s; 658 Blöcke |
| Start mit `--kv-cache-memory-bytes 2G` | 175 Blöcke (176 wären ein Vielfaches von 16, §11) |
| Chat mit und ohne Denken, ganz und als Strom | sinnvolle Antworten, `usage` mit Denk-Token |
| sechs Anfragen zugleich | vier laufen, zwei warten, `vllm:kv_cache_usage_perc` steigt und fällt auf 0 |
| `profile_request.py`, `completions` mit `--repeat-text`, 4 096 + 128 Token | `repeat_text_matches`; beim zweiten Mal 2 112 Token aus dem Präfix-Cache |
| `profile_request.py`, `chat-text` | `PROFILE_OK` |
| Werkzeugaufruf, ganz und als Strom | `get_weather` mit `{"city": "Kiel"}` |
| Client geht | Anfrage endet, Blöcke frei; `vllm:request_success_total` bleibt gleich |
| SIGTERM mit offener Antwort | Fehlerstück und `[DONE]` beim Client, Prozess nach 0,9 s beendet, GPU-Speicher frei |
| Rang 1 stirbt | Server endet nach 30 s (§16.5) |

### 16.5 Befunde und Abweichungen

**Berichtigung zu §15.4.** Der Parser zählt Denk-Token beim Streamen jetzt wie die Referenz und scheitert wie sie, wenn der Prompt den Denkblock geschlossen hat und die Antwort einen kaputten Aufruf als JSON enthält. Die Referenz zählt nicht nur am Ende: Mit `continuous_usage_stats` liest sie die Antwort bei jedem Schritt neu, und der Fehler bricht den Strom ab.

Der Port übernimmt diese Eigenheiten der Referenz:

- Ist `messages` leer und `add_generation_prompt` aus, scheitert die Referenz erst bei der ersten Ausgabe, mit HTTP 500.
- Ganze Zahlen dürfen als Text kommen, und Pydantic liest dabei mehr als erwartet: `"0__1"` ist 1 und `"0-1"` ist −1, `"1__1"` und `"-_1"` sind Fehler.
- Auch Felder, die ihr Schema nicht kennt, liest die Referenz: `mm_processor_kwargs` und `media_io_kwargs` bei `/v1/completions` und `/tokenize` (abgelehnt mit HTTP 400), `kv_transfer_params` und `echo` bei `/tokenize` mit Nachrichten.
- `echo` in einem Chat scheitert beim Streamen, sobald die letzte Nachricht Text hat und ihre Rolle die der Antwort ist: Der Text liegt als Liste von Teilen vor, das Stück des Stroms nimmt nur eine Zeichenkette. Ohne Streaming geht es.
- `vllm:prompt_tokens_total` zählt auch die Token aus dem Präfix-Cache. Bricht ein Client ab, zählt `vllm:request_success_total` seine Anfrage nicht, auch nicht unter `abort`.
- Mit `n` größer als 1 bekommt jede Antwort den Seed plus ihre Nummer.
- `/load` ist immer 0. Die Referenz zählt nur mit `--enable-server-load-tracking`, und den Schalter setzt der Launcher nicht.
- Ein Stopp durch SIGTERM bricht offene Anfragen ab, statt sie auslaufen zu lassen (`--shutdown-timeout` 0).

Bewusste Abweichungen:

| Punkt | Referenz | Port |
|---|---|---|
| Beam Search, Grammatiken (`response_format` mit Schema, `structured_outputs`, erzwungene Aufrufe) | führt sie aus | HTTP 400 mit dem Namen des Feldes (Entscheidung 7) |
| Bilder in Nachrichten | führt sie aus | HTTP 400, bis Teil C sie bringt. Erledigt: `/tokenize` zählt sie seit Baustein 12 (§18), Chats beantwortet der Server seit Baustein 13 (§19) |
| Übrige Routen (`/v1/responses`, `/v1/messages`, `/docs` und andere) | vorhanden | 404 |
| Einzelne Surrogate in JSON (`"\ud800"`) | behält sie und zitiert sie in Fehlern | liest sie als U+FFFD |
| CORS-Kopfzeilen bei HTTP 500 | fehlen, der Fehler entsteht außerhalb der Schicht | vorhanden |
| Fehler des Parsers im Strom | gibt die Anfrage erst beim Aufräumen des Speichers frei | bricht sie sofort ab |
| `/metrics` | 92 Messgrößen, je nach `Accept` auch OpenMetrics | Gauges und Zähler von Scheduler und Token im Textformat; keine Histogramme, nichts über den Prozess |
| `system_fingerprint` | Hash über die ganze Konfiguration von vLLM | gleiche Form, eigener Hash über `config.json`, Route und KV-Einstellung |
| Ein Rang stirbt | die Engine gilt sofort als tot | Rang 0 hat 30 s Zeit, seinen eigenen Fehler zu melden, dann endet der Prozess; offene Verbindungen reißen ab |
| Protokoll je Anfrage | uvicorn schreibt eine Zeile | keins |

### 16.6 Offene Punkte aus Baustein 10

- **Baustein 11:** der Paritätssatz mit `reference.py` und `profile_request.py` mit allen Prüfungen des Launchers, auf allen Profilen. Erledigt für die sechs Routen auf zwei Karten (§17).
- **Route 1 × 1M:** Sie läuft im Server ohne Präfix-Caching, der Launcher schaltet es ein (Entscheidung 4, schon in §11.6 offen). Der Vergleich über HTTP braucht `align` auch dort. Erledigt (§17.1).
- **NVFP4-KV:** `rustport-server` lehnt die Route ab, weil der Scheduler für ihren KV-Plan noch fehlt (§11.6). Erledigt (§17.2).
- **Speicherreserve des Servers:** unverändert offen (§11.6). Sie wird vor dem Launcher entschieden.
- **Schalter:** Der Launcher setzt auch Schalter, für die der Port keine Entsprechung braucht (`--dtype`, `--enforce-eager` und andere). `rustport-server` weist unbekannte ab. Phase 7 übersetzt sie.

### 16.7 Regression

Workspace auf ki-rig, Stand der Crates 6aa1e97fb7:

- `cargo test --release`: alle 254 Tests grün. Ohne GPU liefen `vllm-core`, `vllm-loader` und `vllm-text` (43 Tests) und `vllm-server` (34 Tests), auf den GPUs `vllm-sys`, `vllm-model` und `vllm-runner` mit `--test-threads=1` (177 Tests).
- `cargo clippy --workspace --all-targets -- -D warnings` und `cargo fmt --all -- --check` sind sauber.


## 17. Parität über HTTP (Baustein 11)

Bis Baustein 10 war die Engine gegen aufgezeichnete Token-Prompts und der Server über einer erfundenen Engine geprüft. Baustein 11 stellt beides zusammen: Referenz und Port starten auf derselben Route und bekommen dieselben Anfragen über HTTP, in derselben Reihenfolge und mit demselben Client.

### 17.1 Präfix-Caching auf 1×1M und INT4

- **Anlass:** Der Launcher schaltet für jede Qwen-Route mit FP8-KV Präfix-Caching mit `MAMBA_CACHE_MODE=align` ein, auch bei nur einer Anfrage (`launcher.sh:1862-1885, 1971-1989, 5390-5402`). Die Routen der Phasen 2 bis 4 liefen ohne (Abweichung A2).
- **Routen:** `fp8kv1x` und `int4align` in `rust/parity/routes.sh` und `vllm-runner/src/route.rs` sind die Fassungen des Launchers. `fp8kv` und `int4` bleiben, damit ihre Goldens gelten.
- **NVFP4-KV:** Dort läuft kein Präfix-Caching, auch nicht im Launcher.
- **Mitschnitt c10** (`fp8kv1x`, 2026-12-22): 111 Anfragen ohne Fehler, der längste Prompt mit 1 048 512 Token. Gegenüber dem alten Rezept kommen 8 Varianten in 8 bekannten Kerneln dazu, kein neuer Kernel. Alle 297 sind byte-identisch nachgebaut. Der volle Bau hat 8 445 Varianten und ändert keine der alten.
- **Mitschnitt c11** (`int4align`, 2026-12-22): 111 Anfragen ohne Fehler, der längste Prompt mit 419 936 Token. Neun Spezialisierungen kommen dazu, fünf davon in Kerneln, die das INT4-Rezept noch nicht hatte (`preprocess_`, `precopy_` und `postprocess_mamba_…`, `get_aligned_state_indices_multi_group_kernel`, `_mamba_align_block_table_kernel`). Alle 123 sind byte-identisch nachgebaut.

### 17.2 Blockpool je Gruppe für NVFP4-KV

Der kompakte KV-Plan der Referenz (`VLLM_QWEN_AUDIT_COMPACT_KV=1`) gibt jeder KV-Gruppe einen eigenen Pool: je 2 Blöcke für die sieben Zustands- und Hilfsgruppen, 100 für die Aufmerksamkeit, zusammen 810 489 728 Byte. `vllm-core` kannte nur den gemeinsamen Pool.

- **Verwalter** (`kv/coordinator.rs`, `kv/manager.rs`), nach `kv_cache_coordinator.py`:
  - ein `BlockPool` je Gruppe, jeder mit eigenem Null-Block;
  - eine Anfrage bekommt nur Blöcke, wenn der Bedarf jeder Gruppe in ihren Pool passt; freie Blöcke in anderen Pools helfen nicht;
  - die Zahl freier Blöcke ist die Summe, die Auslastung die des vollsten Pools;
  - zu nullende Blöcke werden je Gruppe gemeldet.
- **Abgelehnt mit Fehler:** Präfix-Caching mit Pools je Gruppe. Der Launcher fährt diese Verbindung nicht.
- **Goldens** (`kernels-aot/golden/scheduler.sh` mit `GOLDEN_KV_DTYPE=nvfp4`): 26 Lasten mit einer Anfrage und 29 mit zwei, zusammen 16 036 Ereignisse. Drei der Lasten verkleinern gezielt einen Pool: Verdrängung an der Grenze des Aufmerksamkeitspools, Zulassung hinter einer zu großen Anfrage und ein Zustandspool für nur eine Anfrage. Der Port trifft alle Schrittfolgen.
- **Speicher:** Der Plan ist fest. Der Server misst trotzdem wie sonst und lehnt den Start ab, wenn der Plan nicht in das Budget passt („Compact QSA KV requires …“ in der Referenz). `--kv-cache-memory-bytes` prüft ebenso.

### 17.3 Werkzeuge

| Datei in `rust/parity/` | Aufgabe |
|---|---|
| `run_http.sh` | startet Referenz oder Port auf einer Route und fährt vier Schritte: Paritätssatz, dessen lange Prompts noch einmal aus dem Präfix-Cache, 56 Einzelanfragen, Startprüfungen des Launchers |
| `reference.py` | der Paritätssatz, unverändert |
| `http_answers.py` | 56 Anfragen, die Status, Kopfzeilen und ganze Antworten festhalten: Text und Chat, ganz und als Strom, Logprobs, Stopp-Strings, Sampling mit Seed, `n` = 2, Denken, Werkzeuge, Präfix-Treffer, Fehler |
| `launcher_checks.sh` | schneidet die Prüffunktionen aus dem Launcher der Referenz und lässt sie unverändert laufen, `profile_request.py` ebenso |
| `http_compare.py`, `http_report.sh` | Vergleich zweier Läufe |

Beide Seiten bekommen dieselbe Blockzahl (550, Entscheidung 5) über `--kv-cache-memory-bytes`; bei NVFP4-KV legt der Plan sie fest.

Nicht verglichen werden, was zwischen zwei beliebigen Läufen anders ist (IDs, `created`, `date`), der Wert von `system_fingerprint` (§16.5) und die Kopfzeile `server`: Der Port gibt sich nicht als uvicorn aus.

### 17.4 Ergebnisse

Gemessen am 2026-12-22 auf 2 × 2080 Ti, Modus `safe` ohne Spec-Decode, Greedy. Das sind Vergleiche der Ausgaben, keine Messungen der Geschwindigkeit. Paritätssatz und Startprüfungen des Ports auf den Routen mit NVFP4-Gewichten liefen vor der Korrektur in §17.5. Sie ändert nur, wann eine Anfrage hinter einer anderen startet, und diese Schritte schicken eine nach der anderen. Die Wiederholung auf 4×262K und INT4 liefen danach.

**Paritätssatz** (50 Prompts, bei NVFP4-KV 49), je Route gegen die Referenz über HTTP. Über 2 048 Token wiederholt sich die Referenz selbst nicht (Abweichung A6). Verglichen wird dort der Abstand des Ports zu jedem Referenzlauf mit dem Abstand der Referenzläufe untereinander. Bei NVFP4-KV sind das die drei Läufe aus Phase 3. Bei FP8-KV zählen alle vier Referenzläufe, denn eine einzelne Anfrage rechnet auf jeder dieser Routen gleich: Bis 2 048 Token sind auch sie untereinander 32/32 bitgleich.

| Route | bis 2 048 Token bitgleich | darüber: gleiches erstes Token | am weitesten außen (erwartet) | lange Prompts aus dem Präfix-Cache: gleiches erstes Token | am weitesten außen (erwartet) |
|---|---|---|---|---|---|
| 1×1M | 32/32 | 18/18 | 6 von 18 (7,2) | 18/18 | 9 von 18 (7,2) |
| 2×524K | 32/32 | 18/18 | 7 von 18 (7,2) | 18/18 | 10 von 18 (7,2) |
| 3×300K | 32/32 | 18/18 | 4 von 18 (7,2) | 18/18 | 10 von 18 (7,2) |
| 4×262K | 32/32 | 18/18 | 7 von 18 (7,2) | 18/18 | 14 von 18 (7,2) |
| NVFP4-KV 1×208K | 32/32 | 17/17 | 5 von 17 (8,5) | kein Präfix-Caching | – |

„Am weitesten außen“ zählt die Prompts, bei denen der Port weiter von einem Referenzlauf liegt als zwei Referenzläufe voneinander (größter Abstand der Logprobs an der ersten Stelle).

- **4×262K aus dem Präfix-Cache:** 14 von 18 kommt bei einem weiteren Lauf derselben Verteilung nur mit P = 0,001 vor, bei acht solchen Vergleichen also mit knapp 1 %. Eine unabhängige Wiederholung dieser Route, vorab als einzelner Vergleich festgelegt, liegt mit 7 von 18 beim erwarteten Wert (erster Durchgang: 32/32 bitgleich, 9 von 18). Das spricht dafür, dass der erste Wert Zufall war.
- **Alle Läufe zusammen:** Ein Permutationstest über vier Port- und vier Referenzläufe trennt die beiden Gruppen nicht (Rang 14 von 35 im ersten Durchgang, 12 von 35 aus dem Präfix-Cache; mittlerer Abstand Port gegen Referenz 1,000 und 1,005 des Mittels über alle Paare). Gemessen ist dabei der quadratische Mittelwert der Logprob-Abstände an der ersten Stelle; mit dem größten Abstand sind es Rang 23 und 6 von 35.

**INT4 1×420K:** Hier wiederholt sich die Referenz bei keiner Länge (BEFUND-PHASE3, Baustein 10). Zwei Referenzläufe haben bis 2 048 Token nur 3 bis 4 von 32 Antworten mit gleichen Token, der Port mit jedem von ihnen ebenso viele. Der Port wird deshalb bei jeder Länge an der Streuung gemessen (`spread.py --budget 0`):

| Vergleich | gleiches erstes Token | am weitesten außen (erwartet) | P |
|---|---|---|---|
| Port gegen beide Läufe über HTTP | 48/50 | 37 von 50 (33,3) | 0,17 |
| Port gegen diese und die beiden Läufe aus Phase 3 | 47/50 | 22 von 50 (20,0) | 0,33 |
| zum Maßstab: ein Referenzlauf gegen die drei anderen | 47/50 | 30 von 50 (25,0) | 0,10 |
| Port aus dem Präfix-Cache, nur lange Prompts | 18/18 | 9 von 18 (12,0) | 0,96 |

Das ist derselbe Befund wie in Phase 3, jetzt mit Präfix-Caching und über HTTP. Das Kriterium selbst ist noch nicht bestätigt (§17.6).

**56 Einzelanfragen:**

| Route | gleich | gleicher Inhalt, Stücke anders geteilt | verschieden |
|---|---|---|---|
| 1×1M | 56 | – | – |
| 2×524K | 56 | – | – |
| 3×300K | 55 | 1 (`text-n2-stream`) | – |
| 4×262K | 56 | – | – |
| NVFP4-KV 1×208K | 56 | – | – |

INT4 1×420K, gegen drei Aufnahmen der Referenz: 45 sind gleich einer von ihnen, bei 10 sind sich auch die Aufnahmen nicht einig. Bei `chat-quiet` antworten alle drei gleich und der Port kürzer; ein früherer Lauf des Ports gibt dort genau den Text der Referenz. Paarweise stimmen Port und Referenz in 38 bis 43 von 56 Antworten überein (zwei Läufe des Ports, drei der Referenz), die Referenz mit sich selbst in 38 bis 45.

Gleich heißt: Status, Kopfzeilen und Körper stimmen bis auf die Werte aus §17.3. Die Läufe auf den FP8-Routen sind die nach der Korrektur in §17.5; der auf NVFP4-KV liegt davor, dort läuft aber ohnehin nur eine Anfrage zugleich. Eine Probe auf 2×524K dazu: Zwei Prompts hinter einem Prefill starten bei zehn Ankunftszeiten zwischen 0,02 und 0,5 s und zwei Prefill-Längen in 40 von 40 Versuchen gemeinsam.

**Zähler in `/metrics`:** Präfix-Cache-Anfragen und -Treffer, Verdrängungen, Prompt- und Ausgabe-Token und beendete Anfragen nach Grund sind auf den Routen mit FP8-KV und NVFP4-Gewichten nach jedem Schritt gleich. Auf den FP8-Routen kommen nach dem zweiten Durchgang 661 056 von 1 370 154 Prompt-Token aus dem Präfix-Cache, auf beiden Seiten. Bei NVFP4-KV lief die Referenz ohne den Paritätssatz, dort stimmen die Zuwächse je Schritt. Bei INT4 sind die Zähler von Präfix-Cache, Verdrängungen und Prompt-Token gleich; Ausgabe-Token und Abschlüsse nach Grund hängen an den Texten und weichen mit ihnen ab.

**Startprüfungen des Launchers:** Auf jeder Route bestehen Port und Referenz alle sechs: Rauchtest, Eignung, Aufwärmen mit 4 096 + 128 Token, dreimal 4 096 + 128 und einmal 32 768 + 512 mit `profile_request.py`, KV-Auslastung aus `/metrics`. `profile_request.py` läuft unverändert.

### 17.5 Befunde und Abweichungen

- **Späte Anfragen (behoben, 9c7976505e):** Die Referenz startet einen Schritt und plant sofort den nächsten, mit den Anfragen, die sie dann hat. Danach wartet sie auf eine Ausgabe. Der Port rechnet einen Schritt in der Schleife selbst und nahm danach auch auf, was in dieser Zeit eintraf. Auf 2×524K startete so von zwei Folgen hinter einem Prefill nur eine sofort, weil die beendete Anfrage ihren Platz noch belegte; in der Referenz starten beide im Schritt nach deren Ausgabe. Der Text war richtig gerechnet, aber mit anderer Batch-Zusammensetzung und dadurch ein anderer. Baustein 11 überging neue Anfragen an dieser Stelle. Seit Baustein 15 (e6f189f7b5) plant die Engine einen Schritt, bevor sie ihn rechnet, und braucht den Sonderfall nicht mehr; der Test dazu ist geblieben.
- **Zwei Folgen aus dem Leerlauf** (`n` = 2 oder zwei Prompts): Auf Routen mit mehreren Anfragen liefert die Referenz von Lauf zu Lauf verschiedene Texte. Die zweite Folge startet ein oder zwei Schritte nach der ersten, je nachdem, wann sie eintrifft, und die Logits hängen vom Batch ab. Der Vergleich schickt deshalb eine Anfrage voraus, hinter deren Prefill beide warten.
- **Zusammengefasste Stücke im Strom:** Kommen die Token zweier Schritte an, bevor das erste Stück unterwegs ist, fassen beide Server sie zusammen. Im Port trifft das am ehesten die letzten beiden Token einer Antwort, denn dann holt er zwei fertige Schritte direkt nacheinander ab. Der Text ist derselbe.
- **Ausgabe einen Schritt später (behoben, e6f189f7b5):** Der Port rechnete den nächsten Schritt und meldete erst dann die Ausgabe des vorigen. Jedes Token verließ die Engine so einen Schritt später als nötig, auch das erste. Am Inhalt änderte das nichts, an der Latenz schon (§21.3).
- **Zu große `max_tokens`** kürzt die Referenz auf den Rest des Kontexts, ohne Fehler. Der Port tut dasselbe.
- **`--kv-cache-dtype` bei NVFP4-KV** bleibt in der Referenz `fp8`; allein `VLLM_QWEN4_NVFP4_KV=1` stellt den Inhalt um.
- **Kopfzeile `server`:** fehlt im Port; die Referenz nennt `uvicorn`.

### 17.6 Offene Punkte aus Baustein 11

- **Speicherreserve des Servers:** unverändert offen (§11.6), Entscheidung vor dem Launcher. Alle Läufe hier hatten eine feste Blockzahl.
- **Aus Phase 3 unverändert offen:** `GPU_UTIL` 0,95 statt 0,9685 bei INT4 und das Streuungskriterium für INT4 unter 2 048 Token.
- **Spec-Decode, Modi `fast`, `normal`, `aggressive`:** Phase 6. Die Startprüfungen liefen in `safe`.
- **Bilder:** Bausteine 12 bis 14.

### 17.7 Regression

Workspace auf ki-rig, Stand der Crates 9c7976505e:

- `cargo test --release`: alle 259 Tests grün. Ohne GPU liefen `vllm-core`, `vllm-loader`, `vllm-text` und `vllm-server` (81 Tests), auf den GPUs `vllm-sys`, `vllm-model` und `vllm-runner` mit `--test-threads=1` (178 Tests).
- `cargo clippy --workspace --all-targets -- -D warnings` und `cargo fmt --all -- --check` sind sauber.

## 18. Bilder laden und vorverarbeiten (Baustein 12)

Baustein 12 bringt ein Bild von der Anfrage bis vor die Engine: laden, dekodieren, auf Größe bringen, in Patches teilen, Platzhalter im Prompt auffüllen. Zwei Entscheidungen des Auftraggebers vom 2026-12-22 legen den Umfang fest: Der Port liest PNG, JPEG, WebP, GIF und BMP mit eigenen Dekodern, alles andere bekommt HTTP 400. Bilder kommen als `data:`-URL oder über `http` und `https` wie in der Referenz, dafür ist `rustls` mit seinen Paketen freigegeben.

**Stand für den Betrieb:** Mit diesem Baustein zählte `/tokenize` Bilder mit, ein Chat mit Bildern bekam nach allen anderen Prüfungen HTTP 400. Beantwortet werden solche Chats seit Baustein 13 (§19).

### 18.1 Goldens der Referenz

`kernels-aot/golden/image.sh` (Lauf `p5-image`) lässt auf der CPU den Code der Referenz laufen, der ein Bild lädt: `MediaConnector`, `ImageMediaIO` und den Bildprozessor des Checkpoints. Den Teil `images` nimmt `http_server.sh` auf (Lauf `p5-http`, §16.1).

| Datei | Fälle | Inhalt |
|---|---:|---|
| `files.jsonl` | 1 300 | ganze Dateien in den fünf Formaten: aus Pillow, aus libwebp mit Einstellungen, die Pillow nicht anbietet, und aus eigenen Schreibern für Seltenes (verschränkte und 16-Bit-PNG, ungewöhnliche Abtastung in JPEG, Rahmen neben dem Ursprung, Lauflängen in BMP) |
| `broken.jsonl` | 14 561 | die kleinen davon, zufällig beschädigt oder abgeschnitten; 19 fehlen, weil ihr beschädigter Kopf ein großes Bild verlangt |
| `jpeg.jsonl` | 9 332 | JPEG mit fehlenden Durchgängen oder Daten, große, solche mit arithmetischer Kodierung |
| `webp.jsonl` | 17 300 | zufällige WebP-Datenströme, die kein Encoder schreibt, ganz und mit abgeschnittenem Ende |
| `exif.jsonl` | 14 388 | ein kleines Bild mit EXIF-Angaben um die Drehung herum: zufällige und jedes benannte Feld mit Werten jeder Art |
| `edges.jsonl` | 2 351 | Grenzfälle, die der Mutationslauf als Lücken zeigte (§18.3): Längen und Reihenfolge von Chunks und Blöcken, Tabellen, abgebrochene Datenströme |
| `strips.jsonl` | 20 069 | EXIF mit dem größten Streifen-Offset, den Pillow gerade noch zurückschreiben kann, und dem nächsten; das legt die Größe des geschriebenen Blocks auf das Byte fest |
| `sizes.jsonl` | 42 | Patches des Bildprozessors, mit den Grenzen des Launchers und denen des Checkpoints |
| `resize.jsonl` | 20 000 | Zielgrößen für zufällige Größen und Grenzen, 2 066 davon mit Pixeln |
| `fetch.jsonl` | 569 | Antworten eines Webservers: Köpfe, Längen, Chunks, Packung, Umleitungen, Fehler, Zeitlimits, TLS; dazu, was die Referenz ihn fragt |
| `urls.jsonl` | 4 716 | Schreibweisen von URLs: wen die Referenz wonach fragt, oder der Fehler |
| `images.jsonl` | 1 601 | Anfragen mit Bildern und ungewöhnlichen Nachrichtenteilen an den ganzen Server: Prompt-IDs, `max_tokens`, Platz, Raster und SHA-256 der Patches je Bild, die Zählung von `/tokenize`, die Fehler |

### 18.2 Port

Neues Crate `vllm-media`, rund 13 600 Zeilen mit Tests. Mit `rustls` und `ring` wächst der Workspace um 19 fremde Pakete im Lockfile, zehn davon nur für Windows.

- **`image`:** die fünf Dekoder, Entpacken von Deflate, Farbtabellen, Transparenz auf Weiß und die Drehung nach EXIF. Sie folgen Pillow 13.0.0, libjpeg-turbo 3.2.0, libwebp 1.6.0 und zlib Schritt für Schritt, auch bei kaputten Dateien.
- **`processor`:** Zielgröße, Skalierung und Patches des `Qwen2VLImageProcessor`, mit `--mm-processor-kwargs`. Die Skalierung rechnet derselbe Kernel in libtorch (`_upsample_bicubic2d_aa`). Damit ist die offene Frage aus §3 beantwortet: Bei gleicher Größe bleibt das Bild unverändert.
- **`url`, `http`, `unpack`, `load`:** URLs, wie erst urllib3 und dann yarl sie lesen; ein `GET` mit Umleitungen, Wiederholungen und Zeitlimits; gzip und deflate; die Grenzen je Download, je Anfrage und für die Zahl der Pixel aus den `VLLM_*`-Variablen der Referenz.
- **`vllm-server::media`:** lädt die Bilder einer Anfrage nebeneinander, bis zu 100 Downloads zugleich. Dekodieren und Skalieren laufen auf so vielen Threads, wie `VLLM_MEDIA_LOADING_THREAD_COUNT` erlaubt (Vorgabe 8). Danach wird jeder Platzhalter so oft wiederholt, wie das Bild Token hat, und der Prompt ein zweites Mal gekürzt, falls die Anfrage das verlangt.
- **`vllm-text`:** prüft Nachrichtenteile mit einer URL wie Pydantic in der Referenz, mit denselben Texten.
- **Schalter von `rustport-server`:** `--limit-mm-per-prompt`, `--mm-processor-kwargs` und `--allowed-media-domains`. Die ersten beiden setzt der Launcher.

Die Lizenztexte der Projekte, denen der Code folgt, stehen in `licenses/vllm-media-THIRD-PARTY-LICENSES`.

### 18.3 Tests

| Vergleich | Ergebnis |
|---|---|
| Dateien: Pixel oder Art und Text des Fehlers | 1 300/1 300 |
| Beschädigte Dateien | 14 561/14 561 |
| JPEG mit Lücken | 9 332/9 332, davon zwei verlustfreie JPEG wie vereinbart abgelehnt (§18.5) |
| Zufällige WebP-Ströme | 17 300/17 300 |
| EXIF | 14 388/14 388 |
| Grenzfälle der Dateien | 2 351/2 351 |
| EXIF an der Grenze der Offsets | 20 069/20 069 |
| Patches des Bildprozessors | 42/42 |
| Zielgrößen und skalierte Pixel | 20 000/20 000 |
| Antworten eines Webservers und was er gefragt wird | 568/568, sieben davon mit eigenem Text; ein Fall ist ausgelassen (Daten hinter einer Umleitung, §18.4) |
| URLs | 4 716/4 716, davon 38 Hostnamen jenseits von ASCII mit eigenem Text |
| Anfragen an den ganzen Server | 1 599/1 601, 96 davon mit eigenem Text; bei den übrigen zwei antwortet der Port mit 400 statt 500 (§18.5) |

Pixel und Patches sind bitgleich. „Mit eigenem Text“ heißt: gleicher Status, andere Meldung; §18.5 nennt die Gruppen.

- **Eingebaute Fehler:** 975 absichtliche Änderungen in `vllm-media`, `vllm-server::media` und der Prüfung der Nachrichtenteile, je eine auf einmal; 206 davon ließen sich nicht übersetzen. Von den übrigen 769 fielen 595 beim ersten Durchgang auf. Für den Rest bekamen die Goldens die Teile `edges` und `strips` und weitere URLs, Antworten und Nachrichtenteile. Danach blieben rund 75. Einzeln durchgesehen, ändern sie nichts, was ein Client sieht: Startwerte, die gleich überschrieben werden, Grenzen außerhalb des erreichbaren Bereichs, früher freigegebener Speicher, Prüfungen hinter einer anderen, die dieselbe Eingabe schon ablehnt. Zwei sind echte Unterschiede ohne Test: 101 statt 100 Downloads zugleich und die Grenze von 64 MiB für einen Text in PNG.
- **Zeitlimits im Test der Downloads:** Der Test schlug anfangs manchmal an den vier Fällen mit einer Sekunde Zeitlimit fehl. 568 Verbindungen zugleich füllen die Warteschlange des Testservers; der Kernel verwarf 118 davon und wiederholte sie nach einer Sekunde. Diese Fälle laufen jetzt vor den anderen.

**Probe auf 2 × 2080 Ti** mit dem echten `rustport-server` und Route `fp8kv1x`: Ein Bild mit 640 × 480 Pixeln zählt über `http` und als `data:`-URL gleich viele Token (302), eine fehlende Datei gibt HTTP 422, und ein Text-Chat davor und danach antwortet normal.

### 18.4 Befunde

- **Zweiter Versuch bei kaputten Dateien:** Die Referenz lädt ein Bild in `exif_transpose`, übergeht dort jeden Fehler und lädt es dann noch einmal. Pillow gilt ein Bild aber schon als geladen, bevor es den Fehler meldet. Viele beschädigte Dateien nimmt die Referenz deshalb an: mit dem Teil des Bildes, der lesbar war, und ohne Drehung. Der Port tut dasselbe.
- **Fehler im Port, die erst die Goldens zeigten, alle behoben:** Bilder ohne Breite oder Höhe in PNG und GIF, Erweiterungen hinter der Länge eines Chunks, Umleitungen auf einen Host mit Steuerzeichen, der Wortlaut einer Meldung bei Transparenz in GIF.
- **EXIF:** Lässt sich beim Drehen irgendein anderes EXIF-Feld nicht zurückschreiben, bleibt das Foto ungedreht. Auch das übernimmt der Port.
- **Kürzung mit Bildern:** Schneidet `truncate_prompt_tokens` einen Platzhalter ab, sucht die Referenz im Text des Prompts weiter. Schreibt eine Nachricht dort selbst `<|image_pad|>`, landet das Bild an dieser Stelle. Sonst gibt es HTTP 500. Der Port übernimmt beides.
- **Gepackte Antworten in mehreren Stücken:** Bricht ein `deflate`-Körper vorzeitig ab, wartet die Referenz bis zu ihrem Zeitlimit und versucht es dann neu. Der Port meldet den Fehler sofort.
- **Umleitungen auf denselben Server** schickt die Referenz über dieselbe Verbindung. Daten, die der Server zu viel geschickt hat, können dort als Antwort auf die nächste Anfrage zählen. Der Port öffnet je Anfrage eine Verbindung.

### 18.5 Abweichungen

| Punkt | Referenz | Port |
|---|---|---|
| Andere Bildformate (TIFF, JPEG 2000, AVIF, ICO, PSD, PNM und andere) | liest sie mit Pillow | HTTP 400, die Meldung nennt das Format |
| Verlustfreies JPEG (SOF3) | liest es | HTTP 400 |
| Videos | liest sie | HTTP 400; der Launcher erlaubt mit `video: 0` ohnehin keine |
| Bild nur mit `uuid`, ohne Daten | sucht es im Cache der verarbeiteten Bilder | kein Cache; antwortet wie die Referenz bei einem unbekannten `uuid` (HTTP 400) |
| Proxys, `.netrc`, Cookies, Mediencache auf der Platte | vorhanden | fehlen |
| Hostnamen jenseits von ASCII | wandelt sie um | HTTP 400; die `xn--`-Form geht |
| Zertifikate | `SSL_CERT_FILE` und `SSL_CERT_DIR` | nur `SSL_CERT_FILE`, sonst die Liste des Systems |
| TLS | OpenSSL | rustls: TLS 1.2 mit ECDHE und TLS 1.3 |
| Falsche Zahl in einer `VLLM_*`-Variable | Fehler bei der Anfrage | Fehler beim Start |
| Text bei Verbindungsfehlern, zu länglichen Bildern (über 200 : 1) und URLs, die keine Texte sind | Einzelheiten aus Python | eigene Worte, gleicher Status |
| Audio-Teil mit `uuid`, dessen `input_audio` ein Text statt eines Objekts ist | HTTP 500 | HTTP 400 wie bei jedem Audio |
| Client geht während eines Downloads | bricht ihn ab | der Download läuft bis zu seinem Ende oder Zeitlimit weiter |

### 18.6 Offene Punkte aus Baustein 12

- Der Vision-Turm nimmt `PromptImage` (Platz, Raster, Patches) entgegen und normiert die Patches auf der GPU (Plan §2.8). Dazu gehören die Prüfung, ob ein Bild in den Encoder-Cache passt, die Bilder in den Blockschlüsseln des Präfix-Cachings und `multimodal_tokens` in `prompt_tokens_details`: Baustein 13, erledigt (§19).

### 18.7 Regression

Die Läufe für Baustein 12 und 13 sind dieselben und stehen in §19.8.

## 19. Vision-Turm (Baustein 13)

Baustein 13 bringt ein Bild von der Engine bis in den Prompt: den Vision-Turm, die Positionen in drei Richtungen, die Einbettungen an der Stelle der Platzhalter, und die Bilder im Scheduler. Seitdem beantwortet `rustport-server` Chats mit Bildern.

### 19.1 Was die Checkpoints verlangen

- **Kein Deepstack.** Der Plan nennt Deepstack-Einspeisung. `deepstack_visual_indexes` ist in den Checkpoints der Routen leer, und der Turm hat keine Gewichte dafür. Der Port lehnt eine Konfiguration mit solchen Schichten ab, denn es gäbe nichts, woran sie zu prüfen wäre.
- **Turm:** 27 Schichten, 333 Tensoren im Checkpoint, 336 Parameter zur Laufzeit, auf die Ränge verteilt. Aus je vier Patches wird ein Token.
- **Kernel:** Normierung der Pixel, Positionseinbettung und Dreh-Einbettung sind Triton-Kernel. Alle drei lagen schon in den Rezepten der sechs Routen; vorzukompilieren war nichts. Die Attention läuft über `scaled_dot_product_attention` aus libtorch, wie es vLLM auf SM75 wählt.
- **DFlash2** bekommt in der Referenz keine Bilder zu sehen. Für Phase 6 folgt daraus nichts weiter.

### 19.2 Mitschnitt und Goldens

| Quelle | Inhalt |
|---|---|
| Tape-Lauf `p5-tape-image` (`parity/tape_image.py`, 1×1M) | 17 Chats mit Bildern: ein Bild mit allen Modul-Ausgängen, zwei Bilder in einem Lauf des Turms, dasselbe Bild zweimal, fünf Bilder und damit mehr als ein Schritt rechnet, ein Bild über eine Chunk-Grenze, zwölf Formate von 40 × 40 bis 6 000 × 40 Pixeln. Prompts von 93 bis 8 944 Token |
| `positions.jsonl` (`image.sh`, Teil `positions`) | 2 882 Prompts mit 7 335 Bildern: Positionen des ganzen Prompts und der Token danach |
| Lauf `p5-scheduler-images` (`GOLDEN_IMAGES=1 scheduler.sh`) | 170 Lastszenarien mit 1 643 Bildern auf fünf Routen, 20 314 Schritte, 43 050 Ereignisse |

### 19.3 Port

- **`vllm-model::vision`:** der Turm auf einem Rang, von den 8-Bit-Patches bis zu den Einbettungen.
- **`vllm-model::rope`:** die Positionen in Zeit, Höhe und Breite. Die Referenz rechnet sie für den ganzen Prompt aus und kopiert je Schritt einen Ausschnitt mit einem Kernel. Der Port merkt sich nur, wo Text und Bilder beginnen, und füllt den Puffer vom Host.
- **`vllm-core`:** Budget und Cache des Encoders, Bilder in den Hashes der KV-Blöcke, Aufschub, Verdrängung und Freigabe. Ein Schritt rechnet höchstens so viele Bild-Token wie `max_num_batched_tokens`, mindestens aber ein Bild der größten Art.
- **`vllm-runner::images`:** Der Plan eines Schritts nennt jetzt auch die Bilder neuer Anfragen, die zu rechnenden Bilder mit ihren Patches und die Einträge, die der Cache verliert. Jeder Rang rechnet die Bilder eines Schritts in einem Lauf des Turms und hält die Einbettungen, bis der Scheduler sie freigibt.
- **`vllm-server`:** Chats mit Bildern gehen an die Engine. Ein Bild, das nicht in den Encoder-Cache passt, bekommt HTTP 400. `usage` nennt mit `--enable-prompt-tokens-details` die Zahl der Bild-Token. Neu ist der Schalter `--skip-mm-profiling`, den der Launcher bei NVFP4-KV setzt.

### 19.4 Tests

| Vergleich | Ergebnis |
|---|---|
| Gewichte des Turms auf jedem Rang | 336 Tensoren bitgleich, für TP2 und TP4 |
| Turm für sich, von der Bilddatei bis zu den Einbettungen | alle 305 Modul-Ausgänge des ersten Chats und die Stufen der übrigen 16 bitgleich, auf beiden Rängen |
| Positionen | 2 882/2 882 Prompts |
| Scheduler mit Bildern | 170/170 Szenarien ereignisgleich; ohne Bilder unverändert (180 und 55 Szenarien) |
| Engine und Runner auf beiden Rängen, alle 17 Chats | 32 Schritte je Rang: Pläne, Modul-Ausgänge, Token und Top-Logprobs gleich |

Der letzte Vergleich fährt die ganze Kette: Bilddatei, Patches, Scheduler, Turm, Textmodell, Sampler. Im ersten Chat vergleicht er jeden Modul-Ausgang des Turms und des Textmodells (1 053 im ersten Schritt, je 718 in den drei folgenden), in den übrigen die Stufen des Turms, die Ausgabe des Textmodells und die Logits. Die Blockauswahl der QSA kommt aus dem Mitschnitt, denn die Referenz wählt oberhalb des Indexer-Budgets nichtdeterministisch (A6).

- **Eingebaute Fehler:** 204 absichtliche Änderungen am Code für Scheduler, Positionen, Runner und Turm, je eine auf einmal; 43 davon ließen sich nicht übersetzen. Von den übrigen 161 fielen 118 beim ersten Durchgang auf. Sechs weitere bemerkt der Vergleich mit dem Mitschnitt auf den GPUs, den der erste Durchgang bei den Positionen ausließ. Für die Lücken kamen Tests dazu: Bilder in den Hashes der KV-Blöcke, Einträge beendeter Anfragen im Encoder-Cache, Pläne mit null und einem Token, Server ohne Bilder, Grenzen der Positionen, abgelehnte Konfigurationen.
- Es bleiben rund 25. Einzeln durchgesehen, ändern sie auf den Checkpoints der Routen kein Ergebnis. Ohne Test ist dabei die Prüfung, ob ein Tensor des Turms im Checkpoint die erwartete Form hat.

**Probe auf 2 × 2080 Ti** mit dem echten `rustport-server`, Route `fp8kv1x` und den Bildgrenzen des Launchers (614 Blöcke). Dieselben 17 Chats gehen über HTTP an den Port und werden mit den Antworten im Mitschnitt verglichen:

| Chats | Ergebnis |
|---|---|
| 15 mit Prompts bis 2 048 Token | Prompt-IDs, Token, Top-Logprobs und `multimodal_tokens` gleich |
| `image-budget`, 5 160 Token | Prompt-IDs und Token gleich, Logprobs nicht |
| `image-cut`, 8 944 Token | Prompt-IDs gleich, Token nicht |

- Oberhalb von 2 048 Token wählt die Referenz die QSA-Blöcke nichtdeterministisch (A6). Mit ihrer aufgezeichneten Auswahl sind auch diese beiden Chats gleich (Zeile darüber); den Vergleich mit ihrer Streuung bringt Baustein 14.
- `created_cache_tokens` weicht bei den beiden langen Chats ab, weil der Mitschnitt ohne Präfix-Caching lief und der Server mit.

### 19.5 Befunde

- **Speicher:** Mit dem Turm und dem Probelauf der Bilder misst der Port weniger Blöcke als in §11.3:

  | Route | Referenz, mit Turm | Port ohne Turm (§11.3) | Port mit Turm |
  |---|---:|---:|---:|
  | fp8kv (1×1M) | 668 | 659 | 613 |
  | fp8kv2x (2×524K) | 668 | 660 | 614 |
  | fp8kv3x (3×300K) | 668 | 660 | 614 |
  | fp8kv4x (4×262K) | 667 | 660 | 614 |

  - Der Turm belegt 0,50 GiB je Rang. Die Spitze des Probelaufs bleibt bei 1,23 GiB; sie kommt aus den Prompt-Logprobs, nicht aus den Bildern.
  - Die Zahlen der Referenz enthalten den Turm schon immer, denn die Profile laufen mit Bildern. Der Abstand beträgt also 53 bis 55 Blöcke und nicht 7 bis 9, wie §11.3 nahelegt.
  - Jede Route hält weiter so viele Anfragen voller Länge, wie ihr Profil verspricht (nötig sind 536 Blöcke auf 4×262K, 456 auf 3×300K und 516 auf 2×524K).
  - Das Host-Ziel „mindestens die Kapazität der Referenz“ verfehlt der Port damit deutlicher. Der Grund ist derselbe wie in §11.5: Der Port rechnet die Prompt-Logprobs in den Probelauf ein. Die Referenz tut das nicht und bricht dafür bei langen Prompt-Logprobs ab (§12.3). Ohne sie käme der Port rechnerisch auf rund 680 Blöcke (726 aus §11.5, abzüglich der 46 für den Turm); gemessen ist das nicht. Das gehört zur offenen Entscheidung über den Speicherrand des Servers. Nachtrag: Seit §23 rechnet der Port die Prompt-Logprobs sparsamer und kommt mit Turm auf 665 bis 667 Blöcke.
- **Gleiche `uuid`, andere Größe:** Schickt eine Anfrage unter einer bekannten `uuid` ein Bild mit anderer Tokenzahl, beendet der Scheduler der Referenz sie mit einem Fehler, und der Client bekommt HTTP 500. Der Port tut dasselbe; der Server läuft weiter.
- **Encoder-Cache und Bildgröße:** Die Prüfung, ob ein Bild in den Cache passt, kann mit den Grenzen des Servers nicht anschlagen, denn der Cache ist nie kleiner als das größte Bild. Sie greift nur, wenn eine Anfrage eigene Grenzen mitbringt, und die lehnt der Port ab. Geprüft ist sie mit einem künstlich kleinen Cache.
- **Launcher bei NVFP4-KV:** Er setzt für Text und Bild feste 224 × 224 Pixel, also 49 Token je Bild, und lässt den Probelauf des Turms aus (`launcher.sh:6829`).

### 19.6 Abweichungen

| Punkt | Referenz | Port |
|---|---|---|
| Kennung eines Bildes | blake3 über Modell, Datei oder `uuid` und Optionen | SHA-256 über Datei oder `uuid`. Gleich sind zwei Bilder in beiden unter denselben Bedingungen; die Kennung selbst sieht der Client nicht |
| Reihenfolge, in der die Bilder einer beendeten Anfrage frei werden | die eines Python-Sets | die im Prompt. Sie entscheidet nur, welche Einbettung der volle Cache zuerst verdrängt, und fiel in keinem der 170 Szenarien auf. Seit Phase 6 wie die Referenz ([BEFUND-PHASE6.md](BEFUND-PHASE6.md) §10.3) |
| Deepstack | vorhanden | lehnt solche Konfigurationen beim Start ab |

### 19.7 Offene Punkte aus Baustein 13

- **Vier Ränge:** Vom Turm sind dort nur die Gewichte verglichen. Die übrigen Lücken dieses Bausteins (alle Routen für zwei Karten, mehrere Anfragen zugleich, INT4, NVFP4-KV, Encoder-Cache über mehrere Anfragen) schließt Baustein 14 (§20).
- **Entscheidung vor dem Launcher:** der Speicherrand des Servers (§11.6), jetzt mit den Zahlen aus §19.5.

### 19.8 Regression

Workspace auf ki-rig, Stand der Crates 587c6d7297:

- `cargo test --release`: alle 355 Tests grün. Ohne GPU liefen `vllm-core`, `vllm-loader`, `vllm-text`, `vllm-media` und `vllm-server` (169 Tests), auf den GPUs `vllm-sys`, `vllm-model` und `vllm-runner` mit `--test-threads=1` (186 Tests).
- Der Lauf auf den GPUs gilt für 0512b1cb14. Bis 587c6d7297 kamen Tests dazu, und der PNG-Dekoder verlor ungenutzten Code; ihn prüfen die Goldens ohne GPU. Die zwei neuen Unit-Tests in `vllm-model` und `vllm-runner` liefen für sich und sind grün.
- `cargo clippy --workspace --all-targets -- -D warnings` und `cargo fmt --all -- --check` sind sauber.

## 20. Parität mit Bildern über HTTP (Baustein 14)

Baustein 13 prüfte Bilder auf einer Route und eine Anfrage nach der anderen. Baustein 14 fährt Chats mit Bildern über HTTP an Referenz und Port, auf allen sechs Routen für zwei Karten und wie in §17 mit denselben Anfragen in derselben Reihenfolge.

### 20.1 Werkzeuge

| Datei in `rust/parity/` | Aufgabe |
|---|---|
| `image_set.py` | 57 Chats mit 176 Bildern, Greedy: 37 mit höchstens 2 048 Token, 20 längere bis 100 470 Token. Alle fünf Formate, 40 × 40 bis 3 000 × 2 000 Pixel, bis zu 64 Bilder je Chat, Bilder vor, nach und in langen Texten und über eine Chunk-Grenze, mehrere Runden, Werkzeuge, Denken, gemeinsame Anfänge mit gleichen und mit anderen Bildern |
| `image_groups.py` | 37 Chats in fünf Gruppen, die der Scheduler zugleich bedient: Formate, dasselbe Bild mehrfach, große Bilder, Text und Bilder gemischt, lange Prompts |
| `http_image_answers.py` | 27 Einzelanfragen, deren ganze Antwort zählt: Strom, `usage`, Denken, Logprobs, Prompt-Logprobs, Seed, Stopp-Strings, `n` = 2, Werkzeuge, `/tokenize`, Bilder über `http` mit Umleitung und 404, `uuid`, unlesbare und abgelehnte Bilder |
| `run_http.sh`, `http_report.sh` | Schritte 5 bis 8: Bild-Chats, die langen noch einmal aus dem Präfix-Cache, Gruppen, Einzelanfragen. Bildgrenzen wie im Launcher |
| `compare.py`, `spread.py` | vergleichen jetzt auch die Bilder eines Prompts und was `usage` über ihn sagt: Token aus dem Präfix-Cache und Token von Bildern |

- **Gleicher Anfang für Gruppen:** Ein langes Prefill bekommt je Schritt nur einen KV-Block (2 112 Token). Chats, die währenddessen eintreffen, steigen mittendrin ein, und wann, hängt von Millisekunden ab. `image_groups.py` belegt deshalb zuerst alle Plätze und schickt die Gruppe dahinter in die Warteschlange. Wird ein Platz zu früh frei, bricht das Skript ab.
- **Feste Länge:** Die langen Chats laufen mit `ignore_eos`, damit die Zähler beider Seiten vergleichbar bleiben.
- **NVFP4-KV** nimmt höchstens vier Bilder je Prompt (Grenze des Launchers). Dort sind es 52 Chats, davon 40 bis 2 048 Token.

### 20.2 Ergebnisse

Gemessen am 2026-12-23 auf 2 × 2080 Ti, Modus `safe` ohne Spec-Decode, Greedy, 550 Blöcke auf beiden Seiten. Das sind Vergleiche der Ausgaben, keine Messungen der Geschwindigkeit.

| Route | Chats bis 2 048 Token bitgleich | in Gruppen bis 2 048 Token bitgleich | darüber: am weitesten außen (erwartet) | aus dem Präfix-Cache: am weitesten außen (erwartet) | Einzelanfragen gleich |
|---|---|---|---|---|---|
| 1×1M | 37/37 | eine Anfrage zugleich | 11 von 20 (8,0) | 7 von 19 (7,6) | 27/27, eine davon in anders geteilten Stücken |
| 2×524K | 37/37 | 32/32 | 10 von 20 (8,0) | 9 von 19 (7,6) | 27/27 |
| 3×300K | 37/37 | 32/32 | 10 von 20 (8,0) | 10 von 19 (7,6) | 27/27 |
| 4×262K | 37/37 | 32/32 | 15 von 20 (8,0) | 6 von 19 (7,6) | 27/27 |
| NVFP4-KV 1×208K | 40/40 | eine Anfrage zugleich | 8 von 12 (8,0) | kein Präfix-Caching | 27/27 |

Bei jeder Länge gleich sind die Token-IDs der Prompts, die Token aus dem Präfix-Cache und die Token der Bilder. Ebenso gleich sind auf diesen Routen alle zehn verglichenen Zähler in `/metrics` nach jedem Schritt. „Am weitesten außen“ ist wie in §17.4 gezählt; bei FP8-KV gelten die Referenzläufe aller vier Routen als Wiederholungen, bei NVFP4-KV zwei Läufe derselben Route.

**INT4 1×420K:** Diese Referenz wiederholt sich bei keiner Länge (BEFUND-PHASE3, Baustein 10; Kriterium noch nicht bestätigt, §17.6). Der Port wird deshalb überall an der Streuung von drei Referenzläufen gemessen:

| Vergleich | gleiches erstes Token in allen vier Läufen | am weitesten außen (erwartet) | P |
|---|---|---|---|
| 57 Chats | 52/57 | 32 von 57 (28,5) | 0,21 |
| 19 lange Chats aus dem Präfix-Cache | 15/19 | 10 von 19 (9,5) | 0,50 |

Von den 27 Einzelanfragen sind 21 gleich, bei fünf sind sich auch die drei Aufnahmen der Referenz nicht einig. Bei einer (`after-errors`) antworten alle drei „die Stadt **Köln**“ und der Port „die Stadt Köln“ ohne Hervorhebung. An solchen Texten hängen die Zähler für Ausgabe-Token und für Abschlüsse nach Grund; die übrigen sind gleich.

### 20.3 Lange Chats und Streuung

- **4×262K:** 15 von 20 kommt bei einem weiteren Lauf derselben Verteilung nur mit P = 0,002 vor, bei acht solchen Vergleichen auf den FP8-Routen also mit knapp 2 %.
- **Abstand zwischen Port und Referenz:** Über alle 39 langen Vergleiche (20 Chats und 19 aus dem Präfix-Cache) und je vier Läufe beider Seiten beträgt der mittlere Abstand Port gegen Referenz 1,001 des Mittels über alle Paare. Ein Permutationstest trennt die Gruppen nicht (Rang 18 von 35). Gemessen ist wie in §17.4 der quadratische Mittelwert der Logprob-Abstände an der ersten Stelle.
- **Breite der Streuung:** Bei den Bild-Chats liegen die Läufe des Ports untereinander weiter auseinander (1,039) als die der Referenz (0,958). Das ist der größte Unterschied unter den 35 Aufteilungen. Bei den Texten aus §17 geht es im ersten Durchgang in die andere Richtung (0,956 gegen 1,044), und über alle 75 Vergleiche zusammen ist es Rang 4 von 35. Mit der aufgezeichneten Blockauswahl der Referenz rechnet der Port auch lange Bild-Chats bitgleich (§19.4); die Streuung kommt also aus der Auswahl selbst (A6).
- **Wiederholung:** Als vorab festgelegten Einzelvergleich lief 4×262K nach der Engine-Änderung aus Baustein 15 noch einmal. Jetzt liegt der Port bei 9 von 20 Chats am weitesten außen (erwartet 8,0; P = 0,40), aus dem Präfix-Cache bei 6 von 19. Die 15 von 20 wiederholen sich also nicht. Alles andere ist wie zuvor gleich: 37/37 Chats, 32/32 in Gruppen, 27/27 und 56/56 Einzelanfragen, die Zuwächse der zehn Zähler je Schritt.
- **Lange Chats in Gruppen:** Von den fünf langen Chats einer Gruppe gibt es je Route nur eine Aufnahme der Referenz. Verglichen sind dort Prompts, Präfix-Treffer und Zähler, nicht die Streuung der Texte.

### 20.4 Befunde und Abweichungen

- **Unlesbare Bilder (behoben, 6e348ce9ef):** Die Referenz meldet `cannot identify image file <_io.BytesIO object>`. Der Port ließ den Zusatz weg und übernimmt ihn jetzt.
- **Encoder-Cache über Anfragen hinweg:** Dasselbe Bild in einer späteren Anfrage rechnet der Turm nicht noch einmal. Die Gruppe `same` und die Chats mit gemeinsamen Bildern prüfen das über die Ausgaben; die Pläne selbst sind in §19.4 verglichen.
- **Geteilte Stücke im Strom:** Auf 1×1M kam die Antwort `stream` einmal in 49 statt 50 Stücken, mit gleichem Inhalt (§17.5).

### 20.5 Offene Punkte aus Baustein 14

- **INT4:** das Streuungskriterium unter 2 048 Token (§17.6).
- **Vier Ränge:** Vom Turm sind dort weiter nur die Gewichte verglichen (§19.7).

## 21. Benchmarks über HTTP (Baustein 15)

Der Plan verlangt den Leistungstest des Launchers für Port und Referenz bei 260 W. Die Host-Zielwerte weist Phase 6 nach; dieser Abschnitt berichtet nur die Messung.

### 21.1 Messaufbau

- **Hardware:** 2 × RTX 2080 Ti 22 GB, 260 W je Karte (vor jedem Lauf geprüft), 64 GB RAM, sonst keine Last auf dem Rechner. Unter Last 1 860 bis 1 995 MHz und höchstens 73 °C.
- **Leistungstest des Launchers:** Aufwärmen, 3 × 4 096/128 und 1 × 32 768/512 mit den unveränderten Funktionen des Launchers und `profile_request.py` (§17.4), auf allen sechs Routen.
- **Einzelne Lasten:** der Client aus Phase 0 ([BASELINE.md](BASELINE.md)) auf 1×1M, INT4 und NVFP4-KV: 3 × 4 096/128, 3 × 32 768/512, 5 × 128/16, 1 × 128/2 048 und 6 Bildanfragen (448 × 224), jede mit einem etwas anderen Bild. Der Encoder-Cache trifft deshalb nicht.
- **Gleiche Einstellungen:** Kontext und `GPU_UTIL` wie im Profil, bei INT4 0,95 statt 0,9685 (§17.6). Beide Seiten bestimmen ihre Blockzahl selbst. Es läuft immer eine Anfrage zugleich.
- **Drei Vergleiche mit der Referenz:**
  - `safe` ohne Draft ist die Einstellung, die der Port nachbildet. Sie rechnet eager aus Python.
  - `fast` ohne Draft spielt den Decode-Schritt als CUDA-Graph ab. An ihr zeigt sich, was der Port noch liegen lässt.
  - `fast` mit DFlash2 ist das ausgelieferte Profil, einmal auf 1×1M. Nur hier greift die SM75-Abstimmung des Launchers, denn sie verlangt `fast` und DFlash2.
- **Läufe:** auf 1×1M zwei je Seite, abwechselnd, das ausgelieferte Profil einmal; sonst einer je Seite. Beim Decode liegen die Mediane der beiden Läufe im Port höchstens 1,1 % auseinander, in `fast` 0,2 % und in `safe` 4,6 %.

`rust/parity/run_bench.sh` startet und misst einen Lauf, `bench_report.py` macht daraus die Tabellen.

### 21.2 Leistungstest des Launchers

Median in Token/s, Prefill / Decode. KV ist FP8, wo nichts anderes steht; kein Spec-Decode außer in der letzten Zeile.

| Route | Seite | 4 096/128 | 32 768/512 |
|---|---|---|---|
| 1×1M | Port | 3 428 / 50,9 | 3 379 / 50,8 |
| | Referenz `safe` | 3 433 / 13,3 | 3 374 / 13,3 |
| | Referenz `fast` | 3 409 / 87,4 | 3 381 / 86,5 |
| 2×524K | Port | 3 418 / 50,7 | 3 385 / 51,0 |
| | Referenz `safe` | 3 417 / 13,2 | 3 395 / 13,2 |
| | Referenz `fast` | 3 382 / 88,1 | 3 385 / 87,1 |
| 3×300K | Port | 3 442 / 50,2 | 3 375 / 50,2 |
| | Referenz `safe` | 3 389 / 13,4 | 3 395 / 13,5 |
| | Referenz `fast` | 3 433 / 88,2 | 3 400 / 87,2 |
| 4×262K | Port | 3 446 / 51,0 | 3 384 / 51,0 |
| | Referenz `safe` | 3 405 / 13,4 | 3 390 / 13,4 |
| | Referenz `fast` | 3 404 / 88,3 | 3 393 / 87,3 |
| INT4 1×420K | Port | 3 385 / 49,7 | 3 334 / 50,0 |
| | Referenz `safe` | 3 422 / 12,6 | 3 349 / 12,4 |
| | Referenz `fast` | 3 376 / 100,4 | 3 353 / 99,1 |
| NVFP4-KV 1×208K | Port | 835 / 50,4 | 665 / 50,6 |
| | Referenz `safe` | 832 / 13,5 | 665 / 13,7 |
| | Referenz `fast` | 833 / 86,9 | 666 / 85,8 |
| 1×1M wie ausgeliefert | Referenz `fast` mit DFlash2 | 6 144 / 412,7 | 5 625 / 397,9 |

Das ausgelieferte Profil liegt damit nahe an der Baseline aus Phase 0 (Decode 416,5 und 408,8 Token/s mit dem Client).

### 21.3 Zeit bis zum ersten Token

Median in ms, gemessen vom Client:

| Last | Route | Port | Referenz `safe` | Referenz `fast` | wie ausgeliefert |
|---|---|---:|---:|---:|---:|
| 128 Token | 1×1M | 44 | 87 | 88 | 108 |
| | INT4 | 38 | 94 | 98 | – |
| | NVFP4-KV | 47 | 87 | 87 | – |
| 4 096 Token | 1×1M | 1 142 | 1 192 | 1 148 | 631 |
| | INT4 | 1 150 | 1 203 | 1 157 | – |
| | NVFP4-KV | 4 888 | 4 879 | 4 882 | – |
| 32 768 Token | 1×1M | 9 677 | 9 683 | 9 677 | 5 763 |
| | INT4 | 9 821 | 9 796 | 9 768 | – |
| | NVFP4-KV | 49 437 | 49 316 | 49 435 | – |
| Bild 448 × 224 | 1×1M | 119 | 197 | 126 | 129 |
| | INT4 | 114 | 208 | 133 | – |
| | NVFP4-KV | 165 | 259 | 174 | – |

**Ausgabe einen Schritt früher (e6f189f7b5):** Vor dieser Änderung kam jedes Token einen Schritt zu spät aus der Engine (§17.5). Auf 1×1M bringt sie rund einen Decode-Schritt:

| Last | vorher | nachher |
|---|---:|---:|
| 128 Token | 67 ms | 44 ms |
| 4 096 Token | 1 167 ms | 1 142 ms |
| 32 768 Token | 9 690 ms | 9 677 ms |
| Bild | 128 ms | 119 ms |

Vorher ist ein Lauf, nachher sind es zwei. Der Lauf vorher hatte den Speicheranteil 0,92 statt 0,95; das ändert die Blockzahl, nicht den Schritt. Der Decode bleibt bei 51 Token/s.

### 21.4 Decode

| 1×1M, 128/2 048 | Port | Referenz `safe` | Referenz `fast` | wie ausgeliefert |
|---|---:|---:|---:|---:|
| Decode (Token/s) | 50,8 | 13,3 | 88,3 | 440,6 |
| Zeit je Token (ms) | 19,7 | 75,3 | 11,3 | 2,3 |
| GPU beschäftigt (%) | 60 und 70 | eine rund 90, die andere rund 18 | 98 und 98 | nicht ausgewertet |
| Server-CPU je Token (ms) | 39,4 | 227,9 | 34,8 | 7,1 |

- **Der Port hängt am Host.** Die GPUs sind nur zu 60 bis 70 % beschäftigt. Den Rest warten sie darauf, dass der Host den nächsten Kernel startet. In `fast` spielt ein CUDA-Graph den ganzen Schritt ab, und die GPUs sind durchgehend beschäftigt. Die Auslastung stammt aus `nvidia-smi` und zählt auch das Warten in Kollektiven mit; der wahre Abstand ist eher größer.
- **Ein Kern je Rang:** Die beiden Prozesse des Ports belegen je einen Kern dauernd, auch beim Warten auf die GPU. Die CPU-Zeit je Token folgt deshalb der Schrittzeit.
- **Einordnung:** Gegen `safe` ist der Decode 3,8-mal so schnell, gegen `fast` ohne Draft kommt er auf 58 %, bei INT4 auf die Hälfte. CUDA-Graphen und DFlash2 sind Phase 6. Bis dahin ist der Port kein Ersatz für das ausgelieferte Profil.
- **Prefill:** gleichauf mit der Referenz ohne Draft. Dort bestimmen die Kernel die Zeit, und die sind dieselben. Auf NVFP4-KV gilt das ebenso.

### 21.5 Start und Speicher

| Route | Seite | Start bis `/health` (s) | KV-Cache je Karte (GiB) | VRAM-Spitze (MiB) | RSS aller Prozesse (MiB) |
|---|---|---:|---:|---:|---:|
| 1×1M | Port | 23 | 6,96 | 20 472 | 2 788 |
| | Referenz `safe` | 77 | 7,58 | 21 554 | 8 575 |
| | Referenz `fast` | 83 | 7,50 | 21 522 | 8 577 |
| | wie ausgeliefert | 82 | 6,66 | 21 376 | 9 440 |
| INT4 | Port | 35 | 8,59 | 20 518 | 2 790 |
| | Referenz `safe` | 78 | 9,28 | 21 556 | 8 576 |
| | Referenz `fast` | 106 | 9,23 | 21 526 | 8 599 |
| NVFP4-KV | Port | 19 | 0,75 | 15 210 | 2 726 |
| | Referenz `safe` | 72 | – | 14 452 | 7 832 |
| | Referenz `fast` | 76 | – | 14 492 | 7 964 |

- **Start:** Auf den drei übrigen Routen sind es 19 bis 34 s gegen 75 bis 80 s. Die Dateien lagen meist schon im Seiten-Cache; ein kalter Start ist nicht gemessen.
- **KV-Cache:** Der Port behält auf 1×1M 614 Blöcke, die Referenz 668, also 8 % weniger. Das ist der offene Punkt zum Speicherrand (§11.6, §19.5): Der Port lässt gut 1 GiB frei, das die Referenz nutzt. Nachtrag: Mit der Änderung aus §23 sind es auf 1×1M 666 Blöcke; die Tabellen hier zeigen den Stand davor.
- **NVFP4-KV:** Beide Seiten legen nur an, was die Route braucht. Die Referenz schreibt den freien Speicher ins Log, nicht den belegten, daher die Striche. Die Spitze des Ports liegt gut 700 MiB höher.
- **RSS** zählt auch eingeblendete Dateien und hängt damit vom Seiten-Cache ab.

### 21.6 Offene Punkte aus Baustein 15

- **Decode:** CUDA-Graphen und DFlash2 (Phase 6).
- **Speicherrand des Servers:** Entscheidung vor dem Launcher (§11.6, §19.5).
- **Durchsatz mit mehreren Anfragen zugleich** ist nicht gemessen. Der Leistungstest des Launchers schickt eine nach der anderen.

### 21.7 Regression für Baustein 14 und 15

Workspace auf ki-rig, Stand der Crates e6f189f7b5 (letzte Änderung an den Crates; die Quellen sind per Git-Hash gegen den Commit verglichen):

- `cargo test --release`: alle 358 Tests grün. Ohne GPU liefen `vllm-core`, `vllm-loader`, `vllm-text`, `vllm-media` und `vllm-server` (169 Tests), auf den GPUs `vllm-sys`, `vllm-model` und `vllm-runner` mit `--test-threads=1` (189 Tests).
- `cargo clippy --workspace --all-targets -- -D warnings` und `cargo fmt --all -- --check` sind sauber.
- Die Läufe aus Baustein 14 liefen vor der Engine-Änderung e6f189f7b5. Danach ist 4×262K wiederholt (§20.3), mit gleichem Ergebnis bis 2 048 Token, in Gruppen und bei den Einzelanfragen mit Text und Bildern.

## 22. Doku, Status und Abnahme (Baustein 16)

[STATUS.md](STATUS.md) nennt je Profil, was über HTTP mit Text und Bildern geprüft ist, dazu die Geschwindigkeit der sechs Routen und was der Server kann. `rust/README.md` beschreibt die Werkzeuge für Parität und Messung.

### 22.1 Kriterien aus PLAN-PHASE5 §6

| Kriterium | Ergebnis | Beleg |
|---|---|---|
| `cargo clippy -- -D warnings`, `cargo fmt --check`, `cargo test` | grün: 358 Tests auf ki-rig, keiner fehlgeschlagen; nach dem Nachtrag 363 | §21.7, §23.8 |
| Kein `todo!`, `unimplemented!` oder Stub | erfüllt: keine Treffer in `rust/crates` | Suche am 2026-12-23 |
| Scheduler und Block-Manager: Schrittfolgen gleich den Goldens, mit Verdrängung, Präfix-Treffern und `align` | erfüllt: 180 Szenarien der fünf Routen ereignisgleich, ebenso 170 mit Bildern; Block-Manager Aufruf für Aufruf gleich | §9.4, §10, §11, §19.4 |
| Mehrere Anfragen auf 2 × 2080 Ti: Schedule gleich; bis 2 048 Token gleiche Token und Logprobs bitgleich, darüber Wiedergabe und Streuung nach A6 | erfüllt für 2×524K, 3×300K und 4×262K: 43/43 bitgleich, darüber 39/39 mit der Blockauswahl der Referenz | §12 |
| Präfix-Caching: gleiche Trefferlängen und Blocklisten, Ausgaben wie in der Referenz | erfüllt; über HTTP sind auch die Zähler in `/metrics` gleich | §9.4, §12, §17, §20 |
| Frontend: Prompt-IDs, Text und Parser-Ausgaben gleich den Goldens; Antworten über HTTP gleich bis auf IDs und Zeitstempel; `profile_request.py` besteht unverändert | erfüllt. Über HTTP sind 56 Einzelanfragen mit Text und 27 mit Bildern gleich; bei INT4 weichen einzelne Texte ab, dort wiederholt sich die Referenz nicht | §13 bis §17, §20 |
| Bilder: Pixel und Bild-Embeddings bitgleich, Bild-Prompts bis 2 048 Token tokengleich | erfüllt auf allen Routen mit NVFP4-Gewichten: 37/37 und 40/40 Chats, in Gruppen 32/32. Bei INT4 gilt die Streuung der Referenz | §18, §19.4, §20 |
| Status je Profil nachgeführt | erfüllt | [STATUS.md](STATUS.md) |

Unter Vorbehalt steht INT4: Das Kriterium „bis 2 048 Token gleich“ ist dort nicht erreichbar, weil die Referenz sich selbst nicht wiederholt. Der Port liegt in ihrer Streuung. Ob das als Kriterium genügt, war beim Abschluss nicht entschieden. Entschieden am 2026-12-23: bestätigt ([PLAN-PHASE6](PLAN-PHASE6.md) §9, Frage 6).

### 22.2 Was offen bleibt

**Entscheidungen des Nutzers:**

1. **Speicherrand des Servers:** entschieden am 23.12.2026, der Server schaltet erweiterbare Segmente von sich aus ein (§23.7). Ein fester Abzug oder ein kleineres `GPU_UTIL` ist nicht nötig.
2. **INT4:** `GPU_UTIL` 0,95 statt 0,9685 in den Paritätsläufen und das Streuungskriterium unter 2 048 Token ([BEFUND-PHASE3](BEFUND-PHASE3.md) §8). Entschieden am 2026-12-23: bestätigt ([PLAN-PHASE6](PLAN-PHASE6.md) §9, Frage 6).

**Übertrag in spätere Phasen:**

- **Phase 6:** DFlash2, CUDA-Graphen und die Modi `fast`, `normal` und `aggressive`; im KV-Cache dazu `_fill_num_accepted_kernel` und `postprocess_mamba_fused_kernel` mit Spec-Decode (§9.6); der Nachweis der Host-Zielwerte.
- **Phase 7:** der Launcher, der auch die Schalter übersetzt, die der Port nicht braucht (§16.6).
- **Lauf auf 4 × T10:** mehrere Anfragen je Schritt mit TP4 und DCP2, Präfix-Caching mit DCP (die Engine weist es ab), die Blockzahl über den erweiterbaren KV-Cache, der Vision-Turm auf vier Rängen und eine Route dafür in `rustport-server`.

**Nicht gemessen:** Durchsatz mit mehreren Anfragen zugleich und ein kalter Start (§21). Die Werte in §21 stammen aus Läufen ohne erweiterbare Segmente; der Vergleich mit ihnen steht in §23.9.

Der Branch `rust-port/phase5-server` ist nicht gepusht.

## 23. Nachtrag: Speicherrand des Servers

Der Port behielt beim selben `GPU_UTIL` 53 bis 55 KV-Blöcke weniger als die Referenz (§19.5) und brach mit größerem Pool ab (§11.5). Dieser Nachtrag klärt die Ursache, behebt sie und misst, wie viel Rand danach bleibt. Dabei zeigte sich ein zweiter Fehler: Scheiterte ein Rang, blieb der Server ohne Meldung stehen (§23.6).

### 23.1 Ursache

- Prompt-Logprobs rechnen beide Seiten in Stücken von 1 024 Zeilen. Für ein Stück liegen auf jedem Rang gleichzeitig der eigene Teil der Logits (243 MiB), der gesammelte Tensor beider Ränge (486 MiB) und dessen Umordnung nach dem All-Gather (486 MiB): zusammen 1,19 GiB.
- Der Port zählt diese Spitze im Probelauf mit und zieht sie vom KV-Cache ab. Die Referenz lässt sie aus und bricht bei der Cache-Größe des Profils ab, sobald eine Anfrage sie braucht (§12.3).

### 23.2 Änderung

Die Matrixmultiplikation mit `lm_head` läuft weiter über 1 024 Zeilen wie in der Referenz, denn ihre Bits können von der Zeilenzahl abhängen. Das All-Gather und alles danach (Top-k, Log-Softmax, Ränge) läuft in Stücken von 128 Zeilen (`PROMPT_GATHER_ROWS`, `sampler/logprob.rs`). Diese Schritte behandeln jede Zeile für sich.

**Abweichung von der Referenz:** nur die Stückelung, nicht das Ergebnis. Nachweise:

| Vergleich | Ergebnis |
|---|---|
| Golden des Samplers, 1 100 Zeilen mit 20 Prompt-Logprobs | bitgleich |
| Stücke gegen ganze Blöcke bei Logits mit sehr vielen gleichen Werten, 1 bis 1 100 Zeilen (neuer Test `prompt_logprobs_in_pieces_keep_the_order_of_ties`) | bitgleich, auch in der Reihenfolge gleicher Werte |
| `torch.topk` im Referenz-Image, 269 Zeilen gegen Stücke von 1 bis 128 Zeilen, k von 1 bis zum ganzen Vokabular | 80 von 80 Vergleichen gleich |
| Hauptsatz auf 4×262K gegen den Referenzlauf `p5-b6-4x-a`, Blockauswahl der Referenz, erweiterbare Segmente | 82 von 82 Anfragen bitgleich, dazu 2 ohne Seed gleich bis zur ersten Abweichung der Token |
| Last mit Verdrängung gegen `p5-b6-preempt-a`, Blockauswahl der Referenz, ohne erweiterbare Segmente | 11 von 11 bitgleich, 12 Verdrängungen, Schedule gleich |

Beide Lasten enthalten Prompt-Logprobs und laufen über das All-Gather zweier echter Ränge.

### 23.3 Blockzahl

`GPU_UTIL` 0,95, mit Vision-Turm und dem Probelauf der Bilder:

| Route | Referenz | Port bisher (§19.5) | Port jetzt | Port jetzt, erweiterbare Segmente |
|---|---:|---:|---:|---:|
| fp8kv (1×1M) | 668 | 613 | 666 | 681 |
| fp8kv2x (2×524K) | 668 | 614 | 667 | 684 |
| fp8kv3x (3×300K) | 668 | 614 | 666 | 684 |
| fp8kv4x (4×262K) | 667 | 614 | 667 | 684 |

- Die Spitze des Probelaufs sinkt von 1,22 bis 1,23 auf 0,63 bis 0,64 GiB, ohne Bilder auf 0,46 GiB. Das ist der Wert, den der Port früher ganz ohne Prompt-Logprobs hatte (§11.3).
- Zwischen zwei Starts schwankt die Zahl um ein bis zwei Blöcke; in der Referenz war es einer (§8.6). Der Server kam ohne erweiterbare Segmente auf 666, 665, 667 und 667 Blöcke, mit ihnen auf 679 (1×1M) und 681 (4×262K).
- Erweiterbare Segmente bringen weitere Blöcke, weil nach dem Laden der Gewichte weniger Speicher reserviert bleibt (erschlossen).

### 23.4 Rand unter Last

**Engine-Tests auf dem gemessenen Pool.** Die Szenarien aus §11.4 liefen seit §11.5 mit festen 300 Blöcken. Jetzt nehmen sie den gemessenen Pool, ohne Turm 725 Blöcke. In diesen Läufen waren beide Tests grün, auch `preempt_resume`, `logprobs` und `preempt_queue@1024`, an denen §11.5 scheiterte. Ohne erweiterbare Segmente war das Glück: In einem späteren Lauf reichte derselbe Rand nicht (§23.5). Knappster freier Speicher, alle 100 ms abgefragt:

| Test | ohne | mit erweiterbaren Segmenten |
|---|---:|---:|
| 4×262K mit Präfix-Caching, 11 Szenarien | 87 MiB | 427 MiB |
| 4×262K ohne Präfix-Caching, 4 Szenarien | 335 MiB | 659 MiB |

**Server unter gemischter Last.** Ein Client schickt nacheinander Prompt-Logprobs über 2 100 Token, lange Prompts, je Platz 8 Bilder mit 1024 × 1024 Pixeln und zweimal eine Mischung aus Sampling, Strafen, Logprobs, Bildern und Prompt-Logprobs. Keine Anfrage schlug fehl:

| Route | Blöcke, ohne | frei, mindestens | Blöcke, mit | frei, mindestens |
|---|---:|---:|---:|---:|
| 1×1M | 666 | 483 MiB | 679 | 633 MiB |
| 2×524K | 665 | 525 MiB | – | – |
| 3×300K | 667 | 777 MiB | – | – |
| 4×262K | 667 | 475 MiB | 681 | 405 MiB |
| INT4, `GPU_UTIL` 0,9685 | 844 | 69 MiB | 857 | 151 MiB |

- Auf 4×262K lief dieselbe Last vorher schon einmal länger, mit Prompts bis 24 000 Token: 667 Blöcke, mindestens 465 MiB frei.
- **INT4:** Mit dem `GPU_UTIL` des Profils geht der Referenz auf 2 × 2080 Ti beim ersten längeren Prefill der Speicher aus (`parity/routes.sh`). Der Port übersteht die Last, aber knapp. Das Profil ist für 2 × T10 bemessen; dort ist nichts gemessen.
- Prompts bis zur vollen Kontextlänge liefen hier nicht mit dem gemessenen Pool. Die Spitze hängt an der Größe eines Prefill-Stücks von 4 096 Token, nicht an der Länge des Prompts (erschlossen).

### 23.5 Speicher des Treibers

Die erste volle Regression auf diesem Stand blieb in `ranks_run_the_engine_on_the_route` (4×262K) stehen. Zwei Wiederholungen, beide ohne erweiterbare Segmente:

| Lauf | Ergebnis |
|---|---|
| der Test allein | grün, mindestens 91 MiB frei |
| wie in der Regression nach `ranks_measure_their_kv_blocks` | Abbruch zu Beginn von `preempt_queue@1024`: `rank 1: kernel _qsa_sparse_paged_gqa_splitk_kernel: cuLaunchKernelEx failed: CUDA_ERROR_OUT_OF_MEMORY` |

Das ist der Fehler aus dem dritten Lauf in §11.5.

**Ursache.** `_qsa_sparse_paged_gqa_splitk_kernel` legt je Thread 5 024 Byte in lokalen Speicher (`EIATTR_MIN_STACK_SIZE` im Cubin; auf 4×262K drei Varianten). Der Treiber hält lokalen Speicher für alle 69 632 Threads der Karte vor und vergrößert ihn beim ersten Start eines Kernels, der mehr braucht. Gemessen sind 266 MiB. Das entspricht 5 024 Byte abzüglich 1 KiB, das der Treiber von Anfang an vorhält (265,6 MiB; das eine KiB ist erschlossen).

- Der Probelauf startet diesen Kernel nicht, also fehlt sein Speicher in der Rechnung. Die Referenz rechnet gleich.
- Der Caching-Allokator hielt an dieser Stelle rund 0,9 GiB reserviert, die nicht belegt waren. Freie Blöcke gibt er nur für eigene Anforderungen zurück, nicht für den Treiber.
- Alle übrigen Kernel der geprüften Rezepte brauchen höchstens 2 304 Byte (TP4), die Humming-Kernel keinen lokalen Speicher.

**Änderung.** Meldet der Treiber bei einem Kernelstart oder beim Laden eines Moduls `CUDA_ERROR_OUT_OF_MEMORY`, gibt der Shim die ungenutzten Blöcke des Allokators frei und versucht es genau einmal erneut (`with_driver_memory`, `shim.cpp`). Ein so gescheiterter Start hat nichts eingereiht, die Bits bleiben gleich, und die Blockzahl sinkt nicht. Das gilt für alle Starts aus Rust, also für jeden Triton-Kernel. `tests/launch_memory.rs` füllt dafür die Karte: Ist der Speicher wirklich belegt, bleibt der Start ein Fehler; ist er nur reserviert, gelingt der zweite Versuch.

**Nachweis im Betrieb:** In der Regression (§23.8) lief der Test in derselben Reihenfolge wie beim Stillstand. Auf Rang 1 wurde ein Kernelstart wegen Treiberspeicher einmal wiederholt, danach liefen alle 11 Szenarien durch.

**Abweichung von der Referenz:** Sie bricht in dieser Lage ab (aus dem Code erschlossen, nicht gemessen).

### 23.6 Fehler in einem Rang

Der Abbruch in §23.5 war zuerst nicht zu sehen, weil beide Ränge stehen blieben, 49 Minuten lang bis zum Eingriff. Die Aufrufstapel (`gdb`) zeigen warum:

- Rang 1 hatte `serve_plans` mitten in einem Schritt mit einem Fehler verlassen und baute den Rang ab. `ncclCommDestroy` wartet dabei auf den anderen Rang (`commDestroySync`, `bootstrapIntraNodeBarrier`).
- Rang 0 stand in `cuLaunchKernelEx`: Seine Karte wartete in einem Kollektiv auf Rang 1, und die Warteschlange war voll.
- Die Meldung schreibt Rang 1 erst nach dem Abbau. Die Überwachung in `group.rs` reagiert erst, wenn sein Prozess endet. Beides trat nie ein.

Scheiterte Rang 0, war derselbe Stillstand möglich. Der Hänger aus §11.5, dort nur erschlossen, passt zu diesem Bild.

**Änderung.**

- Ein Rang ab 1, dessen Arbeit scheitert, meldet den Fehler und beendet seinen Prozess sofort, ohne etwas freizugeben (`ProcessGroup::report_failure`). Rang 0 sieht das und bricht nach der schon vorhandenen Frist von 30 Sekunden ab, falls er selbst nicht fertig wird.
- Rang 0 gibt seine Kommunikatoren mit `ncclCommAbort` auf, kehrt mit dem Fehler zurück und beendet die übrigen Ränge.
- Bei einer Panik gilt dasselbe; ein `NcclComm`, das dabei abgebaut wird, bricht ab, statt zu warten.

| Fall | bisher | jetzt |
|---|---|---|
| Fehler oder Panik in Rang 0, nur Kommunikatoren | steht (beendet nach 60 s) | Ende nach 4 s |
| Fehler oder Panik in Rang 1, nur Kommunikatoren | steht (beendet nach 60 s) | Ende nach 34 s |
| Fehler in Rang 0 mit geladenem Modell | nicht geprüft | Ende nach 16 s |
| Fehler in Rang 1 mit geladenem Modell | der Hänger oben | Ende nach 46 s |

In allen Fällen steht die Meldung jetzt auf der Fehlerausgabe. Die Tests sind `vllm-sys/tests/rank_failure.rs` und `vllm-runner/tests/failures.rs`. Für die Spalte „bisher“ lief der erste mit abgeschalteter Änderung.

### 23.7 Entscheidung: erweiterbare Segmente

Ohne weiteres Zutun lag der Port ein bis drei Blöcke unter der Referenz. Zur Wahl stand, ob der Server erweiterbare Segmente selbst einschaltet:

| | ohne, wie die Referenz auf 2 × 2080 Ti | mit |
|---|---|---|
| Kapazität auf den FP8-Routen | 665 bis 667 Blöcke | mehr als die Referenz (§23.3) |
| knappster freier Speicher der Engine-Tests | 87 MiB, dazu die Reserve des Allokators (§23.5) | 427 MiB |
| Bits | gleich | gleich |
| Geschwindigkeit | gemessen (§21) | bei der Entscheidung nicht gemessen, inzwischen in §23.9 |

**Entscheidung des Nutzers vom 23.12.2026: einschalten.** Damit ist das Host-Ziel „mindestens die Kapazität der Referenz“ auf den FP8-Routen erreicht. Für die Stabilität ist es seit §23.5 nicht nötig.

**Umsetzung.**

- `rustport-server` ruft in jedem Rang vor der ersten Belegung `cuda::default_to_expandable_segments` auf. Die Funktion setzt `expandable_segments:True` über die Schnittstelle des Allokators (`setAllocatorSettings`), die auch `torch.cuda.memory._set_allocator_settings` nutzt.
- Eine eigene Einstellung hat Vorrang: Steht etwas in `PYTORCH_ALLOC_CONF` oder `PYTORCH_CUDA_ALLOC_CONF`, ändert der Server nichts, auch wenn es darin um anderes geht. Eine leere Variable zählt nicht. Nach derselben Regel schaltet der Launcher der Referenz sie auf 4 × T10 ein (`launcher.sh:5340`).
- Ausschalten: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False`. Beim Start meldet der Server `expandable segments on` oder `off`.
- Die Engine-Tests mit gemessenem Pool laufen mit derselben Voreinstellung. Die Programme für die Parität (`rustport-parity`, `rustport-engine`) bleiben beim Allokator der Referenzläufe.

**Abweichung von der Referenz:** Auf 2 × 2080 Ti läuft sie ohne erweiterbare Segmente.

**Nachweise.**

- `vllm-sys/tests/expandable_segments.rs` prüft sieben Belegungen der beiden Variablen, jede in einem eigenen Prozess. Der Test sieht auch am Speicher nach: Zwei freigegebene Nachbarn von je 60 MiB reichen mit erweiterbaren Segmenten für 120 MiB, ohne sie reserviert der Allokator neu.
- `vllm-sys/tests/launch_memory.rs` (§23.5) läuft jetzt mit und ohne erweiterbare Segmente.
- In der Regression (§23.8) nahm 4×262K 726 Blöcke, und keinen Kernelstart musste der Shim wiederholen. Am Ende der Szenarien waren mindestens 0,36 GiB frei, in derselben Reihenfolge ohne erweiterbare Segmente 0,13 GiB. Die 427 MiB oben stammen aus einem Lauf des Tests allein.
- Der Server ohne jede Einstellung, unter der Last aus §23.4:

| Route | Blöcke (Referenz) | frei, mindestens |
|---|---:|---:|
| 1×1M | 679 (668) | 637 MiB |
| 1×1M, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False` | 666 (668) | 487 MiB |
| 2×524K | 681 (668) | 453 MiB |
| 3×300K | 679 (668) | 741 MiB |
| 4×262K | 681 (667) | 409 MiB |
| INT4, `GPU_UTIL` 0,9685 | 857 | 155 MiB |
| NVFP4-KV 1×208K | feste Größe | 7 845 MiB |

Keine Anfrage schlug fehl. Auf der NVFP4-KV-Route enthielt die Last höchstens vier Bilder je Anfrage, mehr lässt das Profil nicht zu; zu viele Bilder lehnt der Server mit HTTP 400 ab.

**Laufzeiten.** Die erste Last auf einer Route dauert in manchen Abschnitten zwei- bis sechsmal so lang wie ihre Wiederholung. Mit dem Allokator hat das nichts zu tun. Dieselbe Last viermal hintereinander auf 1×1M:

| Lauf | erweiterbare Segmente | gemischt | gemischt, zweites Mal | Prompt-Logprobs, zweites Mal |
|---|---|---:|---:|---:|
| 1 | ein | 17,2 s | 32,6 s | 4,7 s |
| 2 | aus | 7,4 s | 15,4 s | 1,8 s |
| 3 | ein | 7,4 s | 15,5 s | 1,8 s |
| 4 | aus | 7,5 s | 15,6 s | 1,8 s |

Vermutlich kommen beim ersten Mal die Zeilen der N-Gramm-Tabellen von der Platte (`ngram.rs`) und danach aus dem Seiten-Cache (erschlossen; in Phase 6 mit echten Texten bestätigt, [BEFUND-PHASE6](BEFUND-PHASE6.md) §24.6). Das ist eine Funktionslast und kein Benchmark; den Leistungstest enthält §23.9.

### 23.8 Regression

Zwei volle Läufe auf ki-rig, beide ohne Fehler und ohne übersprungene Tests:

| Stand | Engine-Tests mit | GPU-Tests | Tests ohne GPU |
|---|---|---:|---:|
| nach §23.2, §23.5 und §23.6 | dem einfachen Allokator | 193 | 169 |
| nach §23.7 | erweiterbaren Segmenten | 194 | 169 |

Die GPU-Tests sind `vllm-sys`, `vllm-model` und `vllm-runner`. `cargo clippy -- -D warnings` und `cargo fmt --check` sind auf beiden Ständen sauber. Zusammen sind das jetzt 363 Tests statt 358 (§22.1). Neu sind:

- `prompt_logprobs_in_pieces_keep_the_order_of_ties`
- `a_failed_rank_ends_the_group`
- `a_failed_runner_ends_the_group`
- `a_launch_gets_the_memory_the_allocator_does_not_use`
- `expandable_segments_are_the_default_not_a_must`

Die Paritätsläufe aus §23.2 und die Serverläufe aus §23.4 liefen vor den Änderungen aus §23.5 und §23.6. Diese greifen nur, wenn ein Start oder ein Rang scheitert.

### 23.9 Leistungstest mit erweiterbaren Segmenten

Aufbau wie in §21.1: `run_bench.sh` für den Port, 2 × RTX 2080 Ti bei 260 W, `safe` ohne Spec-Decode, eine Anfrage zugleich, `GPU_UTIL` wie im Profil (0,95, auf NVFP4-KV 0,975), bei INT4 0,95. „Ohne“ heißt `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False`, „mit“ ist die Voreinstellung des Servers. Die Läufe wechselten sich ab. Vor 1×1M und INT4 lief je ein Aufwärmlauf für den Seiten-Cache, der nicht mitzählt. Seit §21 hat der Rechner einen neuen CPU-Kühler; verglichen sind deshalb nur diese Läufe untereinander.

Leistungstest des Launchers, Median in Token/s, Prefill / Decode:

| Route | Läufe je Seite | 4 096/128 ohne | 4 096/128 mit | 32 768/512 ohne | 32 768/512 mit |
|---|---:|---|---|---|---|
| 1×1M | 2 | 3 446 / 50,4 | 3 452 / 50,5 | 3 371 / 50,7 | 3 372 / 50,5 |
| 2×524K | 3 | 3 429 / 50,5 | 3 413 / 50,5 | 3 372 / 50,6 | 3 368 / 50,7 |
| 3×300K | 1 | 3 430 / 50,5 | 3 421 / 50,9 | 3 377 / 50,8 | 3 366 / 51,0 |
| 4×262K | 1 | 3 429 / 50,4 | 3 465 / 50,1 | 3 372 / 50,4 | 3 373 / 50,2 |
| INT4 1×420K | 3 | 3 429 / 49,0 | 3 377 / 49,5 | 3 336 / 49,1 | 3 335 / 49,3 |
| NVFP4-KV 1×208K | 1 | 834 / 50,4 | 834 / 50,1 | 664 / 50,4 | 666 / 50,0 |

Einzelne Lasten auf 1×1M, Zeit bis zum ersten Token im Median (kleinster bis größter Wert), je zwei Läufe:

| Last | ohne | mit |
|---|---:|---:|
| 128 Token | 39 ms (38–45) | 44 ms (38–46) |
| 4 096 Token | 1 143 ms (1 142–1 148) | 1 149 ms (1 146–1 152) |
| 32 768 Token | 9 701 ms (9 682–9 741) | 9 684 ms (9 673–9 742) |
| Bild 448 × 224 | 115 ms (114–123) | 120 ms (115–163) |

- **FP8-Routen und NVFP4-KV:** kein Unterschied über die Streuung hinaus. Der Decode weicht höchstens 0,8 % ab, in beide Richtungen. 2×524K lag im ersten Paar beim Prefill 2,4 % zurück; zwei weitere Läufe je Seite haben das nicht bestätigt (jetzt 0,5 %).
- **INT4, Prefill über 4 096 Token: rund 1,5 % langsamer.** Die drei Läufe mit erweiterbaren Segmenten haben im Median 3 388, 3 374 und 3 377 Token/s, die drei ohne 3 453, 3 404 und 3 429, der Aufwärmlauf 3 397. Kein Lauf mit erreicht einen Lauf ohne. Das spricht für einen kleinen echten Nachteil. Bei 32 768 Token ist er nicht zu sehen, und der Decode ist dort 1 % schneller. Die Ursache ist nicht untersucht.
- **Kurze Prompts und Bilder:** Die Zeit bis zum ersten Token springt von Lauf zu Lauf zwischen zwei Stufen (38 und 44 ms, 115 und 120 ms). Ein Lauf mit erweiterbaren Segmenten lag auf der oberen, der andere auf der unteren. In §21 lagen zwei Läufe ohne sie genauso auseinander.
- **KV-Cache je Karte:** 7,69 statt 7,55 GiB auf 1×1M (Referenz `safe` 7,58, §21.5) und 9,31 statt 9,18 GiB auf INT4 (Referenz `safe` 9,28).

## 24. Abschluss der Phase 5

Der Nutzer hat Phase 5 am 2026-12-23 abgeschlossen.

- Grundlage für den Code ist Commit 78626e9b27; danach kamen nur Dokumente.
- Der Code-Baum auf ki-rig, an dem die Tests liefen, stimmt mit diesem Stand überein: 1 361 Dateien unter `rust/`, per Git-Hash verglichen.
- **Tests:** 194 auf den GPUs (§23.8) und 169 ohne GPU, zusammen 363, keiner fehlgeschlagen oder übersprungen. Die Tests ohne GPU, `clippy -D warnings` und `fmt --check` liefen beim Abschluss erneut sauber.
- **Kriterien aus PLAN-PHASE5 §6:** erfüllt, INT4 unter Vorbehalt. Ergebnis und Beleg je Kriterium stehen in §22.1.
- **Erweiterbare Segmente:** bleiben auf allen Routen die Voreinstellung. Der Nutzer hat dabei den rund 1,5 % langsameren Prefill auf INT4 bei 4 096 Token gekannt (§23.9).

### Beim Abschluss offen

1. **INT4** ([BEFUND-PHASE3](BEFUND-PHASE3.md) §8): `GPU_UTIL` 0,95 statt 0,9685 in den Paritätsläufen und die Streuung der Referenz als Kriterium auch unter 2 048 Token. Beides war beim Abschluss nicht entschieden. Entschieden am 2026-12-23: bestätigt ([PLAN-PHASE6](PLAN-PHASE6.md) §9, Frage 6).
2. **Prefill auf INT4** mit erweiterbaren Segmenten: Die Ursache des kleinen Nachteils ist nicht untersucht (§23.9).
3. **Nicht gemessen:** Durchsatz mit mehreren Anfragen zugleich und ein kalter Start (§21). Beides steht seit Phase 6 in [BEFUND-PHASE6](BEFUND-PHASE6.md) §24.
4. **Hardware:** Auf 2 × T10 und 4 × T10 ist nichts validiert.

Was in die Phasen 6 und 7 und zum Lauf auf 4 × T10 übergeht, steht in §22.2. Der Branch `rust-port/phase5-server` ist nicht gepusht.
