<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

# Phase 5 – Scheduler und HTTP-Server: Plan

Stand: 2026-12-21. Der Nutzer hat den Plan am 2026-12-21 mit allen Vorschlägen freigegeben (Abschnitt 8). Phase 5 ist am 2026-12-23 abgeschlossen worden ([BEFUND-PHASE5.md](BEFUND-PHASE5.md), Abschnitt 24). Der Plan entstand ohne GPU-Läufe. Grundlage sind:
- der Code der Referenz v0.3.5-post8 (Python-Quellen aus dem Image `vllm-2080ti:0.3.5-post8-vllm0.34.0`, Pfade unten relativ zum Paket `vllm/`);
- `launcher.sh` und `tools/` am Tag `v0.3.5-post8`;
- die Dateien des NVFP4-Checkpoints außer den Gewichten, auf ki-rig gelesen;
- `vllm-frontend-rs` auf dem Zweig `origin/0.2.x` (`rust/`).

Die Zeilenangaben stammen aus drei Durchsichten mit Hilfsagenten. Baustein 1 hat sie am 2026-12-21 nachgeprüft und die Abweichungen hier korrigiert ([BEFUND-PHASE5.md](BEFUND-PHASE5.md), Abschnitt 1). Was nur erschlossen ist, steht als „erschlossen“ da.

## 1. Umfang

Laut [PHASENPLAN.md](PHASENPLAN.md):
- Continuous Batching, KV-Block-Manager mit Präfix-Caching und GDN-Zustandscache (`align`), `max_num_seqs` und `max_num_batched_tokens` aus den Profilen;
- OpenAI-Server (tokio/axum) auf Basis von `vllm-frontend-rs`, Qwen4-Parser, Bildvorverarbeitung pixelgleich zur Referenz;
- Benchmarks mit `tools/profile_request.py`, der Methode des Launchers.

Übertrag aus früheren Phasen:
- **Phase 3:** Stopp-Strings mit Tokenizer und Detokenizer; Prompt-Logprobs im Runner; `bad_words` aus Text; der Extraschritt der Referenz nach einem Stopp-Token.
- **Phase 4:** mehrere Anfragen je Schritt; Präfix-Caching auf der TP4-Route; die Blockzahl des KV-Caches aus dem freien Speicher.

Routen. Die Paritätsreferenz bleibt nach A2 dieselbe Route im Modus `safe` ohne Spec-Decode. Auf ki-rig laufen alle vier Profile für 2 × 2080 Ti:

| Profil | Anfragen × Kontext | `MAX_BATCHED_TOKENS` | Stand vor Phase 5 |
|---|---|---|---|
| `nvfp4/dflash2-fp8kv-1x1M-text-image` | 1 × 1 048 576 | 4 096 | Parität gemessen (eine Anfrage, ohne Präfix-Caching) |
| `nvfp4/dflash2-fp8kv-2x524K-text-image` | 2 × 524 288 | 4 096 | noch nicht gebaut |
| `nvfp4/dflash2-fp8kv-3x300K-text-image` | 3 × 300 000 | 4 096 | noch nicht gebaut |
| `nvfp4/dflash2-fp8kv-4x262K-text-image` | 4 × 262 144 | 4 096 | noch nicht gebaut |

Die drei Profile mit mehreren Anfragen sind damit in Phase 5 zum ersten Mal messbar. Die Routen für 2 × T10 und 4 × T10 bekommen den Server ebenfalls; ihre Validierung hängt weiter an der Hardware.

Nicht in Phase 5: DFlash2, die Modi `fast`, `normal`, `aggressive` und CUDA-Graphen (Phase 6), der Launcher (Phase 7).

## 2. Was die Referenz tut

### 2.1 Scheduler (`v1/core/sched/scheduler.py`)

- **Grenzen:** höchstens `max_num_seqs` laufende Anfragen; Tokenbudget je Schritt `max_num_batched_tokens` (:131-143, :755).
- **Schritt** (`schedule()`, :736) in zwei Durchgängen:
  - *Laufende Anfragen* (:849-1095): neue Token = bekannte plus Platzhalter minus berechnete (:898). Gekappt wird nacheinander durch `long_prefill_token_threshold`, das Budget und `max_model_len` (:903-916). Im Modus `align` endet ein Prefill-Chunk auf einer Blockgrenze (:919-922). Schlägt die Blockvergabe fehl, verdrängt der Scheduler die letzte laufende Anfrage (FCFS, :997-1053).
  - *Wartende Anfragen* (:1109-1736), nur wenn im Schritt nichts verdrängt wurde: Präfix-Treffer bei null berechneten Token (:1196-1213), dieselben Kappungen, dann die Blockvergabe mit `full_sequence_must_fit` (Standard an, `config/scheduler.py:202`). Passt eine Anfrage nicht, endet der Durchgang (`break`, :1563-1570).
- **`long_prefill_token_threshold`** gilt nur mit Chunked Prefill und mehr als einer Anfrage (:795-799). Die Teilung für `align` liest den Wert dagegen ohne diese Bedingung (:650-653). Ohne Angabe ist er 0 (`config/scheduler.py:90`). Der Launcher setzt 2 560 (ab TP4: 512) nur mit DFlash und `MAX_NUM_SEQS` > 1 (`launcher.sh:5212-5217`). Die Paritätsreferenz ohne Spec-Decode läuft deshalb ohne Schwelle, die ausgelieferten Profile mit mehreren Anfragen mit. Die Goldens des Schedulers (Baustein 4) decken beide Einstellungen ab.
- **Verdrängung** nur mit Neuberechnung: Blöcke frei, berechnete Token auf 0, die Anfrage vorn in die Warteschlange (:1900-1944).
- **Stoppkriterien** der Engine in `check_stop` (`v1/core/sched/utils.py:98-140`): EOS, `stop_token_ids`, Länge, `min_tokens`, Wiederholung. Stopp-Strings prüft das Frontend (§2.8).
- **Deterministisch:** `schedule()` hängt nur von Warteschlange, Tokenzahlen, Blockpool und Konfiguration ab. Zufall gibt es nicht. Von außen kommen allein der Zeitpunkt, zu dem eine Anfrage eintrifft, und Abbrüche.

### 2.2 Asynchrones Scheduling

- Auf der Route an: `async_scheduling` ist ohne Angabe wahr (`config/vllm.py:1626-1653`), auch mit einem Worker-Prozess je Rang (`v1/executor/multiproc_executor.py:700-701`), der Launcher setzt `--no-async-scheduling` nur mit `NO_ASYNC_SCHEDULING=1` (`launcher.sh:5392`). Damit laufen `AsyncScheduler` und `step_with_batch_queue` mit zwei Schritten in der Schlange (`v1/engine/core.py:222-256, 784-845`).
- Schritt N+1 wird geplant und gestartet, bevor die Ausgabe von N verarbeitet ist. Für das noch unbekannte Token steht ein Platzhalter (`v1/core/sched/async_scheduler.py:36-38`).
- Daraus folgt der Extraschritt aus Phase 3: Endet eine Anfrage mit einem Stopp-Token, ist ihr nächster Schritt schon gerechnet; sein Token wird verworfen (`scheduler.py:2420-2428`). Bei `max_tokens` gibt es ihn nicht, weil der Scheduler das Ende kennt (:859-873).

### 2.3 KV-Cache-Manager, Präfix-Caching und `align`

- **Startregeln des Launchers:** Präfix-Caching ist für Qwen mit FP8-KV an, dazu `MAMBA_CACHE_MODE=align` (`launcher.sh:1862-1885, 1971-1989, 5390-5402`). Bei Qwen4 mit NVFP4-KV ist es nur auf ausdrücklichen Wunsch an. Die Paritätsläufe der Phasen 2 bis 4 liefen mit `DISABLE_PREFIX_CACHING=1` (`rust/parity/server.sh`).
- **`align`:** Ein Prefill-Chunk endet auf einer Blockgrenze, außer dem letzten Chunk des Prompts (`scheduler.py:583-699`). Eine Anfrage hält für GDN und PLE nur etwa einen Block plus einen Prüfpunktblock je Schritt, übersprungene Stellen zeigen auf den Null-Block (`single_type_kv_cache_manager.py:1758-1823, 1877-1951`). Vor jedem Forward kopiert ein Kernel den Zustand über Blockgrenzen (`v1/worker/gpu/model_states/mamba_hybrid.py:194-247`, die Kopie selbst 241-247). Ein Treffer auf einen Block, der im selben Schritt entsteht, wird aufgeschoben (`single_type_kv_cache_manager.py:1731-1739`).
- **Gruppen:** `HybridKVCacheCoordinator` gleicht die Treffer über die Gruppen ab, volle Attention zuerst (`kv_cache_coordinator.py:771-994`). Der QSA-Ring ist ein `CircularBufferSpec` ohne Präfix-Caching, die komprimierten Schlüssel haben eine MLA-artige Spec (`common/qsa_indexer.py:850-890`).
- **Hashes:** SHA-256 über ein Pickle von (Eltern-Hash, Token, Extraschlüssel), nur für volle Blöcke; der Treffer endet spätestens beim vorletzten Prompt-Token (`v1/core/kv_cache_utils.py:121-162, 633-733, 969-1032`; `v1/request.py:352-356`; SHA-256 über Pickle: `utils/hashing.py:26-40`, Vorgabe `config/cache.py:269`). Extraschlüssel sind unter anderem Bild-Hashes und `cache_salt`.
- **Pool:** Block 0 ist der Null-Block. Vergeben wird vom Kopf der Freiliste; freigegebene Blöcke ohne Hash kommen an den Kopf, solche mit Hash ans Ende (LRU). Eine Anfrage gibt ihre Blöcke von hinten frei (`block_pool.py:163-167, 698, 815-842`; `kv_cache_manager.py:658-667`).
- **Nur im Fork:** der erweiterbare KV-Cache (§2.4); der kompakte QSA-Plan hinter `VLLM_QWEN_AUDIT_COMPACT_KV=1` (Phase 3, Baustein 9).

### 2.4 Blockzahl beim Start

- **TP2-Routen (alle Profile für 2 × 2080 Ti):** Der Launcher setzt für Qwen4 mit TP2 `--no-enable-extensible-kv-cache` (`launcher.sh:5365-5369`; Korrektur aus Baustein 1, der Entwurf nannte hier den erweiterbaren KV-Cache). Die Blockzahl kommt dann aus dem Speicherprofil beim Start: angeforderter Speicher (`--gpu-memory-utilization` 0,95 des Gesamtspeichers) minus dem gemessenen Speicher außerhalb des KV-Caches (`v1/worker/gpu_worker.py:678-801`). Im Mitschnitt c7 meldet die Referenz dafür 7,56 GiB auf Rang 0 („Available KV cache memory“).
- **TP4 mit DCP2 in `safe`:** Ohne `--kv-cache-memory-bytes` ist der erweiterbare KV-Cache an (`config/vllm.py:3196-3299`; Ausnahme nur `fast` mit Tuning, `launcher.sh:1487-1498`). Er reserviert Adressraum, rechnet Aufwärm- und Größenschritte und misst dann die Blockzahl: das Minimum aus angefordertem Speicher und Spielraum, abzüglich der gemessenen Spitze (`v1/worker/extensible_kv_cache.py:598-714`; `v1/worker/gpu_worker.py:1085-1243`).
- In beiden Fällen hängt die Zahl an der gemessenen Speicherspitze. Bitgleich nachbilden lässt sie sich nicht sinnvoll (erschlossen). Mit `--kv-cache-memory-bytes` ist sie fest und der erweiterbare KV-Cache aus.

### 2.5 Engine-Schleife und Prozesse

- `EngineCore` läuft als Schleife: Eingänge lesen, Schritt, Ausgaben in die Schlange (`v1/engine/core.py:1794-1873`). Bei TP > 1 gehen die Pläne über eine Shared-Memory-Schlange an die Worker, die Antwort kommt von einem Rang (`v1/executor/multiproc_executor.py:430-531`). Das aktive Warten darin belegt in der Referenz rund drei Kerne (ARCHITECTURE.md).
- Der Port hat einen Prozess je Rang und einen blockierenden Unix-Socket zwischen ihnen (Phase 2). Scheduler und Server kommen in den Prozess von Rang 0.

### 2.6 Runner und Modell mit mehreren Anfragen

- **Plätze:** `RequestState` vergibt Plätze von hinten (die erste Anfrage bekommt `max_num_reqs - 1`) und nimmt freie Plätze in LIFO-Folge zurück (`v1/worker/gpu/states.py:30, 100, 133`).
- **Reihenfolge im Batch:** Decodes zuerst, danach nach Tokenzahl aufsteigend, stabil (`v1/worker/gpu/model_runner.py:2590-2602`).
- **Modellcode, der mit mehreren Anfragen anders rechnet:**
  - GDN: Decode und Prefill gemischt laufen über `causal_conv1d_fn` und getrennte Rekurrenzkernel; ein reiner Decode-Batch über `causal_conv1d_update` (`layers/mamba/gdn/qwen_gdn_linear_attn.py:2080-2321`).
  - QSA-Indexer: Decode-Zeilen müssen vorn einen gleichförmigen Block bilden (`nvidia/qsa_indexer.py:427-461`).
  - QSA-Attention: Prefill-Konfiguration und `prefill_max_seq_len` gelten je Batch (`nvidia/qsa.py:861-862`).
  - PLE: Zustandsindizes Decode zuerst (`nvidia/ple_layer.py:281-289`); der N-Gramm-Kontext je Anfrage (`nvidia/model_state.py:71-125`).
- **Im Port:** `ModelStep` trägt `query_start_loc` je Anfrage, aber GDN und PLE lehnen mehr als eine Anfrage ab (`vllm-model/src/gdn.rs`, `ple.rs`). Runner und Paritätsprogramm rechnen eine Anfrage. Das Kernel-Rezept enthält nur die Spezialisierungen von Schritten mit einer Anfrage.

### 2.7 Frontend: Tokenizer, Chat-Kodierung, Detokenizer, Parser

- **Tokenizer:** Für `Qwen4MoeForConditionalGeneration` gilt `tokenizer_mode="qwen4"` (`config/model.py:776-777`). Geladen wird der Tokenizer des Checkpoints mit `trust_remote_code` (`tokenizers/hf.py:171-186`). Im NVFP4-Checkpoint ist das `Qwen4Tokenizer` aus `tokenization_qwen4.py` (351 Zeilen): BPE über tiktoken mit `tiktoken.model`, Vortokenisierung per Regex mit Lookahead.
- **Chat-Kodierung:** ohne Jinja. `Qwen4Renderer` (`renderers/qwen4.py:25-166`) ordnet Werkzeugergebnisse nach der Stelle ihres Aufrufs in der vorangehenden Assistenz-Nachricht, nur wenn sich alle zuordnen lassen (55-60), übersetzt `thinking` und `reasoning_effort` (`none` wird `off`, 108-109), filtert die Argumente nach der Signatur des Encoders und ruft `apply_chat_template` des Tokenizers. Das liefert Token-IDs. Der Encoder ist `encoding_qwen4.py` im Checkpoint (814 Zeilen): Er baut Segmente und tokenisiert jedes mit eigener Erlaubnis für Steuertoken. Das Jinja-Template unter `tokenizer-compat/` ist laut README des Checkpoints nur für Kompatibilität da und gibt nicht in allen Fällen dieselben IDs.
- **Detokenizer:** Der Tokenizer ist kein `TokenizersBackend`, also läuft der langsame inkrementelle Detokenizer: Fenster aus den letzten 7 Prompt-Token mit Versatz 5, Text zurückhalten, solange er auf „�“ endet (`v1/engine/detokenizer.py:27-68, 264-322`; `tokenizers/detokenizer_utils.py`).
- **Stopp-Strings:** im Frontend. Text bleibt um `max(len(stop)) - 1` Zeichen zurück; der früheste Treffer kürzt; danach bricht das Frontend die Anfrage in der Engine ab (`detokenizer.py:87-178, 325-377`; `v1/engine/output_processor.py:826-885`). Gezählt wird in Unicode-Zeichen.
- **Parser:** `--reasoning-parser qwen4` ist für Qwen4 Standard (`launcher.sh:1848, 5417-5419`). `--tool-call-parser qwen4` mit `--enable-auto-tool-choice` nur mit `ENABLE_AUTO_TOOL_CHOICE=1`, Standard 0 (:6662-6676). Die Logik steckt in einer allgemeinen Parser-Engine des Forks (rund 3 400 Zeilen, `parser/engine/*`), der Qwen3-Grammatik (`parser/qwen3.py`, 392 Zeilen) und `parser/qwen4.py` (70 Zeilen). Sie arbeitet auf Token-IDs und Text, kennt Marker wie `<think>`, `<tool_call>`, `<function=`, `<parameter=` und entfernt übrige Sondertoken.
- **Standardwerte:** `--generation-config auto` übernimmt Sampling-Werte aus `generation_config.json` des Checkpoints (`config/model.py:1857-1943`). Im NVFP4-Checkpoint: Temperatur 1,0, top_k 20, top_p 0,95, EOS 248046 und 248044.
- **Ausgabe:** SSE mit `data: <json>` und `[DONE]`; `usage` mit `prompt_tokens_details` (`--enable-prompt-tokens-details`) und `reasoning_tokens`; `finish_reason` `stop`, `length`, `abort`, `repetition`, `tool_calls`; ein internes `error` erreicht den Client nicht als `finish_reason`, sondern als HTTP 500 oder Fehler im Stream (`entrypoints/generate/base/serving.py:177-184`); Logprobs mit `token`, `logprob` (untere Grenze −9999), `bytes`, `top_logprobs` (`entrypoints/openai/chat_completion/serving.py:96-1291`).
- **Routen, die Launcher und Werkzeuge nutzen:** `GET /health`, `GET /v1/models`, `POST /v1/completions` (Token-ID-Prompts, `return_token_ids`, `ignore_eos`, Streaming mit `include_usage`), `POST /v1/chat/completions` (Text und Bild, `chat_template_kwargs.enable_thinking`), `GET /metrics` (`vllm:kv_cache_usage_perc`, ersatzweise `vllm:gpu_cache_usage_perc`) (`launcher.sh:213-220, 5687, 5860-5965`; `tools/profile_request.py`). Das Paritätsprogramm `rust/parity/reference.py` braucht zusätzlich `POST /tokenize` (Prompt und Nachrichten mit `add_generation_prompt` und `chat_template_kwargs`) und in `/v1/completions` die Logprobs im Completions-Format mit `return_tokens_as_token_ids` und `prompt_token_ids` in der Antwort.

### 2.8 Bilder

- **Dekodieren:** Pillow, EXIF-Drehung, RGB; Transparenz auf Weiß (`multimodal/image.py:18-115`).
- **Vorverarbeitung:** `Qwen3VLMultiModalProcessor` (`model_executor/models/qwen3_vl.py:1349ff`, für Qwen4 registriert in `nvidia/model.py:1146-1150`) mit dem Bildprozessor aus transformers; Zielgröße und Tokenzahl über `smart_resize` mit Faktor Patch × Merge = 32 und den Grenzen aus `--mm-processor-kwargs` (`Qwen3VLProcessingInfo`, `qwen3_vl.py:932-1024`). Der Checkpoint nennt `Qwen2VLImageProcessorFast`. Laut Baustein 1 skaliert im Server `Qwen2VLImageProcessor` aus transformers 5.22 über torchvision 0.29: uint8-Tensor auf der CPU, bikubisch ([BEFUND-PHASE5.md](BEFUND-PHASE5.md), Abschnitt 3). Das Ziel heißt „pixelgleich zur Referenz“, nicht „pixelgleich zu PIL“.
- **Normierung** auf der GPU in fp32 aus den rohen Pixeln (`config/multimodal.py:351, 728-738`; `layers/fusion/mm_input_norm.py:145-235`).
- **Vision-Turm:** `Qwen3_VisionTransformer` aus `qwen3_vl.py` (rund 530 Zeilen, 27 Schichten), Deepstack-Einspeisung und 3D-M-RoPE-Positionen (`nvidia/model.py:1141-1257`; `qwen3_vl.py:2892ff`). **Er ist nicht portiert, und bisher nennt ihn keine Phase.** ARCHITECTURE.md führt ihn nur in der Crate-Liste.

### 2.9 `vllm-frontend-rs`

- Stand Upstream `b23433088b` (v0.29.1rc0-33), unverändert im Fork. 15 Crates, rund 120 000 Zeilen, 637 Pakete im Lockfile.
- **Passt:** HTTP-Schicht mit axum, OpenAI-Protokolltypen, SSE; alle Felder, die `profile_request.py` sendet.
- **Passt nicht:**
  - kein Engine-Trait; der Server spricht mit einer konkreten ZMQ-Struktur (`engine-core-client`), in rund 25 Dateien;
  - für Qwen4 weder der Tokenizer (tiktoken mit Segmenten) noch die Chat-Kodierung (Python-Encoder) noch der Detokenizer (anderes Verfahren als der langsame Detokenizer der Referenz) noch die Parser (Qwen3-Parser statt der Parser-Engine des Forks);
  - Bilder über die Git-Abhängigkeit `llm-multimodal`;
  - auch der kleinste brauchbare Teil bringt geschätzt 250 bis 330 Pakete. Der Port hat heute 38.
- Folge: Übernehmen ließen sich die HTTP-Schicht und die Protokolltypen. Die Qwen4-Teile müssen in jedem Fall aus der Referenz portiert werden. Das berührt die Entscheidung 5 aus Phase 0 (Freigabefrage 1).

## 3. Parität mit mehreren Anfragen

- **Das Problem:** Mit mehreren Anfragen hängen die Bits einer Anfrage an ihren Nachbarn im Schritt: GEMM-Formen und damit cuBLAS-Algorithmen, der gemischte GDN-Pfad, die Prefill-Konfiguration der QSA. In der Referenz bestimmt der Ankunftszeitpunkt, wer zusammen rechnet. Über HTTP ist der nicht reproduzierbar.
- **Vorschlag:**
  1. Ein Hook in der Referenz zeichnet je Schritt den Plan auf: Anfragen mit Tokenzahl, berechnete Token, neue Blöcke je Gruppe, Präfix-Treffer, Verdrängungen, Abschlüsse, dazu den Schritt, in dem jede Anfrage eintraf (Schedule-Tape).
  2. Der Scheduler des Ports muss aus denselben Ankünften denselben Plan bilden. Das prüft ein Test ohne GPU gegen den Scheduler der Referenz, der im Image auf der CPU mit synthetischen Anfragen läuft (wie der Planer in Phase 4, Baustein 6).
  3. Das Paritätsprogramm des Ports lässt die Anfragen in denselben Schritten eintreffen und vergleicht je Anfrage nach A6: bis 2 048 Token bitgleich, darüber Wiedergabe und Streuung.
- **Präfix-Caching:** Die Hash-Werte selbst (SHA-256 über ein Python-Pickle) muss der Port nicht gleich bilden. Verglichen werden Trefferlängen und Blocklisten. Dazu kommen Läufe, in denen Anfragen einen Präfix teilen.
- **Frontend ohne GPU:** Prompt-IDs, Text und Parser-Ausgaben gegen die Klassen der Referenz im Image, wie der Sampler-Golden in Phase 3.

## 4. Was auf ki-rig geht

- Alles außer der Hardware von T10 und echtem TP4. Die Profile mit mehreren Anfragen für 2 × 2080 Ti laufen auf ki-rig mit denselben Gewichten wie die Paritätsroute.
- Die Paritätsläufe brauchen beide GPUs und ein freies llama-swap. Benchmarks laufen bei 260 W und nur nach Freigabe.
- `profile_request.py` läuft wie im Launcher mit dem Python des Images als Client. Das ist ein Messwerkzeug, keine Laufzeitabhängigkeit des Ports.

## 5. Bausteine

**Teil A – Engine**

1. **Inventur:** Zeilenangaben dieses Plans nachprüfen. Mitschnitt `c7` im Modus `parity` mit mehreren Anfragen (gemischte Prefill- und Decode-Schritte, Präfix-Treffer), daraus die neuen Spezialisierungen ins Kernel-Rezept. Hook für das Schedule-Tape. Bild-Backend der Vorverarbeitung feststellen.
2. **Mehrere Anfragen je Schritt** in Modell und Runner: GDN gemischt, PLE, QSA und Indexer mit Decode-Block vorn, N-Gramm-Kontext, Sampler über mehrere Plätze, Plätze und Batch-Reihenfolge wie die Referenz. Tests gegen ein Tape mit mehreren Anfragen je Schritt.
3. **KV-Block-Manager:** Pool mit Freiliste und LRU, hybrider Koordinator, Präfix-Caching, `align` mit Null-Lücken, Prüfpunktblöcken und dem Kopierkernel für Zustände. Goldens: der Manager der Referenz, auf der CPU getrieben.
4. **Scheduler:** beide Durchgänge, Kappungen, Verdrängung, Stoppkriterien, asynchrone Verzögerung mit Platzhaltern und Extraschritt (Freigabefrage 3), Prompt-Logprobs. Goldens: Schrittfolgen des Schedulers der Referenz aus synthetischen Lasten.
5. **Engine-Schleife und Ränge:** Scheduler in Rang 0, Pläne an die Ränge ohne aktives Warten; Blockzahl aus dem eigenen Speicher, fest für Paritätsläufe (Freigabefrage 5).
6. **Parität der Engine:** Paritätssatz mit mehreren Anfragen auf den Profilen 2×524K, 3×300K, 4×262K, mit und ohne gemeinsamen Präfix, gegen die Referenz mit Schedule-Tape.

**Teil B – Text-Frontend**

7. **Tokenizer und Chat-Kodierung:** BPE wie tiktoken mit den Sondertoken des Checkpoints; Port von `encoding_qwen4.py` und `Qwen4Renderer` (Freigabefrage 2). Goldens: Token-IDs aus den Klassen der Referenz für einen Satz von Nachrichten mit Denken an und aus, mehreren Runden, Werkzeugen und Bildplatzhaltern.
8. **Detokenizer und Ausgabe:** langsamer inkrementeller Detokenizer, Stopp-Strings mit Abbruch, `bad_words` aus Text, `finish_reason`, `usage`, Logprobs im Format der Referenz.
9. **Parser:** die Parser-Engine des Forks mit Qwen3-Grammatik und Qwen4-Änderungen, für Denken und Werkzeugaufrufe, auch beim Streamen. Goldens: der Parser der Referenz auf aufgezeichneten Tokenfolgen.
10. **HTTP-Server:** die Routen aus §2.7 einschließlich `/tokenize`, mit und ohne Streaming, SSE wie die Referenz, `/metrics` mit dem Gauge, den der Launcher liest.
11. **Parität über HTTP:** der Paritätssatz mit `reference.py` unverändert gegen den Port; `profile_request.py` mit allen Prüfungen, die der Launcher verlangt.

**Teil C – Bilder** (Freigabefrage 6)

12. **Dekodieren und Vorverarbeitung** mit dem Backend aus Baustein 1, Pixel bitgleich zur Referenz auf einem Bildsatz.
13. **Vision-Turm:** ViT, Deepstack, 3D-M-RoPE-Positionen. Kernel über Mitschnitt und AOT wie bisher, Goldens bitgleich.
14. **Parität mit Bildern** Ende zu Ende über den Chat-Pfad.

**Abschluss**

15. **Benchmarks** wie der Launcher (Aufwärmen, 3 × 4K/128, 1 × 32K/512) für Port und Referenz, bei 260 W und nur nach Freigabe. Die Host-Zielwerte weist Phase 6 nach; Phase 5 berichtet die Messung.
16. **Doku und Status** je Profil in [STATUS.md](STATUS.md).

## 6. Abnahme

- `cargo clippy -- -D warnings`, `cargo fmt --check` und `cargo test` sind grün. Kein `todo!`, `unimplemented!` oder Stub.
- **Scheduler und Block-Manager:** Schrittfolgen gleich den Goldens der Referenz, einschließlich Verdrängung, Präfix-Treffern und `align`.
- **Mehrere Anfragen auf 2 × 2080 Ti:** Schedule-Tape gleich; je Anfrage bis 2 048 Token gleiche gierige Token und Logprobs bitgleich, darüber Wiedergabe und Streuung nach A6.
- **Präfix-Caching:** gleiche Trefferlängen und Blocklisten; die Ausgaben wie in der Referenz.
- **Frontend:** Prompt-IDs, Text und Parser-Ausgaben gleich den Goldens; Antworten über HTTP gleich bis auf IDs und Zeitstempel; `profile_request.py` besteht unverändert.
- **Bilder:** Pixel und Bild-Embeddings bitgleich; Bild-Prompts bis 2 048 Token tokengleich.
- **Status** je Profil in STATUS.md nachgeführt.

## 7. Risiken

1. **Asynchrone Verzögerung:** Platzhalter, Extraschritte und die um einen Schritt verspätete Freigabe. Falsch nachgebildet, weichen Plan und Sampling-Offsets ab.
2. **`align`-Buchführung:** Null-Lücken, Prüfpunkte, Zustandskopien und aufgeschobene Treffer. Fehler verderben den GDN- oder PLE-Zustand still, und zwar nur bei Präfix-Treffern.
3. **Code aus dem Checkpoint:** Tokenizer, Chat-Kodierung und Bildprozessor gibt es nur als Python im Checkpoint, nicht in der Referenz. Ihr Verhalten ist an Python-Semantik gebunden (Unicode-Zeichen, `json.dumps`, Rundung).
4. **Größe des Parsers:** rund 3 800 Zeilen mit Streaming-Feinheiten.
5. **Vision-Turm:** eigenes Modell mit eigenen Kerneln, bisher in keiner Phase eingeplant.
6. **Blockzahl:** gemessen statt berechnet; Paritätsläufe brauchen eine feste Zahl auf beiden Seiten.
7. **Abhängigkeiten:** Ein Server bringt in jedem Fall neue Crates mit, bei `vllm-frontend-rs` mehrere hundert.

## 8. Freigabefragen und Entscheidungen

Der Nutzer hat am 2026-12-21 alle acht Fragen wie vorgeschlagen entschieden:

- **Zu 1:** eigener schlanker Server auf axum und tokio. HTTP-Schicht und OpenAI-Typen kommen als Kopie mit Herkunfts- und Lizenzhinweis aus `vllm-frontend-rs`, soweit sie der Referenz entsprechen; die Qwen4-Teile werden aus der Referenz portiert. Neue Crates sind dafür freigegeben (tokio, axum mit hyper und tower, ein Regex-Crate mit Lookahead, base64). Das ersetzt für das Frontend Entscheidung 5 aus Phase 0.
- **Zu 2:** Freigegeben ist der Download der Python- und JSON-Dateien von Tokenizer und Prozessor vom Upstream-Modell (zusammen unter 1 MB, keine Gewichte), um sie mit den Dateien des NVFP4-Checkpoints zu vergleichen. Sind sie gleich, gilt Apache-2.0 mit Hinweis auf Alibaba Cloud / Qwen Team. Sind sie verschieden, halte ich an und frage.
- **Zu 3:** Der Port bildet das asynchrone Scheduling nach, mit Platzhaltern und Extraschritt.
- **Zu 4:** Präfix-Caching in der Paritätsreferenz wie im Launcher: an mit `align` für FP8-KV, aus für NVFP4-KV.
- **Zu 5:** Der Port misst die Blockzahl selbst. Für Paritätsläufe ist sie auf beiden Seiten fest, in der Referenz über `--kv-cache-memory-bytes`.
- **Zu 6:** Bilder und Vision-Turm gehören als Teil C zu Phase 5.
- **Zu 7:** Phase 5 portiert den Tool-Parser, nicht das Decodieren mit Grammatik. Anfragen, die es brauchen, bekommen einen Fehler.
  Nachtrag aus Baustein 1: Mit `ENABLE_AUTO_TOOL_CHOICE=1` setzt der Launcher auch `VLLM_ENFORCE_STRICT_TOOL_CALLING=1` (`launcher.sh:6662-6676`). Grammatik bekommt eine Anfrage dann nur mit `tool_choice` `required` oder einer benannten Funktion oder mit einem Werkzeug mit `strict: true`. `tool_choice` `auto` ohne `strict` läuft ohne Grammatik (`parser/beam.py:156-172`; `tool_parsers/structural_tag_registry.py:175-197`). Nur diese drei Fälle bekommen im Port einen Fehler.
  Berichtigung aus Baustein 9: Maßgeblich für Qwen4 ist nicht `parser/beam.py`, sondern `DelegatingParser._apply_structural_tag` in `parser/abstract_parser.py:513`. Dort kommt ein vierter Fall hinzu: `tool_choice` `auto` mit `parallel_tool_calls: false` ([BEFUND-PHASE5](BEFUND-PHASE5.md) §15.4).
- **Zu 8:** Teil A, dann B, dann C. Der Branch `rust-port/phase5-server` beginnt bei `3a4ce97c03`, dem Abschluss von Phase 4 (`7e9fe7b8d2`) plus diesem Planentwurf. Jeder Baustein startet auf ausdrücklichen Wunsch.

Die Fragen im Wortlaut:

1. **Frontend-Basis.**
   - (a) *Vorschlag:* ein schlanker eigener Server im Port auf axum und tokio. Die HTTP-Schicht und die OpenAI-Typen werden aus `vllm-frontend-rs` übernommen, als Kopie mit Herkunfts- und Lizenzhinweis, soweit sie der Referenz entsprechen. Tokenizer, Chat-Kodierung, Detokenizer und Parser werden aus der Referenz portiert. Neue Crates: tokio, axum (mit hyper und tower), ein Regex-Crate mit Lookahead, base64; geschätzt 80 bis 120 Pakete statt heute 38.
   - (b) eine Teilmenge von `vllm-frontend-rs` als Workspace-Mitglieder mit einem In-Prozess-Ersatz für den ZMQ-Client. Geschätzt 250 bis 330 Pakete. Die Qwen4-Teile müssen trotzdem portiert werden.
   - (a) weicht von Entscheidung 5 aus Phase 0 ab („`vllm-frontend-rs` wiederverwenden“). Grund: Für Qwen4 passt dort nur die HTTP-Schicht (§2.9).
2. **Code aus dem Checkpoint.** Tokenizer, Chat-Kodierung und Bildprozessor portieren heißt, aus `tokenization_qwen4.py`, `encoding_qwen4.py` und `processing_qwen4.py` abzuleiten. Die Dateien liegen im NVFP4-Checkpoint, dessen Lizenz (DealignAI) unveränderte Upstream-Teile ausnimmt; Upstream ist Qwen unter Apache-2.0. Vorschlag: dieselben Dateien vom Upstream-Modell laden (wenige Python- und JSON-Dateien, zusammen unter 1 MB) und vergleichen. Sind sie gleich, gilt Apache-2.0 mit Hinweis auf Alibaba Cloud / Qwen Team in den abgeleiteten Dateien. Sind sie verschieden, halte ich an und frage. Der Download braucht eine Freigabe.
3. **Asynchrones Scheduling.** Vorschlag: im Port nachbilden, einschließlich Platzhaltern und Extraschritt. Die Profile laufen asynchron, und die Philox-Offsets des FlashInfer-Samplers hängen an den Extraschritten (Phase 3, Baustein 8). Alternative: Referenz für die Parität mit `--no-async-scheduling`; dann prüft die Parität nicht, was ausgeliefert wird.
4. **Präfix-Caching in der Paritätsreferenz.** Vorschlag: für FP8-KV-Routen wie der Launcher, also an mit `align`; NVFP4-KV bleibt ohne, wie im Launcher. Bisher liefen alle Paritätsläufe ohne.
5. **Blockzahl.** Vorschlag: Der Port misst sie aus dem eigenen Speicher; das Ziel ist mindestens die Kapazität der Referenz (Host-Ziel, Phase 6). Für Paritätsläufe ist sie auf beiden Seiten fest, in der Referenz über `--kv-cache-memory-bytes`. Das schaltet dort den erweiterbaren KV-Cache ab; nach Phase 4 (BEFUND-PHASE4 §1.2) ändert er nur Speicherort und Blockzahl, nicht die Rechnung (erschlossen).
6. **Bilder und Vision-Turm.** Vorschlag: als Teil C in Phase 5, nach dem Text-Server. Alternative: eine eigene Phase danach. Die Profile sind alle `text+image`; ohne Teil C bedient der Port nur Text.
7. **Werkzeugaufrufe.** Der Launcher schaltet sie standardmäßig nicht ein. Vorschlag: Phase 5 portiert den Tool-Parser für die Ausgabe, aber nicht das grammatikgebundene Decodieren (xgrammar, „strict tool calling“). Anfragen, die es brauchen, bekommen einen Fehler. Das Decodieren mit Grammatik käme später, mit eigener Freigabe.
8. **Reihenfolge und Branch.** Vorschlag: Teil A, dann B, dann C, auf dem Branch `rust-port/phase5-server` ab `7e9fe7b8d2`. Jeder Baustein startet wie bisher auf ausdrücklichen Wunsch.
