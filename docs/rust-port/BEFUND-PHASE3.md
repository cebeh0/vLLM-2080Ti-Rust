# Befund Phase 3 – Sampling, KV-Varianten, Quant-Routen

Rust-Port von vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
basierend auf Upstream-vLLM. Lizenz: Apache-2.0.

Stand: 2026-12-21. **Phase 3 ist abgeschlossen** (Abschnitt 8). Die Bausteine 1 bis 11 sind erledigt (Abschnitt 7). NVFP4-KV, INT4 und die FP8-Gewichte tragen für ihre Zielhardware den Status „nicht validiert“. Drei Bestätigungen sind beim Abschluss offen geblieben; eine davon, die Tensornamen des FP8-Checkpoints, ist seither erledigt (Abschnitt 8). Die Abschnitte 1 bis 5 halten den Umfang fest, wie er sich aus dem Phasenplan und dem Code der Referenz ergibt; die Fragen dazu hat der Nutzer entschieden (Abschnitt 6).

Referenz wie in Phase 2: v0.3.5-post8, Image `vllm-2080ti:0.3.5-post8-vllm0.34.0`, Model Runner v2. Gelesen wurden `vllm/v1/worker/gpu/sample/*`, `vllm/v1/sample/ops/topk_topp_sampler.py`, `vllm/sampling_params.py`, `vllm/v1/core/sched/utils.py` und `tools/docker_runtime.sh` des Forks.

## 1. Umfang laut Phasenplan

- Sampling-Parameter und Stoppkriterien wie in der Referenz, einschließlich des Kernelpfads für Gumbel, Top-k und Top-p.
- FP8-KV auf der Route von Phase 2.
- Gebaut, aber nur mit vorhandener Hardware validiert: NVFP4-KV (2 × T10), INT4 W4A16 (2 × T10), FP8-Gewichte (4 × T10).
- Routen ohne Zielhardware behalten den Status „nicht validiert“.

Abnahme nach Auftrag: Logits innerhalb der Toleranz des Datentyps, Greedy-Token exakt gleich. Für gesampelte Token nennt der Auftrag kein eigenes Kriterium.

## 2. Sampling in der Referenz

### Ablauf je Schritt (`v1/worker/gpu/sample/sampler.py`)

Braucht keine Anfrage im Batch eine Verarbeitung, gehen die Logits unverändert in die Auswahl (der Weg aus Phase 2). Sonst:
1. Kopie der Logits nach FP32.
2. Logits-Prozessoren in fester Reihenfolge:
   - `logit_bias` (`_bias_kernel`): `logit_bias`, `allowed_token_ids` und `min_tokens`. Solange weniger als `min_tokens` Token erzeugt sind, werden alle Stopp-Token gesperrt.
   - Penalties (`_bincount_kernel`, `_penalties_kernel`): `repetition_penalty`, `frequency_penalty`, `presence_penalty` über Prompt- und Ausgabetoken.
   - `bad_words` (`_bad_words_kernel`).
3. Denkbudget (`thinking_token_budget`, drei Kernel). Es läuft als Letztes, damit keine Stufe das erzwungene Ende des Denkblocks überschreibt.
4. Temperatur (`_temperature_kernel`), dann `min_p` (`_min_p_kernel`).
5. Auswahl auf einem von zwei Wegen:
   - **Gumbel-Weg** (`gumbel_sample`, Triton): `apply_top_k_top_p`, dann Argmax über Logits plus Gumbel-Rauschen. Das Rauschen ist zählerbasiert, ein Murmur3-Hash aus Seed, Position und Offset. Bei gleichem Seed ist das Ergebnis also reproduzierbar, unabhängig von Batch und Laufgeschichte.
   - **FlashInfer-Weg** (`flashinfer.sampling.top_k_top_p_sampling_from_logits` und Varianten, `deterministic=True`): nur wenn Top-k oder Top-p gesetzt ist, keine Anfrage im Batch greedy ist und keine einen eigenen Seed hat. Der Zufall kommt hier aus dem CUDA-Generator von torch (Philox, Seed und Offset).
6. Logprobs wie in Phase 2 (`compute_topk_scores`), auf der Route im Modus `raw_logprobs`. Dazu kommen `logprob_token_ids` und `prompt_logprobs` mit eigenen Kerneln.

### Woher der Zufall kommt

- Anfrage mit `seed`: Gumbel-Weg mit diesem Seed, also reproduzierbar.
- Anfrage ohne `seed`: `SamplingStates.add_request` zieht einen Seed mit `np.random.randint` über den ganzen int64-Bereich. vLLM setzt beim Start den globalen Seed 0 (`ModelConfig.seed`) für `random`, numpy und torch. Die Seeds folgen also einer festen Folge je Serverstart und hängen von der Zahl der Anfragen seit dem Start ab.
- FlashInfer-Weg: Seed und Offset aus dem CUDA-Generator von torch, ebenfalls ab Seed 0. Jeder Aufruf schiebt den Offset weiter.

### Welcher Weg auf der Route läuft

- `tools/docker_runtime.sh` schaltet den FlashInfer-Sampler nur für Qwen4 mit NVFP4-KV, für Flash Next und für DeepSeek V4.1 ab (`VLLM_USE_FLASHINFER_SAMPLER=0`). Auf der Route von Phase 2 (FP8-KV) ist er an; der Standard in `envs.py` ist 1. Das Serverlog des Paritätslaufs `p2-ref-a` bestätigt es: „Using FlashInfer for top-p & top-k sampling“.
- Die Route setzt `--generation-config auto`. `generation_config.json` des Checkpoints gibt `temperature` 1,0, `top_k` 20 und `top_p` 0,95 vor.
- Eine Chat-Anfrage ohne eigene Parameter und ohne Seed nimmt daher auf FP8-KV den FlashInfer-Weg, auf NVFP4-KV den Gumbel-Weg.
- Mit Spec-Decode (DFlash2) entscheidet der Rejection-Sampler. Das gehört zu Phase 6; die Paritätsreferenz läuft ohne Spec-Decode (A2).

### Nicht auf der Route

- Wasserzeichen (`GPUWatermarkSampler`, nur mit `watermark_config`) und `trace_replay` sind aus.
- Structured Outputs (Grammatik über xgrammar) laufen über den Scheduler. Der Auftrag nennt sie nicht; sie sind nicht Teil von Phase 3.

## 3. Stoppkriterien

- **Engine** (`v1/core/sched/utils.py`, `check_stop`), nach jedem Token, in dieser Reihenfolge:
  1. eos;
  2. `stop_token_ids`;
  3. `max_model_len` oder `max_tokens`;
  4. darunter wird erst ab `min_tokens` geprüft;
  5. `repetition_detection`.

  Eos und Stopp-Token aus der Konfiguration liest der Runner schon seit Phase 2 (`vllm-runner/src/stop.rs`).
- **Stopp-Strings** (`stop`, `include_stop_str_in_output`): Die prüft nicht die Engine, sondern der Detokenizer im API-Server (`v1/engine/detokenizer.py`, `output_processor.py`), auf dem dekodierten Text. Dafür braucht es Tokenizer und Detokenizer. Die kommen laut [ARCHITECTURE.md](ARCHITECTURE.md) Abschnitt 4 mit dem Server in Phase 5.

## 4. KV-Varianten und Quant-Routen der Familie Qwen4-35B-A3B

| Route | Gewichte | KV | Hardware der Referenz | Checkpoint auf ki-rig | auf ki-rig lauffähig |
|---|---|---|---|---|---|
| Phase-2-Route | NVFP4 | FP8 | 2 × 2080 Ti | ja (45 GB) | ja, erledigt |
| `2xT10/…/nvfp4/dflash2-nvfp4kv-1x208K` | NVFP4 | NVFP4 | 2 × T10 | ja, derselbe | vermutlich ja: gleiche SM75, mehr Speicher je Karte |
| `2xT10/…/int4/dflash2-fp8kv-1x420K` | INT4 W4A16 (AutoRound, `compressed-tensors`) | FP8 | 2 × T10 | nein | vermutlich ja, nach Download |
| `4xT10/…/fp8/…` | FP8 | FP8 | 4 × T10, TP4 und DCP2 | nein | nein: braucht vier GPUs |

Was die Varianten im Port verlangen:
- **NVFP4-KV:**
  - Die Route setzt `VLLM_QWEN4_NVFP4_KV=1` und `VLLM_QWEN_AUDIT_COMPACT_KV=1`. Die QSA-Langzeit-K/V liegt dann in E2M1 mit einer E4M3-Skala je 16 Werte, in getrennten Pools für QSA-Verlauf und begrenzten Modellzustand.
  - Neu sind das KV-Layout, die Schreib- und Lesekernel und die Chunks von 2 048 Token.
  - Die Triton-Varianten dieser Route fehlen im AOT-Rezept; sie brauchen einen eigenen Mitschnitt.
- **INT4 W4A16:** Lader und Umformung für `compressed-tensors`, andere GEMM- und MoE-Kernel, ein eigener AOT-Mitschnitt.
- **FP8-Gewichte:** Lader und FP8-Kernel. Die Route selbst ist TP4/DCP2, also Phase 4.

TurboQuant (`turboquant_4bit_nc`, `turboquant_k8v4`) nutzt keine Qwen4-Route, nur Qwen3.8-27B. Nach der Umfangsentscheidung vom 2026-12-19 (erste Familie Qwen4-35B-A3B) ist es deshalb nicht Teil von Phase 3. Ein reines INT8-KV gibt es in den Profilen nicht (BEFUND-PHASE0, Abschnitt 5).

## 5. Offene Fragen

1. **Kriterium für gesampelte Token.** Mit Seed sind Gumbel-Token reproduzierbar und lassen sich exakt vergleichen. Ohne Seed hängt das Ergebnis an der Zufallsfolge seit dem Serverstart: numpy-Seeds und der CUDA-Generator von torch.
   - Möglichkeit A: Auch ohne Seed exakt. Der Port bildet dazu die numpy-Folge (MT19937, `randint`) und die Philox-Offsets von torch nach, einschließlich allem, was beim Start Zufall verbraucht.
   - Möglichkeit B: Exakt nur mit Seed. Ohne Seed gelten:
     - bitgleiche verarbeitete Logits vor der Auswahl;
     - ein Golden-Test der FlashInfer-Auswahl mit festem Seed und Offset;
     - eine statistische Prüfung der Verteilung.
2. **Stopp-Strings.** In Phase 3 mit einem eigenen Detokenizer, oder in Phase 5 mit dem Server. In Phase 3 kämen dann die Kriterien der Engine.
3. **Ersatzhardware.** NVFP4-KV und INT4 laufen in der Referenz auf 2 × T10. Beide lassen sich vermutlich auf ki-rig gegen die Referenz prüfen, die dort mit den Parametern der T10-Route im Modus `safe` ohne Spec-Decode läuft. Der Status wäre dann „Parität auf 2 × 2080 Ti gemessen, auf 2 × T10 nicht validiert“.
4. **Checkpoints.** INT4 W4A16 (`ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound`) und FP8 (`Qwen/Qwen4-35B-A3B-FP8`) fehlen auf ki-rig. Die Größen sind noch nicht bekannt; der NVFP4-Checkpoint hat 45 GB, frei sind 570 GB. Die FP8-Route braucht vier GPUs. Ohne Checkpoint lassen sich die Kernel nur einzeln gegen die Referenz prüfen.

## 6. Entscheidungen (2026-12-20)

| Frage | Entscheidung |
|---|---|
| Kriterium für gesampelte Token | Exakt nur mit Seed (Gumbel-Weg). Ohne Seed: verarbeitete Logits bitgleich, Golden-Test der FlashInfer-Auswahl mit festem Seed und Offset, statistische Prüfung der Verteilung. |
| Stopp-Strings | Phase 5, mit Tokenizer und Detokenizer. Phase 3 bringt die Stoppkriterien der Engine. |
| Ersatzhardware | NVFP4-KV und INT4 W4A16 werden auf ki-rig gegen die Referenz geprüft: die T10-Route mit ihren Parametern im Modus `safe`, ohne Spec-Decode. Status dann „Parität auf 2 × 2080 Ti gemessen, auf 2 × T10 nicht validiert“. |
| Checkpoints | Nur INT4 W4A16 wird geladen. Die FP8-Gewichte werden ohne Checkpoint Kernel für Kernel geprüft; Status „nicht validiert“. |

## 7. Bauplan

Belege zum Zufall: Der Paritätsserver von Phase 2 lief mit `seed=0` (Serverlog `p2-ref-a`, „Initializing a V1 LLM engine“).

### Sampler-Kernel im AOT-Rezept

Der Mitschnitt `c3-parity` enthält schon die meisten Sampler-Kernel, weil sein Workload die Sampling-Pfade der API abfragt:
- `_temperature_kernel`, `_min_p_kernel`;
- `_bincount_kernel`, `_penalties_kernel`, `_bias_kernel`, `_bad_words_kernel`;
- `_topk_topp_kernel`, `_gumbel_sample_kernel`, `_gumbel_combine_kernel`;
- `_topk_log_softmax_kernel`, `_ranks_kernel`, `_prompt_logprobs_token_ids_kernel`.

Es fehlen:
- **Split-Kernel für Top-p ohne Top-k** (`_topp_sb_stats_kernel`, `_topp_sb_step_kernel`, `_topp_sb_mask_kernel`). `apply_top_k_top_p_triton` nimmt sie für Top-p ohne Top-k bei bis zu 64 Anfragen. Auf FP8-KV landet eine solche Anfrage ohne Seed im FlashInfer-Weg, deshalb kamen sie im Mitschnitt nicht vor. Mit Seed oder auf NVFP4-KV (FlashInfer-Sampler aus) laufen sie.
- **Denkbudget** (`_thinking_budget_kernel`, `_load_effective_token`, `_update_committed_marker_cache_kernel`): Der Workload setzt kein `thinking_token_budget`.
- **`_fill_logprob_token_ids_kernel`:** Der Workload fragt keine `logprob_token_ids` ab.

### Bausteine

| # | Baustein | Weg im Port | Prüfung |
|---|---|---|---|
| 1 | Mitschnitt ergänzen | Workload um Fälle mit Seed für Top-p, Top-k, beides und `min_p` erweitern, dazu `thinking_token_budget` und `logprob_token_ids`; Lauf `c4-sampling` im Modus `parity` | Spezialisierungen byteweise gleich der Referenz, wie in Phase 1 |
| 2 | Sampling-Parameter und Zustände | Port von `SamplingParams` (nur die Felder des Samplers und der Engine) und `SamplingStates` samt Standardwerten aus `generation_config.json` | Einheitentests gegen die Python-Werte |
| 3 | Logits-Prozessoren | Port der Python-Hüllen von `logit_bias`, Penalties, `bad_words` und Denkbudget; die Triton-Kernel kommen aus dem AOT-Cache | Golden-Test je Stufe gegen die Referenz im Image, bitgleich |
| 4 | Temperatur, `min_p`, Top-k/Top-p | Hüllen von `_temperature_kernel`, `_min_p_kernel` und `apply_top_k_top_p_triton` mit Puffer- und Tabellencache | Golden-Test, bitgleich |
| 5 | Auswahl | Gumbel mit Seed und Position (Erweiterung von Phase 2); FlashInfer-Weg über das AOT-Modul `sampling` mit eigenem Philox-Zustand (Seed, Offset) wie der CUDA-Generator von torch | Gumbel: Token exakt. FlashInfer: Golden-Test mit festem Seed und Offset, bitgleich |
| 6 | Logprobs | `logprob_token_ids` und `prompt_logprobs` zusätzlich zu Phase 2 | Golden-Test, bitgleich |
| 7 | Stoppkriterien der Engine | `check_stop` mit eos, `stop_token_ids`, `max_tokens`, `max_model_len`, `min_tokens`, `repetition_detection` | Einheitentests nach dem Python-Code |
| 8 | Parität mit Sampling | Lauf der Referenz mit gesampelten Anfragen mit Seed, zweimal mit Neustart (Determinismus); Lauf des Ports mit denselben Anfragen. Ohne Seed: verarbeitete Logits und Verteilung | Token exakt mit Seed bis 2 048 Token Kontext; darüber wie A6 |
| 9 | NVFP4-KV | T10-Route auf ki-rig: eigener Mitschnitt, getrennte KV-Pools, Schreib- und Lesekernel in E2M1/E4M3 | wie Phase 2: Modulausgaben, dann 50 Prompts |
| 10 | INT4 W4A16 | Lader für `compressed-tensors` (AutoRound), Umformung wie die Referenz, eigener Mitschnitt | wie Phase 2 |
| 11 | FP8-Gewichte | Lader und Kernel ohne Checkpoint | Golden-Tests der Kernel mit synthetischen Gewichten; Status „nicht validiert“ |

### Ergebnis Baustein 1: Mitschnitt c4

Lauf `c4-sampling` (2026-12-20) im Modus `parity`, nur die Workload-Phasen `sampling` und `chat` (neue Option `--phases`): 34 Anfragen, alle beantwortet.
- **Stolperstelle:** Die Route setzt `--generation-config auto`. Eine Anfrage, die `top_k` oder `top_p` nicht setzt, bekommt deshalb `top_k` 20 und `top_p` 0,95 aus dem Checkpoint, auch über die Completions-API. Top-p allein verlangt `top_k=0`. Ein erster Lauf ohne das erreichte die Split-Kernel nicht. Dieselbe Regel gilt später für die Paritätsanfragen.
- **Neue Varianten:** 8, alle byte-identisch mit dem Referenz-Cache (`build.py --require-reference`):
  - `_topp_sb_stats_kernel`, `_topp_sb_step_kernel` (2), `_topp_sb_mask_kernel` und eine weitere Variante von `_topk_topp_kernel`;
  - `_thinking_budget_kernel` und `_update_committed_marker_cache_kernel` (das Denkbudget ist auf der Route aktiv);
  - `_fill_logprob_token_ids_kernel`.

  Das Rezept hat jetzt 289 Spezialisierungen in 84 Kerneln. Humming bleibt bei denselben 25 Kerneln.
- **Voller Bau der Route:** 8433 Varianten, 8144 davon ergänzt.
  - `tests/triton_cache.rs`: 8430 wählen sich selbst, 3 sind unerreichbar (vorher 1).
  - Die zwei neuen unerreichbaren sind Artefakte der Aufzählung, wie das bisherige: eine „durch 16 teilbar“-Variante für die Ganzzahlparameter `BATCH_SIZE` (`_topk_topp_kernel`) und `ROUND` (`_topp_sb_step_kernel`), die Triton wegen `do_not_specialize` nie spezialisiert.
- **Für Phase 5 vorgemerkt:** `_topk_topp_kernel` unterscheidet Batchgröße 1 von größeren Batches. Bei einer Sequenz je Schritt genügen die erfassten Varianten.

### Ergebnis Bausteine 2 bis 7

Der Port liegt in `rust/crates/vllm-model/src/sampler/`, ein Modul je Datei der Referenz (`params`, `states`, `logit_bias`, `penalties`, `bad_words`, `thinking_budget`, `gumbel`, `topk_topp`, `flashinfer`, `logprob`). `sampler.rs` setzt die Stufen in der Reihenfolge von `Sampler.sample` zusammen. `check_stop` steht in `rust/crates/vllm-runner/src/stop.rs`.

**Golden-Test** `crates/vllm-model/tests/sampling.rs` gegen `rust/parity/sampling_golden.py`, Lauf `p3-golden` (2026-12-20, ki-rig, GPU 0):
- Das Skript treibt im Referenz-Image den Sampler der Referenz selbst: `Sampler` mit `RequestState`, das Token übernimmt `post_update` des Runners. Eingaben sind float16-Logits über 248 320 Token, Zufall mit festem Seed. 23 Fälle mit je 5 Schritten, eine Anfrage je Schritt.
- Die Fälle folgen dem Mitschnitt c4, damit alle Spezialisierungen im Rezept liegen:
  - greedy mit 5 und 20 Logprobs;
  - Penalties (Wiederholung; Präsenz und Frequenz);
  - Temperatur;
  - Top-p allein, Top-k allein, beides, `min_p`, je ohne und mit Seed;
  - Logit-Bias, `allowed_token_ids`, `min_tokens`;
  - `bad_words` mit einem Wort aus einem und einem aus zwei Token;
  - Denkbudget 2 (erzwingt `</think>` im dritten Schritt);
  - `logprob_token_ids`.
- Die Fälle ohne Seed laufen einmal mit dem FlashInfer-Weg (wie FP8-KV) und einmal mit dem Gumbel-Weg (wie NVFP4-KV).
- Dazu kommen:
  - Prompt-Logprobs über zwei Chunks: 1100 Zeilen, `prompt_logprobs=20`, Logits = `hidden * base`;
  - die nächsten Prompt-Token eines Prefills (`get_prompt_logprobs_token_ids`).
- Verglichen werden je Schritt:
  - die Logits nach der Verarbeitung, vor Top-k/Top-p;
  - die Logits, aus denen gezogen wurde;
  - das Token;
  - die Logprobs (IDs, Werte, Rang);
  - beim FlashInfer-Weg der Stand des Generators danach.
- **Ergebnis:** alle 409 aufgezeichneten Ausgaben bitgleich. Der Test prüft auch, dass er jede aufgezeichnete Ausgabe verglichen hat.
- **Gegenprobe:** Ohne den Seed der Referenz weichen die Gumbel-Fälle ohne Seed ab (21 Abweichungen in 5 Fällen).

**Abweichungen, bewusst und dokumentiert:**
- **Anfragen ohne Seed:** Der Port zieht die Gumbel-Seeds mit SplitMix64 aus dem Engine-Seed, nicht mit numpy `randint`. Den Philox-Zustand für FlashInfer (Seed, Offset) führt er selbst. Der Golden-Test übernimmt deshalb Seed und Generatorstand der Referenz (Entscheidung 1). Der Offset wächst wie in der Referenz um 32 je Schritt mit einer Anfrage.
- **Prompt-Logprobs:** Die Rechenwege sind portiert und geprüft. Die Einbindung in den Runner braucht die Hidden States aller Prompt-Positionen und folgt in Phase 5.
- **Stopp-Strings:** folgen in Phase 5.

**Beobachtung, Referenzverhalten übernommen:** `_bad_words_kernel` sucht das Präfix eines mehrteiligen Bad Words nur in der Ausgabe (ab `prompt_len`), nicht im Prompt. Ein Prompt, der mit dem ersten Token des Worts endet, sperrt das zweite Token deshalb nicht. Der Golden-Fall erzeugt das erste Token darum im ersten Schritt.

**Stoppkriterien (Baustein 7):** Einheitentests nach `v1/core/sched/utils.py` decken ab:
- die Reihenfolge eos, `stop_token_ids`, Länge, `min_tokens`, Wiederholung;
- `ignore_eos`;
- die Musterlängen der Wiederholungserkennung.

### Ergebnis Baustein 8

**Aufbau.** Der Satz `rust/parity/sampling_set.py` hat 1 870 Anfragen in drei Teilen, in dieser Reihenfolge:
- **forced:** 20 kurze Prompts ohne Seed, je eine der neun Konfigurationen (Standard der Route, Temperatur 0,7 mit Top-p 0,9, Top-k 40, `min_p` 0,05, Penalties, Temperatur 1,3, Logit-Bias, `min_tokens` 48, Denkbudget 32). Der Port übernimmt die Token der Referenz (teacher forcing) und zieht an jeder Stelle trotzdem selbst.
- **distribution:** der Rohprompt „Fruits: apple, banana,“ je 600-mal für drei Konfigurationen, ein Token, ohne Seed:
  - Standard (Top-k 20, Top-p 0,95; FlashInfer-Weg);
  - Top-p 0,9 (FlashInfer-Weg);
  - Temperatur 0,8 mit `min_p` 0,02 (Gumbel-Weg).
- **exact:** die 50 Prompts von Phase 2 mit Seed 1000 + i, die Konfigurationen reihum.

Zur Wahl des Prompts:
- Der erste Prompt des Verteilungsteils („raw-story“, Lauf `p3-smoke`) war fast deterministisch: Der behaltene Satz hatte in allen drei Konfigurationen nur ein Token.
- Der Ersatz wurde aus acht Kandidaten mit dem Port gemessen; bis 2 048 Token ist er bitgleich zur Referenz.
- Die Top 20 decken 0,915 der Masse ab, Top-p 0,9 behält 18 Token und `min_p` 10. Damit lässt sich die erwartete Verteilung aller drei Konfigurationen aus den Top-20-Logprobs berechnen.

**Referenz.** Lauf `p3-sampling` (2026-12-20, ki-rig, beide GPUs bei 260 W) im Referenz-Image, Route und Modus wie in Phase 2 (A2):
- Server a mit zwei Durchgängen, dann Server b nach frischem Start mit einem Durchgang (`rust/parity/run_sampling.sh`).
- Die Sonde `rust/parity/sampling_probe/sitecustomize.py` schreibt je Aufruf des Samplers Position, Token, Weg (FlashInfer oder Gumbel) und den SHA-256 der verarbeiteten Logits mit.

**Port.** `rustport-parity --record` über dieselben Anfragen, TP2, ein Prozess je Rang:
- Die Parameter entstehen wie im Server: `SamplingDefaults::completion_params`, dann `generation_config.json`, Engine-Seed 0, FlashInfer-Sampler an, Denkbudget mit den Markern von Qwen4.
- Je Schritt zeichnet der Port Weg, eigenes Token und den SHA-256 der verarbeiteten Logits auf.

Ausgewertet hat `rust/parity/sampling_compare.py`.

**Ergebnis: bestanden.**

| Teil | Prüfung | Ergebnis |
|---|---|---|
| exact, bis 2 048 Token Kontext | Token, Logprobs und Endgrund bitgleich zu allen drei Referenzläufen; verarbeitete Logits an jeder Position gleich | 32/32, 32/32 |
| exact, über 2 048 Token | wie A6 (`spread.py`): Top-1 an Position 0 gleich, Port nicht weiter entfernt als Referenz gegen Referenz | 18/18; am weitesten entfernt 11/18 (P(≥ 11) = 0,240), trennt sich zuerst 3/18 (P(≥ 3) = 0,999) |
| forced | Länge und Endgrund, Top-20-Logprobs bitgleich, verarbeitete Logits und Weg an jeder Position gleich | 20/20 |
| distribution | verarbeitete Logits und Weg gleich, kein Token außerhalb des behaltenen Satzes, Homogenität Port gegen Referenz | 3/3; siehe unten |

**Determinismus der Referenz:**
- **Mit Seed:** Die 32 Anfragen bis 2 048 Token sind über beide Durchgänge und den Neustart bitgleich. Die 18 darüber weichen schon in den Logits des Prefills ab (Position 0), wie in Phase 2.
- **Ohne Seed:** Der frisch gestartete Server b gibt dieselben Token wie a im ersten Durchgang, 20/20 bei forced und 1 800/1 800 bei distribution. Der zweite Durchgang auf demselben Server liegt auf Zufallsniveau (0/20 und 408/1 800).
- Das bestätigt Abschnitt 2: Die Seeds und der Philox-Stand hängen nur von der Folge der Anfragen seit dem Start ab. Der Probelauf beim Start verschiebt sie nicht, weil `gpu_worker.py` den Seed danach neu setzt.

**Verteilung ohne Seed** (je 600 Anfragen):

| Konfiguration | Weg | behaltener Satz | Anpassung Referenz (p) | Anpassung Port (p) | Homogenität (p) | Port um k Anfragen versetzt gleich |
|---|---|---|---|---|---|---|
| Standard | FlashInfer | 14 Token | 0,765 | 0,769 | 1,000 | k = 8: 592/592 |
| Top-p 0,9 | FlashInfer | 18 Token | 0,444 | 0,436 | 1,000 | k = 8: 592/592 |
| Temperatur 0,8, `min_p` 0,02 | Gumbel | 10 Token | 0,920 | 0,908 | 0,913 | Zufallsniveau (192/592) |

**Befund: Der FlashInfer-Weg trifft die Referenz auch ohne Seed tokengenau.**
- Port und Referenz ziehen aus demselben Philox-Strom: Seed 0, Offset 32 je Schritt.
- Die Referenz rechnet nach jeder Anfrage, die auf ein Stopp-Token endet, noch einen Schritt; das kommt vom asynchronen Scheduling. Dessen Token verwirft sie, sein Aufruf des Samplers schiebt den Offset aber weiter.
- Vor dem Verteilungsteil waren das acht solche Aufrufe auf dem FlashInfer-Weg. Um genau diese acht Anfragen versetzt sind die Token des Ports gleich denen der Referenz, 592/592.
- Dazu passt der forced-Teil: Bis zum ersten solchen Schritt (nach „sheep“) zieht der Port an allen 2 211 Stellen der ersten sechs FlashInfer-Anfragen selbst dasselbe Token wie die Referenz. Danach ist der Offset versetzt.
- Der Homogenitätstest vergleicht auf dem FlashInfer-Weg deshalb zwei Ausschnitte desselben Stroms, keine unabhängigen Stichproben. Aussagekräftig sind dort der Versatz und die Anpassungstests je Seite.
- Der Gumbel-Weg ohne Seed zieht im Port andere Seeds (SplitMix64 statt numpy, Entscheidung 1). Dort ist die Verteilung unabhängig gezogen und gleich (p = 0,913).

**Abweichungen, bewusst und dokumentiert:**
- **Extraschritt nach dem Stopp:** Der Runner des Ports hält synchron an und rechnet ihn nicht. Ob der Port ihn nachbildet, entscheidet sich mit dem Scheduler in Phase 5. Für Entscheidung 1 ändert sich nichts.
- **`bad_words`:** Der Paritätsläufer lehnt Anfragen mit `bad_words` ab, weil die Umwandlung in Token den Tokenizer des Servers braucht (Phase 5). Die Stufe selbst ist im Golden-Test geprüft.

**Prüfungen auf ki-rig:** `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings` und `cargo test --workspace` sind grün: 116 Tests. Darunter sind die Greedy-Paritätstests von Phase 2, die jetzt über den Runner mit dem Sampler laufen.

### Befund Baustein 9: Der Launcher sperrt NVFP4-KV außerhalb von `fast` mit DFlash2

Geprüft am 2026-12-20 auf ki-rig mit `launcher.sh --print-config` der Referenzkopie (v0.3.5-post8). Profil `2xT10/qwen4-35b-a3b/nvfp4/dflash2-nvfp4kv-1x208K-text-image.env`, TP2:

| Modus | Spec-Decode | Ergebnis |
|---|---|---|
| `safe` | aus | abgelehnt: „NVFP4 KV requires Qwen4 NVFP4, SM75 TP2 x PP1, fast mode and DFlash2 n=7.“ |
| `safe` | DFlash2 n = 7 | abgelehnt, gleiche Meldung |
| `fast` | aus | abgelehnt, gleiche Meldung |
| `fast` | DFlash2 n = 7 (`Qwen4-35B-A3B-Dflash2`) | angenommen: CUDA-Graphen `FULL_DECODE_ONLY`, `--kv-cache-dtype fp8` plus `VLLM_QWEN4_NVFP4_KV=1`, Chunks von 2 048 Token |

- **Woher die Sperre kommt:** Sie steht nur im Launcher (`launcher.sh`, Prüfung vor dem Start). Der Python-Code im Image verlangt weder `fast` noch Spec-Decode:
  - `qsa.py` schaltet die QSA-Schichten bei `VLLM_QWEN4_NVFP4_KV=1` auf `nvfp4`.
  - `kv_cache_planning.py` verlangt für die kompakten Pools SM75, PP1, den Runner V2, das Layout BLNHC, kein erweiterbares KV und kein festes Blockbudget.
- **Wie die Referenz die Route geprüft hat:** Die README der Route nennt Tests auf 2 × T10 mit DFlash2 n = 7 und FULL-decode-Graphen, sonst nichts.
- **INT4 (Baustein 10) betrifft das nicht:** Dessen Profil startet im Modus `safe` ohne Spec-Decode (`--enforce-eager`, Graphen aus).
- **Folge für den Bauplan:** Die Paritätsreferenz nach A2 (gleiche Route, `safe`, ohne Spec-Decode) lässt sich für NVFP4-KV mit dem Launcher nicht starten. Das Abnahmekriterium von Baustein 9 ist so nicht erreichbar; das Vorgehen braucht eine Entscheidung.

**Entscheidung (2026-12-20): Sperre umgehen, nur in der Paritätskopie.**
- `rust/parity/allow_nvfp4kv_safe.sh` ergänzt die Kopie `~/rustport/ref-fork` um den Schalter `RUSTPORT_ALLOW_NVFP4_KV_SAFE=1`. Mit ihm überspringt `launcher.sh` diese eine Prüfung. Das Produktiv-Checkout bleibt unberührt.
- `rust/parity/routes.sh` wählt die Route über `RUSTPORT_ROUTE` (`fp8kv` wie bisher, `nvfp4kv` neu). `server.sh` und `kernels-aot/capture/capture.sh` lesen sie dort.
- Mit Schalter nimmt der Launcher die Route im Modus `safe` ohne Spec-Decode an: eager, `--kv-cache-dtype fp8` plus `VLLM_QWEN4_NVFP4_KV=1`, `VLLM_QWEN_AUDIT_COMPACT_KV=1`, Runner V2, FlashInfer-Sampler aus, Chunks von 2 048 Token, `max_model_len` 208 896.
- Status der Ergebnisse: „Parität gemessen in `safe` ohne Spec-Decode; diese Einstellung lässt der Launcher der Referenz nicht zu“. Der Abgleich mit der freigegebenen Einstellung (`fast`, DFlash2, Graphen) folgt in Phase 6.

**Was NVFP4-KV im Code der Referenz ändert** (Image, `models/qwen4_exp/nvidia/`, `v1/core/kv_cache_planning.py`):
- **Hauptschicht der QSA:** `qsa.py` setzt den KV-Typ der QSA-Hauptschicht auf `nvfp4`. Eine Zeile je Kopf hat 2 × (128 + 16) Byte: K und V als E2M1, je 16 Werte mit einer E4M3-Skala.
- **Schreiben:** `_store_nvfp4` (Triton) statt `reshape_and_cache_flash`.
- **Lesen:** derselbe `_qsa_sparse_paged_gqa_splitk_kernel` mit `NVFP4=True`, ohne K/V-Skalen. Softmax-Skala ist `head_dim^-0.5`, Ausgabeskala 1.
- **Nur in `fast`:** die kurze Prefill (`qsa_short_prefill`, `unpack_nvfp4_rows`) und der WMMA-Weg (`VLLM_SM75_QSA_ATTN_CUDA`). Beide laufen in `safe` nicht.
- **KV-Aufteilung:** Mit `VLLM_QWEN_AUDIT_COMPACT_KV=1` plant `_get_compact_qsa_configs` jede KV-Gruppe als eigenen Pool:
  - eigene Seitengröße und eigene Blockzahl `1 + max_num_seqs · cdiv(max_memory_usage, page_size)`;
  - die Pools liegen hintereinander in einem Puffer, der QSA-Verlauf als letzter;
  - je Gruppe gibt es einen eigenen `BlockPool` und einen eigenen Zeroer.
  - Mit NVFP4 bekommt der Verlauf keinen Restspeicher, die Blockzahlen hängen also nur von der Konfiguration ab.
  - Serverlog des Mitschnitts: Blockgröße 2 112 Token, acht Gruppen, Seitengrößen [6 488 064 × 5, 1 081 344, 11 200, 7 434 240] Byte, Blockzahlen (2, 2, 2, 2, 2, 2, 2, 100), zusammen 810 489 728 Byte.

**Plan:**
1. Mitschnitt `c5-nvfp4kv` im Modus `parity`, daraus das AOT-Rezept der Route `routes/2xT10/qwen4-35b-a3b/nvfp4/dflash2-nvfp4kv-1x208K-text-image`.
2. Tape-Lauf der Route für die Modultests.
3. Port:
   - KV-Typ der QSA-Hauptschicht in `vllm-model` (Schreiben, Lesen, Zeilenbreite);
   - kompaktes Layout, Pools und Zeroer je Gruppe in `vllm-runner`;
   - Routenparameter (`max_model_len`, Chunkgröße, KV-Typ) im Paritätsläufer.
4. Modultests gegen das Tape, dann die 50 Prompts wie in Phase 2. Prompts über 208 896 Token entfallen.

### Ergebnis Baustein 9

Status: „Parität gemessen in `safe` ohne Spec-Decode; diese Einstellung lässt
der Launcher der Referenz nicht zu“, gemessen auf 2 × 2080 Ti, auf 2 × T10
nicht validiert.

**Mitschnitt und Kernel-Rezept** (Lauf `c5-nvfp4kv`, Modus `parity`):
- 110 Anfragen, keine mit Fehler. Die Langkontext-Phase lässt Prompts über
  208 896 Token aus; der längste lief mit 208 832 + 32 Token.
- Rezept `kernels-aot/routes/2xT10/qwen4-35b-a3b/nvfp4/dflash2-nvfp4kv-1x208K-text-image`:
  114 Triton-Spezialisierungen in 61 Kerneln, alle byte-identisch mit dem
  Referenz-Cache.
  - Neu ist nur der Kernel `_store_nvfp4`.
  - 19 Spezialisierungen bekannter Kernel kommen wegen anderer Seiten-Strides
    dazu, darunter 6 des Split-K-Kernels mit `NVFP4=True`.
- Humming: dieselben 25 Kernel wie die FP8-KV-Route. Auch die MoE-Tabellen
  aus dem Tape sind dieselben.
- `kernels-aot/build.sh` baut 136 Triton-Varianten (22 davon ergänzt) und
  die 25 Humming-Cubins nach `target/aot-nvfp4kv`. Die 114 erfassten
  Varianten und die 25 Cubins sind byte-identisch mit der Referenz.

**Tape-Lauf** `p3-tape-nvfp4kv`, mit Chunks von 2 048 Token:
- short-sky-blue: 4 Schritte, mit Moduldumps.
- medium-04: 2 689 Token, 2 Chunks und 3 Decodes. Der erste Lauf hatte nur 4
  Schritte aufgezeichnet, wie in der FP8-KV-Route mit Chunks von 4 096. Der
  Replay-Test fand das („the forward selects more often than the tape
  recorded“), also lief das Tape mit 5 Schritten neu.
- raw-repeat-9k: 9 280 Token, 5 Chunks und 2 Decodes.
- very-long-64k: aufgezeichnet ab Chunk 31 von 32.

**Port:**
- `vllm-model`:
  - `KvCacheDtype` (`Fp8`, `Nvfp4`) bestimmt die Zeilenbreite der
    QSA-Hauptschicht: 512 oder 288 Byte je Token und Kopf.
  - Schreiben über `_store_nvfp4`, Lesen über den Split-K-Kernel mit
    `NVFP4=True`, Skalen `head_dim^-0.5` und 1.
  - `Pages` beschreibt einen Pool von Seiten in einem Byte-Puffer. Die
    Zustandsansichten von GDN, PLE und QSA nehmen ihren Pool statt des ganzen
    Puffers.
- `vllm-runner`:
  - `route.rs` hält die Parameter der beiden Paritätsrouten.
  - `KvPlan::Compact` legt einen Pool je Gruppe hintereinander, den
    QSA-Verlauf zuletzt. Jeder Pool hat `1 + max_num_seqs · cdiv(Bedarf,
    Seite)` Blöcke: 2 je Zustandsgruppe, 100 für den Verlauf.
  - `BlockPools` vergibt die Block-IDs je Pool, und ein Zeroer je Gruppe
    nullt nur Attention-Schichten. Den Ring nullt der Port wie die Referenz
    in `safe` nie (Befund unten).
  - Der Test `compact_layout_matches_the_nvfp4_server_log` prüft das Layout
    gegen das Serverlog: Seitengrößen, Blockzahlen und 810 489 728 Byte.
  - `rustport-parity --route nvfp4kv` wählt die Route.
- Der Referenzclient lässt Prompts über `MAX_MODEL_LEN` der Route aus
  (`reference.py --max-model-len`). Damit entfällt very-long-256k, und der
  Satz hat 49 Prompts.

**Befund beim ersten Testlauf: kein Nullen von Block 0 beim Aufwärmen.**
- Der Port nullte nach dem Anlegen des KV-Puffers Block 0 jeder Gruppe, wie
  `KVBlockZeroer.warmup`. Auf der NVFP4-Route verlangte das für den Ring eine
  Variante mit `BLOCK_SIZE` 512, die im Rezept fehlt.
- Die Referenz ruft `warmup` nur aus `warmup_kernels` auf. Das läuft mit
  `enforce_eager` nicht: Das Serverlog meldet „disabling … JIT kernel
  warmup“. In `safe` startet die Referenz also ohne dieses Nullen. Der Puffer
  ist ohnehin genullt (`torch.zeros`).
- Der Port nullt deshalb beim Start nichts mehr. Den Ring-Zeroer legt er an
  wie die Referenz, startet ihn aber nie: Ringblöcke stehen nicht in
  `new_block_ids_to_zero`. Für die FP8-KV-Route war das Nullen ein
  numerisch neutraler Aufruf derselben Variante.
- Das Aufwärmen der Modi mit Graphen kommt in Phase 6.

**Modultest** `runner_modules_match_the_nvfp4_tape`
(`vllm-runner/tests/modules.rs`):
- Der Runner erzeugt short-sky-blue auf den kompakten Pools. Je Schritt
  vergleicht der Test jede Modulausgabe mit den Dumps des Tapes.
- Ergebnis auf beiden Rängen: alle Ausgaben bitgleich, 748 Module im
  Prefill und je 718 in den drei Decodes, Logits eingeschlossen. Die Tokens
  sind die servierten.

**Runner und Replay gegen das Tape** (`tests/runner.rs`, `tests/replay.rs`):
- `runner_reproduces_the_nvfp4_tape_run`: Die vier Prompts geben die
  servierten Tokens. Bis 2 048 Token sind auch die Logprobs bitgleich,
  darüber gilt A6.
- `runner_reproduces_the_nvfp4_tape_run_with_its_block_selections`: Mit den
  aufgezeichneten Auswahlen (40, 50 und 70) sind short-sky-blue, medium-04
  und raw-repeat-9k auf beiden Rängen bitgleich, Tokens und Logprobs.
- GPU-Tests einer Testdatei laufen jetzt nacheinander (`support::gpus()`).
  Parallel reichte der Speicher nicht: Ein Rang brach mit CUDA-OOM ab, der
  andere hing im All-Reduce.
- Volle Workspace-Prüfung: fmt, clippy mit `-D warnings`, 122 Tests, alle
  grün. Die Tests der FP8-KV-Route laufen unverändert.

**Paritätssatz** (2026-12-20/21, `~/rustport/p3-nvfp4kv-runs.sh`): 49
Prompts, ohne very-long-256k.
- Referenz A (`p3-nvfp4kv-ref-a`, zwei Durchgänge auf einem Server) und B
  (`p3-nvfp4kv-ref-b`, nach Neustart):
  - A1 gegen A2 und A1 gegen B: bis 2 048 Token Kontext alle 32 Prompts
    bitgleich;
  - darüber streuen alle 17 gegen sich selbst, wie auf der FP8-KV-Route
    (A6). Gleiche Tokens: 9 398 bzw. 9 539 von 11 096.
- Port (`rustport-parity --route nvfp4kv`) über die Anfragen von A1, Prüfung
  mit `spread.py` gegen A1, A2 und B:
  - bis 2 048 Token: 32/32 bitgleich mit jedem Referenzlauf;
  - darüber: 17/17 im Streubereich. Das Top-1-Token an Position 0 gleicht
    in allen 17 jedem Referenzlauf. Der Port ist in 7 von 17 Prompts der
    entfernteste Lauf nach `dlogp0`; bei einer weiteren Stichprobe wären 8,5
    zu erwarten (P(≥ 7) = 0,83). Er trennt sich in 1 von 17 Prompts zuerst.
  - `result=PASS`.
- Ergebnisse auf ki-rig: `~/rustport/parity/p3-nvfp4kv-ref-{a,b}/`,
  `~/rustport/src/rust/target/parity/p3-nvfp4kv-port.jsonl`, Vergleich in
  `~/rustport/logs/p3-nvfp4kv-compare.txt`. Nicht eingecheckt.

**Damit ist Baustein 9 abgeschlossen.** Status: „Parität gemessen in `safe`
ohne Spec-Decode; diese Einstellung lässt der Launcher der Referenz nicht
zu“, auf 2 × 2080 Ti; auf 2 × T10 nicht validiert. Offen für Phase 6:
- der Abgleich mit der freigegebenen Einstellung (`fast`, DFlash2 n = 7,
  FULL-decode-Graphen);
- der Kurz-Prefill und der WMMA-Weg der NVFP4-QSA, die nur in `fast` laufen;
- das Nullen von Block 0 beim JIT-Aufwärmen.

### Ergebnis Baustein 10

**Referenz:**
- Der Modellordner der Referenz (`~/rustport/models/Qwen4-35B-A3B-W4A16-AutoRound-parity`) enthält Hardlinks auf Gewichte und Konfiguration des INT4-Downloads. Dazu kommen die vier `.py`-Dateien des NVFP4-Checkpoints, byte-gleich mit denen des Downloads. Aus dem Download läuft kein Code.
- **Abweichung `GPU_UTIL=0.95` statt 0,9685** (`parity/routes.sh`, `PARITY_SETS`):
  - Mit dem Profilwert brach der Mitschnitt beim ersten Prefill über etwa 3 000 Token mit CUDA-OOM ab:
    - Lauf `c6-int4-oom`, Standard-Allocator, bei len-3000;
    - Lauf `c6-int4-oom-expandable`, `expandable_segments`, bei len-4063 in `ple_gate`.
    - Beim Abbruch hielt PyTorch 20,64 GiB.
  - Eine Diagnose ohne Tape mit sich wiederholenden Token-IDs lief bei 2 047, 3 000 und 4 096 Token durch (21 656 bis 21 952 MiB). Wahrscheinlich belegt die PLE bei sich wiederholenden N-Grammen weniger Speicher.
  - Alle Profile dieses Modells für 2 × 2080 Ti nutzen 0,95 mit Chunks von 4 096. Der Profilwert ist für 2 × T10 gesetzt.
  - Der Wert ändert nur die Größe des KV-Caches. Bei 0,95 meldet die Referenz 9,28 GiB KV-Speicher, 1 686 176 Token (4,01 ×) und 819 Blöcke.
  - Die Entscheidung fiel während der autonomen Arbeit; sie steht zur Bestätigung aus.

**Mitschnitt und Kernel-Rezept** (Lauf `c6-int4`, Modus `parity`):
- 111 Anfragen, keine mit Fehler. Der längste Prompt hatte 419 936 Token.
- Rezept `kernels-aot/routes/2xT10/qwen4-35b-a3b/int4/dflash2-fp8kv-1x420K-text-image`:
  - 114 Triton-Spezialisierungen in 60 Kerneln, alle byte-identisch mit dem Referenz-Cache.
  - Gegenüber der FP8-KV-Route haben 10 Spezialisierungen andere Konstanten:
    - `moe_fused_mul_sum` mit `already_weighted=False`;
    - drei QSA-Kernel mit 200 statt 498 Verlaufsblöcken, aus dem kleineren `max_model_len`.
  - 59 Humming-Kernel. Dazu kommen die Dispatch-Tabellen aus dem Tape-Lauf (6 800 MoE-Aufrufe aus 34 Tapes):
    - MoE w13 mit 10 Zeilen, w2 mit 12 und process_input mit 4;
    - neu `dense-tables.json` für die INT4-Linearschichten: 2048 × 2048 mit 16 Zeilen (GDN `out_proj`, QSA `o_proj`), 4608 × 2048 mit 31 (QSA `qkv_proj`) und 6144 × 2048 mit 39 (GDN `in_proj_qkvz`).
  - Die dichten Tabellen haben mehr als 64 Werte. Der Tape-Hook schreibt die `configs` der Humming-Aufrufe deshalb vollständig mit (`parity/tape/sitecustomize.py`). `moe_tables.py --dense-out` schreibt sie.
- `kernels-aot/build.sh` baut 136 Triton-Varianten (22 ergänzt) und 59 Humming-Cubins nach `target/aot-int4`. Die 114 erfassten Varianten und die 59 Cubins sind byte-identisch mit der Referenz.

**Tape-Lauf** `p3-tape-int4`, mit Chunks von 4 096 Token:
- short-sky-blue: 4 Schritte, mit Moduldumps. Gegenüber NVFP4 kommen 10 Dumps von `self_attn.indexer.index_qk_proj` dazu.
- medium-04 (2 689 Token) mit 4 Schritten, raw-repeat-9k (9 280 Token) mit 5 Schritten, very-long-64k ab Schritt 15 (die ersten 14 Schritte nicht aufgezeichnet).

**Port:**
- `quant.rs`: liest `quantization_config`. Angenommen wird `compressed-tensors` nur in der Form dieses Checkpoints: genau eine Gruppe für `Linear` (int4, symmetrisch, Gruppen zu 128, `pack-quantized`, ohne Aktivierungsquantisierung); weitere Gruppen nur für `mtp.`. Dazu die `ignore`-Liste.
- `linear.rs`: `Linear` ist entweder fp16 (`ops::linear`) oder INT4 über `humming::launch_kernel` mit der dichten Tabelle der Schichtform, wie `apply_humming_linear`.
- Lader (`weights.rs`):
  - Umformung wie `convert_linear_layer_to_humming_standard`: uint4-Wörter über `WeightRepack` (4 Bit), Gruppenskalen über `permute_group_scales`.
  - Spalten- und Zeilen-Sharding der gepackten Wörter und der Skalen.
  - Die INT4-Experten haben keine zweite Skala.
  - Schicht für Schicht wird geprüft, dass `config.json` und die Tensoren dasselbe sagen. Jede INT4-Schicht muss den Code 0 (−8) enthalten. Ohne ihn würde die Referenz nach float4e0m3 umwandeln; der Port bricht dann ab.
  - Die Skala der N-Gramm-Tabelle liegt im INT4-Checkpoint als bf16. Die Referenz kopiert sie in ihren float32-Parameter, der Port ebenso.
- QSA: q/k/v in INT4 heißt `qkv_proj` ohne den Indexer. `index_qk_proj` bleibt eine eigene fp16-Schicht.
- MoE: Die INT4-Experten wenden die Router-Gewichte erst in der Summe an. Die w2-GEMM bekommt keine Zeilenskala, und `moe_fused_mul_sum` läuft mit `already_weighted=False`. Nur das NVFP4-Orakel verlangt `use_routed_output_scale`.
- `HummingDispatch` hält die MoE- und die dichten Tabellen einer Route.
- `Route::INT4` (819 Blöcke, 420 000 Token, Chunks von 4 096); `rustport-parity --route int4 --model-dir …`.

**Befund: Die INT4-Referenz ist nicht deterministisch.**
- Ein zweiter Tape-Lauf (`p3-tape-int4-b`), Modul für Modul gegen den ersten:
  - Im Prefill von short-sky-blue weicht zuerst `layers.1.mlp.experts` ab: 7 324 von 57 344 Elementen, höchstens 1,2e-4. Ab dort weichen fast alle Module ab, 813 von 888 Tensoren.
  - In den Decodes trägt der GDN-Zustand die Abweichung weiter.
  - Die Greedy-Tokens beider Läufe sind für alle vier Prompts gleich. Die Top-20-Logprobs liegen bis zu 1,33 auseinander.
- Ursache nach dem Code von Humming: Die w13-GEMM der Experten teilt K auf mehrere CTAs auf (Stream-K, `use_stream_k`). Der erste Teil einer Kachel schreibt seine Teilsumme in den fp16-Ausgang, die anderen addieren ihre dazu. Das Ergebnis einer Zeile hängt also davon ab, wo ihre Kachel geteilt wird.
- In welche Kachel eine Zeile fällt, folgt der Reihenfolge der Zeilen eines Experten aus `moe_align_block_size`. Dass diese Reihenfolge zwischen Läufen wechselt, ist die wahrscheinliche Ursache; einzeln gemessen ist das nicht.
- Port gegen Tape zeigt dasselbe Bild: zuerst `layers.1.mlp.experts`, 6 879 Elemente, höchstens 1,2e-4.

**Prüfung im Port:**
- `int4_weights_match_reference`: 976 Tensoren je Rang gegen das Gewichtsmanifest des Tapes, bitgleich. Das schließt die umgepackten INT4-Gewichte und die permutierten Skalen ein.
- `runner_modules_match_the_int4_tape` speist jedes Modul mit den Eingaben des Tapes: Jede Ausgabe wird verglichen und dann durch den Dump ersetzt.
  - Ergebnis: Alle Ausgaben sind bitgleich, außer den Experten im Prefill. Dort weichen 36 der 40 Schichten ab, höchstens 8,3e-4 relativ zum Betragsmaximum. Die Schranke im Test ist 2^-8.
  - Die Experten der Decodes sind bitgleich.
- `runner_reproduces_the_int4_tape_run`: Die vier Prompts geben die servierten Tokens. Die Logprobs werden nicht verglichen, nur berichtet: höchstens 0,27 bis 1,29 je Token, im Bereich der beiden Referenzläufe.
- Den Replay-Test gibt es für INT4 nicht: Die aufgezeichneten Blockauswahlen beseitigen die Streuung der Experten nicht.

**Paritätssatz** (2026-12-21, `p3-int4-runs.sh`, 50 Prompts, Modus `parity` mit den Parametern der Route):
- Referenz A mit zwei Durchläufen auf einem Server, B nach einem Neustart mit einem Durchlauf, dann der Port über die Anfragen von A1.
- Die Referenz reproduziert sich auch unter 2 048 Token nicht:

  | Paar | gleiche Tokens | größte Δlogprob |
  |---|---|---|
  | A1 – A2 | 2 975 / 11 417 | 6,74 |
  | A1 – B | 3 115 / 11 417 | 5,65 |
  | A2 – B | 2 749 / 11 533 | 9,10 |
  | A1 – Port | 3 086 / 11 417 | 6,45 |

  - Nur raw-single ist in allen Läufen gleich.
  - In short-arithmetic, short-translate-fr und short-no-thinking unterscheiden sich schon die Referenzläufe im ersten Ausgabetoken.
- Das Kriterium aus Phase 2, bitgleich bis 2 048 Token, ist auf dieser Route deshalb nicht erreichbar. `spread.py` mit Budget 2 048 findet 1 von 32 Prompts bitgleich, raw-single.
- Mit `--budget 0` wird jeder Prompt so geprüft wie in A6 die Prompts über 2 048 Token. Ergebnis: **PASS**.
  - Das Top-1-Token an Position 0 gleicht in 47 von 50 Prompts allen Referenzläufen. Die drei übrigen sind die obigen, in denen sich schon die Referenzläufe unterscheiden.
  - Nach Δlogprob an Position 0 liegt der Port in 25 von 50 Prompts am weitesten von den Referenzen. Für eine weitere Stichprobe der Referenz wären 25 zu erwarten.
  - In 5 von 50 Prompts trennt sich der Port als Erster von den anderen Läufen.

**Status Baustein 10:** „Parität auf 2 × 2080 Ti gemessen, auf 2 × T10 nicht validiert“. Gemessen ist: Der Port liegt innerhalb der Streuung der Referenz, bei jeder Kontextlänge. Bitgleich kann er nicht sein, weil schon die Referenz nicht deterministisch ist. Zwei Punkte brauchen noch die Bestätigung:
1. Die Abweichung `GPU_UTIL=0.95` (siehe oben).
2. Für INT4 gilt das Kriterium „innerhalb der Streuung“ auch unter 2 048 Token. A6 sieht das nur über 2 048 Token vor.

### Ergebnis Baustein 11

**Status: nicht validiert.** Es gibt keinen FP8-Checkpoint auf dem Testrechner. Geprüft ist der Kernelweg der Experten gegen Golden-Daten der Referenz auf synthetischen Gewichten.

**Was der FP8-Checkpoint quantisiert:**
- Quelle ist seine `config.json`. Sie wurde auf der öffentlichen Modellseite gelesen; heruntergeladen wurde nichts.
  - `quant_method: fp8`, `activation_scheme: dynamic`, `weight_block_size: [128, 128]`.
  - `modules_to_not_convert` hat 809 Einträge und nennt alle Linearschichten des Textmodells außer den gerouteten Experten: `lm_head`, Embedding, die Projektionen von GDN, QSA und Indexer, Router, Shared Expert, HC, PLE, Vision und MTP.
- FP8 sind also nur die gerouteten Experten. Alles andere bleibt BF16.
- Routen mit diesem Checkpoint gibt es nur für 4 × T10 (`profiles/4xT10/qwen4-35b-a3b/fp8`): TP4 mit DCP2, Chunks von 4 096. Ein Rang hat 128 der 512 Zwischenkanäle.

**Weg der Referenz auf SM75** (nach dem Code von v0.3.5-post8):
- `Fp8Config` nimmt `ignored_layers`, sonst `modules_to_not_convert`. Blockquantisierung verlangt dynamische Aktivierungen. Die Mindest-Capability ist 75.
- Backend: Triton-FP8 braucht `supports_fp8()`, also SM89. `prioritize_humming` stellt Humming vor Marlin; der Launcher setzt dafür `VLLM_SM75_PREFER_HUMMING=1`. Der Golden-Lauf hat `Fp8MoeBackend.HUMMING` mit `HummingIndexedExperts` bestätigt.
- `VLLM_HUMMING_INPUT_QUANT_CONFIG` ist leer, also bleiben die Aktivierungen FP16 (W8A16).
- Umformung (`Fp8WeightSchema._convert_humming`, `transform_humming_tensors`):
  - Die Gewichte werden als int32 gelesen, vier Codes je Wort, und mit `weight_repack_nk<8, 16, …>` umgepackt.
  - Die float32-Blockskalen werden über die 128 Zeilen ihres Blocks wiederholt und nach FP16 gewandelt. So werden sie zu Gruppenskalen über 128 Eingänge, transponiert und je 64 Kanäle permutiert wie bei INT4.
- `use_routed_output_scale` gibt es nur für float4e2m1. Die w2-GEMM wendet deshalb keine Router-Gewichte an, `moe_fused_mul_sum` läuft mit `already_weighted=False`, und Stream-K bleibt an, wie bei INT4.
- Dichte FP8-Schichten (`Fp8LinearMethod`, auf SM75 Marlin) hat dieser Checkpoint nicht.

**Port** (Commit a13cf5c331):
- `quant.rs`: `WeightQuant::Fp8Block` mit der Ausnahmeliste wie `Fp8Config`. `ExpertFormat` unterscheidet NVFP4, INT4 und FP8.
- `humming.rs`: `WeightRepack` für 4 und 8 Bit. Die Bitbreite folgt aus dem Checkpoint.
- `weights.rs`:
  - `load_fp8_experts` lädt wie `FusedMoE` bei TP: w13 als Gate-, dann Up-Zeilen des Rang-Anteils, w2 als Spalten des Rang-Anteils, die Blockskalen in ganzen Blöcken.
  - `fp8_experts` formt wie die Referenz um.
  - Eine dichte FP8-Schicht bricht das Laden ab.
- `moe.rs`: Router-Gewichte in der w2-GEMM nur für NVFP4.

**Golden-Test** (`kernels-aot/golden/`, Lauf `fp8-experts-tp4`):
- `fp8_moe.py` baut im Referenz-Image `FusedMoEFactory` mit `Fp8Config` in den Formen eines TP4-Rangs: 256 Experten, H = 2048, I = 128, Top-8, `max_num_batched_tokens` 4 096.
  - Gewichte: synthetisch, Blockskalen bis unter die kleinste normale FP16-Zahl.
  - Dann die Umformung der Referenz und `forward_modular` für 13 Fälle von 1 bis 4 096 Token, jeweils zweimal.
- Die Referenz reproduziert sich in 5 der 13 Fälle nicht (37, 512, 1 024, 2 048 und 4 096 Token). Die größte Abweichung des zweiten Laufs liegt bei 1,2e-4 bis 3,7e-4, Stream-K wie bei INT4.
- Rezept `kernels-aot/golden/fp8-experts-tp4/humming`: 25 Kernel, alle byte-identisch mit der Referenz, dazu die Dispatch-Tabellen. Die Tabellen gelten für 68 SMs, also die 2080 Ti, nicht für die T10.
- `tests/fp8_experts.rs`:
  - Die umgeformten Gewichte und Skalen sind bitgleich mit der Referenz.
  - Die Ausgänge sind in 8 von 13 Fällen bitgleich, nämlich in den 8 Fällen, in denen auch die Referenz sich reproduziert.
  - In den anderen 5 liegt die größte Abweichung genau bei der des zweiten Referenzlaufs. Relativ zum Betragsmaximum sind das höchstens 1,3e-3; die Schranke ist 2^-8 wie bei Baustein 10.

**Annahmen, nicht geprüft:**
- ~~Die Tensornamen im Checkpoint lauten `…mlp.experts.<e>.{gate,up,down}_proj.weight` und `.weight_scale_inv`.~~ Am 2026-12-21 bestätigt, siehe Nachtrag unten.
- Datentypen und Formen: `weight` als F8_E4M3, `weight_scale_inv` als F32 `[N/128, K/128]`. Der Index nennt nur Namen und Dateien; Datentyp und Form stehen erst in den Köpfen der Gewichtsdateien.
- Der Lader im Ganzen ist mangels Checkpoint nicht gelaufen. Geprüft sind Umformung und Kernelweg ab den geladenen Parametern.

**Nachtrag 2026-12-21: Tensornamen aus dem Index** (nach Abschluss der Phase 3, Freigabe mit dem Phase-4-Plan):
- Quelle: `model.safetensors.index.json` von `Qwen/Qwen4-35B-A3B-FP8`, Revision `96ea0a8503ca`, 7 340 981 Byte, SHA-256 `2b2c439ee212…`. Sonst wurde nichts vom Checkpoint geladen. Die Datei liegt auf ki-rig unter `~/rustport/models/Qwen4-35B-A3B-FP8-index/`, nicht im Repository.
- Laut Index hat der Checkpoint 64 361 Tensoren in 33 Dateien, zusammen 60,2 GB.
- **Geroutete Experten:** `model.language_model.layers.<0–39>.mlp.experts.<0–255>.{gate,up,down}_proj.{weight,weight_scale_inv}`, je 10 240 Namen. Das sind genau die Namen, die `load_fp8_experts` liest.
- **Alles außer Experten und MTP:** Die 1 356 Namen sind genau die des NVFP4-Checkpoints der Phase 2, einschließlich der 128 Teile der N-Gramm-Einbettung und ihrer `weight_scale`. Gegen den INT4-Checkpoint unterscheiden sich nur dessen quantisierte dichte Schichten (`weight_packed`, `weight_scale`, `weight_shape`).
- **FP8-Skalen** (`weight_scale_inv`) tragen nur die gerouteten Experten und die MTP-Experten. Eine dichte FP8-Schicht gibt es nicht, die Sperre in `int4_layer` greift also nicht. Das stimmt mit der `config.json` überein.
- **MTP:** Hier liegen die Experten einzeln vor (`mtp.layers.0.mlp.experts.<e>.…`), im NVFP4-Checkpoint dagegen zusammengefasst (`experts.gate_up_proj`, `experts.down_proj`). Der Port lädt MTP noch nicht; das betrifft Phase 6.
- TP4 selbst gehört zu Phase 4. Der Golden-Test rechnet einen Rang ohne Kommunikation.

### Reihenfolge

1. ~~Baustein 1 (braucht GPU-Zeit).~~ Erledigt am 2026-12-20.
2. ~~Bausteine 2 bis 7, je mit Golden-Test.~~ Erledigt am 2026-12-20.
3. ~~Baustein 8.~~ Erledigt am 2026-12-20.
4. ~~Baustein 9.~~ Erledigt am 2026-12-21.
5. ~~Baustein 10.~~ Erledigt am 2026-12-21. Die zwei Bestätigungen oben stehen noch aus.
6. ~~Baustein 11.~~ Erledigt am 2026-12-21, Status „nicht validiert“.

Der INT4-Checkpoint (Revision `4ffea364`, 37 Dateien, 42,3 GB) liegt seit dem 2026-12-20 vollständig in `~/rustport/models/` auf ki-rig, nicht im Produktivverzeichnis.

## 8. Abschluss der Phase 3

Der Nutzer hat Phase 3 am 2026-12-21 abgeschlossen. Grundlage ist der Stand von Commit 918259d3b9; danach kamen nur Dokumente. Drei Punkte hat der Nutzer beim Abschluss nicht entschieden. Sie bleiben offen (siehe unten).

### Kriterien aus dem Phasenplan

| Kriterium | Ergebnis | Beleg |
|---|---|---|
| Sampling-Parameter wie in der Referenz, mit dem Kernelweg für Gumbel, Top-k und Top-p | erfüllt: Alle 409 Ausgaben des Golden-Tests sind bitgleich. Im Paritätssatz sind die Läufe mit Seed bis 2 048 Token bitgleich (32/32), darüber liegen sie in der Streuung (18/18). forced 20/20, Verteilung 3/3 | `vllm-model/tests/sampling.rs`, Bausteine 2 bis 8 |
| Stoppkriterien wie in der Referenz | erfüllt für die Kriterien der Engine (`check_stop`). Stopp-Strings kommen laut Entscheidung 2 in Phase 5 | `vllm-runner/src/stop.rs`, Baustein 7 |
| FP8-KV (diese Route) | erfüllt: Phase 2 und der Paritätssatz von Baustein 8 laufen auf dieser Route | Baustein 8 |
| NVFP4-KV (2 × T10) | Parität gemessen in `safe` ohne Spec-Decode, auf 2 × 2080 Ti: bis 2 048 Token 32/32 bitgleich, darüber 17/17 in der Streuung. Die Einstellung lässt der Launcher der Referenz nicht zu (Sperre nur in der Paritätskopie umgangen). Auf 2 × T10 nicht validiert | Baustein 9 |
| INT4 W4A16 (2 × T10) | Parität auf 2 × 2080 Ti: Der Port liegt bei jeder Kontextlänge in der Streuung der Referenz (`spread.py --budget 0`: PASS). Bitgleich geht nicht, weil die Referenz selbst nicht deterministisch ist. Gemessen mit `GPU_UTIL=0.95`; dieser Wert und das Kriterium sind seit dem 2026-12-23 bestätigt (Punkte 1 und 2 unten). Auf 2 × T10 nicht validiert | Baustein 10 |
| FP8-Gewichte (4 × T10) | nicht validiert. Umformung und Kernelweg der Experten sind gegen Golden-Daten der Referenz geprüft: Umformung bitgleich, Ausgänge so weit wie Referenz gegen Referenz | Baustein 11 |
| Routen ohne Zielhardware behalten „nicht validiert“ | erfüllt: NVFP4-KV, INT4 und FP8 tragen den Status | Bausteine 9 bis 11 |
| `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test` | grün über den ganzen Workspace: 135 Tests, auf ki-rig im Referenz-Container (2026-12-21) | `~/rustport/logs/p3-fp8-ws.log` |
| Kein `todo!`, `unimplemented!` oder Stub | erfüllt: keine Treffer in `rust/` | Suche am 2026-12-21 |
| Nachweis mit denselben Skripten wie die Referenz | Die Anfragen kommen aus den Referenzläufen. Port und Referenz werden mit demselben `compare.py` und `spread.py` ausgewertet. Den HTTP-Server bringt Phase 5 | Bausteine 8 bis 10 |

### Beim Abschluss offen

Diese Punkte waren beim Abschluss offen. Nachtrag vom 2026-12-23: Der Nutzer hat die Punkte 1 und 2 mit dem Plan für Phase 6 bestätigt ([PLAN-PHASE6](PLAN-PHASE6.md) §9, Frage 6). Der Vorbehalt für INT4 entfällt damit.

1. **`GPU_UTIL=0.95` statt 0,9685 für die INT4-Paritätsroute** (Baustein 10). Mit dem Profilwert brach der Mitschnitt mit OOM ab. Der Wert ändert nur die Größe des KV-Caches.
2. **Kriterium für INT4.** „Innerhalb der Streuung der Referenz“ soll hier auch unter 2 048 Token gelten; A6 sieht das nur darüber vor. Grund: Die INT4-Referenz reproduziert sich bei keiner Länge, A1 und A2 teilen nur 2 975 von 11 417 Tokens.
3. ~~**Tensornamen des FP8-Checkpoints.**~~ Erledigt am 2026-12-21: Der Nutzer hat den Index mit dem Phase-4-Plan freigegeben. Die Namen stimmen (Nachtrag zu Baustein 11). Datentypen und Formen bleiben angenommen.

### Übertrag in spätere Phasen

- **Phase 4:** FP8-Gewichte mit TP4. Der Lader im Ganzen ist mangels Checkpoint ungeprüft (Baustein 11).
- **Phase 5:**
  - Stopp-Strings mit Tokenizer und Detokenizer;
  - Prompt-Logprobs im Runner;
  - `bad_words` aus Text;
  - der Extraschritt der Referenz nach einem Stopp-Token (asynchrones Scheduling).
- **Phase 6:**
  - NVFP4-KV mit `fast`, DFlash2 und Graphen, dazu der NVFP4-Kurz-Prefill und der WMMA-Weg nur für `fast`;
  - das Nullen beim Aufwärmen;
  - Humming-Tabellen der übrigen Modi.
- **Hardware:** Die Validierung auf 2 × T10 und 4 × T10 braucht die Zielrechner.
- Der Branch `rust-port/phase3-sampling` ist nicht gepusht.
