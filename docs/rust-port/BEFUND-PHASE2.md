# Befund Phase 2 – Greedy mit TP2, eager

Rust-Port von vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
basierend auf Upstream-vLLM. Lizenz: Apache-2.0.

Stand: 2026-12-20. **Phase 2 ist abgeschlossen** (Abschnitt 8). Die Parität über 50 Prompts ist erreicht (Abschnitt 6). TP2 läuft mit einem Prozess je Rang wie in der Referenz; damit ist der Deadlock der Rang-Threads behoben (Abschnitt 7). Der Wiedergabetest je Modul über dem Indexer-Budget wird nach Entscheidung des Nutzers nicht nachgeholt.

Referenz:
- v0.3.5-post8, Image `vllm-2080ti:0.3.5-post8-vllm0.34.0` (`sha256:094fb2f9366d…`)
- Host ki-rig, 2 × RTX 2080 Ti bei 260 W, Treiber 580.196.07

**Paritätsreferenz** (PHASENPLAN, Abweichung A2):
- Route `2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-1x1M-text-image`
- Modus `safe`, ohne Spec-Decode und ohne Prefix-Caching (Abschnitt 2)
- Diese Referenz ist keine validierte Route.
- Start über `rust/parity/server.sh`, Argumente laut Serverlog:
  - `--dtype half --tensor-parallel-size 2 --enforce-eager`
  - `--kv-cache-dtype fp8 --quantization modelopt_mixed`
  - `--max-num-seqs 1 --max-num-batched-tokens 4096 --enable-chunked-prefill`
  - `--no-enable-prefix-caching`, `engram_config` mit `disk_offload`
  - `gdn_prefill_backend: flashqla_legacy`
  - `sparse_indexer_topk_backend: auto`

## 1. Determinismus der Referenz: die Referenz weicht von sich selbst ab

PHASENPLAN, Phase 2: „Vorher: Referenz gegen Referenz prüfen (Determinismus). Weicht die Referenz von sich selbst ab, halte ich an und dokumentiere das.“ Dieser Fall ist eingetreten.

### Messung

- Lauf `p2-ref-a`: ein Serverprozess, zwei Durchgänge über alle 50 Prompts aus `rust/parity/prompts.py`, nacheinander.
- Jeder Prompt läuft als Token-IDs über `/v1/completions` mit `temperature 0` und den Top-20-Logprobs jeder Ausgabeposition.
- Verglichen wird mit `rust/parity/compare.py` bei Toleranz 0.

Ergebnis: 9 926 von 11 227 Token gleich, max. |Δlogprob| 3,28.

Die Trennlinie ist die Kontextlänge:

| Kontext (Prompt + Ausgabe) | Prompts | Ergebnis |
|---|---|---|
| 68 … 1 838 Token | 32 (22 kurze/raw, 10 medium) | **bitgleich**: alle Token-IDs und alle Top-20-Logprobs |
| 2 525 … 256 100 Token (Prompt ≥ 2 269) | 18 | **abweichend** in allen 18 Fällen |

Bei den 18 abweichenden Prompts:

- Die Logprobs unterscheiden sich schon an **Ausgabeposition 0**, also im Prefill. Das Top-1-Token ist dort in allen 18 Fällen noch gleich.
- An Position 0 beträgt |Δlogprob| für das Top-1-Token 0 bis 0,018. Über die gemeinsamen Top-20-Token sind es bis 1,48 (long-32k). Bis zu 6 Token wechseln die Top-20-Menge.
- Die Greedy-Folge trennt sich in 14 der 18 Prompts, nach 2 bis 202 Token. Beispiele:
  - very-long-128k nach 2 Token
  - long-20k nach 20
  - medium-09 nach 202
- In 4 Prompts bleiben die Token gleich, die Logprobs nicht: long-8k, long-12k, raw-repeat-4k, raw-repeat-9k.

| Prompt | Prompt-Token | erste abweichende Ausgabeposition | max. \|Δlogprob\| Position 0 (Top-20) |
|---|---|---|---|
| medium-05 | 2 269 | 135 | 1,07 |
| medium-09 | 2 366 | 202 | 0,46 |
| medium-04 | 2 689 | 31 | 0,34 |
| long-4k | 4 035 | 52 | 0,77 |
| raw-repeat-4k | 4 160 | – | 0,48 |
| long-6k | 6 024 | 46 | 0,63 |
| long-8k | 8 026 | – | 1,36 |
| raw-repeat-9k | 9 280 | – | 0,27 |
| long-12k | 12 021 | – | 0,49 |
| long-16k | 16 032 | 31 | 0,79 |
| long-20k | 20 020 | 20 | 0,82 |
| long-24k | 24 027 | 47 | 0,69 |
| long-32k | 32 027 | 43 | 1,48 |
| long-40k | 40 032 | 31 | 0,23 |
| long-48k | 48 035 | 23 | 0,52 |
| very-long-64k | 64 029 | 16 | 0,91 |
| very-long-128k | 128 034 | 2 | 0,96 |
| very-long-256k | 256 036 | 4 | 0,69 |

### Ursache

Die Grenze liegt zwischen 1 838 und 2 269 Token Kontext. Dazwischen liegt das Budget des QSA-Indexers: `indexer_budget` = 2 048 Token, `compress_ratio` 4, also 512 komprimierte Blöcke.

**Bis 2 048 Token Kontext** sind alle Blöcke sichtbar. Die Auswahl hat dann nichts zu entscheiden.

**Darüber** wählt `torch.ops._C.persistent_topk` 512 Blöcke aus.
- Aufrufstelle: `vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py`, Funktion `_topk`.
- `cooperative_topk` setzt SM90 voraus, deshalb läuft auf SM75 immer `persistent_topk`.
- Die Qwen4-QSA-Implementierung liest `sparse_indexer_topk_backend` nicht. Es gibt also keinen Schalter, der einen anderen Pfad wählt.

Der Logit-Kernel davor (`_qsa_mqa_paged_prefill_kernel`, Triton) enthält keine Atomics. Er bildet die Scores als Summe von `max(q·k, 0)` über die Köpfe. Wo alle Köpfe negativ sind, entsteht der Score exakt 0. Dadurch gibt es viele Gleichstände.

Einzeltest des Ops: `rust/parity/topk_determinism.py`, GPU 0, Referenz-Image, je 50 Aufrufe auf derselben Eingabe, k = 512.

| Zeilen × Breite | Scores | Reihenfolge gleich | Auswahl (Menge) gleich |
|---|---|---|---|
| 64 × 1 024 | verschieden | nein | ja |
| 64 × 1 024 | ReLU (≈50 % Nullen) | nein | **nein** |
| 64 × 1 024 | ReLU (≈70 % Nullen) | nein | **nein** |
| 1 024 × 1 024 | verschieden | nein | ja |
| 1 024 × 1 024 | ReLU (≈50 % / 70 % Nullen) | nein | **nein** |
| 64 × 4 096 | verschieden | nein | ja |
| 64 × 4 096 | ReLU (≈50 % / 70 % Nullen) | nein | **nein** |
| 16 × 65 536 | verschieden | nein | ja |
| 16 × 65 536 | ReLU ≈50 % / ≈70 % Nullen | nein | ja / **nein** |

`persistent_topk` ist auf SM75 also auf zwei Arten nicht deterministisch:

1. **Reihenfolge.** Die Reihenfolge der gewählten Blöcke wechselt von Aufruf zu Aufruf, auch bei eindeutigen Scores. Die Aufmerksamkeit über die gewählten Token akkumuliert dann in anderer Reihenfolge.
2. **Auswahl.** Bei Gleichständen am Schwellwert wechselt die gewählte Menge selbst. Gleichstände entstehen durch die ReLU-Nullen.

Nicht isoliert ist, welcher der beiden Effekte im Modell die gemessenen Abweichungen auslöst. Mindestens die Auswahl ist ein echter Unterschied der Rechnung und nicht nur Rundung.

### Folge für das Abnahmekriterium

Das Kriterium „Token-IDs exakt unter Greedy, Logits innerhalb der FP16-Toleranz über 50 Prompts“ ist gegen diese Referenz nicht erreichbar. Die Referenz erfüllt es gegen sich selbst nur für die 32 Prompts bis 2 048 Token Kontext.

Ein Rust-Forward mit denselben Kerneln ruft dasselbe `persistent_topk` aus dem vorgebauten `_C` auf und erbt dieselbe Streuung. Bitgleich wäre er oberhalb von 2 048 Token nur mit einer deterministischen Auswahl. Das wäre ein Eingriff in einen Kernel der Referenz und braucht eine Freigabe (Phase-0-Entscheidung: Neuschreiben nur mit Freigabe je Kernel). Entschieden ist Option A (unten).

### Optionen zur Entscheidung

**A – Kriterium nach Kontext teilen (am 2026-12-19 gewählt)**
- Bis 2 048 Token Kontext (32 Prompts) bleibt das Kriterium unverändert: Token-IDs exakt, Logits innerhalb der FP16-Toleranz. Die Referenz ist dort gegen sich selbst bitgleich.
- Darüber (18 Prompts) prüft ein Wiedergabetest je Modul. Der Rust-Forward bekommt die Blockauswahl, die die Referenz im Tape aufgezeichnet hat, und muss damit die Modulausgaben der Referenz treffen. So wird die Rechnung oberhalb des Budgets deterministisch verglichen, ohne die Referenz zu ändern.
- Zusätzlich gibt es einen Ende-zu-Ende-Vergleich gegen die gemessene Streuung der Referenz. Rust gegen Referenz darf nicht weiter abweichen als Referenz gegen Referenz: erste abweichende Position und |Δlogprob| an Position 0.

**B – Deterministische Auswahl für Referenz und Port (Paritäts-Patch)**
- `persistent_topk` bekommt einen festen Gleichstandsbruch und eine sortierte Ausgabe, in einer Paritätsvariante der Referenz und im Port.
- Danach gilt das Kriterium über alle 50 Prompts.
- Nachteil: Die Referenz rechnet dann anders als die ausgelieferte Route. Das ist eine Reparatur, die nur mit Freigabe für diesen Kernel erfolgt.

**C – Kriterium auf ≤ 2 048 Token Kontext beschränken**
- Einfach, lässt aber den gesamten Sparse-Pfad von QSA ohne Paritätsnachweis.

### Diagnoselauf mit fester Blockauswahl

Option A setzt voraus, dass die Referenz bei fester Blockauswahl sonst deterministisch ist. Das prüft der Diagnoselauf `p2-diag-fixed-topk`. Er ist keine Paritätsreferenz.

**Aufbau**
- Gleicher Server, gleiche Argumente und gleiche Prompts wie Lauf A, zwei Durchgänge nacheinander.
- Einziger Unterschied: `rust/parity/fixed_topk/sitecustomize.py` ersetzt `qsa_indexer._topk` durch eine Auswahl, die durch ihre Konstruktion feststeht.
  - Gewählt werden die 512 höchsten Scores unter den sichtbaren Blöcken.
  - Jeder Schlüssel ist eindeutig: Bei gleichem Score gewinnt der kleinere Blockindex.
  - Die Ausgabe ist aufsteigend sortiert.
- `rust/parity/fixed_topk/check.py` hat die Auswahl vorher auf GPU 0 gegen `persistent_topk` geprüft; alle 30 Prüfungen bestanden.
  - Bis 512 sichtbare Blöcke: dieselben Einträge wie `persistent_topk`, aufsteigend, Rest `-1`.
  - Darüber bei eindeutigen Scores: dieselbe Menge.
  - Bei Gleichständen: 50-mal dieselbe Ausgabe, und sie ist eine gültige Top-k-Auswahl.
- Der Hook lief in beiden TP-Prozessen: je 237 568 Aufrufe und 9 125 308 Zeilen. 7 981 400 davon hatten mehr als 512 sichtbare Blöcke.

**Ergebnis**

| Vergleich | Prompts | Ergebnis |
|---|---|---|
| Durchgang 1 gegen Durchgang 2 | 50 | **bitgleich**: 11 227 von 11 227 Token, max. \|Δlogprob\| 0, auch very-long-256k |
| Durchgang 1 gegen Lauf A, Kontext ≤ 2 048 | 32 | **bitgleich** |
| Durchgang 1 gegen Lauf A, Kontext > 2 048 | 18 | abweichend, wie erwartet, weil Lauf A die streuende Auswahl hatte; in 5 davon gleiche Token |

Die Laufzeit ist praktisch gleich: 1 154 bzw. 1 156 s je Durchgang gegen 1 174 s in Lauf A. Nur very-long-256k braucht 129,5 statt 120,5 s.

**Folgerungen**
- Die Blockauswahl von `persistent_topk` ist die **einzige** Quelle der Streuung innerhalb eines Serverlaufs. Mit fester Auswahl rechnet die Referenz auch oberhalb des Budgets bitgleich.
- Damit trägt der Wiedergabetest nach Option A. Bekommt der Rust-Forward die aufgezeichnete Auswahl der Referenz, ist der Rest des Sparse-Pfads gegen die Referenz exakt vergleichbar.
- Die Aufzeichnung dafür schneidet das Tape mit: Ereignis `topk` und mit `dump` `block_indices` und `visible_blocks` je Aufruf. Der Tape-Lauf `p2-tape` hat sie für medium-04, raw-repeat-9k und ab Schritt 15 für very-long-64k aufgezeichnet. Der Wiedergabetest damit ist bestanden (Abschnitt 3, `vllm-runner`).

### Entscheidung

Option A, gewählt am 2026-12-19, im PHASENPLAN als Abweichung A6 eingetragen.
- Bis 2 048 Token Kontext gilt das Kriterium unverändert.
- Darüber gelten der Wiedergabetest je Modul mit der aufgezeichneten Blockauswahl und der Ende-zu-Ende-Vergleich gegen die Streuung der Referenz.
- Die Referenz bleibt unverändert. `persistent_topk` wird weder in der Referenz noch im Port ersetzt.

### Determinismus über einen Neustart (Lauf B)

Lauf `p2-ref-b` startete am 2026-12-20 einen frischen Server mit denselben Argumenten. Ohne Hook lief ein Durchgang über die 50 Prompts, Gesamtlaufzeit 1 143 s.

| Vergleich | Prompts | Ergebnis |
|---|---|---|
| Lauf B gegen Lauf A (beide Durchgänge), Kontext ≤ 2 048 | 32 | **bitgleich** |
| Lauf B gegen Lauf A, Kontext > 2 048 | 18 | abweichend wie innerhalb von Lauf A |

Die Referenz ist bis 2 048 Token Kontext also auch über einen Neustart bitgleich. Das Kriterium für diesen Bereich gilt damit unverändert.

### Streubreite der Referenz oberhalb von 2 048 Token

Grundlage des Ende-zu-Ende-Vergleichs nach Option A sind drei Stichproben: Lauf A, Durchgang 1 und 2, sowie Lauf B. Je Prompt ist angegeben:
- die erste Ausgabeposition, an der sich die Token-Folgen trennen, für die Paare A1/A2, A1/B und A2/B (`–` heißt gleich über die ganze Ausgabe);
- die größte Abweichung an Ausgabeposition 0, über die gemeinsamen Top-20-Token und für das Top-1-Token.

| Prompt | Prompt-Token | erste Trennung A1A2 / A1B / A2B | max. \|Δlogprob\| Pos. 0, Top-20 | max. \|Δlogprob\| Pos. 0, Top-1 |
|---|---|---|---|---|
| medium-04 | 2 689 | 31 / 19 / 19 | 0,453 | 0,0004 |
| medium-05 | 2 269 | 135 / 135 / 185 | 1,624 | 0,0012 |
| medium-09 | 2 366 | 202 / 70 / 70 | 0,631 | 0,0094 |
| long-4k | 4 035 | 52 / 32 / 32 | 0,773 | 0,0000 |
| long-6k | 6 024 | 46 / 46 / 64 | 2,007 | 0,0006 |
| long-8k | 8 026 | – / – / – | 1,366 | 0,0183 |
| long-12k | 12 021 | – / 76 / 76 | 1,039 | 0,0002 |
| long-16k | 16 032 | 31 / 31 / 63 | 1,390 | 0,0002 |
| long-20k | 20 020 | 20 / 5 / 5 | 0,824 | 0,0091 |
| long-24k | 24 027 | 47 / 48 / 47 | 1,171 | 0,0012 |
| long-32k | 32 027 | 43 / 42 / 42 | 1,484 | 0,0011 |
| long-40k | 40 032 | 31 / 31 / 46 | 0,498 | 0,0023 |
| long-48k | 48 035 | 23 / 20 / 20 | 0,633 | 0,0006 |
| very-long-64k | 64 029 | 16 / 16 / – | 0,906 | 0,0009 |
| very-long-128k | 128 034 | 2 / 2 / – | 0,964 | 0,0035 |
| very-long-256k | 256 036 | 4 / – / 4 | 1,437 | 0,0004 |
| raw-repeat-4k | 4 160 | – / – / – | 0,484 | 0,0004 |
| raw-repeat-9k | 9 280 | – / – / – | 0,406 | 0,0001 |

Drei Stichproben ergeben nur eine grobe Grenze. Das Top-1-Token an Position 0 ist in allen 54 Paaren gleich, mit |Δlogprob| ≤ 0,019. Die erste Trennung der Folgen schwankt je Prompt stark: bei long-20k zwischen 5 und 20, bei very-long-128k nach 2 Token oder gar nicht.

Der Ende-zu-Ende-Vergleich bleibt deshalb eine Zusatzprüfung. Der Nachweis für diesen Bereich ist der Wiedergabetest.

### Offen

- Welcher der beiden Effekte (Reihenfolge oder Auswahl) die Abweichungen ohne Hook verursacht. Der Diagnoselauf legt beide zugleich fest. Für Option A ist die Unterscheidung nicht nötig.

## 2. Weitere Abweichung der Paritätsreferenz: Prefix-Caching aus

Die Paritätsreferenz läuft mit `DISABLE_PREFIX_CACHING=1`. Mit Prefix-Caching schneidet der Mamba-Align-Modus die Chunks des Prefills an anderen Stellen. Die GDN-Zustände entstehen dann in anderen Schritten, je nachdem, was im Cache liegt. Damit kann das Ergebnis eines Prompts davon abhängen, welche Prompts vorher liefen. Das folgt aus dem Code und ist nicht gemessen.

Diese Abweichung kommt zu A2 hinzu und gilt für die Phasen 2 bis 5. Prefix-Caching gehört zu Phase 5 (Scheduler) und soll dort gegen die Referenz mit Prefix-Caching geprüft werden.

## 3. Bisherige Bausteine (Branch `rust-port/phase2-greedy`)

- **`vllm-loader`**: liest Safetensors-Dateien und den Checkpoint-Index der Route (124 267 Tensoren), auch zeilenweise Ausschnitte. Prüft Header, Offsets, Lücken und Überlappungen.
  - Test gegen `safetensors`/torch im Image über SHA-256 von rund 40 Stichproben des Route-Checkpoints.
- **`vllm-sys`**: Operator-Argumente für Tensorlisten, `Tensor?[]`, `Device`, `ScalarType`, Zahl- und Bool-Listen. Undefinierte Tensoren kommen als `None` zurück.
- **`TritonCache`**: wählt die AOT-Variante eines Triton-Kernels aus den Startargumenten, nach den Regeln von Tritons Binder 3.8 (Spezialisierung, Annotationen, `do_not_specialize`).
  - Fehlt eine Variante, ist das ein harter Fehler.
  - Über den vollen Routen-Build werden 8 344 von 8 345 Varianten von ihren eigenen Argumenten gewählt. Die eine übrige Variante kann Triton nicht erreichen: `enumerate.py` kombiniert für einen Parameter mit `do_not_specialize_on_alignment` die Teilbarkeit.
- **Paritätswerkzeuge** (`rust/parity`):
  - 50 Prompts, Referenz-Client, Vergleich
  - Op-Tape des Referenz-Forwards: aten- und Custom-Ops, Triton-Starts, Aufrufe der Fork-Erweiterungen, Blockauswahl des QSA-Indexers, Modulausgaben, Gewichts-Hashes
  - Diagnose-Hook mit fester Blockauswahl (`fixed_topk/`), über `RUSTPORT_SITE_HOOK` von `run_reference.sh` geladen
  - `tape_summary.py` zur Auswertung
  - Der Mitschnitt verändert die Rechnung nicht (Abschnitt 4).
- **Erfassungsmodus `parity`** (`kernels-aot/capture/capture.sh`): erfasst Triton- und Humming-Kernel der Paritätsreferenz, deren Decode-Pfad ohne Spec-Decode kein DFlash2-Modus erreicht.
- **`vllm-model`** (Qwen4-Exp-Textmodell der Route):
  - `TextConfig` mit den Defaults von transformers `Qwen4ExpTextConfig` und den Prüfungen von `validate_architecture`.
  - Gewichte eines TP-Rangs (`WeightLoader`, `ModelWeights`) wie der Loader der Referenz: dieselben Shards und Fusionen, bf16 → fp16 über `param.copy_` vom Host, NVFP4-Experten mit dem Humming-Kernel `weight_repack_nk` aus der kernels-aot-Ausgabe und der Permutation der Gruppenskalen, Rotary-Cache auf der GPU mit denselben libtorch-Ops.
  - Test `weights_match_reference`: beide Ränge laden in rund 24 s je 12,4 GiB. Alle 966 Tensoren je Rang stimmen in Form, Strides, Dtype und SHA-256 mit dem Gewichts-Manifest von `p2-tape` überein. Nicht verglichen: Aliasse, `visual.*` und die stillgelegten Input-Scales der Experten, die der Forward nicht liest.
  - Ein Beobachter der Runtime gibt Modulausgaben unter den Modulnamen der Referenz heraus. Bitgleich mit den Dumps von short-sky-blue (Prefill): die Einbettung auf beiden Rängen samt All-Reduce, der HC-Mix von Schicht 0 (`input_mix_weight_down_block_inject`, `input_mix_weight_up`) und die GDN-Projektionen `in_proj_qkvz` und `in_proj_ba`.
  - GDN-Linear-Attention (`gdn.rs`) mit Prefill (Conv, Post-Conv, legacy FlashQLA, Zustand holen und zurückschreiben) und Decode (Conv-Update, Packed-Recurrent-Decode). Der Zustand liegt in den KV-Seiten (`GdnState::in_pages`); der Test nimmt das Layout des Tape-Laufs: 668 Blöcke zu 12 165 120 Byte, Conv-Zustand von Schicht 0 am Seitenanfang, SSM-Zustand direkt dahinter, Request in Block 1. Wie dieses Layout für alle Schichten entsteht, klärt Baustein 9.
  - Textmodell (`TextModel` in `model.rs`): `Qwen4ExpModel.forward` eines Rangs aus `ModelWeights`. Es umfasst die Einbettung mit All-Reduce, das N-Gramm-Embedding der PLE-Schichten, alle 40 Decoder-Schichten mit dem verzögerten HC-Combine, den End-Mixer und `lm_head`. Ein Schritt bekommt die Eingaben des Model Runners (`ModelStep`) und die KV-Sichten jeder Schicht (`LayerCache`).
  - Test `text_model_matches_reference_on_both_ranks` (`tests/model.rs`, ersetzt `tests/layers.rs`): das ganze Modell von den Token-Ids bis zum Greedy-Token über alle vier Schritte des Tapes. Das sind der Prefill (28 Token) und drei Decode-Schritte, jeder auf den Zuständen und Caches der Schritte davor.
    - Die KV-Seiten haben das Layout des Tape-Laufs. Die Offsets der späteren Schichten stimmen mit den Tape-Argumenten überein (GDN 36 bis 38, QSA 35 und 39).
    - Auf beiden Rängen sind alle gedumpten Module bitgleich: 748 im Prefill, je 718 pro Decode-Schritt. Darin enthalten sind die Einbettung, alle Schichten, der End-Mixer und die Logits.
    - Die Greedy-Tokens `[760, 1156, 16561, 264]` sind die servierten.
    - Laufzeit rund 29 s, davon das meiste das Laden der Gewichte. Die Gewichte (12,4 GiB) und die 668 KV-Seiten (7,6 GiB) passen auf jede GPU.
    - Das Layout leitet der Test noch aus dem Tape ab. Die Ableitung aus der Konfiguration gehört zu Baustein 9.
  - PLE-Schicht (`ple.rs`, Schicht 1): `kv_proj`, `_ple_gate_kernel`, `_ple_conv_kernel`, im Prefill `_ple_conv_writeback_kernel`. Der Conv-Zustand liegt in der PLE-Seite. Die Schicht 1 trägt die PLE mit der Id 2, denn `ple_layer_ids` zählt ab 1.
  - N-Gramm-Embedding (`ngram.rs`, Engram-Disk-Offload wie in der Referenz): `_ple_ngram_ids_kernel` hasht auf der GPU. Die verschiedenen Zeilen-Ids gehen auf den Host und werden per `pread` aus den 128 FP8-Shards des Checkpoints gelesen. Der N-Gramm-Kontext sind die zwei Token der Anfrage vor dem Schritt, EOS für negative Positionen.
  - Korrektur in `vllm-sys`: Ein Triton-Bool, das kein constexpr ist (`i1`/`u1`), ist ein Kernel-Parameter von einem Byte. `driver.c` legt es als int32 ab, `cuLaunchKernel` kopiert aber nur ein Byte. Der Port übergibt jetzt ein Byte; vorher lehnte der Launcher `_ple_conv_kernel` ab.
  - QSA-Aufmerksamkeit (`qsa.rs`, Schichten 3, 7, …, 39) auf dem Pfad der Referenz mit fp16 und FP8-KV auf SM75. Die Schritte:
    - `qkv_proj` mit fusionierter Indexer-Projektion, dann `_fused_qk_rmsnorm_rope_gate_kernel`.
    - Der ungefuste Indexer: FlashInfer `gemma_rmsnorm` und `triton_mrope` auf Queries und komprimierten Keys, die 4er-Kompression über den Raw-Key-Ring, drei Cache-Stores, Block-Scores (Prefill in Zeilen-Chunks mit TP-Zeilenaufteilung ab 16 384 Token Kontext, Decode über alle Spalten), `_C::persistent_topk` und die Expansion zu Token-Indizes.
    - `reshape_and_cache_flash`, Split-k-Sparse-Attention mit Merge und Sigmoid-Gate, `o_proj`, All-Reduce.
    - Die drei Caches sind Sichten der KV-Seiten. Die Metadaten einer Anfrage folgen `_build_qsa_metadata_kernel`. Die Positionen sind die Sicht `[3, n]` des Puffers `[3, 4097]`; der Zeilenstride 4097 geht in die Spezialisierung der Kernel ein.
    - Die SM75-Tabellen von `_select_config`, `_decode_kernel_launch` und der Logits-Breite haben Einheitentests mit den Werten aus den Tapes.
    - Nicht portiert, weil auf der Route aus: der fusionierte Prepare (nur bf16), DCP und die Schalter von Modus `fast`.
  - Modellende (`model.rs`): End-Mixer (`hyper_connection_mixer`, GatedResidual ohne Combine-Gewicht), `hidden[logits_indices]`, `lm_head`, All-Gather der Logits. Test `model_tail_matches_reference_on_both_ranks` (`tests/tail.rs`): ab dem Dump von Schicht 39 sind End-Mixer, `language_model.model` und die Logits (248 320) in Schritt 1 und 2 auf beiden Rängen bitgleich.
  - Greedy-Auswahl und Logprobs (`sampler.rs`): `gumbel_sample` ohne Temperaturanwendung (bei Temperatur 0 das erste Maximum) und `compute_topk_scores` im Modus `raw_logprobs`, mit den vier Triton-Kerneln der Referenz und `aten::topk`. Test `greedy_tokens_and_logprobs_match_the_served_ones` (`tests/sample.rs`): Aus den gedumpten Logits aller vier Schritte stimmen auf beiden Rängen das Token und die 20 Top-Logprobs exakt mit der Serverantwort der Referenz überein.
  - Lücke im Modelltest: Kein Decode-Schritt von short-sky-blue schließt eine 4er-Gruppe ab (Positionen 28 bis 30). Geschlossen durch den Wiedergabetest (`vllm-runner`): medium-04 schließt die Gruppe 2 688 … 2 691 im dritten Decode-Schritt mit Keys früherer Schritte aus dem Ring, bitgleich.
  - Stolperstelle: Jeder Referenz-Worker setzt mit `torch.cuda.set_device` das Gerät seines Prozesses. Im Port muss jeder Rang es selbst setzen (`cuda::set_device`); damals liefen die Ränge als Threads eines Prozesses. Der FlashQLA-Operator hat keinen Device-Guard; ohne gesetztes Gerät lief Rang 1 auf cuda:0, und das All-Reduce danach wartete endlos. `TpCommunicator::new` und `Runtime::new` prüfen das Gerät jetzt.
  - MoE-Block (`moe.rs`): Shared Expert mit Sigmoid-Gate, Router, `topk_softmax`, `moe_align_block_size`, die w13- und w2-GEMM und `process_input` über den Humming-Launcher der Referenz, `moe_fused_mul_sum`, Summe mit dem Shared Expert und ein All-Reduce. Die w2-GEMM wendet die Router-Gewichte an (routed output scale, auf SM75 erzwungen), die Summe ist daher ungewichtet.
  - Die Dispatch-Tabellen (Kernel und SM-Zahl je Bereich von `valid_shape_m`) baut Humming beim Start mit seiner SM75-Heuristik. Der Port übernimmt sie als Routendaten (`kernels-aot/…/humming/moe-tables.json`), gelesen aus den Op-Tapes mit `kernels-aot/humming/moe_tables.py`: 4080 Starts, überall dieselben Tabellen. Erfasst ist nur der Modus `parity`; die Heuristik selbst ist nicht portiert. Für andere Modi braucht es eigene Tabellen (Phase 6).
  - MoE über 230 Token: Ab `valid_shape_m` > 1840, also mehr als 230 Token je Schritt, nehmen die Tabellen andere Kernel mit Blockgrößen 16 bis 64. Der Modelltest deckt nur 28 und 1 Token ab; der Wiedergabetest (`vllm-runner`) deckt Schritte von 2 689, 4 096 und 1 088 Token bitgleich ab. Der Shared Expert läuft im Port auf dem Hauptstrom, in der Referenz bis 256 Token auf einem Nebenstrom; gleiche Kernel, gleiche Bits.
- **`vllm-runner`** (Model Runner der Paritätsroute, eine Anfrage nach der anderen):
  - KV-Layout aus der Konfiguration (`kv_cache.rs`) wie der Planer der Referenz:
    - Blockgröße 2 112 nach `_align_hybrid_block_size`; die Mamba-Seiten werden auf die Attention-Seite (1 081 344 Byte) aufgefüllt.
    - Sechs Gruppen nach `_get_packed_kv_cache_groups`: GDN in drei Gruppen (Schicht `L` in Gruppe `L % 4`), PLE, QSA-Ringe, QSA komprimiert und Haupt-KV.
    - Platzierung nach `_place_cache_groups`: Blockbreite 12 165 120 Byte, Tabellenbreite 498.
    - Test `layout_matches_the_tape_run`: Gruppen, alle 40 Schicht-Offsets und die 29 Nullsegmente stimmen mit dem Tape überein.
    - `num_blocks` misst die Referenz aus dem freien Speicher nach dem Profiling. Das Layout hängt nicht davon ab; Tests und Paritätsprogramm nehmen die 668 des Tape-Laufs.
  - Blockvergabe (`blocks.rs`) wie der KV-Cache-Manager ohne Prefix-Caching: ein Pool, Block 0 als Null-Block, `popleft_n` je Gruppe in Gruppenreihenfolge, Freigabe je Gruppe rückwärts an den Anfang der Queue. Der Test bildet die Blocklisten aller vier Tape-Prompts nach, einschließlich der Übergaben zwischen den Anfragen.
  - Neue Attention-Blöcke nullt der Kernel der Referenz, `_zero_kv_blocks_kernel` (AOT), mit den Segmenten des `KVBlockZeroer`, vor dem Forward des Schritts. Die GDN-, PLE- und Ring-Blöcke nullt er nicht, wie in der Referenz.
  - Greedy-Schleife (`runner.rs`):
    - Chunks von `min(Rest, 4096)` Token, danach ein Token je Schritt. `is_prefilling` wird für einen letzten Ein-Token-Chunk gelöscht (`prefill_runs_as_decode`).
    - Auswahl nur nach dem letzten Prompt-Chunk. Die Referenz rechnet die Logits früherer Chunks und verwirft sie.
    - Stoppkriterien nach `check_stop`: `<|im_end|>` (248046) aus `tokenizer_config.json`, die weiteren EOS-Ids aus `generation_config.json` (248044), dann `max_tokens` und `max_model_len`.
    - Logprobs wie serviert: das gewählte Token zuerst, dann die Top-20 ohne Wiederholung, begrenzt auf −9999.
  - Korrektur in `ple.rs`: Ein Schritt von einem Token ist für den Short-Conv-Builder nur dann ein Decode, wenn schon Token berechnet sind. Ein ganzer Ein-Token-Prompt (raw-single) läuft als Prefill.
  - Auf dem Host statt auf der GPU berechnet der Port die ganzzahligen Eingaben und die Buchhaltung, die in der Referenz elf Triton-Kernel des Model Runner v2 schreiben:
    - für die Eingaben `_prepare_pos_seq_lens_kernel`, `_combine_sampled_and_draft_tokens_kernel`, `_gather_block_tables_kernel`, `_compute_slot_mappings_kernel`, `_build_qsa_metadata_kernel`, `_prepare_rope_positions_kernel`, `_prepare_prefill_inputs_kernel` und `_apply_write_kernel`;
    - für die Buchhaltung nach der Auswahl `_get_num_sampled_and_rejected_kernel`, `_post_update_kernel` und `_scatter_num_accepted_kernel`.
    - Es sind dieselben Werte (Token-Ids, Positionen, Slots, Blocktabellen, Zählerstände), ohne Gleitkommarechnung. Belegt durch die bitgleichen Ergebnisse unten.
    - Der Rest des Forwards startet dieselben Kernel wie die Referenz: Gegen die Triton-Starts der Tapes fehlen im Port nur diese elf.
  - Test `runner_reproduces_the_tape_run` (beide Ränge, die vier Prompts des Tape-Laufs in seiner Reihenfolge auf einem frischen Pool):
    - Alle Token sind gleich der Serverantwort: 28, 2 689, 9 280 Token in drei Chunks und 64 029 Token in sechzehn Chunks.
    - short-sky-blue (Kontext bis 2 048) liefert auch die Top-20-Logprobs bitgleich.
    - Darüber streut `persistent_topk` wie in der Referenz. An Position 0 lag die Abweichung zum Tape-Lauf in zwei Läufen bei 0,27 bis 0,97, im Bereich der Referenz gegen den Tape-Lauf (0,29 bis 0,94).
    - Rund 50 s.
  - Wiedergabetest `runner_reproduces_the_tape_run_with_its_block_selections` (`tests/replay.rs`, Option A aus Abschnitt 1):
    - `Runtime::set_topk_replay` setzt die aufgezeichneten Blockauswahlen an die Stelle von `persistent_topk`, je Rang in Aufrufreihenfolge, nachdem die sichtbaren Blöcke jedes Aufrufs geprüft sind.
    - Es laufen die drei ab dem ersten Schritt aufgezeichneten Prompts. Auf beiden Rängen sind Token und Top-20-Logprobs von short-sky-blue, medium-04 und raw-repeat-9k bitgleich zur Serverantwort; alle 40, 40 und 50 Auswahlen wurden verbraucht.
    - Damit ist der Sparse-Pfad oberhalb des Indexer-Budgets geprüft, ebenso der Chunked Prefill über Blockgrenzen und die Wiederverwendung von Blöcken einer früheren Anfrage.
    - very-long-64k ist erst ab Schritt 15 aufgezeichnet und lässt sich nicht von vorn wiedergeben.

## 4. Aktive Pfade der Paritätsreferenz (Tape-Lauf `p2-tape`)

Lauf mit `rust/parity/run_tape.sh` und dem Standardplan:
- short-sky-blue (28 Token) mit Modulausgaben und Gewichts-Hashes;
- medium-04 (2 689), raw-repeat-9k (9 280) und very-long-64k (64 029) mit Blockauswahl des QSA-Indexers, ohne Modulausgaben.

Das ergibt 68 Mitschnitte: Forward und Sampling je Schritt und Rang.

### Der Mitschnitt ist rechnerisch neutral

| Prompt | Token wie Lauf A | Logprobs |
|---|---|---|
| short-sky-blue | ja | bitgleich |
| medium-04 | ja | bis 0,89 Abweichung |
| raw-repeat-9k | ja | bis 0,45 Abweichung |
| very-long-64k | ja | bis 0,38 Abweichung |

Die drei langen Prompts liegen über 2 048 Token. Ihre Abweichungen bleiben innerhalb der Streuung der Referenz (Abschnitt 1, bis 1,48).

Zwei Fehler des Hooks waren vorher zu beheben (Commit 59a4a4b1e6):
- **Rekursion:** Der Dispatch-Modus rief Custom-Ops mit wieder aktivem Modus auf und fing sie endlos selbst ab.
- **Fake-Kernel:** Das Register der Python-Kernel nahm die Fake-Implementierungen, die `_register_fake` ebenfalls über `Library.impl` einträgt. Dadurch liefen `vllm::moe_forward_shared` und `vllm::all_reduce` nur als `empty_like`.

### Ablauf eines Schritts (Rang 0, Rang 1 gleich)

| Abschnitt | Aufrufe |
|---|---|
| Eingaben (Model Runner v2) | Triton: `_prepare_pos_seq_lens_kernel`, `_combine_sampled_and_draft_tokens_kernel`, `_gather_block_tables_kernel`, `_compute_slot_mappings_kernel`, `_build_qsa_metadata_kernel` (2×), `_prepare_rope_positions_kernel`. Nur im Prefill zusätzlich `_prepare_prefill_inputs_kernel`, `_apply_write_kernel`, `_zero_kv_blocks_kernel`. |
| Embedding | `_C::vocab_parallel_embedding`, All-Reduce, `_ple_ngram_ids_kernel` |
| HC (2× je Schicht und am Ende) | Linear, `_hc_silu_kernel`, Linear, `_hc_gate_mix_kernel`. Norm: `_grouped_gemma_rmsnorm_kernel` (Schicht 0), `_hc_combine_norm_kernel`, `_hc_combine_kernel` (Schicht 1). |
| PLE (Schicht 1) | N-Gramm-Embedding, `kv_proj`, `_ple_gate_kernel`, `_ple_conv_kernel`, im Prefill `_ple_conv_writeback_kernel` |
| GDN (30 Schichten) | `in_proj_qkvz`, `in_proj_ba`, dann `vllm::qwen_gdn_attention_core`:<br>– Prefill: `_causal_conv1d_fwd_kernel`, `_fused_post_conv_kernel`, `_gather_initial_states_kernel`, `flash_qla_legacy_gdn.gdn_forward` (über `vllm_sm75_flashqla.chunk_gated_delta_rule_fwd_legacy`), `_scatter_states_kernel`<br>– Decode: `_causal_conv1d_update_kernel`, `fused_recurrent_gated_delta_rule_packed_decode_kernel`<br>Danach `vllm::fla_rms_norm_gated` (`layer_norm_fwd_kernel`), `out_proj`, All-Reduce. |
| QSA (Schichten 3, 7, …, 39) | `qkv_proj`, `_fused_qk_rmsnorm_rope_gate_kernel`.<br>Indexer: FlashInfer `gemma_rmsnorm` (2×), `_triton_mrope_forward` (2×), `_compress_qsa_groups_kernel`, `_store_qsa_rows_kernel` (3×), dann `_qsa_mqa_paged_prefill_kernel` (Prefill) oder `_qsa_mqa_paged_uniform_kernel` (Decode), `_C::persistent_topk`, `_expand_qsa_indices_kernel`.<br>Danach `_C_cache_ops::reshape_and_cache_flash` (FP8-KV), `_qsa_sparse_paged_gqa_splitk_kernel`, `_qsa_merge_splitk_kernel` (nicht in jedem Schritt), `o_proj`, All-Reduce. |
| MoE (40 Schichten) | `vllm::moe_forward_shared`:<br>– Shared Expert: `gate_up_proj`, `_C::silu_and_mul`, `down_proj`, `shared_expert_gate`<br>– Router-Gate, `_moe_C::topk_softmax`, `_moe_C::moe_align_block_size`<br>– Humming `launch_process_input` und 2× `launch_kernel` (NVFP4-Experten)<br>– `moe_fused_mul_sum_kernel`, All-Reduce |
| Logits und Auswahl | `lm_head` (`aten::linear`), `vllm::all_gather` (NCCL AllGather, Ring).<br>Triton: `_gumbel_sample_kernel`, `_gumbel_combine_kernel`, `_topk_log_softmax_kernel`, `_ranks_kernel`, `_get_num_sampled_and_rejected_kernel`, `_post_update_kernel`, `_scatter_num_accepted_kernel`.<br>`aten::topk` für die Logprobs. |

Linear-Schichten laufen als `aten::linear`, also über cuBLAS und cuBLASLt. Im Prefill von short-sky-blue sind das 433 Aufrufe bei 1 956 CUDA-Kernelstarts.

### Was das All-Reduce wählt

Jedes All-Reduce betrifft `[Token, 2048]` in FP16. `vllm::all_reduce` wählt nach Größe (`custom_all_reduce.py`, `should_custom_ar`):
- **Unter 8 MiB, also bis 2 047 Token:** `_C_custom_ar::all_reduce` mit dem Kernel `cross_device_reduce_1stage<__half, 2>`. Das gilt für Decode und kurze Prefills.
- **Ab 8 MiB:** NCCL 2.31.2 mit `ncclDevKernel_AllReduce_f16_RING`. Das gilt für die Prefill-Chunks von medium-04, raw-repeat-9k und very-long-64k.

Die TP-Gruppe der Referenz meldet `Using ['CUSTOM', 'PYNCCL'] all-reduce backends`. Weitere Fakten:
- **PCIe-IPC-Backend.** `tools/docker_runtime.sh` setzt `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1` nur für die flash-next-Routen und einige TP4-Profile. Ist die Variable gesetzt, kommt `FLASHINFER_PCIE_IPC` als erstes Backend hinzu. Das zeigte der erste Lauf des Golden-Tests, der sie fälschlich setzte. Die Paritätsreferenz läuft ohne sie.
- **NVLink.** Die beiden GPUs sind über NVLink verbunden (`nvidia-smi topo -m`: NV2). Darum ist `fully_connected` wahr.
- **Größen.** Der Custom-AR hat `max_size` = 8 MiB, einen vorregistrierten Puffer von 16 MiB und 8 MiB `rank_data`.

### Lücke im AOT-Rezept

Die Mitschnitte enthalten 41 Triton-Kernel. Einer davon fehlt im Rezept der Route: `fused_recurrent_gated_delta_rule_packed_decode_kernel`, der GDN-Decode ohne Spec-Decode.

Der Grund: Alle Erfassungsläufe liefen mit DFlash2, und dort nimmt der Decode `fused_sigmoid_gating_delta_rule_update_kernel`. Im Triton-Cache der Referenz liegt der Kernel. Der neue Erfassungsmodus `parity` erfasst die Paritätsreferenz mit derselben Last.

Ergebnis von Lauf `c3-parity` (2026-12-20):
- 99 Anfragen, keine abgelehnt.
- 32 Triton-Varianten, die kein DFlash2-Modus erreicht, in 14 Kerneln. Der Decode rechnet einen Token je Schritt statt acht. Darum brauchen auch Kernel, die schon im Rezept standen, neue Spezialisierungen, zum Beispiel `_qsa_sparse_paged_gqa_splitk_kernel` (7) und `_store_qsa_rows_kernel` (9).
- Ohne diesen Lauf hätte `TritonCache` den Decode der Paritätsreferenz mit einem Fehler abgebrochen, denn fehlende Varianten sind ein harter Fehler.
- Keine neuen Humming-Kernel. Die Paritätsreferenz nutzt dieselben 25.

Das Rezept hat jetzt 281 erfasste Spezialisierungen in 78 Kerneln. Alle 281 sind nachgebaut byte-identisch mit dem Referenz-Cache, die 249 bisherigen sind unverändert. Der volle Routen-Build hat 8 422 Varianten. Davon wählen 8 421 sich selbst, die eine übrige ist wie bisher unerreichbar (Abschnitt 3).

## 5. Port-Plan je Baustein

| # | Baustein | Weg im Port | Stand | Prüfung |
|---|---|---|---|---|
| 1 | aten-Ops: Linear über cuBLAS/cuBLASLt, elementweise Ops, Indexing, `topk` | libtorch-Dispatcher (`vllm_sys::Operator`). Gleiche libtorch 2.14.0+cu130, damit gleiche cuBLAS-Heuristik. | vorhanden (Phase 1) | Modulausgaben |
| 2 | vLLM-Custom-Ops `_C`, `_C_cache_ops`, `_C_custom_ar`, `_moe_C` | vorgebaut aus dem Image | vorhanden, Schemas geprüft (Phase 1) | Modulausgaben |
| 3 | Humming, NVFP4-Experten | Launcher aus dem Image, AOT-Cubins | vorhanden (Phase 1). `c3-parity` bringt keine neuen Kernel. | Modulausgaben |
| 4 | Triton, 41 Kernel | `TritonCache` | vorhanden, Rezept um `c3-parity` ergänzt | Golden-Test der Variantenwahl gegen Python |
| 5 | FlashInfer `gemma_rmsnorm` | AOT-Modul `norm` (`vllm_sys::flashinfer`) | vorhanden (Phase 1), Maschinencode geprüft | Modulausgaben |
| 6 | GDN-Prefill `flash_qla_legacy_gdn` | `tools/flashqla_sm75_patches/gdn_forward.cu` (MIT) ohne pybind11-Block als eigene `libvllm_sm75_flashqla.so`, Operatoren `sm75_flashqla::`. Eine eigene Bibliothek ist nötig, weil `gdn_checkpoints.cu` dieselben Host-Funktionen definiert. Die Python-Hülle `sm_legacy.py` prüft nur Eingaben und setzt den Standardwert von `scale`; sie kommt mit dem GDN-Modul (Baustein 8). | Kernel vorhanden. Maschinencode gleich dem Image; drei Golden-Fälle mit den Formen der Route bitgleich (`tests/fork_ops.rs`). | Maschinencode, Ergebnisse bitgleich mit dem pybind11-Modul, Modulausgaben |
| 7 | TP2-Kommunikation | Ein Prozess je Rang wie in der Referenz (`vllm_sys::dist::run_ranks`, seit Abschnitt 7; vorher ein Thread je Rang). Der Custom-AR läuft über die `_C_custom_ar`-Operatoren des Image, mit denselben Puffergrößen, `init_custom_ar` und `register_buffer`, die Puffer über CUDA-IPC-Handles wie in der Referenz. NCCL 2.31.2 kommt aus dem Image (sha256 geprüft) und wird wie in pynccl aufgerufen: All-Reduce ab 8 MiB, All-Gather der Logits. Die Wahl des Backends folgt `cuda_communicator.py`. Wegen A1 aus Phase 4 vorgezogen. | vorhanden. Golden-Test gegen die TP-Gruppe der Referenz mit zwei Worker-Prozessen (`tests/tp_comm.rs`): gleiche Backends, gleiche Wahl je Eingabe, alle 15 Fälle auf beiden Rängen bitgleich (All-Reduce unter und ab 8 MiB, FP32, BF16, ungerade Größe, All-Gather der Logits). Der Deadlock der Thread-Variante ist mit einem Prozess je Rang behoben (Abschnitt 7). | Modulausgaben beider Ränge |
| 8 | Modell-Forward | Port aus `vllm/models/qwen4_exp/…`: HC, PLE, GDN mit Zustandsverwaltung (Gather und Scatter), QSA mit Indexer und Metadaten, MoE-Ablauf. Dazu Laden und Aufbereiten der Gewichte (TP-Aufteilung, NVFP4-Layout). | vorhanden: Gewichte beider Ränge bitgleich zum Manifest. Das ganze Textmodell (`TextModel`) ist bitgleich zu den Dumps in Prefill und drei Decode-Schritten, von der Einbettung bis zu den Logits; die Greedy-Tokens sind die servierten (`tests/model.rs`). Die Ring-Kompression über eine Schrittgrenze und die MoE-Tabellenzeilen über 230 Token prüft der Wiedergabetest (Abschnitt 3). | Modulausgaben je Modul (Tape-Flag `d`) |
| 9 | Eingaben des Model Runner v2 | Port (`vllm-runner`): KV-Layout aus der Konfiguration, Blockvergabe, Nullen neuer Blöcke mit dem AOT-Kernel der Referenz, Chunked Prefill, Positionen, Slots und Metadaten auf dem Host statt mit elf Triton-Kerneln (Abschnitt 3) | vorhanden: Layout gleich dem Tape; die vier Tape-Prompts liefern die servierten Token, bis 2 048 Token Kontext auch die Logprobs bitgleich (`tests/runner.rs`) | Layout gegen die Tape-Argumente, Token und Logprobs |
| 10 | Greedy-Auswahl und Logprobs | Port: Gumbel-Kernel bei Temperatur 0, `topk_log_softmax`, Ränge | vorhanden: Token und Top-20-Logprobs aus den gedumpten Logits exakt gleich der Serverantwort (`tests/sample.rs`). Die Buchhaltung nach der Auswahl (`_post_update_kernel` u. a.) rechnet der Runner auf dem Host (Baustein 9). | Token und Logprobs |
| 11 | QSA-Blockauswahl über 2 048 Token (A6) | `persistent_topk` wie in der Referenz. Wiedergabetest: die mitgeschnittene Blockauswahl (Tape-Flag `k`) über `Runtime::set_topk_replay` einspielen; nur in Tests. | vorhanden: Mit der Auswahl des Tape-Laufs sind Token und Top-20-Logprobs von medium-04 (2 689 Token) und raw-repeat-9k (9 280 Token) auf beiden Rängen bitgleich (`tests/replay.rs`). | Wiedergabetest |

### Reihenfolge

1. ~~Die Kernel-Lücken schließen: Baustein 6 und das Rezept mit `c3-parity`.~~ Erledigt am 2026-12-20.
2. ~~TP2-Kommunikation (Baustein 7), denn jede Schicht braucht sie.~~ Erledigt am 2026-12-20.
3. ~~Gewichte laden und den Forward Modul für Modul gegen die Ausgaben von short-sky-blue prüfen, im Prefill und im Decode.~~ Erledigt am 2026-12-20: alle Modularten, dann das ganze Textmodell über alle 40 Schichten bis zum Greedy-Token.
4. ~~Runner-Eingaben und Greedy-Schleife, dann die Parität über 50 Prompts und der Wiedergabetest.~~ Erledigt am 2026-12-20 (Abschnitt 6).
5. ~~Den Deadlock der Rang-Threads beheben (Abschnitt 7).~~ Erledigt am 2026-12-20 mit einem Prozess je Rang.

## 6. Parität über 50 Prompts (Lauf `p2-rust-a`)

Der Lauf fand am 2026-12-20 auf ki-rig statt, mit beiden GPUs bei 260 W. Er nutzte das Programm `rustport-parity` (`vllm-runner`, Release-Build) mit den Einstellungen des Paritätsservers:
- TP2 mit einem Thread je Rang,
- eine Anfrage nach der anderen, Chunks von 4 096 Token,
- `max_model_len` 1 048 576, 20 Logprobs,
- 668 KV-Blöcke wie im Tape-Lauf.

Die Anfragen (Prompt-Token-Ids, `max_tokens`, `ignore_eos`) stammen aus `p2-ref-a/pass-1.jsonl`. Ausgewertet wurde mit `rust/parity/spread.py` gegen die drei Referenzstichproben A1, A2 (Lauf A, Durchgang 1 und 2) und B (Lauf B nach Neustart).

**Bis 2 048 Token Kontext: 32 von 32 Prompts bitgleich.** Ausgabe-Token und Top-20-Logprobs aller Positionen sind gleich A1, A2 und B. Darunter sind der Ein-Token-Prompt raw-single, raw-story ohne Chat-Template, Mehrfachdialog, System-Prompt und alle Prompts mit Stopp durch EOS. Das Kriterium (Token exakt, Logits in der FP16-Toleranz) ist damit mehr als erfüllt.

**Über 2 048 Token Kontext: 18 Prompts, verglichen mit der Streuung der Referenz.** Der Port zählt als vierte Stichprobe. Je Prompt stehen die Abstände der drei Referenzpaare den Abständen des Ports zu A1, A2 und B gegenüber:

| Prompt | Kontext | max \|Δlogprob\| Pos. 0, Referenzpaare | dto., Port gegen Referenzen | erste Trennung, Referenzpaare | dto., Port gegen Referenzen |
|---|---|---|---|---|---|
| medium-04 | 2 945 | 0,336–0,453 | 0,382–0,616 | 19–31 | 13 |
| medium-05 | 2 525 | 1,071–1,624 | 1,043–1,870 | 135–185 | 80 |
| medium-09 | 2 622 | 0,463–0,631 | 1,114–1,566 | 70–202 | 70–183 |
| long-4k | 4 163 | 0,508–0,773 | 0,617–1,000 | 32–52 | 32–50 |
| long-6k | 6 152 | 0,625–2,007 | 0,570–1,468 | 46–64 | 46–100 |
| long-8k | 8 154 | 0,764–1,366 | 0,572–1,168 | – | 64 |
| long-12k | 12 149 | 0,492–1,039 | 0,648–0,703 | 76 bis – | 48 |
| long-16k | 16 160 | 0,789–1,390 | 0,547–1,102 | 31–63 | 31–64 |
| long-20k | 20 148 | 0,448–0,824 | 0,563–0,609 | 5–20 | 5–121 |
| long-24k | 24 155 | 0,687–1,171 | 0,453–1,241 | 47–48 | 47–52 |
| long-32k | 32 155 | 0,828–1,484 | 0,437–1,265 | 42–43 | 42 |
| long-40k | 40 160 | 0,225–0,498 | 0,227–0,428 | 31–46 | 31–46 |
| long-48k | 48 163 | 0,515–0,633 | 0,571–0,703 | 20–23 | 20–54 |
| very-long-64k | 64 093 | 0,429–0,906 | 0,390–0,672 | 16 bis – | 16–50 |
| very-long-128k | 128 098 | 0,352–0,964 | 0,507–0,910 | 2 bis – | 2 bis – |
| very-long-256k | 256 100 | 0,687–1,437 | 0,407–1,094 | 4 bis – | 4–55 |
| raw-repeat-4k | 4 416 | 0,390–0,484 | 0,297–0,508 | – | – |
| raw-repeat-9k | 9 408 | 0,273–0,406 | 0,281–0,484 | – | – |

`–` heißt: über die ganze Ausgabe gleich. „76 bis –“ heißt: ein Paar trennt sich bei 76, ein anderes nie. Der Kontext ist der von A1.

Auswertung:
- **Top-1-Token an Position 0:** gleich allen drei Referenzen in 18 von 18 Prompts.
- **Weitester Abstand bei Δlogprob an Position 0:** Ist der Port nur eine weitere Stichprobe, hält jedes der sechs Paare unter vier Stichproben mit gleicher Wahrscheinlichkeit den größten Abstand. Drei davon enthalten den Port, also erwartet man ihn in der Hälfte der Prompts vorn, hier 9,0. Gemessen: 8 von 18 (P(≥ 8) = 0,76).
- **Früheste Trennung:** Der Port trennt sich in 4 von 18 Prompts früher als jedes Referenzpaar (Gleichstand zählt nicht; P(≥ 4) = 0,996).
- Der Port weicht also nicht weiter von der Referenz ab als die Referenz von sich selbst. Das ist das Kriterium nach A6.
- Den Nachweis über dem Budget führt der Wiedergabetest (Abschnitt 3, `vllm-runner`). Mit der aufgezeichneten Blockauswahl sind dort Token und Top-20-Logprobs bitgleich.

**Abweichung vom Phasenplan beim Wiedergabetest.** Der Plan sieht einen Vergleich je Modul gegen die Modulausgaben der Referenz vor. Der Tape-Lauf hat aber nur für short-sky-blue Modulausgaben aufgezeichnet (Flag `d`), und dieser Prompt liegt unter dem Budget. Für medium-04 und raw-repeat-9k gibt es nur die Blockauswahl (Flag `k`). Der Wiedergabetest vergleicht deshalb das Endergebnis: die Token und die 20 Top-Logprobs jeder Position, bitgleich. Weicht ein Modul ab, ändern sich in aller Regel die Logits und damit die Logprobs. Einen Vergleich je Modul über dem Budget ermöglicht erst ein Tape-Lauf mit den Flags `dk` für einen dieser Prompts.

**Laufzeit, keine Benchmark-Aussage.** Die 50 Anfragen brauchten 476 s, einschließlich Laden der Gewichte. Ein Durchgang von Lauf A brauchte 1 174 s. Die Werte sind nicht vergleichbar: Die Referenz lief über den HTTP-Server mit Client und Python-Overhead je Schritt, der Port im Prozess ohne Server. Messverfahren und Leistungsfenster des Repositorys wurden nicht angewandt.

## 7. Deadlock der Rang-Threads beim ersten Laden von Kerneln (behoben)

### Beobachtung

Am 2026-12-20 lief auf ki-rig die Workspace-Prüfung im Debug-Build. Dabei hing `tests/runner.rs` 77 Minuten lang. Dasselbe Binary hatte um 15:48 in 52,6 s bestanden. Vorher waren alle TP2-Läufe ohne Hänger durchgelaufen:
- die GPU-Tests model, tail, embedding und replay,
- runner zweimal,
- die 50 Prompts von `p2-rust-a`.

Zustand während des Hängers:

| | Thread | GPU |
|---|---|---|
| Rang 0 | schläft auf einem Futex, 26 s CPU-Zeit insgesamt | GPU 0: 0 %, 21 W |
| Rang 1 | 100 % CPU, etwa die Hälfte im Kernel (`sched_yield`), 77 min CPU-Zeit | GPU 1: 100 %, 123 W |

### Stacktrace

Aufgenommen mit gdb (`thread apply all bt`). Beide Ränge standen im ersten 4 096-Token-Chunk von raw-repeat-9k (Prompt 9 280 Token, `Runner::forward`):
- **Rang 0** steckte in `GdnLayer::fused_post_conv_prep` → `TritonCache::launch` → `TritonKernel::load` (erstes Laden der Variante, `cubin.rs:81`) → `cuModuleGetFunction` → `pthread_mutex_lock` in `libcuda`.
- **Rang 1** steckte in einem Humming-Operator (`vs_op_call`) → `get_or_load_kernel` im Humming-Launcher des Image → `cuModuleLoadData` → `sched_yield` in `libcuda`.

### Ablauf

Daraus abgeleitet:
1. Rang 1 ist Rang 0 eine Schicht voraus. Sein All-Reduce läuft auf GPU 1 und wartet auf den Beitrag von GPU 0.
2. Danach lädt Rang 1 einen Humming-Kernel zum ersten Mal. `cuModuleLoadData` hält dabei eine Sperre des Treibers und wartet in einer Schleife auf GPU 1.
3. Rang 0 braucht dieselbe Sperre, um eine Triton-Variante zum ersten Mal zu laden. Er kommt deshalb nicht zu seinem All-Reduce.

Keiner der beiden kann weiter.

Die Referenz hat dieses Problem nicht, weil jeder Rang ein eigener Prozess mit eigenem Treiberzustand ist. Ein Ladevorgang in einem Rang blockiert dort den anderen nicht.

### Wann der Zyklus entstehen kann

Der Zyklus braucht ein erstmaliges Laden auf beiden Rängen, während einer der beiden mit einem laufenden Kollektiv vorausläuft. Kernel werden je Prozess beim ersten Gebrauch geladen, in drei Fällen:
- Triton-Varianten über `TritonCache`,
- Humming-Kernel über den Launcher,
- die Kernel der Bibliotheken. `CUDA_MODULE_LOADING` ist nicht gesetzt, also gilt das Laden bei Bedarf.

Sind alle Kernel geladen, entsteht dieser Zyklus nicht mehr. Ob andere Treiberaufrufe, die auf die GPU warten (etwa `cudaFree`, wenn der Caching-Allocator unter Speicherdruck freigibt), denselben Zyklus bilden können, ist nicht geprüft.

Auf die Rechenergebnisse hat das keinen Einfluss. Ein Hänger ändert keine Werte, die Ergebnisse von Abschnitt 6 gelten weiter.

### Wege

**A. Ein Prozess je Rang, wie in der Referenz.**
- Die Ränge tauschen Host-Werte über eine Pipe oder gemeinsamen Speicher aus.
- Die Custom-AR-Puffer werden über CUDA-IPC-Handles geteilt, wie in `custom_all_reduce.py`.
- Damit fällt die ganze Fehlerklasse weg.
- Aufwand: `vllm_sys::dist` umbauen, die Ränge im Runner starten, die Tests anpassen. Phase 5 braucht dann einen Nachrichtenweg vom Scheduler zu den Rängen, wie vLLM ihn hat.
- Das kehrt die Entscheidung „ein Prozess, Threads“ um.

**B. Threads behalten und alles vor dem ersten Forward laden.**
- Zu laden sind die Triton-Varianten des Rezepts (281 Spezialisierungen statt aller 8 422 Varianten) und die 25 Humming-Kernel. Der Launcher bietet dafür keine Schnittstelle; es bliebe nur ein Aufruf jedes Kernels oder das eigene Laden der Cubins.
- Für die Bibliotheken käme `CUDA_MODULE_LOADING=EAGER` dazu. Das kostet Gerätespeicher in unbekannter Höhe (zu messen), und die Referenz lädt bei Bedarf.
- Andere Treiberaufrufe, die auf die GPU warten, deckt B nicht ab. Dieses Restrisiko lässt sich nicht wegtesten.

### Entscheidung und Umsetzung

Der Nutzer hat am 2026-12-20 Weg A gewählt: ein Prozess je Rang. Umgesetzt in Commit a6343c0bcc:
- **Start der Ränge.** `vllm_sys::dist::run_ranks` (`vllm-sys/src/group.rs`) macht den aufrufenden Prozess zu Rang 0. Die übrigen Ränge startet er als Kopien des eigenen Programms: ein Programm mit denselben Argumenten, ein Test nur mit diesem Test (`test_args`).
- **Host-Austausch.** Die Ränge treffen sich über einen Unix-Socket im temporären Verzeichnis. `ProcessGroup` tauscht Host-Bytes blockierend über Rang 0 aus und ersetzt `ThreadGroup`. Sie steht an der Stelle der Gloo-Gruppe der Referenz.
- **Fehlerfälle.**
  - Endet der Prozess von Rang 0, enden die anderen: Rang 0 hält das Schreibende ihrer Standardeingabe.
  - Scheitert ein anderer Rang, hat Rang 0 30 s, um selbst zu enden. Danach bricht der Prozess ab, weil ein Kollektiv, das auf der GPU auf den gescheiterten Rang wartet, nie zurückkehrt.
  - Scheitert Rang 0, beendet er die anderen.
- **Custom-AR.** Er teilt seine Puffer wie `custom_all_reduce.py` über CUDA-IPC-Handles (`allocate_shared_buffer_and_handle`, Austausch der Handles, `open_mem_handle`). Das eigene Einschalten des Peer-Zugriffs entfällt.
- **Umgestellt:** `RankSetup`, `rustport-parity` und alle TP2-Tests (`tp_comm`, embedding, tail, model, runner, replay). Jeder Rang prüft seine eigenen Ergebnisse, Rang 0 sammelt die Befunde. `tests/weights.rs` lädt beide Ränge weiter in Threads; dort gibt es keine Kollektive.

Prüfung auf ki-rig:
- fmt, clippy `-D warnings` und `cargo test --workspace` sind grün. `tp_comm` ist weiter bitgleich zur TP-Gruppe der Referenz, alle 15 Fälle auf beiden Rängen. model, tail, embedding, runner und replay liefern dieselben Ergebnisse wie mit Threads.
- `tests/runner.rs` lief danach fünfmal hintereinander, je 54–55 s, ohne Hänger. Das belegt allein nicht, dass der Hänger fehlt; er war selten. Nach dem Stacktrace kann der Zyklus aber nicht mehr entstehen: Die Treibersperre gilt je Prozess, und jeder Prozess hat nur noch einen Rang.
- Lauf `p2-rust-b` über die 50 Prompts, wie `p2-rust-a` (Abschnitt 6), aber mit einem Prozess je Rang. Ergebnis von `spread.py` gegen A1, A2 und B:
  - bis 2 048 Token Kontext 32 von 32 Prompts bitgleich;
  - darüber Top-1-Token an Position 0 in 18 von 18 Prompts gleich allen Referenzen;
  - der Port hat in 8 von 18 Prompts den weitesten Abstand (P(≥ 8) = 0,76) und trennt sich in 4 von 18 als Erster (P(≥ 4) = 0,996).

  Das Kriterium nach A6 ist damit weiter erfüllt. Die Rechenzeit ohne Bauen betrug 474 s (mit Threads 476 s). Das ist keine Benchmark-Aussage.

## 8. Abschluss der Phase 2

Der Nutzer hat Phase 2 am 2026-12-20 abgeschlossen. Grundlage ist der Stand von Commit a6343c0bcc.

### Kriterien aus dem Phasenplan

| Kriterium | Ergebnis | Beleg |
|---|---|---|
| Lader für die Gewichte der Route, gleiche Umformung wie die Referenz | erfüllt: Gewichte beider Ränge bitgleich zum Manifest | `vllm-model/tests/weights.rs` |
| Qwen4-Forward: GDN, QSA, HC, MoE/Humming, PLE/Engram mit `disk_offload` | erfüllt: ganzes Textmodell bitgleich zu den Modul-Dumps in Prefill und Decode | `vllm-model/tests/model.rs`, Abschnitt 3 |
| Draft vorerst ohne | wie geplant nicht portiert | Phase 6 |
| TP2 über Custom-AR, FlashInfer-PCIe-IPC und NCCL wie in der Referenz | Custom-AR und NCCL erfüllt: gleiche Backends, gleiche Wahl je Eingabe, bitgleich. PCIe-IPC ist auf der Paritätsroute nicht aktiv (Abschnitt 4) und deshalb hier nicht angeschlossen; seit Phase 6 ist es das ([BEFUND-PHASE6](BEFUND-PHASE6.md) §19) | `vllm-sys/tests/tp_comm.rs` |
| Bis 2 048 Token: Token exakt, Logits in der FP16-Toleranz | erfüllt, sogar bitgleich: 32 von 32 Prompts, mit Threads (`p2-rust-a`) und mit Prozessen (`p2-rust-b`) | Abschnitte 6 und 7 |
| Darüber: Wiedergabetest je Modul mit der aufgezeichneten Blockauswahl | **Abweichung:** Der Wiedergabetest vergleicht das Endergebnis statt jedes Moduls; Token und Top-20-Logprobs von medium-04 und raw-repeat-9k sind auf beiden Rängen bitgleich. Einen Tape-Lauf mit Modul-Dumps über dem Budget gibt es nicht. Der Nutzer hat entschieden, ihn nicht nachzuholen | `vllm-runner/tests/replay.rs`, Abschnitt 6 |
| Darüber: Ende-zu-Ende nicht weiter abweichend als Referenz gegen Referenz | erfüllt: 18 von 18 Prompts innerhalb der Streuung, in beiden Läufen | `rust/parity/spread.py`, Abschnitte 6 und 7 |
| `cargo fmt --check`, `cargo clippy -- -D warnings`, `cargo test` | grün über den ganzen Workspace, auf ki-rig im Referenz-Container | Abschnitt 7 |
| Kein `todo!`, `unimplemented!` oder Stub | erfüllt: keine Treffer in `rust/` | Suche am 2026-12-20 |
| Nachweis mit denselben Skripten wie die Referenz | Die Anfragen kommen aus dem Referenzlauf `p2-ref-a` (gleiche Token-Ids), ausgewertet mit demselben `spread.py` für Port und Referenz. Der Port läuft im Prozess, ohne HTTP-Server; den Server bringt Phase 5 | Abschnitt 6 |

### Übertrag in spätere Phasen

- **FlashInfer-PCIe-IPC als All-Reduce-Backend.** Das AOT-Modul `pcie_ipc_comm` lädt seit Phase 1, ist aber nicht an `TpCommunicator` angeschlossen. **Seit Phase 6, Baustein 13 erledigt** ([BEFUND-PHASE6](BEFUND-PHASE6.md) §19). Es kommt mit der ersten Route, die `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC` setzt (flash-next-Routen, einige TP4-Profile).
- **Humming-Dispatch-Tabellen** gibt es nur für den Modus `parity`. Die anderen Modi brauchen eigene Tabellen (Phase 6).
- **Auf der Route aus, deshalb nicht portiert:** der fusionierte Prepare (nur bf16), DCP (Phase 4) und die Schalter des Modus `fast` (Phase 6).
- **DFlash2-Draft:** Phase 6.
- **Wiedergabe von very-long-64k** von vorn ist nicht möglich, weil der Tape-Lauf erst ab Schritt 15 aufzeichnet. Ein neuer Tape-Lauf mit den Flags `dk` würde das und den Vergleich je Modul über dem Budget nachholen, falls eine spätere Phase das braucht.
- **Offene Frage aus Abschnitt 1:** ob Reihenfolge oder Auswahl die Streuung der Referenz verursacht. Für das Kriterium nach A6 ist das nicht nötig.
- Der Branch `rust-port/phase2-greedy` ist nicht gepusht.
