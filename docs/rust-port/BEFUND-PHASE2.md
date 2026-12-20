# Befund Phase 2 – Greedy mit TP2, eager

Rust-Port von vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
basierend auf Upstream-vLLM. Lizenz: Apache-2.0.

Stand: 2026-12-19. Dieser Bericht wird je Arbeitsschritt ergänzt.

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
- Die Aufzeichnung dafür schneidet das Tape jetzt mit: Ereignis `topk` und mit `dump` `block_indices` und `visible_blocks` je Aufruf. Auf der GPU ist die Aufzeichnung noch nicht gelaufen.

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
