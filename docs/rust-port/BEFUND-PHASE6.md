# Befund Phase 6 – DFlash2, CUDA-Graphen, Startmodi

Rust-Port von vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
basierend auf Upstream-vLLM. Lizenz: Apache-2.0.

Stand: 2026-12-24. Baustein 1 (Inventur) steht in §1 bis §7, Baustein 2 (Probe zu den Graphen) in §8, Baustein 3 (KV-Layout und Block-Manager) in §9, Baustein 4 (Scheduler) in §10. Plan und Entscheidungen stehen in [PLAN-PHASE6.md](PLAN-PHASE6.md).

## 1. Zeilenangaben des Plans (Baustein 1)

Ich habe alle 34 Verweise des Plans (40 Zeilenbereiche) gegen die Quellen geöffnet: die Python-Quellen von vLLM aus dem Image `vllm-2080ti:0.3.5-post8-vllm0.34.0` sowie `launcher.sh` und `tools/docker_runtime.sh` am Tag `v0.3.5-post8`. Alle stimmen.

## 2. Sonden in der Referenz

Zwei Module unter `rust/parity/probes/` zeichnen das spekulative Dekodieren auf ([README](../../rust/parity/probes/README.md)):

- **`rp_spec.py`** schreibt je Schritt mit Sampling eine Zeile: Eingabe, geprüfte Drafts, angenommene Token, neue Drafts und die Zahl der abgespielten CUDA-Graphen.
- **`rp_topk.py`** zeichnet die Blockauswahl des QSA-Indexers jetzt auch in CUDA-Graphen auf. Ein abgespielter Graph führt kein Python aus; die Sonde nimmt deshalb Kopien der Auswahl mit in den Graphen auf und liest sie nach jedem Abspielen.

**Damit ist die offene Frage aus PLAN-PHASE6 §4 beantwortet:** Die Wiedergabe mit der Blockauswahl der Referenz geht auch für den Decode in `fast`. Die Ausweichregel (dort nur Streuung) wird nicht gebraucht.

`tape_check.py` prüft beide Aufzeichnungen gegeneinander. Eine Abfrage an Position p sieht p // 4 oder p // 4 + 1 komprimierte Blöcke; eine Kopie aus einem falschen Schritt fällt damit auf. Geprüft an je einem vollständigen Lauf pro Modus auf 1×1M, beide Ränge:

| Modus | Schritte mit Drafts | davon im Graphen | übrige Schritte | falsche Schritte |
|---|---|---|---|---|
| `safe` | 9 217 | 0 | 439 | 0 |
| `fast` | 9 285 | 9 285 (ein voller Graph) | 439 eager | 0 |
| `normal` | 9 239 | 9 239 (42 Teile je Schritt) | 21 in Teilen, 418 eager | 0 |
| `aggressive` | 9 206 | 9 206 (ein voller Graph) | 21 in Teilen, 418 eager | 0 |

- Mit vier Anfragen zugleich (4×262K, §3.4) ebenso: je Modus 1 328 bis 1 375 Schritte, auf beiden Rängen 0 falsche.
- Gegenprobe: Ein um einen Schritt verschobenes Tape meldet der Test als falsch.
- Die Sonden ändern das Ergebnis nicht: Läufe mit und ohne Sonden sind bis 2 048 Token bitgleich (§3).
- Der Plan nennt rund 41 Bruchstellen je unterbrochenem Graphen (erschlossen). Gemessen sind 42 Teile, das passt.

## 3. Wiederholt sich die Referenz?

### 3.1 Eine Anfrage zur Zeit, 1×1M

Je Modus drei Serverstarts mit DFlash2 (n = 7): einer ohne Sonden, einer mit `rp_schedule` und `rp_spec`, einer zusätzlich mit `rp_topk`. Verglichen wird jeder gegen den ersten, dazu im dritten Lauf der zweite Durchgang gegen den ersten im selben Server. Werkzeuge: `run_repeat.sh` und `repeat_report.py`.

| bis 2 048 Token | `safe` | `fast` | `normal` | `aggressive` |
|---|---|---|---|---|
| Prompts, Token und Logprobs bitgleich | 32/32 | 32/32 | 32/32 | 32/32 |
| Sampling mit Seed, bitgleich | 25/25 | 25/25 | 25/25 | 25/25 |
| Antworten über HTTP gleich | 56/56 | 56/56 | 56/56 | 56/56 |
| Anfragen mit gleichen Drafts und Annahmen in jedem Schritt | 102/102 | 102/102 | 102/102 | 102/102 |
| Schritte mit Drafts darin | 5 647 | 5 685 | 5 659 | 5 654 |
| angenommene Drafts | 10 735 von 39 529 | 10 771 von 39 795 | 10 719 von 39 613 | 10 722 von 39 578 |

- **Die Referenz wiederholt sich in allen vier Moden, auch über Serverstarts hinweg.** Risiko 1 des Plans tritt mit einer Anfrage zur Zeit nicht ein, das Kriterium aus §4 des Plans gilt unverändert.
- **Über 2 048 Token streut sie wie ohne Drafts** (A6): In `fast` ist zwischen zwei Serverstarts keiner der 18 langen Prompts bitgleich, 3 haben dieselben Token.
- Die Annahmequote ist die dieses Prompt-Satzes und kein Leistungswert.

### 3.2 Die Modi untereinander

Dieselben Anfragen in den anderen Modi gegen `safe`, bis 2 048 Token:

| gegen `safe` | `normal` | `aggressive` | `fast` |
|---|---|---|---|
| Prompts bitgleich | 31/32 | 31/32 | 1/32 |
| Sampling mit Seed bitgleich | 25/25 | 21/25 | 1/25 |

- **Das Zielmodell rechnet in `normal` und `aggressive` bitgleich zu `safe`**, ob eager, in Teilen oder als voller Graph.
- **Die eine Ausnahme ist ein Prompt mit 13 Token.** Prefills bis 16 Token laufen in beiden Modi als unterbrochener Graph und werden dafür auf die nächste Aufnahmegröße aufgefüllt (1, 2, 4, 8, 16), hier auf 16. Die Logprobs weichen ab der ersten Position ab. Ein Prompt mit 1 Token trifft eine Aufnahmegröße genau und ist bitgleich.
- **Der volle Draft-Graph schlägt teils andere Drafts vor als der eager gerechnete Draft.** Er rechnet den Kontextschritt in anderen Stücken (PLAN-PHASE6 §2.5). Unter Greedy ändert das die Ausgabe nicht. Mit Sampling ändert es sie, weil Annahme und Ersatz-Token am Draft hängen: vier der 25 Läufe in `aggressive`.
- `fast` nimmt andere Rechenwege im Prefill (PLAN-PHASE6 §2.6) und weicht deshalb fast immer ab.

**Folge für den Port:** Die Parität in `normal` und `aggressive` (Baustein 17) stützt sich beim Zielmodell auf `safe`. Eigene Prüfung brauchen dort das Auffüllen, die Bruchstellen und der volle Draft-Graph.

### 3.3 NVFP4-KV und INT4 in `fast`

Je zwei Serverstarts mit denselben Sonden, sonst wie in §3.1:

| bis 2 048 Token | NVFP4-KV 1×208K | INT4 1×420K |
|---|---|---|
| Prompts bitgleich | 32/32 | 0/32 |
| Sampling mit Seed bitgleich | 25/25 | 0/25 |
| Antworten über HTTP gleich | 56/56 | 33/56, eine weitere nur anders gestückelt |
| Anfragen mit gleichen Drafts und Annahmen in jedem Schritt | 102/102 | 7/102 |

- **NVFP4-KV wiederholt sich** wie die FP8-KV-Route.
- **INT4 wiederholt sich auch mit DFlash2 bei keiner Länge.** Das ist der Befund aus Phase 3 ([BEFUND-PHASE3](BEFUND-PHASE3.md), Baustein 10): Die Experten der INT4-Route sind nicht deterministisch. Als Kriterium gilt dort die Streuung der Referenz bei jeder Länge (PLAN-PHASE6 §9, Frage 6). Der Vergleich der Annahmen je Schritt entfällt damit für INT4.

### 3.4 Vier Anfragen zugleich, 4×262K

Lastsatz `main` aus Phase 5 (84 Anfragen, davon 43 bis 2 048 Token mit Seed oder Greedy, 39 darüber, 2 ohne Seed), feste 400 Blöcke, DFlash2. Der zweite Lauf lässt jede Anfrage an derselben Stelle eintreten wie der erste (`run_engine.sh … repeat`). Wie die Route dafür startet, steht in §4.

**Ohne Eingriff wiederholt sich die Referenz in keinem Modus:**

| bitgleiche Anfragen | `safe` | `fast` | `normal` | `aggressive` |
|---|---|---|---|---|
| bis 2 048 Token | 3/43 | 3/43 | 2/43 | 3/43 |
| darüber | 0/39 | 0/39 | 0/39 | 0/39 |

Ohne Drafts waren es in Phase 5 bis 2 048 Token 43/43. Der Ablauf ist in allen vier Modi derselbe:

1. Eine Anfrage über dem Indexer-Budget wählt andere Blöcke (A6) und bekommt andere Drafts oder nimmt andere an.
2. Damit rückt sie um eine andere Zahl von Token vor. Ab Schritt 30 bis 44 sind die Pläne verschieden.
3. Die kurzen Anfragen daneben laufen ab da in anders zusammengesetzten Batches. Das ändert ihre Rechnung, zuerst ab Schritt 50 bis 84.

**Mit der Blockauswahl des ersten Laufs ist der zweite bitgleich.** `RUSTPORT_TOPK=replay` gibt der Referenz die Auswahl zurück, die sie im ersten Lauf getroffen hat, auch in den CUDA-Graphen:

| mit nachgespielter Auswahl | `safe` | `fast` | `normal` | `aggressive` |
|---|---|---|---|---|
| Pläne, Ereignis für Ereignis | gleich | gleich | gleich | gleich |
| Schritte mit gleichen Drafts und Annahmen | 1 375/1 375 | 1 328/1 328 | 1 354/1 354 | 1 343/1 343 |
| bis 2 048 Token bitgleich | 43/43 | 43/43 | 43/43 | 43/43 |
| darüber bitgleich | 39/39 | 39/39 | 39/39 | 39/39 |
| ohne Seed bitgleich | 2/2 | 2/2 | 2/2 | 2/2 |

**Nur kurze Anfragen wiederholen sich von selbst.** Der Lastsatz `short` enthält die 43 Anfragen aus `main` bis 2 048 Token mit Seed oder Greedy, wieder vier zugleich, zwei Serverstarts, ohne nachgespielte Auswahl:

| Lastsatz `short`, ohne Eingriff | `safe` | `fast` | `normal` | `aggressive` |
|---|---|---|---|---|
| Pläne, Ereignis für Ereignis | gleich | gleich | gleich | gleich |
| Schritte mit gleichen Drafts und Annahmen | 938/938 | 896/896 | 896/896 | 913/913 |
| bitgleiche Anfragen | 43/43 | 43/43 | 43/43 | 43/43 |

**Folge für das Paritätskriterium:** Die Blockauswahl über 2 048 Token (A6) ist die einzige Quelle der Streuung. Der Port kann exakt verglichen werden, wenn er die aufgezeichnete Auswahl der Referenz bekommt, wie schon in Phase 5. Mit mehreren Anfragen zugleich muss die Wiedergabe dann aber für den ganzen Lauf gelten, auch für den Vergleich der kurzen Anfragen.

## 4. Mehrere Anfragen: Die Referenz nimmt nicht jede Route an

Mit mehr als einer Anfrage prüft der Launcher nach dem Start, ob der KV-Cache alle Anfragen in voller Länge fasst (`launcher.sh:178-206`). Reicht er nicht, beendet er den Server mit „configured concurrency cannot be admitted by the allocated GPU KV cache“. Ohne Drafts bestanden in Phase 5 alle Routen. **Mit DFlash2 fallen auf 2×2080 Ti zehn der zwölf Kombinationen durch:**

| Route | nötige Blöcke | `safe` | `fast` | `normal` | `aggressive` |
|---|---|---|---|---|---|
| 1×1M | 499 | 538 | 538 | 527 | 520 |
| 2×524K | 542 | **539** | **537** | **508** | **500** |
| 3×300K | 522 | 539 | 536 | **505** | **496** |
| 4×262K | 628 | **538** | **520** | **499** | **492** |
| INT4 1×420K | 226 | 676 | 676 | 664 | 658 |

Fett: zu wenig, der Launcher lehnt ab. Bei einer Anfrage (1×1M, INT4) prüft er nicht; der Platz reicht. NVFP4-KV hat im Profil feste 9 Blöcke (1,03 GiB) für seine eine Anfrage. Gemessen mit `GPU_UTIL` 0,95 aus dem Profil in den Mitschnitten aus §5 und den Läufen aus §3.1. Ein zweiter Start von 4×262K in `fast` kam auf 519.

**Warum mehr Platz nötig ist als ohne Drafts:**

- Eine Anfrage mit L Token belegt ceil(L / 2 304) + 43 Blöcke: 36 für die vier Zustandsgruppen (je 2 + 7 Plätze für Drafts), einen für den QSA-Ring und 6 für das Fenster des Drafts. Die Formel trifft jede Tokenzahl in den Serverlogs, zum Beispiel 536 / 174 × 300 000 = 924 137.
- Der feste Anteil zählt je Anfrage. Vier Anfragen zahlen ihn viermal.
- Zugleich bleiben für den KV-Cache nur noch 6,1 bis 6,7 statt 7,6 GiB je Karte. Der Rest geht an den Draft und an die Schätzung für die Graphen.

**Die Graphen kosten vor allem, was die Referenz zu viel schätzt:**

| 4×262K | `fast` | `normal` | `aggressive` |
|---|---|---|---|
| geschätzt | 0,35 GiB | 0,48 GiB | 0,57 GiB |
| belegt | 0,13 GiB | 0,05 GiB | 0,13 GiB |

**Folge für den Port.** Der Port misst seine Blockzahl selbst. In Phase 5 brauchte er außerhalb des KV-Cache 0,66 GiB weniger als die Referenz, das wären hier rund 53 Blöcke. Reserviert er Platz für Prompt-Logprobs wie heute, ist der Vorsprung aufgebraucht (BEFUND-PHASE5 §11.3). Was mit DFlash2 übrig bleibt, ist nicht gemessen. Hochgerechnet:

- 4×262K passt auch dann nicht: 628 Blöcke sind 7,76 GiB, der größte Cache der Referenz hat 6,66 GiB.
- 2×524K und die beiden abgelehnten Modi von 3×300K liegen im Bereich des Vorsprungs: Es fehlen 3 bis 42 Blöcke.

Der Port prüft solche Starts wie der Launcher, mit seiner eigenen Blockzahl (Entscheidung 1 in §7).

**Für die Messungen dieses Bausteins** ist die Prüfung in der Paritätskopie abgeschaltet (`RUSTPORT_ALLOW_TIGHT_KV=1`). Die Engine selbst nimmt den kleineren Cache an; passt eine Anfrage nicht, wartet sie oder wird verdrängt.

## 5. Mitschnitte, Rezepte und Kernel

Je zugelassener Kombination aus Route und Modus ein Mitschnitt mit DFlash2 (`kernels-aot/capture/capture.sh`), zusammen 21: 17 neue Kombinationen mit allen Phasen und viermal 1×1M mit einem kürzeren Satz, weil dort nur die Humming-Tabellen fehlten. Aus alten und neuen Mitschnitten zusammen ist je Route ein Rezept entstanden, das alle Modi enthält:

| Route | Mitschnitte | Spezialisierungen vorher → jetzt | davon nur `fast` | Vollbau, Varianten |
|---|---|---|---|---|
| 1×1M | c17, c22, c27, c32 | 297 → 304 | 92 | 8 445 |
| 2×524K | c15, c20, c25, c30 | 136 → 323 | 104 | 8 499 |
| 3×300K | c14, c19, c24, c29 | 136 → 339 | 98 | 8 549 |
| 4×262K | c13, c18, c23, c28 | 131 → 309 | 94 | 8 488 |
| INT4 1×420K | c16, c21, c26, c31 | 123 → 305 | 92 | 8 446 |
| NVFP4-KV 1×208K | c12 (nur `fast`) | 114 → 315 | 201 ¹ | 12 544 |

¹ NVFP4-KV hat keinen anderen DFlash2-Modus; hier zählen alle Varianten, die `parity` nicht hat.

- **Alle erfassten Varianten sind byte-gleich zur Referenz nachgebaut**, Triton und Humming.
- **Jede gebaute Variante wird gefunden:** Der Test `triton_cache` wählt auf jeder Route jede erreichbare Variante mit ihren eigenen Argumenten.
- **Die Aufzählung greift:** Auf 1×1M kamen sieben Varianten dazu, die `enumerate.py` alle schon ergänzt hatte. Der Vollbau blieb derselbe.
- **Kein alter Bau verliert etwas:** Alle Varianten aus Phase 1 bis 5 sind in den neuen byte-gleich enthalten.
- **Fehler in den Mitschnitten** gibt es nur, wo die Referenz selbst ablehnt: `min_p` und `logit_bias` mit HTTP 400.
- **Dieselben 84 Kernel** decken alle FP8-KV-Routen ab. NVFP4-KV kommt mit 81 aus, zwei davon hat sonst keine Route.
- **Regeln:** Die fünf übrigen Routen haben jetzt dieselben vier Regeln in `rules.json` wie 1×1M. Für NVFP4-KV kommt eine fünfte dazu (`_unpack_rows`).
- **Humming:** Kernel und Dispatch-Tabellen sind in allen Modi dieselben.

**`normal` und `aggressive` brauchen kaum eigene Varianten.** Auf den Routen mit mehreren Anfragen sind es gegenüber `safe` höchstens drei, wenn man den Sonderfall der Blockzahl im nächsten Absatz abzieht. Zwei davon löst der volle Graph aus (PLE-Faltung mit dichten Zustandsindizes). Mit einer Anfrage (1×1M, INT4) sind es 16 bis 21, vor allem für andere Zeilenzahlen der QSA-Kernel.

**Die Blockzahl wählt mit.** Triton spezialisiert die QSA-Kernel darauf, ob die KV-Blockzahl durch 16 teilbar ist. Auf 3×300K hatte `aggressive` zufällig 496 Blöcke und damit 21 Varianten, die sonst kein Lauf hat. 2×524K, 4×262K und INT4 haben nur die Varianten für nicht teilbare Zahlen. Der Port rundet eine gemessene Zahl deshalb schon seit Phase 5 ab. Für die feste Zahl der Paritätsläufe gilt dasselbe (§6).

**Der Port läuft mit den neuen Bauten wie vorher.** Am 2026-12-24 auf ki-rig: 194 GPU-Tests (`vllm-sys`, `vllm-model`, `vllm-runner`) und 169 Tests ohne GPU bestanden, keiner übersprungen, `clippy -D warnings` und `fmt --check` sauber. Das ist derselbe Umfang wie beim Abschluss der Phase 5. Rust-Code hat Baustein 1 nicht geändert.

## 6. Feste Blockzahl für die Paritätsläufe

Wie in Phase 5 bekommen Port und Referenz dieselbe Blockzahl über `--kv-cache-memory-bytes`. Sonst fallen Präfix-Treffer und Verdrängungen verschieden aus. Ein Block hat mit DFlash2 2 304 Token und auf den FP8-KV-Routen 13 271 040 Byte je Rang.

| Route | nötig für eine Anfrage in voller Länge | kleinste gemessene Zahl der vier Modi | fest |
|---|---|---|---|
| 1×1M | 499 | 520 | **510** |
| 2×524K | 271 | 500 | **399** |
| 3×300K | 174 | 496 | **399** |
| 4×262K | 157 | 492 | **399** |
| INT4 1×420K | 226 | 658 | **399** |
| NVFP4-KV 1×208K | – (eigene Blockgröße) | 9 | **9**, aus dem Profil |

- **Eine Zahl für alle Modi:** Sie liegt unter der kleinsten gemessenen, sonst müsste jeder Modus eine eigene bekommen.
- **Kein Vielfaches von 16**, wegen der Kernel-Varianten (§5).
- **Platz für Prompt-Logprobs:** 4×262K lief mit 400 Blöcken in allen vier Modi mit dem ganzen Lastsatz durch, mit vollen Prompt-Logprobs. 1×1M lässt nur 10 Blöcke Abstand.
- **Geprüft mit 399:** 3×300K und 2×524K in `fast` mit demselben Lastsatz, je 84 von 84 Anfragen beantwortet, keine Verdrängung (1 721 und 2 546 Schritte).
- `run_engine.sh` nimmt mit DFlash2 jetzt 399 als Vorgabe. Die Skripte für HTTP und Bilder rechnen noch mit Blöcken zu 2 112 Token; das ändert Baustein 9.

Ob der Port in `fast` neben seinen Graphen auf 510 Blöcke kommt, ist nicht gemessen. Das zeigt sich in Baustein 11.

## 7. Entscheidungen des Nutzers

**Der Nutzer hat am 2026-12-24 beide Vorschläge übernommen.** Im Plan stehen sie als Entscheidungen zu Frage 8 und 9 ([PLAN-PHASE6.md](PLAN-PHASE6.md) §9).

1. **Routen, deren Start der Launcher der Referenz mit DFlash2 ablehnt** (§4: 4×262K und 2×524K in allen Modi, 3×300K in `normal` und `aggressive`).
   - *Vorschlag:* Der Port prüft wie der Launcher, mit seiner eigenen Blockzahl, und lehnt ab, was nicht passt. Damit übernimmt er den Stand der Referenz, und eine Route startet nur dort zusätzlich, wo der Port wirklich genug Blöcke hat. Die Paritätsläufe bleiben wie freigegeben, mit fester Blockzahl und abgeschalteter Prüfung. Sie prüfen die Wege für zwei bis vier Anfragen.
   - *Alternative:* Die abgelehnten Kombinationen entfallen in Phase 6. Mehrere Anfragen mit DFlash2 prüft dann nur 3×300K in `fast` und `safe`. Das spart Paritätsläufe, lässt aber Schritte mit vier Anfragen ungeprüft.
2. **Paritätskriterium mit mehreren Anfragen zugleich** (§3.4). Das freigegebene Kriterium verlangt bis 2 048 Token exakte Gleichheit. Neben langen Anfragen hält das die Referenz selbst nicht ein.
   - *Vorschlag:* Verglichen wird der ganze Lauf mit nachgespielter Blockauswahl, und zwar exakt: Pläne, Drafts, Annahmen, Token und Logprobs, bei jeder Länge. Dazu kommt ein Lauf nur mit kurzen Anfragen, ebenfalls exakt und ohne Eingriff. Das ist strenger als die Streuung nach A6.
   - *Alternative:* Mit mehreren Anfragen gilt nur die Streuung der Referenz. Das ist einfacher, verdeckt aber Fehler im Scheduler.

Für eine Anfrage zur Zeit gilt das freigegebene Kriterium unverändert (§3.1).

## 8. Probe zu den CUDA-Graphen (Baustein 2)

**Ergebnis:** Der Port kann CUDA-Graphen aufnehmen und abspielen, auch mit All-Reduce über zwei Ränge. Die Wiedergabe ist bitgleich mit derselben Rechnung ohne Graph. Erweiterbare Segmente bleiben eingeschaltet, nur der Speicherpool der Graphen kommt in einfache Segmente. Das kostet keine messbare Zeit und in der Probe höchstens 8 MiB je Rang, also weniger als einen KV-Block. Risiko 2 des Plans ist damit geklärt, eine Entscheidung ist nicht nötig.

### 8.1 Anbindung

- **`vllm_sys::GraphPool`** nimmt auf wie `torch.cuda.graph`: auf das Gerät warten, Allocator-Caches leeren, auf einem eigenen Stream aufnehmen. `Graph::replay` spielt ab. Scheitert die Aufnahme, kommt der Fehler zurück, und der Prozess bleibt benutzbar.
- **`TpCommunicator::graph_capture`** entspricht `CustomAllreduce.capture()`: Danach tauschen die Ränge die CUDA-IPC-Handles der Puffer aus. Das ist auch nötig, wenn der Graph die Eingaben kopiert. Ohne den Austausch greift der Kernel auf ungültige Adressen zu; die Referenz tauscht ebenfalls in jedem Fall aus.
- **`cuda::without_expandable_segments`** schaltet die Segmente vorübergehend ab, wie `non_expandable_allocations()` der Referenz.

### 8.2 Bitgleichheit

`crates/vllm-sys/tests/cuda_graph.rs` rechnet einen verkleinerten Decode-Schritt: je Schicht ein cuBLAS-Produkt in FP16, der All-Reduce und ein Triton-Kernel, am Ende ein All-Gather über NCCL. Zwei Graphen verschiedener Größe teilen sich einen Pool und laufen abwechselnd mit ungraphierten Schritten.

| Segmente im Prozess | Pool der Graphen | Eingaben des All-Reduce | Ergebnis |
|---|---|---|---|
| einfach | einfach | direkt gelesen | bitgleich |
| einfach | einfach | kopiert | bitgleich |
| erweiterbar | erweiterbar | kopiert | bitgleich |
| erweiterbar | **einfach** | **direkt gelesen** | bitgleich |
| erweiterbar | erweiterbar | direkt gelesen | nicht möglich; der Port meldet es bei der Aufnahme |

Der letzte Fall bestätigt die Vermutung des Plans: CUDA IPC kann erweiterbare Segmente nicht teilen.

### 8.3 Kosten der beiden Auswege

Gemessen am 2026-12-24 auf 2 × RTX 2080 Ti (260 W) mit `crates/vllm-sys/examples/graph_probe.rs`: 80 Schichten, also so viele All-Reduces wie ein Decode-Schritt mit 40 Schichten, 300 Runden je Prozess, die Wege im Wechsel. **Das ist ein Ersatzmodell.** Die Zeiten vergleichen die Wege und sagen nichts über Token je Sekunde.

Zeit je Schritt, Median in ms:

| Anfragen (Zeilen) | Segmente im Prozess | ohne Graph | Graph, direkt gelesen | Graph, kopiert |
|---|---|---:|---:|---:|
| 1 (8) | einfach | 3,034 | 2,899 | 3,048 |
| 1 (8) | erweiterbar | 3,023 | 2,901 | 3,052 |
| 4 (32) | einfach | 4,041 | 4,052 | 4,212 |
| 4 (32) | erweiterbar | 4,036 | 4,053 | 4,215 |

Das 10. und das 90. Perzentil liegen bei den Graphen höchstens 0,004 ms neben dem Median.

Speicher des Pools je Rang, alle Graphgrößen einer Route zusammen:

| Anfragen | Zusätzliche Zwischentensoren | erweiterbarer Pool (kopiert) | einfacher Pool (direkt gelesen) |
|---|---|---:|---:|
| 1 | keine | 2 MiB | 4 MiB |
| 1 | künstlich, 1,5 bis 25 MiB | 42 MiB | 50 MiB |
| 4 | keine | 4 MiB | 6 MiB |
| 4 | künstlich, 6 bis 102 MiB | 124 MiB | 128 MiB |

- **Kopieren kostet 0,15 bis 0,16 ms je Schritt**, knapp 2 µs je All-Reduce. Ein Schritt der Referenz in `fast` dauert im Durchsatz-Benchmark rund 19 ms (eigene Rechnung: 259 Graph-Starts auf 1 024 Token, also je Schritt zwei Graphen und knapp 8 Token, bei 412,7 Token/s). Das wären etwa 0,8 %, fast der ganze Abstand von 1 %, den das Durchsatzziel zulässt.
- **Der einfache Pool kostet 2 bis 8 MiB mehr** als ein erweiterbarer. Ein KV-Block hat 12,7 MiB.
- **Wie groß der Pool des echten Modells wird, ist nicht gemessen.** Das zeigt Baustein 11, der den Graph-Speicher in die Blockzahl aufnimmt.

**Festgelegt für Teil B:** Pool in einfachen Segmenten, Eingaben direkt gelesen. So nimmt auch die Referenz auf dieser Route auf. Der kopierende Weg bleibt eingebaut und geprüft.

### 8.4 Was dabei auffiel

1. **libtorch gibt mit jedem Graphen den cuBLAS-Arbeitsspeicher seines Streams frei**, auch nach einer gescheiterten Aufnahme. Andere Graphen desselben Streams rechnen damit weiter. Das ergäbe falsche Werte ohne Fehlermeldung. Der Pool gibt seine Graphen deshalb nur alle zusammen frei.
2. **NCCL wartet beim Schließen eines Kommunikators endlos auf Graphen, die ihn benutzen.** Das Messprogramm hing daran beim Beenden. Der Pool hält die Kommunikatoren jetzt, bis seine Graphen weg sind; die Reihenfolge beim Aufräumen ist damit gleichgültig.
3. **Aufwärmen gehört auf den Aufnahme-Stream.** Sonst landet der cuBLAS-Arbeitsspeicher (8,1 MiB) im Pool, und der wächst in der Probe von 2 auf 22 MiB.
4. **Späte Modul-Ladevorgänge stören die Aufnahme nicht** (Risiko 5): Ein Rang lädt einen Kernel zwischen zwei aufgenommenen All-Reduces, die Wiedergabe ist bitgleich. Während der Aufnahme läuft auf der GPU nichts, auf das der Treiber warten müsste. Für Schritte ohne Graph gilt das nicht, dort bleibt es beim Vorabladen.
5. **Speicher für den ersten Start eines Kernels** holt der Treiber erst am Ende der Aufnahme. Reicht er nicht, scheitert sie mit einer klaren Meldung. Den Allocator-Cache leert der Shim während einer Aufnahme nicht mehr, das geht dort nicht.

### 8.5 Prüfung

Am 2026-12-24 auf ki-rig: 197 GPU-Tests (`vllm-sys`, `vllm-model`, `vllm-runner`) und 169 Tests ohne GPU bestanden, keiner übersprungen, `clippy -D warnings` und `fmt --check` sauber. Drei Tests sind neu. Das Modell selbst nutzt die Graphen noch nicht; das folgt in Teil B.

## 9. KV-Layout und Block-Manager (Baustein 3)

**Ergebnis:** Der Port legt den KV-Cache mit DFlash2 auf allen Routen für zwei Karten genauso an wie die Referenz. Sein Block-Manager trifft bei denselben Lasten jede Entscheidung gleich. Rechnen kann der Port damit noch nicht: Der Runner lehnt ein Layout mit Draft ab, bis Draft-Modell und Schritt da sind (Bausteine 5 bis 8).

### 9.1 Layout

| | ohne Drafts | mit DFlash2 |
|---|---:|---:|
| Token je Block | 2 112 | 2 304 |
| Zeilen im Ring des Indexers | 4 | 12 |
| Zeilen im Conv-Zustand, GDN / PLE | 3 / 9 | 10 / 16 |
| Blöcke je Anfrage und Zustandsgruppe, mit Präfix-Caching | 2 | 9 |
| ohne Präfix-Caching | 1 | 8 |
| Draft-Gruppe (5 Schichten, Fenster 2 048 Token) | – | höchstens 6 Blöcke, NVFP4-KV 4 |

Eine Anfrage voller Länge braucht im gemeinsamen Pool ⌈Länge / 2 304⌉ + 43 Blöcke: 157 auf 4×262K, 174 auf 3×300K, 271 auf 2×524K, 499 auf 1×1M und 226 auf INT4 1×420K. NVFP4-KV hat je Gruppe einen eigenen Pool.

`crates/vllm-runner/tests/kv_draft.rs` vergleicht mit dem Plan der Referenz: Gruppen, Seitengrößen, Blockzahlen, den Versatz aller 66 Schicht-Caches und die Einstellungen, die der Scheduler daraus bekommt.

### 9.2 Block-Manager

- **Gleitendes Fenster:** Die Draft-Gruppe gibt Blöcke frei, sobald das Fenster sie verlassen hat. Ein Präfix-Treffer braucht dort nur den letzten Block vor der Trefferstelle. Bei der Aufnahme einer Anfrage zählen für diese Gruppe höchstens die Blöcke aus der Tabelle (Fenster plus Token im Flug), nicht der ganze Prompt.
- **Zusatzblöcke:** Jede Zustandsgruppe hält hinter ihrem Zustand sieben weitere Blöcke, einen je Draft. Rückt der Zustand einen Block weiter, nimmt er den ersten davon, und hinten kommt ein neuer dazu.

### 9.3 Goldens

Lauf `p6-kv-manager` vom 2026-12-24: Scheduler und Manager der Referenz auf der CPU, mit sieben Drafts je Schritt und vorgegebenen Annahmen. Der Port wiederholt jeden Aufruf und vergleicht Ergebnis, freie Blöcke, Reihenfolge der freien Blöcke und Zustand jeder Gruppe.

| | Phase 5, ohne Drafts | Phase 6, mit DFlash2 |
|---|---:|---:|
| Routen / Lasten | 5 / 40 | 10 / 239 |
| Aufrufe des Managers | 16 768 | 185 524 |
| Vergleiche des ganzen Zustands | 2 135 | 24 006 |
| Präfix-Treffer | 63 | 679 |
| abgelehnte Zuteilungen | 5 | 3 005 |
| Verdrängungen | 2 | 84 |

**Alles gleich.** Zwei der zehn Routen sind 1×1M mit 9 216 und 23 040 Token je Schritt. Das ist kein Profil der Referenz, sondern dient nur der Prüfung (§9.4).

### 9.4 Was dabei auffiel

1. **Der Port zählte auf den Routen mit Präfix-Caching zu wenig Blöcke je Anfrage**, auch schon in Phase 5: einen statt zwei je Zustandsgruppe, zusammen vier. Betroffen war nur die Prüfung beim Start, ob eine Anfrage voller Länge in den Pool passt. Sie zählt jetzt wie die Referenz.
2. **Die ersten Goldens übersahen drei von zehn absichtlich eingebauten Fehlern.** Dafür kamen Lasten genau an der Fensterkante und die zwei Routen mit größeren Schritten dazu. Die Gegenprobe mit 13 Fehlern findet jetzt alle, elf davon in den Goldens. Zwei zeigen sich nur in einem Unit-Test: Sie betreffen einen Präfix-Treffer der Draft-Gruppe, hinter dem Blöcke schon verdrängt sind. Das kam in keiner Last vor.
3. **Zusatzblöcke wandern auf den Routen nie.** Das geschieht nur, wenn ein Schritt zwei Blockgrenzen auf einmal nimmt. Mit 4 096 Token je Schritt kommt das nicht vor, weil die Stücke eines Prompts an Blockgrenzen enden. Eingebaut ist es trotzdem, für größere Werte von `MAX_NUM_BATCHED_TOKENS`.
4. **Noch nicht gegen die Referenz geprüft** ist, welche Bytes der Port beim Nullen neuer Draft-Blöcke löscht. Das folgt der Referenz nach Code; der Vergleich kommt mit den Paritätsläufen in Baustein 9.

### 9.5 Prüfung

Am 2026-12-24 auf ki-rig: 199 GPU-Tests (`vllm-sys`, `vllm-model`, `vllm-runner`) und 173 Tests ohne GPU bestanden, keiner übersprungen, `clippy -D warnings` und `fmt --check` sauber. Sechs Tests sind neu. Die Goldens aus Phase 5 bestehen unverändert.

## 10. Scheduler (Baustein 4)

**Ergebnis:** Der Scheduler des Ports plant mit DFlash2 auf allen Routen für zwei Karten Schritt für Schritt dasselbe wie die Referenz. Geprüft ist er mit vorgegebenen Annahmen auf der CPU. Drafts erzeugen und prüfen kann der Port noch nicht: Die Engine lehnt einen Plan mit Drafts ab, und die Routen laufen weiter ohne (Bausteine 5 bis 8).

### 10.1 Was der Scheduler jetzt tut

- **Platzhalter:** Eine laufende Anfrage bekommt je Schritt acht Zeilen, eine für das letzte Token und sieben für die Drafts. Geplant wird, als würden alle angenommen.
- **Rücknahme:** Kommt die Ausgabe zurück, zieht der Scheduler die abgelehnten Drafts wieder ab. Der nächste Schritt ist dann schon geplant; seine Zahlen sind Obergrenzen, die der Worker berichtigt.
- **Auffüllen auf 8:** Eine wartende Anfrage mit nur einem offenen Token bekommt ebenfalls acht Zeilen, wenn sie zu laufenden Anfragen stößt oder einen Präfix-Treffer hat. Das unterbleibt, solange eine laufende Anfrage noch im Prefill ist und wenn die Zeilen nicht mehr in die Kontextlänge passen. Reicht das Budget des Schritts nicht, wartet sie.
- **Verdrängung mit Ausgabe im Flug:** Die Anfrage beginnt von vorn und verliert ihre Drafts. Die Token des Schritts, der noch unterwegs ist, bekommt der Client trotzdem, und ein Stopp darin beendet die Anfrage.
- **Schwelle:** `dflash_long_prefill_token_threshold` gibt den Wert des Launchers: 2 560 ab zwei Anfragen, 512 ab TP4, keine Schwelle bei einer Anfrage. Der Server setzt ihn erst in Baustein 8 selbst; bis dahin gibt es nur `--long-prefill-token-threshold`.
- **Zähler:** Schritte mit Drafts, geprüfte und angenommene Drafts, auch je Position, insgesamt und je Anfrage. `/metrics` und die Antwort zeigen sie ab Baustein 8.

### 10.2 Goldens

Läufe `p6-scheduler` und `p6-scheduler-images` vom 2026-12-24. Der Scheduler der Referenz läuft auf der CPU mit zwei Schritten im Flug; ein nachgestellter Worker nimmt je Schritt eine vorgegebene Zahl von Drafts an. Der Port plant jeden Schritt selbst. Verglichen werden Plan, Ausgaben, Zustand jeder Anfrage, freie Blöcke und alle Zähler.

| | Phase 5, ohne Drafts | mit DFlash2 | Bilder mit DFlash2 |
|---|---:|---:|---:|
| Routen / Lasten | 7 / 235 | 10 / 2 331 | 5 / 177 |
| Schritte | 32 628 | 145 444 | 16 827 |
| verglichene Ereignisse | 67 646 | 311 247 | 36 246 |
| Verdrängungen | 141 | 1 991 | 12 |
| Stopp in der Ausgabe eines verdrängten Schritts | 0 | 51 | 0 |
| auf acht Zeilen aufgefüllte Anfragen | – | 389 | 0 |
| Schritte mit gekürzten Drafts (Kontextende) | – | 324 | 0 |

**Alles gleich.** In den Textlasten prüften die Schritte zusammen 1 010 251 Drafts, davon wurden 413 563 angenommen. Zwei der zehn Routen, 4×16 136 und 4×16 137 Token, sind keine Profile der Referenz: Zwischen diesen beiden Längen liegt die Grenze, ab der eine Anfrage nicht mehr aufgefüllt wird.

### 10.3 Was dabei auffiel

1. **Bilder kommen mit DFlash2 ein Token früher dran.** Das Draft-Modell liest das Token hinter dem Schritt. Beginnt dort ein Bild, rechnet die Referenz es schon in diesem Schritt. Ist kein Platz dafür, läuft der Schritt unverändert, und der Draft liest an dieser Stelle die gewöhnliche Token-Einbettung (wichtig für Baustein 6).
2. **Die Referenz lässt das Draft-Modell aus, wenn niemand die Drafts braucht:** bei Prefill-Stücken vor dem Ende und vor dem letzten Token wegen `max_tokens`. Der Plan sagt das mit `skip_drafts`; Baustein 8 muss es auswerten.
3. **Freigabe von Bildern:** Die Referenz geht die Bilder einer Anfrage in der Reihenfolge eines Python-Sets durch. Ab neun Bildern in einer Anfrage kann sie von der im Prompt abweichen, und davon hängt ab, welche Einbettung ein voller Cache zuerst verdrängt. BEFUND-PHASE5 §19.6 führte das als Abweichung ohne sichtbare Folge; hier wurde sie sichtbar. Der Port bildet die Reihenfolge jetzt nach (`py_set.rs`, geprüft mit 200 000 Schritten gegen das Python 3.12 des Images).
4. **Nicht festgelegt** ist die Reihenfolge, wenn im selben Schritt mehrere Anfragen an einem widersprüchlichen Bild scheitern: Die Referenz würfelt sie je Prozess neu aus. Der Test vergleicht diese Meldungen ohne Reihenfolge.

### 10.4 Eingebaute Fehler

32 absichtlich eingebaute Fehler, jeder für sich in einer Kopie des Schedulers: 30 fallen auf, alle in den Vergleichen mit der Referenz oder im Test zur Zahl der laufenden Anfragen. Zwei bleiben ohne Wirkung, weil es die Lage nicht gibt:

- **Gekürzte Token einer veralteten Ausgabe zurücknehmen:** Nach der Verdrängung stehen die Zähler der Anfrage schon auf null.
- **Auffüllung nach einer Kürzung an der Blockgrenze behalten:** Aufgefüllt wird nur ein einzelnes Token am Anfang oder hinter einem Treffer, und Treffer enden an Blockgrenzen. Acht Zeilen von dort erreichen keine Grenze.

Im ersten Durchgang überlebten drei weitere. Ein Fehler war so gebaut, dass er nichts ändern konnte, und ist durch einen schärferen ersetzt. Für einen zweiten lief der zuständige Test nicht mit. Der dritte zeigte eine überflüssige Bedingung im Port; sie ist entfernt, und ein Fehler an derselben Stelle fällt jetzt auf.

### 10.5 Prüfung

Am 2026-12-24 auf ki-rig: 200 GPU-Tests (`vllm-sys`, `vllm-model`, `vllm-runner`) und 181 Tests ohne GPU bestanden, keiner übersprungen, `clippy -D warnings` und `fmt --check` sauber. Neun Tests sind neu. Nach dem GPU-Lauf änderte sich noch eine Schleife in `py_set.rs` (nur Schreibweise, Hinweis von `clippy`); danach liefen alle Tests ohne GPU und der GPU-Test mit Bildern noch einmal.

Die Goldens aus Phase 5 bestehen weiter. Ohne Drafts schreibt der geänderte Generator für 4×262K dieselben Lasten und Ereignisse wie damals (74 Dateien; neu sind nur Zähler und Konfigurationsfelder).
