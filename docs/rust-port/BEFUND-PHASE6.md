# Befund Phase 6 – DFlash2, CUDA-Graphen, Startmodi

Rust-Port von vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
basierend auf Upstream-vLLM. Lizenz: Apache-2.0.

Stand: 2026-12-27. Baustein 1 (Inventur) steht in §1 bis §7, Baustein 2 (Probe zu den Graphen) in §8, Baustein 3 (KV-Layout und Block-Manager) in §9, Baustein 4 (Scheduler) in §10, Baustein 5 (Zielmodell mit acht Token je Anfrage) in §11, Baustein 6 (Draft-Modell) in §12, Baustein 7 (Rejection-Sampler) in §13, Baustein 8 (Runner, Engine und Frontend) in §14, Baustein 9 (Parität in `safe`) in §15, Baustein 10 (Schritt mit festen Adressen) in §16, Baustein 11 (volle Graphen) in §17, Baustein 12 (Prefill-Wege von `fast`) in §18, Baustein 13 (All-Reduce über PCIe-IPC) in §19, Baustein 14 (Warten ohne Dauerlast) in §20, Baustein 15 (Parität in `fast`) in §21, Baustein 16 (unterbrochene Graphen) in §22, Baustein 17 (Parität in `normal` und `aggressive`) in §23, Baustein 18 (Leistungstest und Host-Zielwerte) in §24. Plan und Entscheidungen stehen in [PLAN-PHASE6.md](PLAN-PHASE6.md).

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

Baustein 5 ergänzte je 12 Varianten auf 2×524K, 3×300K und 4×262K (jetzt 8 511, 8 561 und 8 500) und 15 auf NVFP4-KV (12 559), siehe §11.3. Baustein 7 ergänzte alle sechs Rezepte, siehe §13.3.

- **Alle erfassten Varianten sind byte-gleich zur Referenz nachgebaut**, Triton und Humming.
- **Jede gebaute Variante wird gefunden:** Der Test `triton_cache` wählt auf jeder Route jede erreichbare Variante mit ihren eigenen Argumenten.
- **Die Aufzählung greift:** Auf 1×1M kamen sieben Varianten dazu, die `enumerate.py` alle schon ergänzt hatte. Der Vollbau blieb derselbe.
- **Kein alter Bau verliert etwas:** Alle Varianten aus Phase 1 bis 5 sind in den neuen byte-gleich enthalten.
- **Fehler in den Mitschnitten** gibt es nur, wo die Referenz selbst ablehnt: `min_p` und `logit_bias` mit HTTP 400.
- **Dieselben 84 Kernel** decken alle FP8-KV-Routen ab. NVFP4-KV kommt mit 81 aus, zwei davon hat sonst keine Route.
- **Regeln:** Die fünf übrigen Routen haben jetzt dieselben vier Regeln in `rules.json` wie 1×1M. Für NVFP4-KV kommt eine fünfte dazu (`_unpack_rows`), seit Baustein 5 eine sechste nur für die Parität.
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

Der Port kommt in `fast` neben seinen Graphen auf 1×1M auf 559 Blöcke, also weit über 510 (Baustein 11, §17.4).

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

## 11. Zielmodell mit acht Token je Anfrage (Baustein 5)

**Ergebnis:** Das Zielmodell prüft sieben Drafts je Anfrage und Schritt bitgenau wie die Referenz in `safe`, auch über Blockgrenzen. Die Drafts und die angenommenen Token kommen dabei aus Aufnahmen der Referenz. Erzeugen kann der Port sie erst mit Draft-Modell und Sampler (Bausteine 6 und 7); bis Baustein 8 lehnt die Engine einen Plan mit Drafts weiter ab.

### 11.1 Was neu ist

- **Zustände je Token:** GDN und PLE legen für jede decodierende Anfrage den Zustand nach jedem der bis zu acht Token ab. Der nächste Schritt beginnt bei dem Zustand hinter dem letzten angenommenen Token. Die Zahl der angenommenen Token steht je Platz auf der GPU.
- **Nachkopie:** Endet oder überschreitet eine Anfrage mit den angenommenen Token einen Block, kopiert der Port den Zustand genau an der Grenze in den Block, der dort endet. Die Kopie vor dem Schritt (seit Phase 5) berücksichtigt jetzt ebenfalls die angenommenen Token.
- **QSA und Indexer:** Bis zu acht Token zählen als Decode. Die Länge der Anfrage kommt vom Scheduler und ist eine Obergrenze, weil er alle Drafts als angenommen plant.
- **Reihenfolge im Schritt:** Anfragen mit Drafts zuerst, dann die übrigen mit acht Token, dann nach Länge.
- **Fünf Zwischenzustände:** Das Textmodell gibt die Eingaben der Schichten 20, 24, 28, 32 und 36 für das Draft-Modell mit aus.
- **`Runner::verify_given`** rechnet einen Schritt mit vorgegebenen Drafts und angenommenen Token. Die Tests nutzen es; im Betrieb ruft es niemand auf.

### 11.2 Goldens

Fünf Aufnahmen vom 2026-12-24, alle in `safe` mit DFlash2: vier auf 4×262K mit 399 Blöcken, eine auf NVFP4-KV 1×208K mit der Kopie der Referenz, die dort `safe` zulässt. Je Schritt und Rang verglichen:

- die Logits aller acht Zeilen, die Ausgabe des Textmodells und die fünf Zwischenzustände; in `spec-short` und `spec-alone` jede Modulausgabe;
- Platz, berechnete und angenommene Token und Zustandsspalte jeder Anfrage;
- die GDN- und PLE-Zustände, von denen der nächste Schritt ausgeht, und die an einer Blockgrenze, als SHA-256.

| Szenario | Anfragen | Schritte | angenommene Drafts | Zustände je Rang | Was es abdeckt |
|---|---:|---:|---:|---:|---|
| `spec-short` | 5 | 14 | 72 von 210 | 1 054 | kurze Prompts, einer aus einem Token |
| `spec-medium` | 4 | 12 | 47 von 154 | 806 | Drafts neben Prefills von 1 500 Token |
| `spec-blocks` | 8 | 23 | 93 von 378 | 2 170 | jede Anfrage passiert ein Blockende, jede aus einem anderen Abstand |
| `spec-prefix` | 4 | 24 | 31 von 196 | 1 209 | Prefill-Stücke, letztes Stück aus einem Token |
| `spec-hit` | 3 | 18 | 38 von 91 | 651 | Start von einem Zustand aus dem Präfix-Cache |
| `spec-slots` | 4 | 50 | 181 von 448 | 2 108 | auf acht Zeilen aufgefüllte Anfragen in einem benutzten Platz |
| `spec-mixed` | 4 | 21 | 136 von 287 | 1 581 | ein und acht Token lange Prompts neben einem Prefill von 9 000 Token |
| `spec-alone` | 2 | 9 | 46 von 49 | 279 | NVFP4-KV, kurz |
| `spec-alone-long` | 1 | 11 | 24 von 63 | 341 | NVFP4-KV, 2 290 Token |

**Alles gleich.** Der Port bekommt dabei die aufgezeichnete Blockauswahl der Referenz, weil sie sich ab 2 048 Token nicht wiederholt (§3). Nur in `spec-medium` wählt er selbst.

**Der gezielte Test zur Blockgrenze** prüft die Kopien allein, ohne Modell und ohne Referenz. Für jede Zahl angenommener Token von 1 bis 8 und jede Lage der Grenze darin vergleicht er den ganzen KV-Puffer mit einer Kopie, die der Host nach der Regel der Referenz ausführt. Das sind 43 Fälle, in denen die angenommenen Token die Grenze erreichen, und 3, in denen sie es nicht tun. Dazu kommt die Kopie vor dem Schritt für jede Zahl angenommener Token.

### 11.3 Was dabei auffiel

1. **Die Referenz liest Positionen hinter dem Prompt aus einem alten Puffer.** Füllt der Scheduler eine Anfrage mit einem offenen Token auf acht Zeilen auf, liegen sieben Zeilen hinter dem Prompt. Ihre Positionen liest die Referenz aus dem Puffer des Platzes, und den löscht niemand: Dort stehen die Positionen eines früheren, längeren Prompts, auf einem frischen Platz Nullen. Der Port zählte zuerst einfach weiter und wich in `spec-short` ab Schritt 2 ab. Er bildet den Puffer jetzt nach (`SlotPositions` in `rope.rs`); `spec-slots` prüft einen benutzten Platz.
2. **Bei einem Prompt aus einem Token gehen die sieben Platzhalter in den Zustand ein.** Stößt so eine Anfrage zu laufenden, rechnet die Referenz sie als Prefill von acht Token, und GDN und PLE behalten den Zustand nach dem letzten Platzhalter. Zusammen mit Punkt 1 hängt die Antwort damit davon ab, ob die Anfrage allein startet und wer den Platz vorher hatte. Das ist das Verhalten der Referenz; der Port übernimmt es und repariert nichts.
3. **Ein Zustand an einer Blockgrenze mitten in der Ausgabe kommt nicht in den Präfix-Cache.** Die Referenz kopiert ihn zwar, der Block-Manager merkt sich mit der Einstellung der Routen aber nur Zustände am Ende eines Prompts. In `spec-prefix` beginnt die Fortsetzung einer Antwort deshalb von vorn; in `spec-hit` trifft erst die dritte Anfrage, bei Token 4 608 aus dem Prompt der zweiten.
4. **Auf den Routen für mehrere Anfragen fehlte ein Kernel.** Trifft ein Prompt aus einem Token ein, während eine Anfrage im Prefill ist, füllt der Scheduler ihn nicht auf. Prüft im selben Schritt noch jemand Drafts, rechnet die Referenz ihn mit einer eigenen Variante der PLE-Faltung. Kein Mitschnitt hatte diese Lage, deshalb fehlte die Variante in den Rezepten. Die Referenz übersetzt sie bei Bedarf, der Port wäre mit einem Fehler stehen geblieben. Eine neue Regel ergänzt sie auf 2×524K, 3×300K und 4×262K (je 12 Varianten mehr, alle bisherigen byte-gleich); `spec-mixed` prüft sie auf 4×262K. Ohne DFlash2 tritt der Fall nicht ein. Ob weitere seltene Lagen einen ungebauten Kernel brauchen, ist damit nicht ausgeschlossen.
5. **NVFP4-KV brauchte 15 weitere Kernel-Varianten.** Der Launcher lässt die Route nur in `fast` zu, und dort kommen sie nicht vor. In `safe` teilt die QSA einen Schritt ab 25 Zeilen anders auf. Die Varianten dienen nur der Parität; die übrigen 12 544 sind unverändert.

### 11.4 Eingebaute Fehler

30 absichtlich eingebaute Fehler, jeder für sich in einer Kopie des Ports: 27 fallen auf. Drei bleiben ohne Wirkung, weil sie auf den Routen in `safe` kein Ergebnis ändern:

- **Länge der Anfrage nach dem eigenen Stand statt nach dem Plan des Schedulers:** Beide liegen höchstens sieben Token auseinander. In `safe` hängen davon nur die Breite eines Puffers und die Teilung langer Prefills über die Ränge ab, nicht das Ergebnis. In `fast` wählt die Länge auch zwischen kurzem und langem Prefill; dort muss der Wert vom Scheduler kommen (Baustein 12).
- **Prefill-Einstellung der QSA schon ab zwei Token:** Sie ändert erst etwas, wenn Zeilen mal KV-Köpfe über 2 048 liegen. Hat jede Anfrage höchstens acht Token, sind es höchstens 32 Zeilen.
- **PLE rechnet einen Prompt aus einem Token als Prefill statt als Decode:** Das Ergebnis ist bitgleich. Die Aufnahme dafür (`spec-mixed`) deckte aber den fehlenden Kernel auf (§11.3, Punkt 4).

Im ersten Durchgang überlebten drei weitere, weil der zuständige Test nicht mitlief. Mit ihm fallen sie auf.

### 11.5 Prüfung

Am 2026-12-24 auf ki-rig: 208 GPU-Tests (`vllm-sys`, `vllm-model`, `vllm-runner`) und 181 Tests ohne GPU bestanden, keiner übersprungen. Danach kamen `spec-mixed` mit einem weiteren GPU-Test und die ergänzten Kernel-Sätze dazu. Damit liefen die sieben Tests in `drafts.rs`, der Test `triton_cache` je Route, `clippy -D warnings` und `fmt --check` noch einmal, alle sauber. Neun Tests sind neu.

Noch offen:

- Die Aufnahmen decken 4×262K und NVFP4-KV ab. Die übrigen Routen folgen mit den Paritätsläufen in Baustein 9, ebenso Bilder neben Drafts.
- Ein selbst gemessener KV-Pool mit Draft-Modell wird abgelehnt, bis der Profil-Lauf das Draft-Modell enthält (Baustein 8). Feste Blockzahlen gehen.

## 12. Draft-Modell (Baustein 6)

**Ergebnis:** Das Draft-Modell rechnet jeden aufgezeichneten Schritt bitgenau wie die Referenz in `safe`, mit den Kernel-Sätzen aller sechs Routen für zwei Karten. Es läuft bisher nur in Tests, ohne das Zielmodell: Was das Zielmodell je Schritt hinterlässt, kommt aus Aufnahmen. Verbunden werden beide in Baustein 8, nachdem Baustein 7 den Sampler liefert, der Drafts annimmt oder verwirft.

### 12.1 Was neu ist

Alles liegt in `vllm-model/src/dflash/`:

- **Gewichte:** Der Port lädt den Draft-Checkpoint `Qwen4-35B-A3B-Dflash2` (BF16, fünf Schichten) als FP16 und teilt Attention und MLP auf die Ränge auf. Einbettung und Ausgabekopf sind die des Zielmodells. Einen Checkpoint mit eigenen lehnt er ab, ebenso jede Einstellung, für die die Referenz einen anderen Weg nähme.
- **SM75-Variante:** Die Schichten rechnen in FP16 auf verkleinerten Werten, der Reststrom bleibt in FP32. Das MLP gibt jeder Zeile einen eigenen Maßstab, den beide Ränge vor dem Aufsummieren abgleichen.
- **Kontext:** Nach jedem Schritt werden die fünf Zwischenzustände des Zielmodells zu K/V aller fünf Schichten und landen im Draft-Teil des KV-Caches. Verworfene Drafts schreibt der Kernel nicht. In einem Schritt ohne Bedarf an Drafts bleibt es dabei (`DraftModel::store_context`).
- **Vorschlag:** Ein Durchlauf über acht Token je Anfrage, das letzte angenommene und sieben Masken, mit einem Fenster von 2 048 Token. Der Ausgabekopf liefert je Maske 16 Kandidaten, ein Bewertungskopf jedes Paar benachbarter Kandidaten, und die Pfadwahl nimmt je Schritt den besten Nachfolger (`DraftModel::propose`).
- **Kein Umweg über den Host:** Wie viele Drafts galten und welches Token zuletzt kam, liest der erste Kernel auf der GPU. Der Host kennt nur den Plan.

### 12.2 Goldens

Drei Aufnahmen vom 2026-12-25, alle in `safe` mit DFlash2. Der Mitschnitt legt jede Modulausgabe des Draft-Modells ab, dazu die Eingaben und die Schritte zwischen den Modulen. Der Test füttert das Draft-Modell mit dem, was das Zielmodell hinterließ, und lässt es alle Schritte der Reihe nach auf seinem eigenen KV-Cache rechnen. Ein falsch geschriebenes K oder V fällt damit in einem späteren Schritt auf.

| Szenario | Route | Schritte | angenommene Drafts | Was es abdeckt |
|---|---|---:|---:|---|
| `draft-short` | 4×262K | 14 | 72 von 210 | ein bis vier Anfragen, jede Zahl verworfener Drafts von 0 bis 7 |
| `draft-window` | 4×262K | 21 | 130 von 245 | Prompt mit 9 000 Token in Stücken, Kontext über Fenster und Block hinaus, zurückgegebene Blöcke |
| `draft-alone` | 1×1M | 11 | 44 von 56 | eine Anfrage zur Zeit, ein Schritt ohne Drafts |
| `draft-alone` | NVFP4-KV | 11 | 46 von 49 | eigener Pool je KV-Gruppe, zwei Schritte ohne Drafts |

**Alles gleich:** 6 774 Ausgaben je Rang, Bit für Bit. Dieselben Aufnahmen laufen auch mit den Kerneln und dem KV-Layout von 2×524K, 3×300K und INT4, ebenfalls bitgleich.

Dazu kommen zwei Tests auf einer GPU:

- **Gewichte:** 81 Tensoren und Schranken je Rang gegen die Referenz, als SHA-256. Dabei sind auch die Werte, die sie einmal aus den Gewichten ableitet.
- **Eingaben:** 400 erfundene Schritte gegen eine Nachbildung des Kernels auf dem Host. Sie treffen, was eine Aufnahme selten hat: Texte an der Längengrenze (117 Schritte), Kontext ohne Block (53 Anfragen) und Token des Vorschlags ohne Block (215).

### 12.3 Was dabei auffiel

1. **Kein Kernel fehlte.** Die Sätze aus Baustein 1 enthalten für alle sechs Routen, was das Draft-Modell in den Aufnahmen braucht.
2. **Neben anderen Anfragen bekommt auch ein unfertiger Prompt Vorschläge.** Rechnet eine Anfrage noch an ihrem Prompt, während eine andere decodiert, schlägt die Referenz für beide vor. Als letztes Token dient dann das nächste Token des Prompts. Der Port macht es genauso.
3. **Die Attention hat nur eine Form.** Die Referenz teilt den Kontext eines Kopfs in 16 Stücke, solange es höchstens acht Token je Anfrage und 128 Blöcke von Anfragezeilen sind. Bei vier Anfragen sind es 16 Blöcke. Darüber nähme sie eine andere Form des Kernels, die für keine Route gebaut ist; der Port lehnt das mit einer Meldung ab.

### 12.4 Eingebaute Fehler

22 absichtlich eingebaute Fehler, jeder für sich in einer Kopie des Ports: Alle fallen auf.

- 14 an Modulausgaben, die von der Referenz abweichen, oder an einem Modul, das nicht lief;
- 6 schon daran, dass es zum falschen Aufruf keinen Kernel gibt. Fünfmal steckt der Wert fest im übersetzten Kernel, zum Beispiel das Fenster von 2 048 Token; einmal ist es die Schrittweite eines Tensors, nach der Triton Varianten unterscheidet. Ob auch die Ausgaben abwichen, zeigen diese sechs Proben nicht;
- 2 an der Lage der K/V im Puffer. Beim falschen Pool bliebe das Draft-Modell in sich stimmig und überschriebe nur Zustände des Zielmodells, das in diesem Test nicht läuft. Deshalb vergleicht der Test auch die Adressen.

Die unveränderten Quellen bestehen auf demselben Weg gebaut und gestartet. Die erste Kontrolle schlug fehl, weil ihr Binary aus einem anderen Verzeichnis stammte und die Prüfsumme der FlashInfer-Bibliothek nicht passte. Kontrolle und Proben liefen danach noch einmal.

### 12.5 Prüfung

Am 2026-12-25 auf ki-rig: 219 GPU-Tests (`vllm-sys`, `vllm-model`, `vllm-runner`) und 181 Tests ohne GPU bestanden, keiner übersprungen, `clippy -D warnings` und `fmt --check` sauber. Zehn Tests sind neu. Nach dem GPU-Lauf änderten sich an vier Dateien nur die Zeilenenden; danach liefen die acht GPU-Tests des Draft-Modells, alle Tests ohne GPU, `clippy` und `fmt` noch einmal.

Noch offen:

- Eigene Aufnahmen des Draft-Modells gibt es für 4×262K, 1×1M und NVFP4-KV. Die übrigen Routen folgen mit den Paritätsläufen in Baustein 9.
- Bilder neben Drafts sind nicht geprüft, sie folgen ebenfalls in Baustein 9.
- Der Port lässt einen selbst gemessenen KV-Pool mit Draft-Modell weiter nicht zu (Baustein 8).
- Zum Durchsatz sagt dieser Baustein nichts. Gemessen ist er in §24.

## 13. Rejection-Sampler (Baustein 7)

**Ergebnis:** Der Port prüft Drafts bitgenau wie die Referenz: verarbeitete Logits, angenommene Token, Zähler und Logprobs, mit den Kernel-Sätzen aller sechs Routen für zwei Karten. Er tut das bisher nur in Tests. Runner und Engine rufen den Sampler ab Baustein 8.

Nebenbei fiel ein Fehler auf, der schon den Server aus Phase 5 traf: Eine Anfrage mit `top_logprobs: 15` beendete die Engine (§13.3).

### 13.1 Was neu ist

- **`Sampler::verify`** (`vllm-model/src/sampler/rejection.rs`) nimmt den ganzen Batch, sobald eine Anfrage Drafts hat, auch Prompt-Zeilen und Anfragen ohne Drafts. Eine Anfrage hat eine Zeile für das Token vor den Drafts und eine je Draft.
- **Sampling-Parameter je Zeile:** Jede Zeile durchläuft dieselben Stufen wie im gewöhnlichen Sampler. Penalties, gesperrte Wörter, `min_tokens` und das Denk-Budget zählen die Drafts davor als Ausgabe. Dafür trennt der Sampler jetzt zwischen dem Platz einer Anfrage und dem einer Zeile.
- **Annehmen und verwerfen:** Greedy gilt ein Draft, wenn er das Argmax seiner Zeile ist. Gesampelt entscheidet das Rauschen aus Seed und Position. Nach dem ersten verworfenen Draft zieht der Sampler aus der Zeile ohne dieses Token; gelten alle, kommt noch ein weiteres dazu.
- **Logprobs** gibt es für jede Zeile, aus den rohen Logits. `Logprobs::rows_of` nennt die Zeilen einer Anfrage.
- **Abgelehnt** werden mehr als 1 081 Zeilen in einem Schritt; die Referenz teilt sie auf. Auf den Routen sind es höchstens 32.

### 13.2 Goldens

`rust/parity/rejection_golden.py` treibt den Sampler der Referenz selbst durch 230 Fälle mit 437 Schritten. Zwei Aufnahmen vom 2026-12-25 sind byte-gleich. Abgedeckt sind:

- jeder Sampling-Parameter des Ports zusammen mit Drafts, darunter eine `min_tokens`-Grenze, ein gesperrtes Wort und ein Denk-Budget, die mitten in die Drafts fallen;
- jede Zahl angenommener Drafts von 0 bis 7, greedy und gesampelt, dazu Platzhalter am Ende eines Prompts und Prompt-Stücke;
- ein bis vier Anfragen mit verschieden vielen Drafts;
- jede Breite der Logprobs, für die es eine eigene Kernel-Variante gibt.

**Alles gleich:** 2 995 Tensoren und jede Zeile der verarbeiteten Logits (als SHA-256), Bit für Bit. Jeder Fall läuft auf jeder Route, die so viele Anfragen zulässt. Was hinter den Token einer Anfrage im Puffer steht, ist in der Referenz nicht gesetzt und wird nicht verglichen.

### 13.3 Was dabei auffiel

1. **Eine zulässige Anfrage konnte den Server beenden.** Triton übersetzt je Breite der Logprobs einen eigenen Kernel und unterscheidet dabei auch, ob die Breite durch 16 teilbar ist. Die Rezepte kannten nur, was ein Mitschnitt traf. Es fehlten:
   - 16 Spalten, also `top_logprobs: 15`;
   - `logprob_token_ids` mit einem, zwei oder mehr als vier Einträgen (zulässig sind 128);
   - `logprob_token_ids` einer Anfrage neben `top_logprobs` einer anderen.

   Die Referenz übersetzt solche Varianten bei Bedarf. Der Port findet keinen Kernel, der Schritt scheitert, und die Engine endet mit allen offenen Anfragen. Am 2026-12-25 auf 1×1M nachgestellt: Mit den Kerneln vor diesem Baustein kommt auf `logprobs: 15` HTTP 500, danach nimmt der Server nichts mehr an. Mit den neuen stimmen alle 61 Antworten von `http_answers.py` mit der Referenz überein, darunter fünf neue mit 16 Spalten und mit 1, 5 und 128 `logprob_token_ids`.
2. **Dem Rejection-Sampler fehlte eine Variante auf fünf Routen.** Eine Anfrage mit einer Temperatur ungleich 0 und 1, die `top_k` und `top_p` ausdrücklich abschaltet, braucht verarbeitete Logits, maskiert aber nichts. Nur der Mitschnitt von INT4 hatte den Fall, weil dessen `generation_config` beides nicht vorgibt. Die neue Cubin ist auf allen fünf Routen byte-gleich mit der von INT4.
3. **Neue Regeln, neue Sätze.** Eine Regel kann jetzt auch den Wert einer Ganzzahl nennen, die mit den Konstanten geht. Alle sechs Sätze sind neu gebaut. Je Satz fallen sechs Varianten weg, die kein Aufruf erreicht (etwa 32 Spalten mit einem Eintrag). Alle übrigen sind byte-gleich mit den alten, die mitgeschnittenen auch mit der Referenz:

   | Route | Varianten vorher | jetzt | neu |
   |---|---:|---:|---:|
   | 1×1M | 8 445 | 8 458 | 19 |
   | 2×524K | 8 511 | 8 690 | 185 |
   | 3×300K | 8 561 | 8 740 | 185 |
   | 4×262K | 8 500 | 8 679 | 185 |
   | INT4 1×420K | 8 446 | 8 458 | 18 |
   | NVFP4-KV 1×208K | 12 559 | 12 572 | 19 |

4. **Die übrigen Kernel des Samplers** habe ich auf Größen durchgesehen, die eine Anfrage bestimmt. Offen bleibt nur eine Variante für strukturierte Ausgabe, die der Port nicht hat.

### 13.4 Eingebaute Fehler

25 Fehler, jeder einzeln eingebaut, dazu auf jeder Karte die unveränderten Quellen als Gegenprobe. **24 fallen auf**, die Gegenproben bestehen. Beispiele:

| Fehler | Abweichungen | zuerst in |
|---|---:|---|
| Platzhalter zählen als Drafts | 409 | `greedy`, geprüfte Drafts |
| Temperatur eines anderen Platzes | 962 | `greedy`, Zahl der Token |
| Rauschen nach Zeilennummer statt Position | 377 | `temp-1` (Temperatur 1), Token |
| `top_k`/`top_p` der ersten Anfrage für alle Zeilen | 122 | `two`, Logits |
| Denk-Budget sieht keine Drafts | 7 | `thinking-budget-ends`, Zahl der Token |
| Gesperrte Wörter sehen keine Drafts | 19 | `bad-words`, Zahl der Token |
| Logit-Bias an der Position des ersten Tokens | 28 | `min-tokens`, Zahl der Token |
| Prompt-Stücke liefern Token | 42 | `three`, Zahl der Token |

**Einer fällt nicht auf und kann es nicht:** Vertauscht man die Logsummen von Zielmodell und Draft, ändert sich nichts. Der Kernel liest sie nur mit Draft-Logits. Die führt die Referenz nur mit `draft_sample_method=probabilistic`. Auf den Routen des Ports gilt `greedy`; `probabilistic` setzen nur die Profile von `inkling-2-mini`, die nicht zum Umfang gehören.

### 13.5 Prüfung

Am 2026-12-25 auf ki-rig mit den neuen Kernel-Sätzen: 221 GPU-Tests (`vllm-sys`, `vllm-model`, `vllm-runner`) und 182 Tests ohne GPU bestanden, keiner übersprungen, `clippy -D warnings` und `fmt --check` sauber. Drei Tests sind neu.

**Ein Test aus Phase 5 fiel einmal aus**, kurz nach den Fehlerproben: `answers_of_a_server` in `vllm-media`, 1 von 568 Fällen. Ein Bild hinter 1 024 leeren gzip-Teilen soll scheitern, weil höchstens 1 024 Teile auf einmal erlaubt sind. Die Referenz zählt aber je empfangenem Stück, der Port ebenso. Kommen die 20 KB in zwei Stücken an, geht das Bild durch; so zeigt es die Referenz auch im Fall mit verteilter Zustellung. Der Test lässt jetzt beide Ergebnisse gelten.

Beim neuen Test der Grenze ohne Netz zeigte sich ein kleiner Fehler im Port: Endet ein gzip-Teil genau am Ende eines Stücks, beginnt die Referenz (aiohttp 3.14.5) im nächsten Stück neu zu zählen. Der Port zählte den beendeten Teil mit und hätte 1 024 folgende abgelehnt. Er ist korrigiert; der Test hält sieben an der Referenz gemessene Aufteilungen für `gzip` und `deflate` fest.

**Noch offen:**

- Runner und Engine geben dem Sampler noch keine Drafts (Baustein 8).
- Verglichen ist mit künstlichen Logits, nicht mit denen des Modells; das folgt mit der Parität in Baustein 9.
- Vier Ränge sind nicht geprüft (Teil E).

## 14. Runner, Engine und Frontend (Baustein 8)

**Ergebnis:** Der Server läuft jetzt mit DFlash2, im Modus `safe`. Auf 1×1M und auf 4×262K stimmen je alle 61 Antworten von `http_answers.py` und alle 20 verglichenen Zähler von `/metrics` mit der Referenz überein. Auf 1×1M waren das 436 Prüfungen mit 3 052 Drafts, 667 davon angenommen; auf 4×262K 439 mit 3 073 und 662.

Das ist noch nicht die Parität nach §4 des Plans. Diese Vergleiche stellen eine Anfrage zur Zeit und nutzen Prompts bis 3 704 Token; der Rest folgt in Baustein 9.

### 14.1 Was neu ist

- **Zähler auf der GPU:** Wie viele Token einer Anfrage berechnet sind, welches Token zuletzt kam und welche Drafts als Nächstes geprüft werden, steht in Puffern der Karte (`vllm-model/src/input_batch.rs`). Ein Schritt liest seine Eingaben von dort und schreibt sie am Ende mit den Kerneln der Referenz fort. Die Drafts gehen nie über den Host.
- **Ein Schritt** rechnet das Zielmodell, prüft die Drafts, führt die Zähler nach und lässt das Draft-Modell neue vorschlagen. Die Kopie der Token zum Host startet gleich nach dem Prüfen (`vllm-runner/src/sampled.rs`). Kann keine Anfrage des Schritts Drafts brauchen, folgt das Draft-Modell nur dem Kontext.
- **Mehrere Token je Schritt** gehen bis zum Detokenizer. Endet eine Anfrage mitten darin, fallen die Token dahinter weg, samt ihren Logprobs.
- **Server:** `--speculative-config` nimmt genau die Einstellungen an, die der Launcher für DFlash2 schreibt, und lehnt andere ab. `min_p` über 0,00001 und jeder `logit_bias` geben HTTP 400 mit dem Text der Referenz. `/metrics` zeigt die vier Draft-Zähler, die Antwort `metrics.speculative_decoding` wie die Referenz: nur bei einer Antwort je Anfrage, im Stream nur im letzten Stück mit `usage`, und nicht nach einem Stop-String.
- **Startprüfung** (Entscheidung zu Frage 8): Mit mehr als einer Anfrage startet der Server nur, wenn der KV-Cache alle in voller Länge fasst. `--allow-tight-kv` schaltet das für die Paritätsläufe ab.
- **Speicherprofil:** Es rechnet jetzt auch das Draft-Modell mit. Bisher verlangte der Port mit Drafts eine feste Blockzahl.

### 14.2 Goldens

- **Mitschnitte:** Der Runner spielt die acht Aufnahmen aus Baustein 5 und 8 nach, mit einer bis vier Anfragen je Schritt, auf 4×262K, 1×1M und NVFP4-KV. Er bekommt aus der Aufnahme nur den Plan des Schedulers und die Blockauswahl der QSA. Drafts, Token und Zähler führt er selbst. Zusammen sind das 47 Anfragen in 13 Szenarien mit 2 422 geprüften Drafts, 958 davon angenommen.
- **Je Schritt gleich, Bit für Bit:** die geprüften Drafts, die Token mit Logprobs, die Zähler auf der Karte, die GDN- und PLE-Zustände (SHA-256) und jede Ausgabe des Draft-Modells.
- **Engine:** Auf 1×1M und NVFP4-KV plant der Scheduler des Ports die Schritte selbst. Jeder Schritt hat dieselben Token und Drafts wie in der Aufnahme.
- **Server:** 2 500 aufgezeichnete Anfragen mit Drafts, ohne GPU, dazu die Seite `/metrics`.
- **Startprüfung:** Die Kapazitäten und Grenzen stimmen mit den Zahlen überein, die die Referenz auf allen Routen ins Log schreibt.

### 14.3 Was dabei auffiel

1. **4×262K startet mit DFlash2 nicht**, weder in der Referenz noch im Port. Für vier Anfragen in voller Länge braucht es 628 Blöcke. Gemessen mit `--gpu-memory-utilization 0.95` und je Route mit den Bildeinstellungen ihres Profils:

   | Route | nötig | Referenz in `safe` | Port, Server | Port startet |
   |---|---:|---:|---:|---|
   | 1×1M | 499 | 538 | 556 | ja |
   | 2×524K | 542 | 539, lehnt ab | 556 | **ja** |
   | 3×300K | 522 | 539 | 556 | ja |
   | 4×262K | 628 | 538, lehnt ab | 555 | nein |

   Der Port hat mehr Blöcke, weil er erweiterbare Segmente nutzt ([BEFUND-PHASE5.md](BEFUND-PHASE5.md) §23). Deshalb startet er auf 2×524K, wo die Referenz in `safe` abbricht. Der Server lief dort bisher nur an; Anfragen mit Drafts hat er auf dieser Route noch nicht beantwortet.
2. **Größere Bilder kosten Blöcke.** Ohne die Bildeinstellungen des Profils misst der Server auf 4×262K nur 402 Blöcke statt 555, weil das Speicherprofil dann mit viel größeren Bildern rechnet. Dann lehnt er auch 2×524K und 3×300K ab, und 4×262K selbst ohne Draft-Modell. Wer den Server von Hand startet, muss `--mm-processor-kwargs` und `--limit-mm-per-prompt` wie der Launcher setzen. Dem Beispiel im [README](../../rust/README.md) fehlten sie; mit der neuen Prüfung wäre es nicht mehr gestartet. Es ist ergänzt und mit 681 Blöcken gestartet.
3. **Ein Test fehlte für die Engine.** Die Tests des Runners bekommen ihren Plan aus der Aufnahme. Ein Fehler zwischen Scheduler und Runner, der Drafts zu oft auslässt, fiel ihnen nicht auf. Dafür gibt es jetzt zwei Tests, in denen die Engine selbst plant.

### 14.4 Eingebaute Fehler

26 Fehler, jeder einzeln eingebaut, dazu die unveränderten Quellen als Gegenprobe. **Alle fallen auf**, die Gegenproben bestehen. 16 stecken in Server, Textausgabe und Startprüfung und laufen ohne GPU, zehn in Runner und Engine. Beispiele:

| Fehler | fällt auf in |
|---|---|
| `min_p` wird mit Drafts angenommen | 39 von 2 500 HTTP-Antworten |
| Annahmequote je Schritt statt je Draft | 411 HTTP-Antworten |
| Nach einem Stop-String bleiben die Draft-Zahlen stehen | 711 HTTP-Antworten |
| Startprüfung zählt den Null-Block nicht | Kapazität auf 1×1M |
| Ein Prompt-Stück gibt dem Draft-Modell keinen Kontext | `draft-short`, Schritt 11 |
| Verworfene Drafts gelten als berechnet | Zähler im nächsten Schritt |
| Zustand an der Blockgrenze wird nicht gesichert | `draft-window`, Schritt 9 |
| Drafts werden zu oft ausgelassen | nur in den zwei neuen Engine-Tests |

### 14.5 Prüfung

Am 2026-12-25 auf ki-rig: 231 GPU-Tests (`vllm-sys`, `vllm-model`, `vllm-runner`) und 186 Tests ohne GPU bestanden, keiner übersprungen, `clippy -D warnings` und `fmt --check` sauber.

HTTP-Vergleich über `run_http.sh`, beide Seiten in `safe` mit DFlash2 und fester Blockzahl, der Port mit `--allow-tight-kv`: 1×1M mit 510 Blöcken, 4×262K mit 399.

**Noch offen** (Baustein 9, wenn nicht anders genannt):

- Der Paritätssatz nach §4 des Plans, mit langen Prompts und mehreren Anfragen zugleich über den Server.
- 2×524K, 3×300K, INT4 und NVFP4-KV mit Drafts über HTTP. Die Engine ist auf NVFP4-KV geprüft, die anderen drei Routen bisher nur in den Tests der Bausteine 6 und 7.
- Bilder zusammen mit Drafts.
- Verdrängen und Fortsetzen einer Anfrage mit Drafts. Der Scheduler ist dafür gegen die Referenz geprüft (§10), der Runner noch nicht.
- Erzwungene Ausgabe mit Drafts. INT4 braucht sie für sein Streuungskriterium. Der Runner kann sie, `rustport-engine` übergibt noch keine Drafts.
- Durchsatz mit Drafts. Gemessen in §24.

## 15. Parität in `safe` (Baustein 9)

**Ergebnis:** Mit DFlash2 im Modus `safe` hält der Port die Parität auf allen sechs Routen für zwei Karten. Bis 2 048 Token sind Token, Logprobs und die angenommenen Drafts jedes Schritts bitgleich. Darüber gilt dasselbe, wenn der Port die Blockauswahl der Referenz nachspielt; ohne Nachspielen liegt er in ihrer Streuung. INT4 wird wie bisher bei jeder Länge an der Streuung gemessen, weil sich die Referenz dort selbst nicht wiederholt.

Geprüft ist auf 2 × 2080 Ti, mit fester Blockzahl und abgeschalteter Startprüfung (Entscheidung zu Frage 8): 510 Blöcke auf 1×1M, sonst 399. Nur NVFP4-KV bemisst seinen Cache selbst. `fast`, `normal` und `aggressive` fehlen noch, ebenso jede Messung der Geschwindigkeit.

### 15.1 Engine gegen Engine

`run_engine.sh` zeichnet in der Referenz auf, wann welche Anfrage ankam, was der Scheduler plante und welche Drafts jeder Schritt prüfte. `rustport-engine` bekommt nur die Ankünfte und plant, prüft und schlägt selbst vor. Bei „mit Blockauswahl“ spielt er zusätzlich die Auswahl des QSA-Indexers nach, sonst nichts.

| Route | Last | Schritte | angenommene / geprüfte Drafts | Anfragen bitgleich bis 2 048 | darüber |
|---|---|---:|---:|---:|---:|
| 4×262K | alle Anfragen, mit Blockauswahl | 1 344 | 9 745 / 31 787 | 43/43 | 39/39 |
| 3×300K | alle Anfragen, mit Blockauswahl | 1 723 | 9 697 / 31 745 | 43/43 | 39/39 |
| 2×524K | alle Anfragen, mit Blockauswahl | 2 484 | 9 865 / 31 745 | 43/43 | 39/39 |
| 1×1M | ohne lange Prompt-Logprobs, mit Blockauswahl | 4 902 | 9 776 / 31 598 | 42/42 | 37/37 |
| 4×262K | nur kurze, ohne Eingriff | 893 | 6 921 / 22 449 | 43/43 | – |
| 3×300K | nur kurze, ohne Eingriff | 1 118 | 6 939 / 22 092 | 43/43 | – |
| 2×524K | nur kurze, ohne Eingriff | 1 671 | 7 051 / 22 302 | 43/43 | – |
| 4×262K | Verdrängung, 235 Blöcke, mit Blockauswahl | 485 | 2 025 / 5 754 | 5/5 | 6/6 |

- **Schedule und Drafts sind in jedem Schritt aller acht Läufe gleich.** In den vier Läufen mit allen Anfragen kamen je 99 072 Token aus dem Präfix-Cache.
- **Verdrängung:** Vier Mal verlor eine Anfrage mit Drafts ihre Blöcke und setzte später fort, darunter eine mit Prompt-Logprobs.
- **In den Läufen mit allen Anfragen und auf 1×1M ziehen zwei ohne Seed.** Ihre Token wechseln von Prozess zu Prozess, und mit anderen Token nähme der Port andere Drafts an; ab dann verschöben sich alle Schritte. Sie bekommen deshalb die Token der Referenz vorgegeben und zählen in der Tabelle nicht mit. Damit ist auch die erzwungene Ausgabe mit Drafts geprüft (offen aus §14.5).

### 15.2 Server gegen Server

Dieselben Anfragen über HTTP, eine zur Zeit, ohne Eingriff:

| Route | Prompts bis 2 048 | darüber | Sampling mit Seed | Einzelanfragen | Chats mit Bildern bis 2 048 | darüber |
|---|---|---|---|---|---|---|
| 1×1M | 32/32 bitgleich | 18 in der Streuung | 25/25 bitgleich | 61/61 gleich | 37/37 bitgleich | 20 in der Streuung |
| 4×262K | 32/32 bitgleich | 18 in der Streuung | 25/25 bitgleich | 61/61 gleich | 37/37 bitgleich | 20 in der Streuung |
| 3×300K | 32/32 bitgleich | – | 25/25 bitgleich | 61/61 gleich | – | – |
| 2×524K | 32/32 bitgleich | – | 25/25 bitgleich | 61/61 gleich | – | – |
| NVFP4-KV 1×208K | 32/32 bitgleich | – | 25/25 bitgleich | 61/61 gleich | – | – |
| INT4 1×420K | 32 in der Streuung | – | 25 in der Streuung | siehe unten | – | – |

- **Tiefe:** 1×1M und 4×262K voll, die anderen kurz, nach der Tabelle in [PLAN-PHASE6.md](PLAN-PHASE6.md) §4. NVFP4-KV ist eine Zugabe: Der Launcher lässt dieses Profil nur in `fast` zu, hier war seine Sperre umgangen.
- **Bilder:** Auf beiden vollen Routen sind auch die 27 Einzelanfragen mit Bildern gleich. Auf 4×262K liefen dazu 37 Bild-Chats mit mehreren zugleich: bis 2 048 Token 32/32 bitgleich, fünf liegen darüber.
- **Aus dem Präfix-Cache:** 17 Prompts und 19 Bild-Chats, alle über 2 048 Token, laufen ein zweites Mal. Auch sie liegen in der Streuung.
- **`/metrics`:** Auf 3×300K, 2×524K und NVFP4-KV sind alle 20 Zähler gleich. Auf 1×1M und 4×262K weichen nur die Draft-Zähler ab. Sie laufen über alle Anfragen mit, und oberhalb von 2 048 Token kommen andere Token.

**Streuung oberhalb von 2 048 Token** (`spread.py`, Port gegen zwei oder drei Referenzläufe). Wäre der Port nur ein weiterer Lauf der Referenz, stünde er im Mittel so oft am weitesten ab wie „erwartet“:

| Route, Schritt | Port am weitesten | erwartet | p | angenommene Drafts Port | Referenz |
|---|---:|---:|---:|---:|---:|
| 4×262K, Prompts | 11 von 18 | 9,0 | 0,24 | 33,1 % | 32,0 / 31,5 / 32,3 % |
| 4×262K, Prompts aus dem Cache | 11 von 17 | 11,3 | 0,67 | 31,2 % | 30,0 / 31,8 % |
| 4×262K, Bilder | 14 von 20 | 13,3 | 0,48 | 22,3 % | 21,5 / 19,9 % |
| 4×262K, Bilder aus dem Cache | 12 von 19 | 12,7 | 0,72 | 23,6 % | 22,4 / 22,0 % |
| 1×1M, Prompts | 9 von 18 | 9,0 | 0,59 | 31,6 % | 32,5 / 32,0 / 31,5 % |
| 1×1M, Prompts aus dem Cache | 11 von 17 | 11,3 | 0,67 | 32,0 % | 31,1 / 32,3 % |
| 1×1M, Bilder | 15 von 20 | 13,3 | 0,30 | 21,9 % | 22,3 / 22,4 % |
| 1×1M, Bilder aus dem Cache | 11 von 19 | 12,7 | 0,85 | 23,9 % | 21,3 / 22,3 % |
| INT4, Prompts | 16 von 32 | 16,0 | 0,57 | 31,9 % | 33,2 / 32,0 / 32,5 % |
| INT4, Sampling | 10 von 25 | 12,5 | 0,89 | 22,6 % | 24,0 / 23,1 / 24,2 % |

**Die fünf langen Bild-Chats zugleich** habe ich genauer geprüft, weil der Port im ersten Lauf bei allen fünf am weitesten abstand (p = 0,13). Mit drei Läufen des Ports und vier der Referenz lassen sich beide Seiten nicht unterscheiden: Ein Permutationstest über alle 35 Aufteilungen der sieben Läufe gibt p = 0,14 für den größten und p = 0,71 für den mittleren Abstand der Logprobs am ersten Token. Bei fünf Chats und sieben Läufen findet er allerdings nur grobe Abweichungen. Exakt, mit nachgespielter Blockauswahl, sind mehrere lange Anfragen zugleich nur mit Text verglichen (§15.1).

**INT4, Einzelanfragen:** Der Port stimmt mit den drei Referenzläufen in 30 bis 35 von 61 Antworten überein, die Referenzläufe untereinander in 32 bis 34. 36 Antworten sind gleich einer der drei Aufnahmen, bei 23 sind sich auch die Aufnahmen nicht einig. Zwei Antworten im Stream weichen von allen dreien ab: Bei `text-stream` kam ein anderes Token, bei `tool-thinking-stream` ist derselbe Text anders auf die Ereignisse verteilt, weil andere Drafts angenommen wurden. Ein zweiter Lauf des Ports teilt ihn genauso auf. Deshalb habe ich beiden Servern dieselbe Anfrage als ganze Antwort je 20-mal gestellt: Diesen Weg nimmt der Port in 14 von 20 Fällen, die Referenz in 13 von 20. Es ist also Zufall, dass alle drei Aufnahmen den anderen Weg nahmen.

### 15.3 Was dabei auffiel

1. **Auf 1×1M fehlt der Referenz mit DFlash2 der Speicher für lange Prompt-Logprobs.** Mit 510 Blöcken endet sie bei einem Prompt von 1 515 Token mit `torch.OutOfMemoryError`: Angefordert sind 486 MiB, frei rund 466 MiB. Mit 500 Blöcken, der kleinsten Zahl für eine Anfrage voller Länge, kommt sie weiter und bricht beim Prompt mit 3 623 Token ab; frei sind da noch 103 MiB. Danach bekommt jede Anfrage HTTP 500. Ausgeliefert hat das Profil in `safe` 538 Blöcke, also noch weniger Platz. Ohne DFlash2 ist das aus Phase 5 bekannt ([BEFUND-PHASE5.md](BEFUND-PHASE5.md) §12.3). Die Last `single` lässt die drei Anfragen mit Prompt-Logprobs weg; auf den drei anderen FP8-KV-Routen sind sie verglichen und gleich.
2. **Ein Prompt aus einem einzigen Token bekommt schon bei der Aufnahme sieben Drafts.** Sie stehen auf null, denn das Draft-Modell hat noch nichts vorgeschlagen. Der Port macht das genauso; nur der Mitschnitt des Ports kannte den Fall nicht und brach ab. Er ist ergänzt.
3. **Mit Drafts sind Anfragen schneller fertig.** `image_groups.py` hält die Slots mit kurzen Anfragen besetzt, bis alle Chats einer Gruppe eingereiht sind. 160 Token reichten dem Port dafür nicht mehr; jetzt sind es 480, auf beiden Seiten.
4. **`tight` läuft mit Drafts nicht.** Diese Last aus Phase 5 prüft das Warten auf Blöcke und ist auf Blöcke von 2 112 Token zugeschnitten. `preempt` deckt das Warten mit ab.

### 15.4 Werkzeuge

- `reference.py`, `sampling.py` und `image_set.py` halten je Schritt fest, wie viele Drafts angenommen wurden; `compare.py` und `spread.py` vergleichen das mit.
- `rustport-engine` nimmt ein Draft-Modell an und schreibt die Drafts im Format der Sonde `rp_spec.py`. `engine_compare.py` vergleicht sie; fehlt die Aufzeichnung auf einer Seite, gilt das als Abweichung.
- `run_http.sh` hat einen neunten Schritt (Sampling mit Seed) und `RUSTPORT_DEPTH=short`, `run_engine.sh` die Lasten `short` und `single` ([README](../../rust/README.md)).

### 15.5 Eingebaute Fehler

Zehn Fehler, jeder einzeln eingebaut, sechs im Mitschnitt der Drafts (Unit-Tests ohne GPU) und vier in Runner und Engine-Vergleich auf beiden Karten. Dazu neun von Hand verfälschte Aufzeichnungen. **Alle fallen auf**, die unveränderten Quellen und Aufzeichnungen bestehen. Die vier auf den Karten:

| Fehler | fällt auf in |
|---|---|
| Ein Slot behält die Zahl angenommener Token seiner letzten Anfrage | 4×262K, alle Anfragen: Der Forward sieht andere Blöcke |
| Der Mitschnitt zeigt für alle Anfragen die Drafts der ersten | Schritt 0 |
| Drafts bei der Aufnahme sind nicht null | Schritt 86, der Prompt mit einem Token |
| Anfragen ohne Seed ziehen selbst | 4×262K, alle Anfragen: Der Forward sieht andere Blöcke |

Den ersten Fehler findet die kurze Last nicht: Die alte Zahl wirkt nur, wenn eine Anfrage aus dem Präfix-Cache startet, und dort startet keine.

### 15.6 Prüfung

Am 2026-12-25 auf ki-rig: 233 GPU-Tests (`vllm-sys`, `vllm-model`, `vllm-runner`) und 186 Tests ohne GPU bestanden, keiner übersprungen, `clippy -D warnings` und `fmt --check` sauber.

**Noch offen:**

- Geschwindigkeit mit Drafts. Gemessen in §24.
- 2×524K, 3×300K, INT4 und NVFP4-KV mit Drafts über HTTP sind nur mit Prompts bis 2 048 Token geprüft, ohne Bilder. Die Engine ist auf 2×524K und 3×300K auch darüber verglichen.
- Verdrängung mit Drafts ist nur auf 4×262K gelaufen.

## 16. Schritt mit festen Adressen (Baustein 10)

**Ergebnis:** Alles, was ein Schritt dem Zielmodell mitgibt, liegt jetzt vor dem Forward in Puffern, die so lange leben wie der Runner. Prüfen alle Anfragen eines Schritts ihre sieben Drafts, liest der Forward nur noch von dort, bei gleicher Anfragezahl immer an denselben Adressen. Das braucht Baustein 11 für die vollen Graphen. Graphen laufen noch keine. Gerechnet wird dasselbe wie vorher: Bis 2 048 Token sind Token, Logprobs und Drafts in `safe` weiter bitgleich zur Referenz.

### 16.1 Was neu ist

- **Feste Puffer** (`vllm-model/src/step_buffer.rs`, `vllm-runner/src/step_metadata.rs`) für Positionen, Zustandsplätze von GDN und PLE, angenommene Token, die Blocktabellen von QSA und Draft-Modell, die übrigen Metadaten der QSA, Token-Einbettung und N-Gramm-Zeilen. Vorher entstanden diese Tensoren in jedem Schritt neu.
- **Schreiben ohne Warten** (`Tensor::write`): Die Werte gehen über gepinnten Speicher hinter die Arbeit, die schon in der Warteschlange der Karte steht. Während einer Graph-Aufnahme ist das ein Fehler, denn der Graph würde bei jeder Wiedergabe die alten Werte kopieren.
- **Einbettung und N-Gramm-Zeilen vor dem Forward** (`TextModel::embed`), in der Reihenfolge der Referenz: Metadaten, Zustandskopien an Blockgrenzen, Metadaten der Attention, Einbettung mit Bildern, N-Gramm-Zeilen. Der Host wartet dabei einmal auf die N-Gramm-Nummern, weil er ihre Zeilen von der Platte liest. Danach braucht der Forward den Host nicht mehr.
- **Kontrolle im Runner:** Mit `full_graphs` vergleicht er jeden Schritt, den ein Graph ausführen könnte, mit dem ersten derselben Anfragezahl: Adresse, Typ, Form und Schrittweite jedes Tensors, dazu die Zahlen, die der Host einsetzt. Weicht etwas ab, bricht er ab. Alle Routen haben `full_graphs` noch aus; bisher schalten es nur die Tests ein.

**Eine Kernel-Variante ist in den Modi mit vollen Graphen anders.** Die Referenz kopiert dort die Zustandsplätze der PLE-Faltung in einen dichten Puffer, statt jede achte Stelle einer Tabelle zu lesen. Triton übersetzt `_ple_conv_kernel` und `_ple_conv_writeback_kernel` dafür eigens. Der Port macht es mit `full_graphs` genauso. Die Kernel dafür liegen in den Rezepten aller sechs Routen vor (§5). In Schritten, in denen auch nur eine Anfrage keine Drafts prüft, bleibt es bei der Tabelle.

### 16.2 Goldens

Der Runner spielt die Aufnahmen aus Baustein 5 und 8 nach, alle in der bisherigen Einstellung und drei davon zusätzlich mit `full_graphs`. Token, Logprobs, Drafts, Zustände und Ausgaben des Draft-Modells sind in beiden Einstellungen in jedem Schritt bitgleich zur Referenz in `safe`.

| Aufnahme mit `full_graphs` | Schritte für Graphen mit 1 / 2 / 3 / 4 Anfragen |
|---|---|
| `spec-short`, `-medium`, `-blocks`, `-prefix` (4×262K) | 26 / 11 / 5 / 12 |
| `draft-alone` (1×1M) | 8 / – / – / – |
| `spec-alone`, `spec-alone-long` (NVFP4-KV) | 16 / – / – / – |

Die Zahl der Schritte für Graphen zählt der Test selbst aus dem Plan und vergleicht sie mit der des Runners. Außerdem prüft jeder Lauf mit Aufnahmen, dass genau die PLE-Varianten des jeweiligen Modus liefen.

### 16.3 Vergleich mit Teil A

Dieselben Referenzläufe wie in §15, alles in `safe` mit DFlash2.

**Engine,** nur kurze Anfragen, ohne Eingriff: Auf 4×262K, 3×300K und 2×524K sind Schedule und Drafts in jedem Schritt gleich und je 43 von 43 verglichenen Anfragen bitgleich, mit denselben Zahlen wie in §15.1.

**Server:**

| Route | Prompts bis 2 048 | darüber | Sampling mit Seed | Einzelanfragen | Bild-Chats bis 2 048 | darüber |
|---|---|---|---|---|---|---|
| 1×1M | 32/32 bitgleich | 18 in der Streuung | 25/25 bitgleich | 61/61 gleich | 37/37 bitgleich | 20 in der Streuung |
| 4×262K | 32/32 bitgleich | 18 in der Streuung | 25/25 bitgleich | 61/61 gleich | 37/37 bitgleich | 20 in der Streuung |
| 3×300K | 32/32 bitgleich | – | 25/25 bitgleich | 61/61 gleich | – | – |
| 2×524K | 32/32 bitgleich | – | 25/25 bitgleich | 61/61 gleich | – | – |
| NVFP4-KV 1×208K | 32/32 bitgleich | – | 25/25 bitgleich | 61/61 gleich | – | – |
| INT4 1×420K | 32 in der Streuung | – | 25 in der Streuung | siehe unten | – | – |

- Auf 1×1M und 4×262K sind auch die 27 Einzelanfragen mit Bildern gleich, auf 4×262K dazu 32/32 Bild-Chats mit mehreren zugleich; fünf liegen über 2 048 Token und stehen bei 3 von 5 am weitesten ab, erwartet sind 2,5.
- Oberhalb von 2 048 Token steht der Port in keinem Schritt auffällig oft am weitesten ab. Der kleinste p-Wert ist 0,15 (4×262K, Bilder: 16 von 20, erwartet 13,3).
- **INT4** wiederholt sich auch in der Referenz nicht, es gilt ihre Streuung bei jeder Länge. Bei den Prompts steht der Port in 15 von 32 Fällen am weitesten ab (erwartet 16, p = 0,70), beim Sampling mit Seed in 11 von 25 (p = 0,79). Von den Einzelanfragen sind 36 gleich, 21 schwanken schon zwischen den Referenzläufen, und vier weichen ab: `chat-logprobs-15`, `tool`, `tool-thinking-stream` und `tool-two-stream`. In Teil A waren es zwei. `tool` und `tool-two` liefen deshalb auf beiden Seiten je 30-mal. Der Werkzeugaufruf ist jedes Mal gleich, nur ein einleitender Satz davor kommt manchmal hinzu: bei `tool` in 1 von 30 Läufen des Ports und 3 von 30 der Referenz, bei `tool-two` in 1 von 30 und 0 von 30. Bei so wenigen Fällen unterscheiden sich die Seiten nicht erkennbar. `chat-logprobs-15` habe ich nicht wiederholt.

### 16.4 Was dabei auffiel

1. **Der Port misst zwei bis drei KV-Blöcke weniger:** auf 1×1M, 2×524K und 3×300K 554 statt 556 (`--gpu-memory-utilization 0.95`, Bildeinstellungen des Profils). Auf 4×262K sind es 552 statt 555. Die Puffer für die Einbettung (16 MiB) und die N-Gramm-Zeilen (8 MiB) sind jetzt dauernd belegt; die Einbettung hält auch die Referenz so. Welche Routen starten, ändert sich nicht: 499, 542 und 522 Blöcke sind nötig, und 4×262K lehnt der Port weiter ab (§14.3).
2. **Ein Schreibzugriff schlug zuerst fehl.** Die Operatoren laufen im Inferenz-Modus von libtorch; ihre Ausgaben darf man nur dort überschreiben. Die Tests auf der CPU und einer Karte hatten nur neu angelegte Tensoren beschrieben. Der Fall steht jetzt im Test.

### 16.5 Eingebaute Fehler

22 Fehler, jeder einzeln eingebaut, dazu die unveränderten Quellen als Gegenprobe. **Alle fallen auf,** drei davon erst mit schärferen Tests. Zwölf sucht die CPU-Suite, drei ein Test auf einer Karte, sieben die Aufnahmen auf beiden Karten.

| Zuerst nicht bemerkt | fällt jetzt auf in |
|---|---|
| Die Prüfung auf feste Plätze übergeht die Schrittweiten eines Tensors | dem erweiterten Unit-Test |
| Die Einbettung liegt in einem eigenen Tensor statt im festen Puffer | der Kontrolle im Runner. Der Allokator gab vorher in jedem Schritt zufällig dieselbe Adresse zurück; der Test belegt jetzt die freien Plätze |
| Alle Zustandsgruppen teilen sich einen Puffer | einem neuen Test, der die Plätze je Gruppe prüft |

### 16.6 Prüfung

Am 2026-12-26 auf ki-rig: 246 GPU-Tests (`vllm-sys`, `vllm-model`, `vllm-runner`) und 186 Tests ohne GPU bestanden, keiner übersprungen, `clippy -D warnings` und `fmt --check` sauber.

**Noch offen** (Baustein 11, wenn nicht anders genannt):

- Der Port nimmt noch keinen Graphen des Modells auf.
- Das Draft-Modell bekommt nur seine Blocktabelle aus einem festen Puffer. Seine übrigen Eingaben, darunter die ersten acht Zeilen Kontext je Anfrage, folgen mit der Teilung des Kontextschritts.
- `full_graphs` ist mit Aufnahmen aus `safe` geprüft, auf 4×262K, 1×1M und NVFP4-KV. Gegen die Referenz in `fast` steht der Vergleich in §21.
- Geschwindigkeit. Gemessen in §24.

## 17. Volle Graphen (Baustein 11)

**Ergebnis:** Ziel und Draft laufen in vollen CUDA-Graphen, einem je Anfragezahl. Die Wiedergabe ist bitgleich mit derselben Rechnung ohne Graph, auf 4×262K mit ein bis vier Anfragen, auf 1×1M und auf NVFP4-KV. Der Modus `fast` ist damit noch nicht fertig: Es fehlen seine Prefill-Wege (Baustein 12) und der All-Reduce über PCIe-IPC (Baustein 13).

### 17.1 Was neu ist

- **Aufnahme beim Start** (`Runner::capture_graphs`, `vllm-runner/src/graphs.rs`): je Anfragezahl ein Graph für das Ziel und einer für den Draft, die größten zuerst, alle in einem Pool aus einfachen Segmenten, die Eingaben des All-Reduce direkt gelesen (§8.3). Die Referenz nimmt mit Platzhaltern auf. Der Port lässt dafür Anfragen mit 17 Token rechnen und nimmt den Schritt danach auf, der ihre Drafts prüft. Der Graph sieht so genau das, was jeder spätere Schritt mitbringt, und die Kontrolle aus §16.1 vergleicht jeden späteren Schritt mit ihm.
- **Auswahl je Schritt:** Prüfen alle Anfragen ihre sieben Drafts, läuft das Ziel im Graphen, sonst ohne. Der Draft läuft immer in seinem Graphen.
- **Geteilter Kontextschritt** (`DraftModel::prepare_graph`, `graph_pass`): Der Draft-Graph rechnet den Kontext der ersten 8 Token je Anfrage. Was ein Prefill darüber hinaus bringt, rechnet der Port vorher ohne Graph, wie die Referenz. Zeilen, die ein kürzerer Schritt nicht füllt, schreiben keine K/V.
- **Speicher in der Blockzahl** (`Runner::measure_graphs`): Vor der Größe des KV-Cache nimmt der Port alle Graphen einmal auf, misst ihren Speicher und gibt sie wieder frei. Die Referenz nimmt zwei auf und rechnet hoch.
- **Abbruch mit Graphen** (`RankSetup::in_group_with`): Scheitert Rang 0, gibt er erst die Graphen frei und dann die Kommunikatoren.

### 17.2 Prüfung gegen die Aufnahmen

Der Runner spielt die Aufnahmen aus Baustein 5 und 8 dreimal nach: Ziel und Draft im Graphen, nur der Draft im Graphen, beide ohne Graph. Token, Logprobs, Zustände und angenommene Drafts sind in jedem Durchgang bitgleich zur Referenz. Vorgeschlagene Drafts und die K/V, die der Draft schreibt, sind in allen Durchgängen gleich.

| Aufnahme | Ziel im Graphen | Schritte für Graphen mit 1 / 2 / 3 / 4 Anfragen |
|---|---|---|
| `spec-short`, `spec-medium` (4×262K) | ja | 7 / 7 / – / 6 |
| dieselben und `spec-blocks`, `spec-prefix` (4×262K) | nein, nur der Draft | 26 / 11 / 5 / 12 |
| `draft-alone` (1×1M) | nein, nur der Draft | 8 / – / – / – |
| `spec-alone` (NVFP4-KV) | ja | 7 / – / – / – |
| `spec-alone`, `spec-alone-long` (NVFP4-KV) | nein, nur der Draft | 16 / – / – / – |

Der Test verlangt außerdem, dass in den Schritten mit Graph kein Modul des Modells einzeln läuft.

### 17.3 Was dabei auffiel

1. **Nach einem Prefill schlägt der Draft in `fast` manchmal etwas anderes vor als in `safe`.** Das kommt vom geteilten Kontextschritt: FP16-Produkte hängen von der Zahl der Zeilen ab. Ohne Graph, aber mit derselben Teilung kommen im Port genau dieselben Drafts heraus wie im Graphen. Bei der Referenz ist es ebenso (§3). Aufnahmen aus `safe` taugen deshalb nicht als Vorlage für die Drafts von `fast`. Die Tests geben dem Ziel die Drafts der Aufnahme vor; die Drafts selbst vergleicht Baustein 12 mit Aufnahmen aus `fast`.
2. **Über 2 048 Token Kontext lässt sich ein Ziel-Graph nicht bitgenau gegen eine Aufnahme prüfen.** Dort schwankt die Blockauswahl des QSA-Indexers (Abweichung A6), und in einen Graphen kann der Port keine aufgezeichnete Auswahl einspielen. Mit eigener Auswahl weicht `spec-alone-long` ohne Graph genauso ab wie mit. Für diese Längen gilt die Streuung (§21.2).
3. **Die Probeanfragen der Aufnahme hinterließen ihre Positionen in den Plätzen.** Eine Anfrage mit nur einem Token Prompt bekommt sofort sieben Platzhalter als Drafts; deren Positionen liest die Referenz hinter dem Prompt, wo nach dem Start Nullen stehen. Im Port standen dort die Positionen der Probeanfragen, und die sieben Zeilen rechneten anders. Der Port leert die Plätze jetzt nach der Aufnahme.
4. **Ein Abbruch von Rang 0 hing.** Der neue Ausfalltest lässt einen Rang zwischen zwei Graphen scheitern. Rang 0 meldete den Fehler, beendete sich aber nicht: `ncclCommAbort` wartet auf die Graphen, die den Kommunikator benutzen, und die gab der Port erst danach frei. Mit der umgekehrten Reihenfolge endet die Gruppe nach 18,5 s, das Laden des Modells eingerechnet.
5. **Der Port zählte zuerst 0,2 GiB zu viel für die Graphen.** So viel Speicher behält der Treiber für Kernel, die der kurze Prefill der Probeanfragen als erster startet. Jede normale Anfrage würde ihn genauso belegen. Die Referenz zählt ihn nicht mit, weil ihre Aufnahme keinen Prefill rechnet. Der Port misst die Graphen jetzt erst hinter diesem Prefill.

### 17.4 Speicher und Blockzahl

Gemessen beim Start mit `GPU_UTIL` 0,95 und den Bildeinstellungen des Profils, ohne die Prefill-Wege aus Baustein 12. Die Werte der Referenz stammen aus §4. Die heute gültigen Blockzahlen aller Modi stehen in §22.4.

| Route | nötige Blöcke | Port in `fast` | Referenz in `fast` | für Graphen reserviert, Port / Referenz |
|---|---|---|---|---|
| 1×1M | 499 | 559 | 538 | 0,04 / 0,12 GiB |
| 2×524K | 542 | 546 | 537 | 0,10 / 0,14 GiB |
| 3×300K | 522 | 558 | 536 | 0,06 / 0,15 GiB |
| 4×262K | 628 | 557 | 520 | 0,07 / 0,35 GiB |

- **2×524K startet im Port auch in `fast`,** mit vier Blöcken Reserve. Die Referenz lehnt den Start ab.
- **4×262K lehnt auch der Port ab,** wie in `safe`: Es fehlen 71 Blöcke.
- Der Port misst alle Graphen, die Referenz zwei und rechnet hoch. Daher der große Abstand bei vier Anfragen.
- Nach dem Start sind je Karte noch 0,23 bis 0,49 GiB frei. Der Start dauert mit zweifacher Aufnahme 17 bis 19 s.

### 17.5 Eingebaute Fehler

Zwölf Fehler, jeder einzeln eingebaut, dazu die unveränderten Quellen als Gegenprobe. Zehn fielen sofort auf: vertauschte Graphen, fehlende Ausgaben und Zustände, liegen gebliebene Positionen, falsch gezählter Speicher, ein Ziel ohne Graphen, ein Abbruch in falscher Reihenfolge. Zwei zuerst nicht:

| Zuerst nicht bemerkt | fällt jetzt auf in |
|---|---|
| Die Probeanfragen behalten ihre Plätze | der Aufnahme mit mehreren Anfragen. Mit nur einer Anfrage gibt es auch nur einen Platz, dort bleibt der Fehler ohne Folgen |
| Die Probeanfragen ziehen Zufallszahlen | einem neuen Unit-Test. Betroffen wären nur Anfragen ohne Seed, und die vergleicht kein Paritätslauf |

### 17.6 Prüfung

Am 2026-12-26 auf ki-rig: 249 GPU-Tests (`vllm-sys`, `vllm-model`, `vllm-runner`) und 186 Tests ohne GPU bestanden, keiner übersprungen, `clippy -D warnings` und `fmt --check` sauber.

**Noch offen:**

- Die Prefill-Wege von `fast` (Baustein 12) und der All-Reduce über PCIe-IPC (Baustein 13).
- Drafts und Blockauswahl gegen die Referenz in `fast` (Baustein 12 und 15).
- Geschwindigkeit. Gemessen in §24.

## 18. Prefill-Wege von `fast` (Baustein 12)

**Ergebnis:** Der Port rechnet Prefills in `fast` auf denselben Wegen wie die Referenz: kurzer Prefill, WMMA-Kernel des Forks, Indexer über cuBLAS und Sequenzparallelität der Hyper-Connections. Aufnahmen der Referenz aus `fast` sind auf 4×262K, 1×1M und NVFP4-KV bitgleich nachgespielt, einschließlich der Drafts.

### 18.1 Was neu ist

| Weg | Bedingung in der Referenz | im Port |
|---|---|---|
| Kurzer Prefill: dichte Scores aus `torch.mm`, auf die gewählten Token maskiert | ein Prefill allein im Schritt, mehr als 32 Zeilen, Kontext bis 4 096 Token | `vllm-model/src/qsa_prefill.rs`, `short_prefill` |
| WMMA-Kernel des Forks (`qsa_attn_wmma_launch`) | jeder andere Schritt, in dem eine Anfrage mehr als 8 Token bringt | `launch_paged_wmma` |
| Blockbewertung des Indexers über cuBLAS, geteilt über die Ränge | Prefill mit einem Kontext ab 16 384 Token, nicht im Graphen | `qsa.rs`, `prefill_logits_cublas` |
| Sequenzparallelität (`--enable-hc-sp`): Jeder Rang hält nur seinen Anteil der Hyper-Connection-Zeilen | Schritt mit mehr als 128 Token | `sequence_parallel.rs`, `SharedRows` |

- Der Launcher schaltet diese Wege nur in `fast` ein (`QWEN4_SM75_TUNING=1`, `--enable-hc-sp`). In `normal` und `aggressive` gibt es sie nicht. Der Port hält das je Route in `Route::sm75_tuning` fest.
- Das gilt für alle sechs Routen, auch für INT4 und NVFP4-KV (`launcher.sh` der Referenz, v0.3.5-post8, Zeilen 5309 bis 5333). [INVENTORY.md](INVENTORY.md) nannte die beiden nicht und ist ergänzt.
- Das Draft-Modell nutzt die Sequenzparallelität auch in der Referenz nicht.
- Der WMMA-Kernel ist die Bibliothek aus dem Referenz-Image, über FFI aufgerufen. Neu geschrieben ist kein Kernel.

### 18.2 Prüfung

- **Einzelne Funktionen** (`vllm-model/tests/fast_prefill.rs`, Golden `p6-fast-prefill`): kurzer Prefill und WMMA-Kernel mit 1 bis 64 Teilen in beiden KV-Formaten, cuBLAS-Bewertung ganz und in den Anteilen eines Rangs, die Tabelle der Bytewerte. Alles bitgleich.
- **Kollektive** (`vllm-sys/tests/tp_comm.rs`): Reduce-Scatter und All-Gather der Sequenzparallelität gegen die Referenz.
- **Ganze Schritte** (`vllm-runner/tests/drafts.rs`, `fast_steps_of_…`): Aufnahmen der Referenz aus `fast` auf 4×262K, 1×1M und NVFP4-KV. Der Port spielt sie mit Graphen nach und vergleicht Token, Logprobs, Zustände, Drafts und Annahmen. Der Test prüft zu jedem Schritt auch, welche der drei QSA-Wege gelaufen sind.

### 18.3 Was dabei auffiel

1. **Der WMMA-Kernel war zuerst nicht registriert.** Seine Bibliothek lädt im Port jetzt der erste Prefill in `fast`, einmal je Prozess.
2. **Die Tabelle der NVFP4-Bytewerte muss auf der CPU entstehen,** wie in der Referenz. Eine GPU wandelt NaN in andere Bits um.
3. **BF16 im Reduce-Scatter gibt es auf SM 7.5 nicht.** Das Modul `_C_custom_ar` des Images hat dafür keinen Kernel. Die Route braucht nur FP16 und FP32; mehr nimmt auch der Port nicht an.
4. **Ein Prozess je Route für die Speichermessung.** Der Speichertest maß bisher vier Routen nacheinander im selben Prozess. Was die Kernel einer Route auf der Karte belegen, bleibt aber bis zum Prozessende liegen, und der zweite Aufbau von PCIe-IPC scheitert ganz (§19.3). Jede Route läuft jetzt in eigenen Prozessen, wie im Server. Die gültigen Blockzahlen aller Modi stehen in §22.4; die Tabelle in §17.4 ist der Stand vor den Prefill-Wegen.

### 18.4 Eingebaute Fehler

Zwölf Fehler, jeder einzeln eingebaut, dazu die unveränderten Quellen als Gegenprobe. Zehn fielen sofort auf: vertauschte Anteile der Ränge, verschobene Grenzen der vier Wege, ein nicht gestarteter WMMA-Kernel, eine zu kleine Kachel und stehen gebliebene negative Werte bei cuBLAS, die auf der GPU gewandelte Bytetabelle, ein Draft, der den Kontext hinter dem Graphen übergeht. Zwei zuerst nicht:

| Zuerst nicht bemerkt | fällt jetzt auf in |
|---|---|
| Der kurze Prefill liest ungültige Seiten | dem Einzeltest. Ungültige Seiten zeigen auf den letzten Block des Pools, und der enthielt im Golden harmlose Werte; der Test hängt jetzt einen Block aus NaN an |
| Hinter einem kürzeren Schritt behält der Graph des Drafts die Plätze des vorigen | einem neuen Test mit gekürzten Schritten. In den Aufnahmen kommt kein solcher Schritt vor, bei dem es Folgen hätte |

## 19. All-Reduce über PCIe-IPC (Baustein 13)

**Ergebnis:** In `fast` läuft der All-Reduce der FP16-Zustände über FlashInfers PCIe-IPC-Kernel, im Graphen und in Schritten mit wenigen Zeilen ohne Graph. Die Summen sind bitgleich zu denen der Referenz.

### 19.1 Was neu ist

- **`vllm_sys::pcie_ipc`:** Jeder Rang hält einen Puffer, den der andere über CUDA-IPC eingeblendet hat. Der Kernel schreibt die eigenen Werte in den Puffer der Gegenseite, wartet auf deren Werte im eigenen und addiert. Der Kernel stammt unverändert aus FlashInfer 0.7.3 im Referenz-Image.
- **Reihenfolge der Backends** wie in der Referenz: PCIe-IPC, dann Custom-All-Reduce, dann NCCL. PCIe-IPC nimmt nur zweidimensionale FP16-Tensoren mit der Breite des Modells, bis zur Zeilenzahl des größten Graphen.
- **Tuning beim Start:** Raster und Blockgröße des Kernels ändern nur die Zeit, nicht das Ergebnis. Die Referenz misst sie je Zeilenzahl der Graphen, der Port ebenso. Die gewählten Werte schwanken in der Referenz von Lauf zu Lauf; der Port misst deshalb bei jedem Start neu und legt keine Datei an. Für die vier Größen von 4×262K dauert das 0,19 s.
- **Nur zwei Ränge.** Die Varianten für vier und acht GPUs samt Blick auf die PCIe-Topologie fehlen; sie gehören zu Teil E.
- Der abgeleitete Code nennt FlashInfer (Apache-2.0) im Kopf.

### 19.2 Prüfung

- `vllm-sys/tests/pcie_ipc.rs`: Summen gegen die Referenzrechnung, mit und ohne Graph, dazu die Grenzen (Breite, Typ, Größe), an denen das Backend ablehnt.
- Die Aufnahmen aus `fast` (§18.2) laufen über dieses Backend. Der Test verlangt, dass es in `fast` an erster Stelle steht und sonst nicht vorkommt.
- Vorzeichen von Nullen können anders ausfallen als beim Custom-All-Reduce. In der Referenz ist es ebenso.

### 19.3 Grenze: einmal je Prozess

Die Einblendung des fremden Puffers bleibt bis zum Prozessende bestehen, denn `_C_custom_ar` hat keinen Aufruf, der sie schließt. Baut derselbe Prozess den Weg ein zweites Mal auf, scheitert er mit „resource already mapped“. In der Referenz ist es ebenso. Ein Server baut ihn einmal beim Start auf; betroffen war nur ein Test (§18.3).

### 19.4 Eingebaute Fehler

Drei Fehler, jeder einzeln eingebaut. Ohne den neuen Weg und mit zu großen Tensoren fallen die Tests sofort auf. Der dritte zuerst nicht: Ein All-Reduce, der nicht auf den vorigen wartet, blieb unbemerkt, weil der Test nur einen Strom benutzte. Er startet jetzt zwei All-Reduces auf verschiedenen Strömen und prüft, dass der zweite wartet.

## 20. Warten ohne Dauerlast (Baustein 14)

**Ergebnis:** In `fast` braucht der Port 1,29 ms CPU je Token, die Referenz unter derselben Last 18,11 ms, also rund ein Vierzehntel. Das Ziel aus dem Plan, höchstens die Hälfte, ist für diese Last erreicht. Die Schritte dauern gleich lang (Median 17,57 gegen 17,60 ms).

### 20.1 Messung

`rust/parity/cpu_profile.py` schickt eine Anfrage als Strom an einen laufenden Server und liest vorher und nachher die CPU-Zeit jedes Threads aus `/proc`. Gemessen am 2026-12-26 auf ki-rig: 1×1M, NVFP4 mit FP8-KV, DFlash2, eine Anfrage mit 512 Token Ausgabe, Median aus drei Läufen, Port und Referenz direkt nacheinander. In `fast` braucht die Anfrage auf beiden Seiten 172 Schritte, also rund drei Token je Schritt.

| | CPU je Token | CPU je Schritt | belegte Kerne | Median je Schritt |
|---|---|---|---|---|
| Referenz `fast` | 18,11 ms | 53,6 ms | 3,05 | 17,60 ms |
| Port `fast` | 1,29 ms | 3,8 ms | 0,22 | 17,57 ms |
| Port `fast` vor der Änderung aus §20.3 | 2,55 ms | 7,6 ms | 0,42 | 17,71 ms |
| Port `safe` | 15,47 ms | 49,2 ms | 1,94 | 25,27 ms |

- **Referenz:** Engine und beide Worker warten aktiv und belegen je einen Kern. Je Token ist das umso teurer, je weniger Drafts angenommen werden. Die 7,04 ms aus [BASELINE.md](BASELINE.md) gelten für eine Last mit rund acht Token je Schritt.
- **Port `safe`:** Ohne Graphen startet jeder Rang alle Kernel einzeln und belegt damit einen ganzen Kern. Daran ändert anderes Warten nichts.
- Das ist kein Leistungstest. Durchsatz und die Zielwerte bei der Last aus BASELINE.md stehen in §24.

### 20.2 Wo der Port wartet

| Stelle | Art |
|---|---|
| Token und Logprobs eines Schritts (`HostCopy`) | blockierendes Event, seit Phase 5 |
| Rang 1 auf den Plan von Rang 0 | blockierendes Lesen vom Socket, seit Phase 5 |
| N-Gramm-Ids vor dem Lesen der PLE-Zeilen | **neu:** Kopie in gepinnten Speicher und blockierendes Event (`Runtime::launched`) statt der wartenden Kopie von libtorch |

### 20.3 Gefunden: Der Schritt wartete auf den vorigen Draft

Zeitmarken im Schritt zeigten, dass der Host in `fast` 2,4 ms vor den Eingaben des nächsten Schritts stand, so lange, wie der Draft auf der GPU rechnet. Der Port kopierte die Werte der Sampling-Parameter blockierend (`SlotValues::upload`), und libtorch wartet dabei aktiv. Die Referenz schreibt sie ohne Warten in gemappten Speicher.

- **Folge:** Erst nach dem Draft bereitete der Host den nächsten Schritt vor. Die GPU stand 0,45 ms leer, bis die N-Gramm-Ids kamen.
- **Behoben:** Was ein Schritt vom Host mitbringt, geht jetzt über `Tensor::from_slice_async` und `Tensor::write`, also über gepinnten Speicher und ohne Warten. Die Lücke schrumpft auf 0,11 ms, die CPU-Zeit je Schritt halbiert sich.
- **Test:** `vllm-runner/tests/drafts.rs` hält die GPU vor jedem Schritt etwa 40 ms beschäftigt und verlangt, dass der Host die Einbettung trotzdem vorher startet. Mit der alten Kopie fällt er im zweiten Schritt auf.

## 21. Parität in `fast` (Baustein 15)

**Ergebnis:** In `fast` mit DFlash2, also so, wie der Launcher die Profile ausliefert, hält der Port die Parität auf allen sechs Routen für zwei Karten. Bis 2 048 Token sind Token, Logprobs und die angenommenen Drafts jedes Schritts bitgleich. Darüber gilt dasselbe, wenn der Port die Blockauswahl der Referenz nachspielt; ohne Nachspielen liegt er in ihrer Streuung. INT4 wird wie bisher bei jeder Länge an der Streuung gemessen.

Beide Seiten liefen mit CUDA-Graphen, allen Prefill-Wegen aus §18 und dem All-Reduce über PCIe-IPC. Eine Ausnahme: Spielt der Port die Blockauswahl nach, rechnet er den Decode des Zielmodells ohne Graph, in denselben Formen (§17); der Draft behält seinen. Mit allen Graphen liefen die kurzen Lasten aus §21.1 und alles über HTTP. Blockzahl und Startprüfung sind wie in §15 festgelegt. Die Geschwindigkeit ist damit nicht gemessen.

### 21.1 Engine gegen Engine

Aufbau und Lasten wie in §15.1, beide Seiten in `fast` mit DFlash2:

| Route | Last | Schritte | angenommene / geprüfte Drafts | Anfragen bitgleich bis 2 048 | darüber |
|---|---|---:|---:|---:|---:|
| 4×262K | alle Anfragen, mit Blockauswahl | 1 353 | 9 650 / 32 130 | 43/43 | 39/39 |
| 3×300K | alle Anfragen, mit Blockauswahl | 1 697 | 9 787 / 31 318 | 43/43 | 39/39 |
| 2×524K | alle Anfragen, mit Blockauswahl | 2 545 | 9 741 / 32 662 | 43/43 | 39/39 |
| 1×1M | ohne lange Prompt-Logprobs, mit Blockauswahl | 4 954 | 9 633 / 31 962 | 42/42 | 37/37 |
| 4×262K | nur kurze, ohne Eingriff | 894 | 6 882 / 22 764 | 43/43 | – |
| 3×300K | nur kurze, ohne Eingriff | 1 115 | 6 937 / 22 358 | 43/43 | – |
| 2×524K | nur kurze, ohne Eingriff | 1 687 | 7 003 / 22 764 | 43/43 | – |
| 4×262K | Verdrängung, 235 Blöcke, mit Blockauswahl | 440 | 2 072 / 5 481 | 5/5 | 6/6 |

- **Schedule und Drafts sind in jedem Schritt aller acht Läufe gleich.** In den drei Läufen mit allen Anfragen und auf 1×1M kamen je 99 072 Token aus dem Präfix-Cache. Im Lauf mit Verdrängung verlor zweimal eine Anfrage ihre Blöcke und setzte später fort.
- **Zwei Anfragen ohne Seed** je Lauf mit allen Anfragen und auf 1×1M zählen in der Tabelle nicht mit. Sie bekommen wie in §15.1 die Token der Referenz vorgegeben.
- 4×262K mit allen Anfragen lief zweimal: vor und nach der Änderung aus §20.3, beide Male gleich.

### 21.2 Server gegen Server

Voller Satz auf allen Routen, eine Anfrage zur Zeit, ohne Eingriff:

| Route | Prompts bis 2 048 | darüber | Sampling mit Seed | Einzelanfragen, ohne / mit Bildern | Chats mit Bildern bis 2 048 | darüber | mehrere Chats mit Bildern zugleich |
|---|---|---|---|---|---|---|---|
| 1×1M | 32/32 bitgleich | 18 in der Streuung | 25/25 bitgleich | 61/61, 27/27 gleich | 37/37 bitgleich | 20 in der Streuung | – |
| 4×262K | 32/32 bitgleich | 18 in der Streuung | 25/25 bitgleich | 61/61, 27/27 gleich | 37/37 bitgleich | 20 in der Streuung | 32/32 bitgleich |
| 3×300K | 32/32 bitgleich | 18 in der Streuung | 25/25 bitgleich | 61/61, 27/27 gleich | 37/37 bitgleich | 20 in der Streuung | 32/32 bitgleich |
| 2×524K | 32/32 bitgleich | 18 in der Streuung | 25/25 bitgleich | 61/61, 27/27 gleich | 37/37 bitgleich | 20 in der Streuung | 32/32 bitgleich |
| NVFP4-KV 1×208K | 32/32 bitgleich | 17 in der Streuung | 25/25 bitgleich | 61/61, 27/27 gleich | 40/40 bitgleich | 12 in der Streuung | – |
| INT4 1×420K | 50 in der Streuung, alle Längen | | 25 in der Streuung | siehe unten | 57 in der Streuung, alle Längen | | – |

- **Aus dem Präfix-Cache** laufen auf den FP8-KV-Routen 17 Prompts und 19 Bild-Chats ein zweites Mal, alle über 2 048 Token. Auch sie liegen in der Streuung.
- **Mehrere Bild-Chats zugleich** (je 37): Fünf liegen über 2 048 Token. Am weitesten steht der Port auf 2×524K bei einem davon, auf 3×300K bei vier, auf 4×262K bei drei und in einem zweiten Lauf (§21.3, Punkt 5) bei vier; erwartet sind 2,5 / 2,5 / 3,3 / 2,5, p = 0,97 / 0,19 / 0,79 / 0,19.
- **`/metrics`:** Der Launcher schaltet die Statistik in `fast` ab, dann zeigt die Referenz keine Zähler der Engine. Der Port macht das jetzt genauso (§21.3).

**Streuung** (`spread.py`; Aufbau wie in §15.2). Auf 2×524K und 3×300K zählen die drei Referenzläufe von 4×262K mit, denn mit einer Anfrage zur Zeit rechnen die drei Routen dasselbe:

| Route, Schritt | Port am weitesten | erwartet | p | angenommene Drafts Port | Referenz |
|---|---:|---:|---:|---:|---:|
| 1×1M, Prompts | 7 von 18 | 9,0 | 0,88 | 32,1 % | 30,3 / 31,7 / 31,6 % |
| 1×1M, Prompts aus dem Cache | 10 von 17 | 11,3 | 0,83 | 30,5 % | 30,2 / 30,6 % |
| 1×1M, Bilder | 12 von 20 | 13,3 | 0,81 | 22,8 % | 22,4 / 22,1 % |
| 1×1M, Bilder aus dem Cache | 9 von 19 | 12,7 | 0,98 | 21,9 % | 21,7 / 22,1 % |
| 4×262K, Prompts | 3 von 18 | 9,0 | > 0,99 | 31,5 % | 31,6 / 31,1 / 32,6 % |
| 4×262K, Prompts aus dem Cache | 7 von 17 | 11,3 | 0,99 | 30,8 % | 29,9 / 32,7 % |
| 4×262K, Bilder | 10 von 20 | 13,3 | 0,96 | 22,8 % | 24,0 / 22,2 % |
| 4×262K, Bilder aus dem Cache | 8 von 19 | 12,7 | 0,99 | 22,9 % | 22,4 / 21,4 % |
| 3×300K, Prompts | 5 von 18 | 7,2 | 0,91 | 32,3 % | 30,7 / 31,6 / 31,1 / 32,6 % |
| 3×300K, Prompts aus dem Cache | 8 von 17 | 8,5 | 0,69 | 31,0 % | 30,5 / 29,9 / 32,7 % |
| 3×300K, Bilder | 7 von 20 | 10,0 | 0,94 | 22,3 % | 22,8 / 24,0 / 22,2 % |
| 3×300K, Bilder aus dem Cache | 8 von 19 | 9,5 | 0,82 | 22,7 % | 22,4 / 22,4 / 21,4 % |
| 2×524K, Prompts | 4 von 18 | 7,2 | 0,97 | 32,3 % | 32,5 / 31,6 / 31,1 / 32,6 % |
| 2×524K, Prompts aus dem Cache | 3 von 17 | 8,5 | > 0,99 | 32,3 % | 31,3 / 29,9 / 32,7 % |
| 2×524K, Bilder | 10 von 20 | 10,0 | 0,59 | 22,9 % | 24,1 / 24,0 / 22,2 % |
| 2×524K, Bilder aus dem Cache | 9 von 19 | 9,5 | 0,68 | 23,4 % | 22,1 / 22,4 / 21,4 % |
| NVFP4-KV, Prompts | 7 von 17 | 8,5 | 0,83 | 31,9 % | 32,8 / 32,3 / 29,9 % |
| NVFP4-KV, Bilder | 5 von 12 | 8,0 | 0,98 | 20,0 % | 21,2 / 20,0 % |
| INT4, Prompts | 21 von 50 | 25,0 | 0,90 | 32,9 % | 32,9 / 31,9 / 31,5 % |
| INT4, Prompts aus dem Cache | 9 von 17 | 8,5 | 0,50 | 30,7 % | 32,1 / 30,4 / 31,9 % |
| INT4, Sampling | 16 von 25 | 12,5 | 0,12 | 23,7 % | 24,3 / 23,9 / 24,6 % |
| INT4, Bilder | 36 von 57 | 28,5 | 0,03 | 23,8 % | 25,0 / 24,1 / 25,0 % |
| INT4, Bilder aus dem Cache | 7 von 19 | 9,5 | 0,92 | 21,6 % | 22,7 / 23,5 / 23,0 % |

Zwei Auffälligkeiten habe ich nachgeprüft:

- **Auf den NVFP4-Routen steht der Port seltener am weitesten ab als erwartet.** Das Kriterium verlangt nur das Gegenteil. Trotzdem die Frage, ob er anders streut: `permutation.py` stellt die drei Läufe des Ports auf 2×524K, 3×300K und 4×262K den vier oder fünf der Referenz gegenüber und vergleicht mit allen anderen Aufteilungen derselben Läufe. Zwischen den Seiten liegen die Läufe so weit auseinander wie innerhalb: Der Anteil der Aufteilungen mit mindestens so großem Abstand ist 0,63 bei Prompts, 1,00 bei Prompts aus dem Cache, 0,71 bei Bildern und 0,14 bei Bildern aus dem Cache.
- **INT4, Bilder (p = 0,03).** Unter 23 Zeilen ist etwa eine solche zu erwarten. Zur Klärung liefen die Bild-Chats noch viermal im Port und dreimal in der Referenz. Der erste Lauf des Ports zählt im Test nicht mit, denn er hat die Prüfung ausgelöst. Nach der ersten Hälfte dieser Läufe stand es 0,13; mit nur zwei Läufen des Ports sagt das wenig. Vor der zweiten Hälfte habe ich deshalb festgelegt, was zählt: die vier neuen Läufe gegen alle sechs der Referenz, mittlerer Abstand, Grenze 0,05. Ergebnis: 0,19, beim größten Abstand 0,47. Der Port ist nicht von der Referenz zu unterscheiden.

**INT4, Einzelanfragen:** Der Port stimmt mit den drei Referenzläufen in 31 bis 35 von 61 Antworten überein, die Referenzläufe untereinander in 31 bis 35. Mit Bildern sind es 13 bis 16 von 27 gegen 11 bis 14. Vier Antworten ohne Bilder und eine mit nennt der Bericht abweichend, eine weitere verteilt denselben Text anders auf die Ereignisse. Abweichend heißt: Die drei Aufnahmen sind sich einig und der Port nicht, oder seine Antwort hat eine andere Form als alle drei. Stellt man jeden der vier Läufe den drei anderen gegenüber, sieht es für alle ähnlich aus: Ohne Bilder sind beim Port 4 Antworten abweichend, bei den Referenzläufen je 3; mit Bildern beim Port eine, bei den Referenzläufen 0 bis 2.

### 21.3 Was dabei auffiel

1. **`--disable-log-stats` fehlte.** Der Launcher setzt den Schalter in allen Modi außer `safe`. Der Server des Ports kennt ihn jetzt und zeigt dann wie die Referenz keine Zähler der Engine. Der Lauf auf 1×1M war älter; bei ihm stehen die Zähler nur auf der Seite des Ports.
2. **Der Schritt wartete auf den vorigen Draft.** Das fand sich beim Messen der CPU-Zeit und steht in §20.3. Es betraf nur die Zeit, nicht die Ergebnisse.
3. **Auf 2×524K und 3×300K wurden die Slots zu früh frei.** `image_groups.py` hält sie besetzt, bis alle Chats einer Gruppe eingereiht sind. Mit zwei oder drei Slots war `fast` dafür zu schnell, auf beiden Seiten: Drei Läufe brachen in diesem Schritt ab. Die Füllanfragen bekommen jetzt umso mehr Token, je weniger Slots es gibt. Die fehlenden Schritte liefen danach auf beiden Seiten nach.
4. **Der Bericht zeigte abgebrochene Läufe als bestanden.** Er verglich null Prompts und meldete „PASS“. Jetzt nennt er jeden fehlenden Schritt und fällt durch.
5. **Mehrere Bild-Chats zugleich hängen am Vorlauf.** Liegt ein Bild aus dem Schritt davor noch im Encoder-Cache, rechnet der Bild-Encoder das nächste allein statt zusammen mit ihm, und die Bits beider ändern sich. Auf 4×262K zerfallen die Referenzläufe deshalb in zwei Klassen: mit den Bild-Chats davor und ohne. Innerhalb einer Klasse sind sie bitgleich, zwischen ihnen weichen 12 von 32 Chats ab. Der Port verhält sich genauso: Mit den Bild-Chats davor ist er gleich der einen Klasse, ohne sie gleich der anderen, je 32/32. Der Bericht vergleicht diese Gruppen jetzt nur noch bei gleichem Vorlauf.

### 21.4 Werkzeuge

- `http_report.sh` nennt fehlende Schritte und lässt bei Bildgruppen Läufe mit anderem Vorlauf aus; `compare.py` lehnt eine leere Aufzeichnung ab.
- `permutation.py` ist neu: ein Permutationstest über mehrere Läufe beider Seiten, mit dem Abstand aus `spread.py`.
- `image_groups.py` richtet die Länge der Füllanfragen nach der Zahl der Slots.

### 21.5 Prüfung

Am 2026-12-26 auf ki-rig: 188 Tests ohne GPU bestanden, keiner übersprungen, `clippy -D warnings` und `fmt --check` sauber. Der ganze Satz der 275 GPU-Tests lief zuletzt nach Baustein 16 (§22.6). Seither hat sich im Rust-Code nur der Server geändert (`--disable-log-stats`).

**Noch offen:**

- Geschwindigkeit mit Drafts. Gemessen in §24.
- 4×262K und 2×524K startet die Referenz mit DFlash2 auf diesem Rechner nur mit abgeschalteter Startprüfung (§4). Die Parität dort gilt für 399 Blöcke, nicht für volle Kontexte in allen Slots.
- Verdrängung mit Drafts ist nur auf 4×262K gelaufen.

## 22. Unterbrochene Graphen (Baustein 16)

**Ergebnis:** Der Port nimmt die unterbrochenen Graphen von `normal` und `aggressive` auf und spielt sie ab: 42 Teilgraphen je Größe, dazwischen laufen GDN, QSA und die Faltung der N-Gramm-Schicht ohne Graph. Aufnahmen der Referenz aus beiden Modi sind bitgleich nachgespielt, auch aufgefüllte Schritte.

### 22.1 Welcher Schritt in welchem Graphen läuft

| Schritt | `normal` | `aggressive` |
|---|---|---|
| alle Anfragen prüfen ihre sieben Drafts | unterbrochener Graph | voller Graph |
| anderer Schritt mit bis zu 16 Token je möglicher Anfrage | unterbrochener Graph | unterbrochener Graph |
| längerer Schritt | ohne Graph | ohne Graph |
| Draft-Modell | ohne Graph | voller Graph |

- **Größen** wie in der Referenz (`_set_cudagraph_sizes`): 1, 2, 4, dann in Achterschritten bis 16 Token je möglicher Anfrage, also 5 Graphen auf 1×1M und 11 auf 4×262K. Ein Schritt nimmt den kleinsten, der reicht, und füllt auf.
- **Auffüllen:** In den Zeilen hinter dem Schritt bleibt stehen, was frühere Schritte dort hinterlassen haben. Die MoE-Schichten lassen sie über die Maske `is_padding` aus, die Kerne an den Bruchstellen sehen nur die echten Zeilen, und die Ausgabe wird auf sie gekürzt. In allen anderen Schichten rechnet jede Zeile für sich.

### 22.2 Was neu ist

- **Kerne** (`vllm-model/src/cores.rs`): Was an den Bruchstellen läuft, ist im Port ein eigener Schritt, der seine Eingaben von festen Adressen liest und seine Ausgabe dorthin schreibt. Ohne Graph läuft derselbe Code.
- **Aufnahme in Teilen** (`DecoderModel::forward_in_pieces`, `vllm_sys::GraphPool::pieces`): Der Pool behält den Speicher über alle Teile hinweg. Was ein Teil an den nächsten Kern oder Teil weitergibt, bleibt als Alias ohne Besitz erreichbar, wie `weak_ref_tensors` in der Referenz.
- **Reihenfolge der Aufnahme** wie in der Referenz: erst die unterbrochenen Graphen vom größten zum kleinsten, dann die vollen, dann der Draft, alle in einem Pool.
- **Speicher:** Die Messung aus §17.1 zählt die unterbrochenen Graphen mit.
- `rustport-server` und `rustport-engine` nehmen `--mode normal` und `--mode aggressive`.

### 22.3 Prüfung

- **Graphen in Teilen** (`vllm-sys/tests/cuda_graph.rs`): Aufnahme mit Bruchstellen und Abspielen gegen dieselbe Rechnung ohne Graph.
- **Ganze Schritte** (`vllm-runner/tests/drafts.rs`): Aufnahmen der Referenz aus beiden Modi auf 4×262K und 1×1M, nachgespielt mit Graphen und ohne. Token, Logprobs, Zustände, Drafts und Annahmen sind bitgleich. Der Test hält auch fest, welcher Schritt in welchem Graphen lief:

| Aufnahme | Schritte in unterbrochenen Graphen, nach Größe |
|---|---|
| `normal`, 4×262K | 8: 35, 16: 18, 24: 7, 32: 4, 40: 1, 48: 1, 56: 1 |
| `normal`, 1×1M | 8: 33 |
| `aggressive`, 1×1M | keine; 32 Schritte im vollen Graphen |

- **Ausfall** (`vllm-runner/tests/failures.rs`): Scheitert ein Rang zwischen zwei Graphen, enden beide.

### 22.4 Speicher und Blockzahl in allen Modi

Mit DFlash2, `GPU_UTIL` 0,95 und den Bildeinstellungen des Profils, jede Route in eigenen Prozessen gemessen (`vllm-runner/tests/engine.rs`). Port / Referenz (§4):

| Route | nötig | `safe` | `fast` | `normal` | `aggressive` |
|---|---|---|---|---|---|
| 1×1M | 499 | 554 / 538 | 548 / 538 | 543 / 527 | 542 / 520 |
| 2×524K | 542 | 554 / 539 | 546 / 537 | 540 / 508 | 537 / 500 |
| 3×300K | 522 | 554 / 539 | 545 / 536 | 537 / 505 | 533 / 496 |
| 4×262K | 628 | 552 / 538 | 525 / 520 | 533 / 499 | 527 / 492 |

- **2×524K** startet im Port in `safe` und `fast`; in `normal` fehlen 2 Blöcke, in `aggressive` 5. Die Referenz startet die Route in keinem Modus.
- **3×300K** startet im Port in allen Modi, in der Referenz nur in `safe` und `fast`.
- **4×262K** startet auf beiden Seiten in keinem Modus.
- Für die Graphen gehen 0,08 bis 0,33 GiB ab. Nach dem Start sind je Karte 0,47 bis 0,72 GiB frei. Der Start dauert 18 bis 20 s.

### 22.5 Eingebaute Fehler

Sechs Fehler, jeder einzeln eingebaut. Vier fielen sofort auf: ein zu großer Graph, falsche Positionen, ein fehlender letzter Teil, übergangene volle Graphen in `aggressive`. Zwei zuerst nicht:

| Zuerst nicht bemerkt | fällt jetzt auf in |
|---|---|
| Keine Zeile gilt als aufgefüllt | einem neuen Unit-Test der Maske. Die Ausgabe der echten Zeilen ändert sich nicht, denn jede rechnet für sich |
| Die Eingaben der Kerne bleiben während der Aufnahme belegt | der Speichermessung, die jetzt eine Obergrenze von 0,35 GiB für die Graphen verlangt. Der Fehler kostet nur Speicher: auf 4×262K in `normal` 0,44 statt 0,24 GiB |

### 22.6 Prüfung

Am 2026-12-26 auf ki-rig, für die Bausteine 12 bis 14 und 16 zusammen: 275 GPU-Tests (`vllm-sys`, `vllm-model`, `vllm-runner`) und 187 Tests ohne GPU bestanden, keiner übersprungen, `clippy -D warnings` und `fmt --check` sauber.

Im ganzen Lauf bestanden zuerst 274 der 275 GPU-Tests. Der Test der simulierten TP-Gruppe (`vllm-sys/tests/sim_tp.rs`) kannte die Fälle der Sequenzparallelität nicht, die Baustein 12 der Referenzrechnung hinzugefügt hat. Er prüft sie jetzt mit und besteht; dafür liefen danach die vier Testprogramme der Kollektive noch einmal, nicht der ganze Satz.

**Noch offen:** nichts aus diesem Baustein. Die Parität in beiden Modi steht in §23, die Geschwindigkeit in §24.

## 23. Parität in `normal` und `aggressive` (Baustein 17)

**Ergebnis:** Auch in `normal` und `aggressive` mit DFlash2 hält der Port die Parität, auf allen fünf Routen, die diese Modi zulassen. NVFP4-KV läuft nur in `fast`. Bis 2 048 Token sind Token, Logprobs und die angenommenen Drafts jedes Schritts bitgleich. Darüber gilt dasselbe, wenn der Port die Blockauswahl der Referenz nachspielt; ohne Nachspielen liegt er in ihrer Streuung. INT4 wird bei jeder Länge an der Streuung gemessen.

Die Tiefe folgt der Tabelle in [PLAN-PHASE6.md](PLAN-PHASE6.md) §4: der volle Satz auf 1×1M und 4×262K, der kurze (Prompts bis 2 048 Token, ohne Bilder) auf 2×524K, 3×300K und INT4. Beide Seiten liefen mit den Graphen ihres Modus (§22.1). Beim Nachspielen der Blockauswahl bleiben die unterbrochenen Graphen in Betrieb, denn die Auswahl fällt an einer Bruchstelle. Nur die vollen Graphen des Zielmodells in `aggressive` entfallen dann wie in §21. Blockzahl und Startprüfung sind wie in §15 festgelegt. Die Geschwindigkeit ist damit nicht gemessen.

### 23.1 Engine gegen Engine

| Modus | Route | Last | Schritte | angenommene / geprüfte Drafts | Anfragen bitgleich bis 2 048 | darüber |
|---|---|---|---:|---:|---:|---:|
| `normal` | 4×262K | alle Anfragen, mit Blockauswahl | 1 331 | 9 708 / 31 514 | 43/43 | 39/39 |
| `normal` | 1×1M | ohne lange Prompt-Logprobs, mit Blockauswahl | 4 888 | 9 766 / 31 500 | 42/42 | 37/37 |
| `normal` | 4×262K | nur kurze, ohne Eingriff | 903 | 6 799 / 22 771 | 43/43 | – |
| `normal` | 3×300K | nur kurze, ohne Eingriff | 1 133 | 6 989 / 22 414 | 43/43 | – |
| `normal` | 2×524K | nur kurze, ohne Eingriff | 1 676 | 7 034 / 22 505 | 43/43 | – |
| `normal` | 4×262K | Verdrängung, 235 Blöcke, mit Blockauswahl | 452 | 2 059 / 5 341 | 5/5 | 6/6 |
| `aggressive` | 4×262K | alle Anfragen, mit Blockauswahl | 1 327 | 9 671 / 31 542 | 43/43 | 39/39 |
| `aggressive` | 1×1M | ohne lange Prompt-Logprobs, mit Blockauswahl | 4 919 | 9 728 / 31 717 | 42/42 | 37/37 |
| `aggressive` | 4×262K | nur kurze, ohne Eingriff | 913 | 6 804 / 22 568 | 43/43 | – |
| `aggressive` | 3×300K | nur kurze, ohne Eingriff | 1 124 | 7 006 / 22 491 | 43/43 | – |
| `aggressive` | 2×524K | nur kurze, ohne Eingriff | 1 675 | 7 008 / 22 540 | 43/43 | – |
| `aggressive` | 4×262K | Verdrängung, 235 Blöcke, mit Blockauswahl | 449 | 2 049 / 5 586 | 5/5 | 6/6 |

- **Schedule und Drafts sind in jedem Schritt aller zwölf Läufe gleich.** In den Läufen mit allen Anfragen und auf 1×1M kamen je 99 072 Token aus dem Präfix-Cache. In den Läufen mit Verdrängung verlor in `normal` vier Mal eine Anfrage ihre Blöcke und setzte später fort, in `aggressive` zwei Mal. Die Tabelle in PLAN-PHASE6 §4 verlangt diese Läufe nicht; sie kamen dazu, weil sie in beiden Modi noch fehlten.
- **Zwei Anfragen ohne Seed** je Lauf mit allen Anfragen und auf 1×1M zählen in der Tabelle nicht mit. Sie bekommen wie in §15.1 die Token der Referenz vorgegeben.

### 23.2 Server gegen Server

Eine Anfrage zur Zeit, ohne Eingriff. Beide Modi haben dasselbe Ergebnis:

| Route | Satz | Prompts bis 2 048 | darüber | Sampling mit Seed | Einzelanfragen, ohne / mit Bildern | Chats mit Bildern bis 2 048 | darüber | mehrere Chats mit Bildern zugleich |
|---|---|---|---|---|---|---|---|---|
| 1×1M | voll | 32/32 bitgleich | 18 in der Streuung | 25/25 bitgleich | 61/61, 27/27 gleich | 37/37 bitgleich | 20 in der Streuung | – |
| 4×262K | voll | 32/32 bitgleich | 18 in der Streuung | 25/25 bitgleich | 61/61, 27/27 gleich | 37/37 bitgleich | 20 in der Streuung | 32/32 bitgleich |
| 3×300K | kurz | 32/32 bitgleich | – | 25/25 bitgleich | 61/61 gleich | – | – | – |
| 2×524K | kurz | 32/32 bitgleich | – | 25/25 bitgleich | 61/61 gleich | – | – | – |
| INT4 1×420K | kurz | 32 in der Streuung | – | 25 in der Streuung | siehe unten | – | – | – |

- **Aus dem Präfix-Cache** laufen auf 1×1M und 4×262K 17 Prompts und 19 Bild-Chats ein zweites Mal, alle über 2 048 Token. Auch sie liegen in der Streuung.
- **Mehrere Bild-Chats zugleich** auf 4×262K (je 37, davon fünf über 2 048 Token) liefen mit und ohne die Bild-Chats davor (§21.3, Punkt 5), verglichen jeweils mit den Referenzläufen gleicher Vorgeschichte: jedes Mal 32/32 bitgleich. Bei den fünf langen steht der Port in `normal` bei 5 und 1 am weitesten ab (erwartet 3,3 und 2,5, p = 0,13 und 0,97), in `aggressive` bei 5 und 2 (p = 0,13 und 0,81).
- **Startprüfungen des Launchers:** Seine unveränderten Skripte bestehen auf 1×1M und 4×262K in beiden Modi gegen den Port.
- **`/metrics`** zeigt wie in `fast` auf keiner Seite Zähler der Engine.

**Streuung** (`spread.py`; Aufbau wie in §15.2):

| Modus | Route, Schritt | Port am weitesten | erwartet | p | angenommene Drafts Port | Referenz |
|---|---|---:|---:|---:|---:|---:|
| `normal` | 1×1M, Prompts | 10 von 18 | 9,0 | 0,41 | 32,0 % | 30,7 / 31,3 / 32,1 % |
| `normal` | 1×1M, Prompts aus dem Cache | 11 von 17 | 11,3 | 0,67 | 31,1 % | 30,1 / 31,4 % |
| `normal` | 1×1M, Bilder | 14 von 20 | 13,3 | 0,48 | 21,4 % | 20,9 / 22,4 % |
| `normal` | 1×1M, Bilder aus dem Cache | 14 von 19 | 12,7 | 0,35 | 22,3 % | 20,1 / 22,4 % |
| `normal` | 4×262K, Prompts | 8 von 18 | 9,0 | 0,76 | 33,8 % | 33,0 / 30,3 / 31,4 % |
| `normal` | 4×262K, Prompts aus dem Cache | 11 von 17 | 11,3 | 0,67 | 30,5 % | 30,8 / 32,8 % |
| `normal` | 4×262K, Bilder | 16 von 20 | 13,3 | 0,15 | 22,6 % | 22,2 / 22,3 % |
| `normal` | 4×262K, Bilder aus dem Cache | 16 von 19 | 12,7 | 0,08 | 20,6 % | 22,2 / 22,0 % |
| `normal` | INT4, Prompts | 17 von 32 | 16,0 | 0,43 | 32,3 % | 32,3 / 31,6 / 31,6 % |
| `normal` | INT4, Sampling | 12 von 25 | 12,5 | 0,66 | 23,2 % | 24,4 / 23,7 / 23,3 % |
| `aggressive` | 1×1M, Prompts | 5 von 18 | 9,0 | 0,99 | 32,2 % | 31,9 / 31,9 / 31,0 % |
| `aggressive` | 1×1M, Prompts aus dem Cache | 11 von 17 | 11,3 | 0,67 | 32,1 % | 32,0 / 31,5 % |
| `aggressive` | 1×1M, Bilder | 9 von 20 | 13,3 | 0,99 | 23,2 % | 21,4 / 22,4 % |
| `aggressive` | 1×1M, Bilder aus dem Cache | 15 von 19 | 12,7 | 0,19 | 22,5 % | 24,2 / 22,2 % |
| `aggressive` | 4×262K, Prompts | 6 von 18 | 9,0 | 0,95 | 31,9 % | 31,8 / 31,3 / 32,8 % |
| `aggressive` | 4×262K, Prompts aus dem Cache | 10 von 17 | 11,3 | 0,83 | 30,6 % | 31,8 / 32,6 % |
| `aggressive` | 4×262K, Bilder | 14 von 20 | 13,3 | 0,48 | 21,2 % | 23,1 / 23,0 % |
| `aggressive` | 4×262K, Bilder aus dem Cache | 11 von 19 | 12,7 | 0,85 | 23,1 % | 22,6 / 22,5 % |
| `aggressive` | INT4, Prompts | 15 von 32 | 16,0 | 0,70 | 31,9 % | 30,6 / 30,4 / 30,2 % |
| `aggressive` | INT4, Sampling | 7 von 25 | 12,5 | 0,99 | 22,9 % | 25,3 / 23,3 / 25,5 % |

Zwei Stellen habe ich mit weiteren Läufen nachgeprüft. Was als bestanden gilt, stand vorher fest: der mittlere Abstand im Permutationstest (`permutation.py`), Grenze 0,05 bei den Einzelanfragen und 0,025 je Schritt bei den Bildern. Der Lauf des Ports, der die Prüfung ausgelöst hat, zählt jeweils nicht mit.

| Prüfung | Läufe Port / Referenz | Abstand im Port | in der Referenz | zwischen beiden | p |
|---|---|---:|---:|---:|---:|
| `aggressive`, INT4, Einzelanfragen (Anteil verschiedener Antworten) | 4 / 6 | 0,432 | 0,437 | 0,429 | 0,85 |
| `normal`, 4×262K, Bilder | 4 / 4 | 1,65 | 1,68 | 1,68 | 0,37 |
| `normal`, 4×262K, Bilder aus dem Cache | 4 / 4 | 1,71 | 1,70 | 1,76 | 0,20 |

- **INT4, Einzelanfragen in `aggressive`:** Stellt man jeden der ersten vier Läufe den drei anderen gegenüber, nennt `http_compare.py` beim Port 5 von 61 Antworten abweichend, bei den Referenzläufen 3, 0 und 1. Abweichend heißt: Die drei anderen sind sich einig und dieser Lauf nicht, oder seine Antwort hat eine andere Form als alle drei. Mit den neuen Läufen verschwindet der Unterschied: Port und Referenz sind voneinander so weit entfernt wie die Referenzläufe untereinander.
- **INT4, Einzelanfragen in `normal`:** Hier ist beim Port eine Antwort abweichend, bei den Referenzläufen sind es 6, 0 und 1. Bei dieser einen, `chat-stream`, kam das Ende des Textes in einem eigenen Schritt; das letzte Ereignis trägt dann keinen Text mehr.
- **4×262K, Bilder in `normal`:** Der Port stand in beiden Schritten bei 16 Chats am weitesten ab (p = 0,15 und 0,08). Der mittlere Abstand bestätigt das nicht. Die zweite Kennzahl von `permutation.py`, bei wie vielen Chats das am weitesten entfernte Paar aus einem Lauf des Ports und einem der Referenz besteht, ist bei den Bildern aus dem Cache auffällig: 16 von 19, Anteil 0,029. Mit dem ersten Lauf des Ports dazu sind es 12 von 19, Anteil 0,35. Ich werte das als Zufall: Es ist eine von sechs Kennzahlen dieser drei Prüfungen, und die mittleren Abstände liegen fast gleichauf.

### 23.3 Werkzeuge

`permutation.py` vergleicht mit `--answers` auch die Einzelanfragen mehrerer Läufe. Der Abstand zweier Antworten ist dann 1, wenn `http_compare.py` sie verschieden nennt, sonst 0.

### 23.4 Prüfung

Der Rust-Code ist seit der Prüfung in §21.5 unverändert; dort bestanden am selben Tag 188 Tests ohne GPU, `clippy -D warnings` und `fmt --check`. Alle Läufe dieses Abschnitts stammen vom 2026-12-26 und endeten ohne Fehler. Danach lief auf demselben Stand der ganze Satz der GPU-Tests in einem Durchgang: 275 bestanden, keiner übersprungen.

**Noch offen:**

- Geschwindigkeit mit Drafts. Gemessen in §24.
- 2×524K, 3×300K und INT4 liefen in diesen Modi nur mit dem kurzen Satz und ohne Bilder.
- 2×524K, 3×300K und 4×262K startet die Referenz in diesen Modi auf diesem Rechner nur mit abgeschalteter Startprüfung (§4). Die Parität dort gilt für 399 Blöcke, nicht für volle Kontexte in allen Slots.
- Verdrängung mit Drafts ist nur auf 4×262K gelaufen.


## 24. Leistungstest und Host-Zielwerte (Baustein 18)

**Ergebnis:** In der ausgelieferten Einstellung `fast` mit DFlash2 erreicht der Port auf allen sechs Routen alle Zielwerte: Prefill und Decode gleichauf mit der Referenz (−0,7 bis +1,2 %), das erste Token nach einem Bild nach 61 bis 68 % ihrer Zeit, ein Vierzehntel der Server-CPU, ein Viertel der Startzeit. In `normal`, `aggressive` und `safe` verfehlt er auf 1×1M ein Ziel knapp: Das erste Token nach einem Bild braucht 0,81 bis 0,82 der Referenzzeit statt höchstens 0,8 (§24.4).

### 24.1 Messaufbau

- **Hardware:** 2 × RTX 2080 Ti 22 GB, 260 W je Karte (freigegeben am 2026-12-26, vor jedem Lauf geprüft), 64 GB RAM, Ryzen 5 5600X, sonst keine Last. Unter Last höchstens 80 °C, 227 bis 257 W und 1 830 bis 1 905 MHz.
- **Einstellung:** die Profile mit DFlash2 (sieben Token) und Präfix-Caching, `GPU_UTIL` wie im Profil, bei INT4 0,95. Jede Seite bestimmt ihre Blockzahl selbst. Routen, deren KV-Cache nicht alle Anfragen in voller Länge fasst, starten ohne diese Prüfung (§4).
- **Neun Runden, abwechselnd**, je Runde ein Lauf beider Seiten; die Reihenfolge wechselt von Runde zu Runde. `fast` auf allen sechs Routen, die drei übrigen Modi auf 1×1M. Die Runden 1 bis 3 (Stand 3d3dc4963b) und 4 bis 6 (6d4ef2dffe) haben zwei der Mängel aus §24.2 gezeigt, die Runden 7 bis 9 laufen auf dem endgültigen Stand (aa78d7db64, 2026-12-27).
- **Welche Runden zählen**, stand vor den Runden 7 bis 9 fest: für den Leistungstest des Launchers der Median der Runden 4 bis 9, für alles andere nur 7 bis 9.
- **Lasten:** der Leistungstest des Launchers (3 × 4 096/128, 1 × 32 768/512) und der Client aus Phase 0 wie in [BEFUND-PHASE5](BEFUND-PHASE5.md) §21.1. Neu ist `bench_parallel.py`: Auf Routen mit mehreren Anfragen sind alle Slots zugleich belegt.
- **Kalter Start:** [BASELINE.md](BASELINE.md) versteht darunter einen leeren Triton- und FlashInfer-Cache, also einen Start, bei dem die Referenz ihre Kernel neu übersetzt. Dazu kommt hier ein zweiter Fall: `cold_cache.py` nimmt vorher die Dateien des Images, des Checkpoints und der Kernel aus dem Seiten-Cache, sodass alles von der Platte kommt.

**Gleiche Prompts für beide Seiten.** Mit DFlash2 hängt der Decode vom Text ab, denn der bestimmt, wie viele Drafts das Ziel annimmt. Bei 32 768/512 sind das 64 bis 67 Schritte, und jeder macht 1,5 % aus. Der Launcher schreibt die Uhrzeit in seine Prompts, der Client den Namen des Laufs. Beide Seiten hatten dadurch verschiedene Texte. `RUSTPORT_BENCH_ROUND` legt die Prompts jetzt je Runde fest.

**Pause vor jeder Anfrage.** Nach dem letzten Token rechnen beide Seiten noch einen Schritt, der schon eingeplant war. Der Client schickte die nächste Anfrage sofort, und sie wartete auf diesen Rest. Den Port traf das mit rund 14 ms, die Referenz mit 4 ms, weil der Client bei ihr länger braucht, um die CPU-Zeit ihrer sechs Prozesse zu lesen. Bei Bildern in `aggressive` hieß das 114 gegen 124 ms statt 100 gegen 120 ms. Der Client wartet jetzt vor jeder Anfrage 0,3 s.

### 24.2 Was die Messung gezeigt hat

Vier Stellen im Port kosteten Zeit. An allen bleiben die Ergebnisse bitgleich, deshalb haben die Paritätsläufe sie nicht gezeigt.

**Der falsche GDN-Kernel im Prefill von `fast`.** Die erste Messung ergab auf 1×1M 6,2 % weniger Prefill bei 4 096 Token und 5,7 % weniger bei 32 768. Ein Vergleich aller Kernel mit den Traces aus Phase 0 führte zum Prefill von GDN: Die Referenz nimmt mit `VLLM_QWEN4_SM75_TUNING=1` eine zweite Fassung aus der Fork-Bibliothek. [INVENTORY.md](INVENTORY.md) nennt beide Fassungen, der Port nahm immer die erste. Er wählt sie jetzt wie die Referenz, samt `VLLM_QWEN4_SM75_GDN_WARPS=2`, dem Wert des Launchers. `vllm-runner/tests/drafts.rs` vergleicht die gewählte Fassung in jedem Schritt mit dem Mitschnitt; mit dem alten Kernel schlägt der Test fehl.

Die Variable wirkt in der Referenz an acht Stellen: `model.py` (zwei), `qsa.py` (fünf, zusammen drei Wege) und im GDN-Prefill. Eine neunte in `fused_sigmoid_gating.py` greift nur bei TP4. Mit der Korrektur sind alle acht abgedeckt. Derselbe Vergleich für `normal`, `aggressive` und `safe` ergab keine weiteren Unterschiede.

**Eine Auffüllmaske je MoE-Schicht.** Der Port baute die Maske der aufgefüllten Zeilen in jeder Schicht neu, die Referenz einmal je Schritt. Jetzt macht es der Port auch so.

**Das Lesen der N-Gramm-Tabelle.** Die Tabelle bleibt auf der Platte. Jeder Schritt liest seine Zeilen aus dem Checkpoint, 16 je Token zu 128 Byte, und solange steht die GPU. Der Leistungstest zeigt davon wenig: Seine Prompts wiederholen einen kurzen Text und brauchen nur wenige verschiedene Zeilen. `run_texts.sh` misst deshalb auch echte Texte (§24.6). Zwei Schritte haben das Lesen beschleunigt:

- *Von der Platte:* Der Port las die Zeilen einzeln nacheinander, und jeder Zugriff wartete für sich. Die Referenz kündigt vorher alle Seiten an (`posix_fadvise`). Mit echten Texten kam das erste Token bei kaltem Seiten-Cache nach 3,8 bis 5,8 s, in der Referenz nach 0,9 bis 1,5 s (acht Texte mit 2 263 bis 5 332 Token, je ein Lauf). Der Port macht es jetzt ebenso und liest gleich in den Speicher, aus dem die Zeilen auf die GPU gehen.
- *Aus dem Seiten-Cache:* Auch dort kosten 65 536 verschiedene Zeilen, also 4 096 Token ohne Wiederholung, mit einem Thread rund 100 ms. Bis zu vier Threads teilen sich jetzt die Zeilen eines Schritts, und was im Seiten-Cache liegt, braucht nur noch einen Systemaufruf statt zwei (`preadv2` mit `RWF_NOWAIT`). Rechnen beide Ränge zugleich, sind es 27 ms.

**Das Laden der Gewichte.** Bei kaltem Seiten-Cache las der Port die Gewichte Tensor für Tensor, und die Platte lieferte rund 300 MB/s. Ein eigener Thread kündigt jetzt die nächsten zwei Schichten an, und sie liefert rund 545 MB/s, nahe an der Grenze von SATA. Der Start sank von 87 auf 58 s. Am warmen Start ändert das nichts.

**Bewusst nicht übernommen: der zweite CUDA-Stream.** Die Referenz rechnet den Shared Expert bis 256 Zeilen auf einem eigenen Stream (`VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD`). Im Port brachte das 0 bis 0,7 % beim Decode (4 096/128: 415,7 statt 412,9 Token/s; 32 768/512: 403,3 statt 403,4; 128/2 048: 441,8 statt 440,9; je drei Läufe mit denselben Prompts) und kostete 24 MiB. Die GPU rechnet dann kürzer, wartet aber länger auf den Host. Der Port bleibt bei einem Stream.

### 24.3 Durchsatz

Leistungstest des Launchers in Token/s, Median der Runden 4 bis 9. Ohne Angabe ist der Modus `fast`:

| Route | Seite | Prefill 4 096 | Decode 128 | Prefill 32 768 | Decode 512 |
|---|---|---:|---:|---:|---:|
| 1×1M | Port | 6 185 | 411,5 | 5 638 | 403,8 |
|  | Referenz | 6 198 | 412,1 | 5 600 | 405,3 |
| | Abstand | −0,2 % | −0,1 % | +0,7 % | −0,4 % |
| 2×524K | Port | 6 196 | 415,4 | 5 623 | 409,1 |
|  | Referenz | 6 158 | 415,7 | 5 605 | 410,6 |
| | Abstand | +0,6 % | −0,1 % | +0,3 % | −0,4 % |
| 3×300K | Port | 6 160 | 416,2 | 5 604 | 412,4 |
|  | Referenz | 6 198 | 417,0 | 5 600 | 413,6 |
| | Abstand | −0,6 % | −0,2 % | +0,1 % | −0,3 % |
| 4×262K | Port | 6 228 | 416,4 | 5 611 | 412,6 |
|  | Referenz | 6 171 | 417,0 | 5 597 | 413,8 |
| | Abstand | +0,9 % | −0,2 % | +0,2 % | −0,3 % |
| INT4 1×420K | Port | 6 080 | 459,4 | 5 535 | 454,5 |
|  | Referenz | 6 006 | 460,0 | 5 508 | 455,1 |
| | Abstand | +1,2 % | −0,1 % | +0,5 % | −0,1 % |
| NVFP4-KV 1×208K | Port | 6 232 | 399,4 | 5 989 | 388,8 |
|  | Referenz | 6 184 | 400,4 | 5 974 | 391,4 |
| | Abstand | +0,8 % | −0,3 % | +0,3 % | −0,7 % |
| 1×1M `normal` | Port | 3 426 | 405,6 | 3 347 | 397,8 |
|  | Referenz | 3 437 | 296,3 | 3 364 | 301,6 |
| | Abstand | −0,3 % | +36,9 % | −0,5 % | +31,9 % |
| 1×1M `aggressive` | Port | 3 435 | 404,3 | 3 348 | 397,0 |
|  | Referenz | 3 440 | 407,3 | 3 360 | 396,4 |
| | Abstand | −0,1 % | −0,7 % | −0,3 % | +0,2 % |
| 1×1M `safe` | Port | 3 420 | 307,9 | 3 357 | 314,1 |
|  | Referenz | 3 439 | 91,8 | 3 360 | 91,8 |
| | Abstand | −0,6 % | +235,2 % | −0,1 % | +241,9 % |

- **Ziel** (höchstens 1 % unter der Referenz vom selben Tag, [PLAN-PHASE6](PLAN-PHASE6.md) §9): auf allen sechs Routen in `fast` erreicht, ebenso auf 1×1M in den drei übrigen Modi. Über alle neun Runden gerechnet ändert sich daran nichts; der größte Rückstand ist dann 0,7 % (`aggressive`, Decode bei 4 096).
- **Streuung:** Drei Läufe reichen für eine Grenze von 1 % nicht immer. Aus nur drei Runden gerechnet lagen einzelne Werte bis zu 2,0 % unter der Referenz: der Decode bei 32 768/512 auf 2×524K in den Runden 1 bis 3, auf 3×300K und INT4 in 4 bis 6, der Prefill bei 4 096 auf 1×1M `normal` in 1 bis 3, auf 1×1M `safe` in 4 bis 6 und auf 3×300K in 7 bis 9. In den übrigen Runden kehrte keiner davon wieder. Beim Decode ist die Ursache bekannt: Über 2 048 Token wählt `persistent_topk` nicht immer dieselben Blöcke, und ein Schritt mehr oder weniger macht 1,5 % aus.
- **`normal` und `safe`:** Hier ist der Decode des Ports ein Drittel schneller und mehr als dreimal so schnell. Die Referenz startet in diesen Modi alle oder einen Teil der Kernel einzeln aus Python und wartet dabei auf den Host.

**Mehrere Anfragen zugleich** (`bench_parallel.py`, alle Slots belegt, Runden 7 bis 9, Port / Referenz). Der Durchsatz zählt die erzeugten Token aller Anfragen über die ganze Dauer:

| Route | Anfragen zugleich | 4 096/128 (Token/s) | erstes Token (ms) | kurze Chats, 256 Token (Token/s) | erstes Token (ms) | CPU je Token (ms) |
|---|---:|---:|---:|---:|---:|---:|
| 2×524K | 2 | 150,3 / 147,5 (+1,9 %) | 1 171 / 1 170 | 272,9 / 253,2 (+7,8 %) | 70 / 136 | 1,0 / 12,0 |
| 3×300K | 3 | 153,5 / 152,8 (+0,5 %) | 1 421 / 1 422 | 334,5 / 306,9 (+9,0 %) | 79 / 144 | 0,8 / 9,9 |
| 4×262K | 4 | 149,2 / 148,4 (+0,5 %) | 1 429 / 1 434 | 378,6 / 341,5 (+10,9 %) | 91 / 156 | 0,7 / 8,9 |

### 24.4 Zeit bis zum ersten Token

Median in ms vom Client, Port / Referenz, dahinter das Verhältnis. Runden 7 bis 9:

| Route | 128 Token | 4 096 Token | 32 768 Token | Bild 448 × 224 |
|---|---:|---:|---:|---:|
| 1×1M | 36 / 97 | 618 / 622 (0,993) | 5 786 / 5 804 | 85 / 126 (0,678) |
| 2×524K | 35 / 96 | 618 / 622 (0,994) | 5 807 / 5 808 | 85 / 126 (0,672) |
| 3×300K | 36 / 94 | 618 / 623 (0,992) | 5 806 / 5 818 | 85 / 126 (0,676) |
| 4×262K | 36 / 93 | 619 / 620 (0,998) | 5 812 / 5 816 | 85 / 126 (0,673) |
| INT4 1×420K | 40 / 103 | 629 / 630 (0,999) | 5 880 / 5 894 | 89 / 133 (0,664) |
| NVFP4-KV 1×208K | 36 / 93 | 610 / 612 (0,997) | 5 454 / 5 464 | 76 / 125 (0,607) |
| 1×1M `normal` | 39 / 97 | 1 144 / 1 144 (1,001) | 9 750 / 9 747 | 99 / 122 (0,812) |
| 1×1M `aggressive` | 39 / 88 | 1 145 / 1 144 (1,001) | 9 756 / 9 751 | 99 / 121 (0,821) |
| 1×1M `safe` | 39 / 95 | 1 144 / 1 145 (0,999) | 9 740 / 9 766 | 99 / 122 (0,812) |

- **Text mit 4 096 Token** (Ziel: nicht langsamer): in `fast` auf allen Routen erreicht. In `normal` und `aggressive` liegt der Port 1 ms hinter der Referenz, bei rund 1 145 ms. Die Mediane der einzelnen Läufe reichen im Port von 1 141 bis 1 147 ms und in der Referenz von 1 142 bis 1 146 ms. Ich werte das als gleichauf.
- **Bild** (Ziel: höchstens 0,8 der Referenz): in `fast` auf allen Routen deutlich erreicht. **In `normal`, `aggressive` und `safe` knapp verfehlt:** 99 ms, erlaubt wären 97 bis 98.

**Warum in diesen drei Modi nicht mehr drin ist.** Ein Trace in `aggressive` zeigt, wohin die Zeit geht: Rund 95 ms rechnet die GPU, zuerst den Vision-Turm (13 ms), dann den Prefill der 391 Token. Es sind dieselben Kernel wie in der Referenz. In `fast` ist nur der Prefill kürzer, weil dort andere Kernel laufen. Beim Host bleiben wenige Millisekunden. Das parallele Lesen der N-Gramm-Zeilen (§24.2) hat 2 ms davon geholt. Die Zeilen schon während des Vision-Turms zu lesen, brächte nach dem Trace noch rund 0,5 ms und würde die Reihenfolge im Schritt ändern. Das habe ich gelassen.

### 24.5 CPU, Start und Speicher

Median der Runden 7 bis 9, Port / Referenz:

| Route | CPU je Token bei 128/2 048 (ms) | CPU je Token bei 4 096/128 (ms) | Start bis `/health` (s) | KV-Cache (Token) | VRAM-Spitze je Karte (MiB) | RSS aller Prozesse (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| 1×1M | 0,5 / 7,1 | 8,2 / 22,0 | 20 / 80 | 1 151 542 / 1 130 528 | 20 873 / 21 375 | 3 734 / 9 380 |
| 2×524K | 0,5 / 7,1 | 8,2 / 22,0 | 20 / 80 | 1 056 314 / 1 038 902 | 21 031 / 21 703 | 3 772 / 9 386 |
| 3×300K | 0,5 / 7,1 | 8,2 / 21,9 | 20 / 80 | 939 655 / 924 137 | 21 027 / 21 709 | 3 806 / 9 398 |
| 4×262K | 0,5 / 7,1 | 8,2 / 21,9 | 20 / 80 | 876 596 / 868 247 | 21 011 / 21 883 | 3 831 / 9 440 |
| INT4 1×420K | 0,5 / 6,4 | 8,4 / 21,5 | 17 / 90 | 1 256 283 / 1 256 283 | 20 851 / 21 405 | 3 770 / 9 413 |
| NVFP4-KV 1×208K | 0,5 / 7,3 | 8,3 / 22,0 | 19 / 76 | 208 896 / 208 896 | 14 947 / 15 821 | 3 685 / 8 710 |
| 1×1M `normal` | 2,4 / 10,3 | 11,2 / 37,0 | 20 / 80 | 1 141 035 / 1 107 413 | 21 195 / 21 433 | 3 420 / 9 178 |
| 1×1M `aggressive` | 0,5 / 7,2 | 8,5 / 34,3 | 20 / 80 | 1 138 934 / 1 092 704 | 21 171 / 21 431 | 3 457 / 9 164 |
| 1×1M `safe` | 6,1 / 33,3 | 15,0 / 59,9 | 19 / 76 | 1 164 150 / 1 130 528 | 21 215 / 21 463 | 3 265 / 9 050 |

- **CPU je Token** (Ziel: höchstens die Hälfte): in jedem Modus erreicht, in `fast` ein Vierzehntel.
- **KV-Cache** (Ziel: nicht weniger) und **Speicher** (Ziel: nicht mehr): auf allen Routen erreicht. Bei INT4 und NVFP4-KV sind es gleich viele Token.
- **Start mit warmem Cache** (Ziel: höchstens 0,8): rund ein Viertel der Referenz.
- **Start mit leerem Triton- und FlashInfer-Cache** (Ziel: gleich dem warmen Wert): erreicht, denn der Port übersetzt beim Start nichts. Die Referenz braucht dann 381, 335 und 332 s (drei Läufe auf 1×1M in `fast`); damit ist auch der Wert aus Phase 0 ohne Python-Trace nachgemessen.
- **Start mit kaltem Seiten-Cache** (kein Zielwert, 1×1M in `fast`): Port 57,7, 57,7, 57,6 und 57,6 s, Referenz 137,4 s im Median aus drei Läufen. Fast die ganze Zeit liest die Platte, eine SATA-SSD.
- **libtorch laden** (`load_time.sh`): `rustport-server` mit einem Argument, das er sofort ablehnt, braucht 0,30 s, mit kaltem Seiten-Cache 2,57 s.

### 24.6 Echte Texte

`run_texts.sh` schickt acht Dateien aus diesem Repository als Prompt, zuerst direkt nachdem der Checkpoint den Seiten-Cache verlassen hat und danach noch einmal. Zeit bis zum ersten Token auf 1×1M in `fast`, Median aus drei Läufen in ms, Port / Referenz:

| Text | Token | kalter Seiten-Cache | warmer |
|---|---:|---:|---:|
| `README.md` | 4 959 | 1 266 / 1 440 | 842 / 926 |
| `README.zh-CN.md` | 6 650 | 1 684 / 1 752 | 1 139 / 1 253 |
| `PHASENPLAN.md` | 3 917 | 1 173 / 1 236 | 637 / 735 |
| `CHANGELOG.md` | 4 201 | 1 150 / 1 180 | 701 / 786 |
| `LICENSE` | 2 333 | 732 / 834 | 371 / 491 |
| `launcher.sh` | 3 985 | 1 037 / 1 086 | 646 / 719 |
| `profile_request.py` | 2 863 | 848 / 891 | 463 / 528 |
| `gdn.rs` | 3 665 | 1 048 / 1 098 | 596 / 675 |

Der Port ist bei jedem Text schneller, kalt um 3 bis 12 % und warm um 9 bis 24 %. Das bestätigt nebenbei die Vermutung aus [BEFUND-PHASE5](BEFUND-PHASE5.md) §23.7: Neue Texte dauern beim ersten Mal länger, weil ihre N-Gramm-Zeilen von der Platte kommen.

### 24.7 Zielwerte im Überblick

| Größe | Ziel | `fast`, sechs Routen | 1×1M in `normal`, `aggressive`, `safe` |
|---|---|---|---|
| Prefill und Decode | ≥ Referenz, bis 1 % darunter | erreicht | erreicht |
| erstes Token, Text 4 096 | ≤ Referenz | erreicht (0,992 bis 0,999) | gleichauf (0,999 bis 1,001) |
| erstes Token, Bild | ≤ 0,8 | erreicht (0,61 bis 0,68) | **verfehlt (0,81 bis 0,82)** |
| Server-CPU je Token | ≤ 0,5 | erreicht (0,07 bis 0,08) | erreicht (0,07 bis 0,23) |
| Start, warmer Cache | ≤ 0,8 | erreicht (0,19 bis 0,25) | erreicht (0,25) |
| Start, leerer Kernel-Cache | gleich dem warmen Wert | erreicht | erreicht |
| KV-Kapazität | ≥ Referenz | erreicht (1,00 bis 1,02) | erreicht (1,03 bis 1,04) |
| VRAM-Spitze | ≤ Referenz | erreicht (0,95 bis 0,98) | erreicht (0,99) |
| RSS | ≤ Referenz | erreicht (0,40 bis 0,42) | erreicht (0,36 bis 0,38) |

### 24.8 Werkzeuge

- `run_bench.sh`: `RUSTPORT_BENCH_ROUND` legt die Prompts fest, `RUSTPORT_COLD=1` misst den Start mit kaltem Seiten-Cache (`cold_cache.py`), `--lanes` auf Routen mit mehreren Anfragen auch den Durchsatz mit allen Slots (`bench_parallel.py`).
- `run_texts.sh` und `text_ttft.py`: Zeit bis zum ersten Token mit echten Texten.
- `bench_report.py` stellt beide Seiten den Zielwerten gegenüber und vergleicht den KV-Cache in Token.

### 24.9 Prüfung

Am 2026-12-27 auf ki-rig, auf dem Stand `aa78d7db64`, mit dem auch die Runden 7 bis 9 gemessen sind:

- **Tests:** 189 ohne GPU und 278 mit GPU bestanden, keiner übersprungen. `clippy -D warnings` und `fmt --check` sauber.
- **Engine gegen Engine**, verglichen mit den Aufnahmen aus §21.1 und §23.1. Schedule und Drafts sind in jedem Schritt gleich:

| Lauf | Anfragen | bis 2 048 Token bitgleich | darüber, mit nachgespielter Blockauswahl |
|---|---:|---:|---:|
| 1×1M `fast` | 81 | 42/42 | 37/37 |
| 4×262K `fast` | 84 | 43/43 | 39/39 |
| 4×262K `fast`, mit zwei Verdrängungen | 11 | 5/5 | 6/6 |
| 4×262K `normal` | 84 | 43/43 | 39/39 |
| 4×262K `aggressive` | 84 | 43/43 | 39/39 |

Je zwei Anfragen ohne Seed fehlen in den Zahlen der Läufe mit 81 und 84 Anfragen. Sie sind gleich, bis sich die Token trennen.

- **Server gegen Server** in `fast`, verglichen mit den Referenzläufen aus §21.2:

| Route | Prompts bis 2 048 | Sampling mit Seed | Einzelanfragen, ohne / mit Bildern | Chats mit Bildern bis 2 048 | mehrere Chats mit Bildern zugleich |
|---|---|---|---|---|---|
| 1×1M | 32/32 bitgleich | 25/25 bitgleich | 61/61, 27/27 gleich | 37/37 bitgleich | – |
| 2×524K | 32/32 bitgleich | 25/25 bitgleich | 61/61, 27/27 gleich | 37/37 bitgleich | 32/32 bitgleich |
| 3×300K | 32/32 bitgleich | 25/25 bitgleich | 61/61, 27/27 gleich | 37/37 bitgleich | 32/32 bitgleich |
| 4×262K | 32/32 bitgleich | 25/25 bitgleich | 61/61, 27/27 gleich | 37/37 bitgleich | 32/32 bitgleich |
| NVFP4-KV 1×208K | 32/32 bitgleich | 25/25 bitgleich | 61/61, 27/27 gleich | 40/40 bitgleich | – |
| INT4 1×420K | in der Streuung | in der Streuung | siehe unten | in der Streuung | – |

Darüber, und bei INT4 bei jeder Länge, liegt der Port in der Streuung (`spread.py`): Bei einer Anfrage zur Zeit liegt p in jedem Schritt zwischen 0,58 und 0,99.

**Mehrere Bild-Chats zugleich über 2 048 Token.** Es sind fünf je Route. Am weitesten steht der Port auf 2×524K bei einem, auf 3×300K bei vier, auf 4×262K bei zweien; erwartet sind 2,5 / 2,5 / 3,3, p = 0,97 / 0,19 / 0,96. Auf 2×524K und 3×300K liefen diese Chats dafür noch einmal allein, weil auch die Aufnahmen der Referenz ohne die Bild-Chats davor entstanden (§21.3, Punkt 5). Vier von fünf waren es auf 3×300K schon in §21.2. Deshalb kamen dort zwei Läufe des Ports und einer der Referenz dazu, mit vorher festgelegtem Kriterium: Verschieden sind die Seiten bei p unter 0,05. Mit vier gegen vier Läufen gibt `permutation.py` p = 0,26 für den mittleren und 0,80 für den größten Abstand. Die Seiten lassen sich also nicht unterscheiden. Bei fünf Chats findet der Test allerdings nur grobe Abweichungen.

Bei INT4 weichen 2 von 61 Einzelanfragen von allen drei Aufnahmen ab, mit Bildern eine von 27. Stellt man die Referenzläufe genauso den übrigen gegenüber, sind es 1, 1 und 5, mit Bildern 0, 2 und 1.

**Noch offen:**

- Das erste Token nach einem Bild in `normal`, `aggressive` und `safe` (§24.4). Ob 0,81 bis 0,82 genügt, entscheidet der Nutzer.
- Die übrigen fünf Routen sind in `normal`, `aggressive` und `safe` nicht gemessen.
- Für den Launcher (Phase 7): Er und der Container müssen ein von außen gesetztes `VLLM_QWEN4_SM75_GDN_WARPS` an den Server weiterreichen, wie es `tools/docker_runtime.sh` tut.
