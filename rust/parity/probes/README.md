<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

# Sonden für Referenzläufe (Phasen 5 und 6)

Python-Module, die in den Prozessen der Referenz mitlaufen. `rp_schedule`,
`rp_image`, `rp_topk` und `rp_spec` zeichnen nur auf; sie ändern weder das
Scheduling noch die Bildverarbeitung noch die Blockauswahl noch die Drafts.
Eingreifen können zwei: `rp_arrivals` bestimmt, wann eine Anfrage in den
Scheduler kommt, und `rp_topk` gibt der Referenz auf Wunsch die Blockauswahl
eines früheren Laufs statt ihrer eigenen (siehe unten). Ein
Fehler beim Aufzeichnen von Schedule oder Bildern wird als Fehlerzeile
geschrieben und erreicht die Referenz nicht; `rp_topk` und `rp_spec` brechen
dagegen ab, weil ein Tape mit Lücke keine Referenz ist.

| Modul | Hängt sich an | Schreibt nach `$RUSTPORT_TRACE_DIR/` |
|---|---|---|
| `rp_schedule.py` | `Scheduler.add_request`, `schedule`, `update_from_output`, `finish_requests` aus `vllm.v1.core.sched.scheduler` | `schedule/<pid>.jsonl`: das Schedule-Tape, eine Zeile je Ereignis |
| `rp_image.py` | `TorchvisionBackend.resize` und `PilBackend.resize` aus `transformers.image_processing_backends` | `image/<pid>.jsonl`: jede Skalierung mit Backend, Prozessorklasse, Eingabe, Zielgröße, Filter und Ausgabe |
| `rp_arrivals.py` | `EngineCore.add_request`, `EngineCoreProc._process_input_queue` aus `vllm.v1.engine.core` | nichts; liest `ARRIVALS.json` und hält jede Anfrage zurück, bis der Lauf so viele Pläne und Ausgaben hinter sich hat wie der frühere Lauf bei ihrer Ankunft. Eine Ankunft, die vorher erzwungen werden musste, steht in `arrivals-forced.jsonl` |
| `rp_topk.py` | `_topk` aus `vllm.models.qwen4_exp.nvidia.ops.qsa_indexer`, in jedem Worker | `topk/rank<r>.bin`: jede Blockauswahl des QSA-Indexers, ab dem Moment, in dem `TOPK` im Verzeichnis liegt (nach dem Warmlauf des Servers); seit Phase 6 auch die Auswahl in CUDA-Graphen. Liegt dort `replay/rank<r>.bin`, liest es dieses Tape und schreibt nichts |
| `rp_spec.py` | `GPUModelRunner.sample` und `sample_tokens` aus `vllm.v1.worker.gpu.model_runner`, in jedem Worker | `spec/rank<r>.jsonl`: das Tape des spekulativen Dekodierens, eine Zeile je Schritt mit Sampling, ab dem Moment, in dem `SPEC` im Verzeichnis liegt |

Jede Zeile der JSONL-Dateien trägt Zeit, PID und die Phase aus `$RUSTPORT_TRACE_DIR/PHASE`.

## Laden

Die Module installieren sich selbst, sobald sie importiert sind und
`RUSTPORT_TRACE_DIR` gesetzt ist: Ein Import-Hook wartet, bis die Referenz das
jeweilige Modul selbst ausgeführt hat, und ersetzt dann die Methoden. Die
Importreihenfolge der Referenz bleibt so, wie sie ist.

- **Mitschnitt** (`kernels-aot/capture/capture.sh`): kopiert die Module neben
  `capture/sitecustomize.py` nach `trace/site/`. Das `sitecustomize` importiert
  davon `rp_schedule`, `rp_image` und `rp_spec`.
- **Paritätsläufe der Engine** (`run_engine.sh`, Phase 5, Baustein 6): kopieren
  `rp_schedule`, `rp_arrivals` und `rp_topk` neben `engine/sitecustomize.py`,
  mit spekulativem Dekodieren auch `rp_spec`.
- **Wiederholbarkeit** (`run_repeat.sh`, Phase 6, Baustein 1): kopiert die in
  `RUSTPORT_PROBES` genannten Module neben `sitecustomize.py` aus diesem
  Verzeichnis, das jedes `rp_*.py` neben sich importiert.

## Schedule-Tape

Ereignisse in `schedule/<pid>.jsonl` (nur der Engine-Core-Prozess schreibt):

- `config`: einmal am Anfang, Blockzahl des Pools, Größe des ganzen KV-Caches
  in Bytes (`kv_bytes`), je KV-Gruppe Blockgröße, Schichtzahl und Art
  (`kv_groups`) und die Einstellungen des Schedulers.
- `add`: Anfrage-ID, Zahl der `schedule()`-Aufrufe (`step`) und der
  `update_from_output()`-Aufrufe (`updates`) davor,
  Prompt-Länge, `max_tokens`, ob sie Bilder trägt, die Prompt-Token-IDs.
- `schedule`: Schrittnummer; neue Anfragen mit berechneten Token
  (Präfix-Treffer) und Block-IDs je KV-Cache-Gruppe; laufende Anfragen mit
  berechneten und ausgegebenen Token und neuen Blöcken; `num_scheduled_tokens`
  in der Reihenfolge des Dicts; beendete und verdrängte Anfragen; zu nullende
  Blöcke und Blockkopien; Länge der Lauf- und Warteschlange nach dem Schritt.
  Mit spekulativem Dekodieren dazu `spec`, die Zahl der Drafts je Anfrage im
  Schritt, und `spec_next`, wie viele der Schritt für den nächsten vorschlägt.
- `output`: der Schritt, dessen Ausgabe verarbeitet wird, und je Anfrage die
  neuen Token, Abschlussgrund und Stoppgrund.
- `finish`: von außen beendete Anfragen (Abbruch, Stopp-String) mit Status.
- `error`: ein Datensatz, der sich nicht bilden ließ.

Mit asynchronem Scheduling folgt `output` für Schritt *k* erst nach
`schedule` für Schritt *k* + 1. Das Feld `at` von `output` nennt, wie viele
Schritte zu dem Zeitpunkt schon geplant waren.

## Tape des spekulativen Dekodierens

Je Schritt eine Zeile in `spec/rank<r>.jsonl`; die Felder beschreibt der Kopf
von `rp_spec.py`. Eingabe, geprüfte Drafts, angenommene Token, verworfene
Drafts und die neuen Drafts stehen je Anfrage darin. `graphs` zählt die
abgespielten CUDA-Graphen vor und nach dem Sampling: `[0, 0]` ist ein Schritt
ohne Graph, `[1, 1]` einer mit je einem vollen Graphen für Zielmodell und
Draft, ein unterbrochener Graph zählt seine Teile. `topk` nennt den Bereich,
den die Blockauswahl des Schritts in `topk/rank<r>.bin` belegt.

Ein abgespielter Graph führt kein Python aus. `rp_topk` legt deshalb beim
Aufzeichnen des Graphen Kopien der Auswahl mit in den Graphen und liest sie
nach jedem Abspielen. `tape_check.py <trace-Verzeichnis>` prüft beide Tapes
gegeneinander: Eine Abfrage an Position p sieht p // 4 oder p // 4 + 1
komprimierte Blöcke; Kopien aus einem anderen Schritt fallen damit auf.

## Paritätsläufe der Engine

`run_engine.sh <lauf> main` schickt den Lastsatz aus `engine_set.py` mit
natürlichen Ankünften und schreibt, was jede Anfrage bekam, nach
`requests.jsonl`. `run_engine.sh <lauf2> repeat <lauf>` schickt dieselben
Anfragen an einen neuen Server und lässt sie über `rp_arrivals` an denselben
Stellen eintreten. Das Programm `rustport-engine` macht dasselbe mit der Engine
des Ports; mit `--topk` gibt es dabei die Blockauswahl aus `rp_topk` wieder.
`engine_compare.py KANDIDAT REFERENZ` vergleicht zwei solche Läufe: Pläne und
Ausgaben Ereignis für Ereignis, danach jede Anfrage.

Mit `RUSTPORT_REF_DRAFT=1` und `RUSTPORT_REF_MODE=<modus>` läuft die Referenz
mit DFlash2 im gewählten Modus des Launchers. `engine_compare.py` vergleicht
dann auch das Tape des spekulativen Dekodierens Schritt für Schritt.

`RUSTPORT_TOPK=replay run_engine.sh <lauf2> repeat <lauf>` gibt der Referenz
die Blockauswahl zurück, die `<lauf>` mit `RUSTPORT_TOPK=1` aufgezeichnet hat.
Damit lässt sich die Streuung der Auswahl (Abweichung A6) von jeder anderen
trennen. In einem CUDA-Graphen läuft dafür hinter jeder Auswahl eine Kopie aus
Host-Speicher mit, die ein Schalter erst beim Wiedergeben wirksam macht.
Passen die sichtbaren Blöcke eines Aufrufs nicht zum Tape, bricht der Lauf ab:
Ab dort ist er nicht mehr der aufgezeichnete.

Der Lastsatz `short` enthält nur die Anfragen aus `main`, die im
Indexer-Budget von 2 048 Token bleiben und deren Stichproben nicht am globalen
Zufallsgenerator hängen.
