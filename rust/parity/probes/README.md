<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

# Sonden für Referenzläufe (Phase 5)

Python-Module, die in den Prozessen der Referenz mitlaufen. `rp_schedule`,
`rp_image` und `rp_topk` zeichnen nur auf; sie ändern weder das Scheduling
noch die Bildverarbeitung noch die Blockauswahl. `rp_arrivals` bestimmt allein,
wann eine Anfrage in den Scheduler kommt. Ein Fehler beim Aufzeichnen von
Schedule oder Bildern wird als Fehlerzeile geschrieben und erreicht die
Referenz nicht; `rp_topk` bricht dagegen ab, weil sich ein Tape mit Lücke
nicht wiedergeben lässt.

| Modul | Hängt sich an | Schreibt nach `$RUSTPORT_TRACE_DIR/` |
|---|---|---|
| `rp_schedule.py` | `Scheduler.add_request`, `schedule`, `update_from_output`, `finish_requests` aus `vllm.v1.core.sched.scheduler` | `schedule/<pid>.jsonl`: das Schedule-Tape, eine Zeile je Ereignis |
| `rp_image.py` | `TorchvisionBackend.resize` und `PilBackend.resize` aus `transformers.image_processing_backends` | `image/<pid>.jsonl`: jede Skalierung mit Backend, Prozessorklasse, Eingabe, Zielgröße, Filter und Ausgabe |
| `rp_arrivals.py` | `EngineCore.add_request`, `EngineCoreProc._process_input_queue` aus `vllm.v1.engine.core` | nichts; liest `ARRIVALS.json` und hält jede Anfrage zurück, bis der Lauf so viele Pläne und Ausgaben hinter sich hat wie der frühere Lauf bei ihrer Ankunft. Eine Ankunft, die vorher erzwungen werden musste, steht in `arrivals-forced.jsonl` |
| `rp_topk.py` | `_topk` aus `vllm.models.qwen4_exp.nvidia.ops.qsa_indexer`, in jedem Worker | `topk/rank<r>.bin`: jede Blockauswahl des QSA-Indexers, ab dem Moment, in dem `TOPK` im Verzeichnis liegt (nach dem Warmlauf des Servers) |

Jede Zeile der JSONL-Dateien trägt Zeit, PID und die Phase aus `$RUSTPORT_TRACE_DIR/PHASE`.

## Laden

Die Module installieren sich selbst, sobald sie importiert sind und
`RUSTPORT_TRACE_DIR` gesetzt ist: Ein Import-Hook wartet, bis die Referenz das
jeweilige Modul selbst ausgeführt hat, und ersetzt dann die Methoden. Die
Importreihenfolge der Referenz bleibt so, wie sie ist.

- **Mitschnitt** (`kernels-aot/capture/capture.sh`): kopiert beide Module neben
  `capture/sitecustomize.py` nach `trace/site/`. Das `sitecustomize` importiert
  sie, wenn sie dort liegen.
- **Paritätsläufe der Engine** (`run_engine.sh`, Baustein 6): kopieren
  `rp_schedule`, `rp_arrivals` und `rp_topk` neben `engine/sitecustomize.py`.

## Schedule-Tape

Ereignisse in `schedule/<pid>.jsonl` (nur der Engine-Core-Prozess schreibt):

- `config`: einmal am Anfang, Blockzahl des Pools und die Einstellungen des
  Schedulers.
- `add`: Anfrage-ID, Zahl der `schedule()`-Aufrufe (`step`) und der
  `update_from_output()`-Aufrufe (`updates`) davor,
  Prompt-Länge, `max_tokens`, ob sie Bilder trägt, die Prompt-Token-IDs.
- `schedule`: Schrittnummer; neue Anfragen mit berechneten Token
  (Präfix-Treffer) und Block-IDs je KV-Cache-Gruppe; laufende Anfragen mit
  berechneten und ausgegebenen Token und neuen Blöcken; `num_scheduled_tokens`
  in der Reihenfolge des Dicts; beendete und verdrängte Anfragen; zu nullende
  Blöcke und Blockkopien; Länge der Lauf- und Warteschlange nach dem Schritt.
- `output`: der Schritt, dessen Ausgabe verarbeitet wird, und je Anfrage die
  neuen Token, Abschlussgrund und Stoppgrund.
- `finish`: von außen beendete Anfragen (Abbruch, Stopp-String) mit Status.
- `error`: ein Datensatz, der sich nicht bilden ließ.

Mit asynchronem Scheduling folgt `output` für Schritt *k* erst nach
`schedule` für Schritt *k* + 1. Das Feld `at` von `output` nennt, wie viele
Schritte zu dem Zeitpunkt schon geplant waren.

## Paritätsläufe der Engine

`run_engine.sh <lauf> main` schickt den Lastsatz aus `engine_set.py` mit
natürlichen Ankünften und schreibt, was jede Anfrage bekam, nach
`requests.jsonl`. `run_engine.sh <lauf2> repeat <lauf>` schickt dieselben
Anfragen an einen neuen Server und lässt sie über `rp_arrivals` an denselben
Stellen eintreten. Das Programm `rustport-engine` macht dasselbe mit der Engine
des Ports; mit `--topk` gibt es dabei die Blockauswahl aus `rp_topk` wieder.
`engine_compare.py KANDIDAT REFERENZ` vergleicht zwei solche Läufe: Pläne und
Ausgaben Ereignis für Ereignis, danach jede Anfrage.
