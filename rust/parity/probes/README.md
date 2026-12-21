<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

# Sonden für Referenzläufe (Phase 5)

Zwei Python-Module, die in den Prozessen der Referenz mitlaufen und nur
aufzeichnen. Sie ändern weder das Scheduling noch die Bildverarbeitung. Ein
Fehler beim Aufzeichnen wird als Fehlerzeile geschrieben und erreicht die
Referenz nicht.

| Modul | Hängt sich an | Schreibt nach `$RUSTPORT_TRACE_DIR/` |
|---|---|---|
| `rp_schedule.py` | `Scheduler.add_request`, `schedule`, `update_from_output`, `finish_requests` aus `vllm.v1.core.sched.scheduler` | `schedule/<pid>.jsonl`: das Schedule-Tape, eine Zeile je Ereignis |
| `rp_image.py` | `TorchvisionBackend.resize` und `PilBackend.resize` aus `transformers.image_processing_backends` | `image/<pid>.jsonl`: jede Skalierung mit Backend, Prozessorklasse, Eingabe, Zielgröße, Filter und Ausgabe |

Jede Zeile trägt Zeit, PID und die Phase aus `$RUSTPORT_TRACE_DIR/PHASE`.

## Laden

Die Module installieren sich selbst, sobald sie importiert sind und
`RUSTPORT_TRACE_DIR` gesetzt ist: Ein Import-Hook wartet, bis die Referenz das
jeweilige Modul selbst ausgeführt hat, und ersetzt dann die Methoden. Die
Importreihenfolge der Referenz bleibt so, wie sie ist.

- **Mitschnitt** (`kernels-aot/capture/capture.sh`): kopiert beide Module neben
  `capture/sitecustomize.py` nach `trace/site/`. Das `sitecustomize` importiert
  sie, wenn sie dort liegen.
- Die Paritätsläufe der Engine (Baustein 6) laden sie auf demselben Weg.

## Schedule-Tape

Ereignisse in `schedule/<pid>.jsonl` (nur der Engine-Core-Prozess schreibt):

- `add`: Anfrage-ID, Zahl der `schedule()`-Aufrufe davor (`step`),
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
