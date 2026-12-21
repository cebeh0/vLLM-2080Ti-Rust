# Kernel-Rezept: 2x2080Ti / qwen4-35b-a3b / nvfp4 / dflash2-fp8kv-4x262K-text-image

Route: Profil `profiles/2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-4x262K-text-image.env`

| Merkmal | Wert |
|---|---|
| Parallelität | TP2 |
| Spekulatives Dekodieren | DFlash2 mit n = 7 |
| KV-Cache | FP8 |
| max. Kontext | 262 144 |
| max. Batch-Tokens | 4096 |
| max. Sequenzen | 4 |

Die Referenz ist v0.3.5-post8 (Fork-Commit e2682f08c7a4), Image
`vllm-2080ti:0.3.5-post8-vllm0.34.0`.

## Herkunft

Erfasst ist nur der Modus `parity` (Phase 5, Bausteine 1 und 2):
- Modus `safe` ohne spekulatives Dekodieren (Abweichung A2 in
  `docs/rust-port/PHASENPLAN.md`);
- Präfix-Caching wie im Launcher an, mit `--mamba-cache-mode align`
  (Entscheidung 4 in `docs/rust-port/PLAN-PHASE5.md`);
- `rust/parity/routes.sh`, Route `fp8kv4x`.

Mit `align` setzt die Referenz die Blockgröße auf 2 112 Token. Prefill-Chunks
enden dann auf einer Blockgrenze und sind meist 2 112 statt 4 096 Token lang.

| Lauf | Modus | Anfragen (davon Fehler) |
|---|---|---|
| c7 (2026-12-21) | `parity`, alle Phasen samt `multi` | 189 (0) |
| c7b (2026-12-21) | ebenso, mit der ganzen Sampling-Mischung in `multi` | 191 (0) |

c7 schickte in `multi` nur die ersten Einträge der Sampling-Mischung
zusammen, so viele wie `max_num_seqs`. c7b lief mit der ganzen Mischung in
Gruppen zu `max_num_seqs` (Phase 5, Baustein 2). Er ergab dieselben 131
Spezialisierungen wie c7, alle byte-identisch mit dem Referenz-Cache,
und dieselben 25 Humming-Kernel. Das Rezept ist deshalb unverändert. Die
Zahlen unten stammen aus c7.

Die Phase `multi` von `capture/workload.py` schickt bis zu vier Anfragen
zugleich. Das Schedule-Tape des Laufs (`rust/parity/probes/`) zeigt:
- Schritte mit 1 bis 4 Anfragen;
- 71 Schritte mit Prefill und Decode zusammen;
- bis zu vier Prefills in einem Schritt;
- sieben Präfix-Treffer von 2 112 und 4 224 Token.

Der längste Prompt hat 262 080 Token.

## Inhalt

- `triton/specs.jsonl`: 131 Spezialisierungen von 65 Kerneln. Jede trägt
  unter `expected` Cache-Schlüssel und SHA-256 der Referenz-Cubin. Alle 131
  lagen im Referenz-Cache und waren nachgebaut byte-identisch
  (`triton/build.py --require-reference`).
  - Gegenüber den Varianten der Route `dflash2-fp8kv-1x1M-text-image` im
    Modus `parity` kommen 27 dazu, 12 fallen weg. Neue Kernel gibt es nicht.
  - Unterschiede aus `max_model_len`:
    - die QSA-Kernel rechnen mit 126 statt 498 Spalten der Blocktabelle;
    - der Split-K-Kernel nutzt dazu andere Kachelzahlen.
  - Unterschiede aus `max_num_seqs` = 4:
    - Ganzzahlen, die bei einer Sequenz den Wert 1 haben (`max_num_reqs`,
      Strides), spezialisiert Triton dort als Konstante, hier nicht;
    - `REQUEST_SCAN_SIZE` ist 4 statt 1.
  - Im Modus `parity` neu sind die Kernel für `align`:
    - Blocktabelle;
    - Zustandsindizes;
    - Vor- und Nachbereitung der Mamba-Zustände.

    Bisher liefen sie nur in den DFlash2-Modi. Dazu kommen Varianten der
    Conv-, PLE-, QSA- und Top-p-Kernel mit mehreren Anfragen.
- `triton/rules.json`: Constexpr-Werte für `_topk_log_softmax_kernel`, wie in
  den anderen Routen; der Grund steht dort.
- `humming/`: 25 Humming-Kernel (`humming/README.md`). Dazu
  `moe-tables.json`.

## Vollbau

`kernels-aot/build.sh` baute auf ki-rig ohne GPU:
- 173 Triton-Varianten: die 131 erfassten und 42 von `enumerate.py`
  ergänzte, in 11 Kerneln;
- die 25 Humming-Kernel, alle identisch mit dem Mitschnitt.

Der Test `triton_cache` (vllm-sys) prüft den Bau: `TritonCache` wählt 169
Varianten über ihre eigenen Argumente. Vier Varianten kann Triton nicht
erreichen. Das Öffnen setzte die Korrektur für annotierte Ganzzahlen mit dem
Wert 1 voraus (`_causal_conv1d_update_kernel`, `batch`).
