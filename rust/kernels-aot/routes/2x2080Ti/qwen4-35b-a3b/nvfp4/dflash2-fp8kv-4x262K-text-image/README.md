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

Erfasst sind die vier Modi des Launchers mit DFlash2 (Phase 6, Baustein 1) und
der Modus `parity` (Phase 5, Bausteine 1 und 2). `parity` heißt:
- Modus `safe` ohne spekulatives Dekodieren (Abweichung A2 in
  `docs/rust-port/PHASENPLAN.md`);
- Präfix-Caching wie im Launcher an, mit `--mamba-cache-mode align`
  (Entscheidung 4 in `docs/rust-port/PLAN-PHASE5.md`);
- `rust/parity/routes.sh`, Route `fp8kv4x`.

Mit `align` setzt die Referenz die Blockgröße auf 2 112 Token, mit DFlash2 auf
2 304. Prefill-Chunks enden dann auf einer Blockgrenze und sind meist einen
Block statt 4 096 Token lang.

| Lauf | Modus | Anfragen (davon Fehler) |
|---|---|---|
| c7 (2026-12-21) | `parity`, alle Phasen samt `multi` | 189 (0) |
| c7b (2026-12-21) | ebenso, mit der ganzen Sampling-Mischung in `multi` | 191 (0) |
| c13 (2026-12-23) | `fast` mit DFlash2, alle Phasen | 229 (4) |
| c18 (2026-12-23) | `normal` mit DFlash2, alle Phasen | 229 (4) |
| c23 (2026-12-23) | `aggressive` mit DFlash2, alle Phasen | 229 (4) |
| c28 (2026-12-24) | `safe` mit DFlash2, alle Phasen | 229 (4) |

**Der Launcher der Referenz lehnt die Route mit DFlash2 auf ki-rig ab**, in
allen vier Modi: Der KV-Cache fasst 821 495 bis 898 302 Token, verlangt sind
4 × 262 144. c13, c18, c23 und c28 liefen deshalb mit abgeschalteter
Startprüfung (`rust/parity/allow_tight_kv.sh`, nur in der Paritätskopie;
`docs/rust-port/BEFUND-PHASE6.md`, §4). Eine ausgelieferte Konfiguration ist
das nicht.

Die vier Fehler je Lauf sind HTTP 400: `min_p` und `logit_bias` lehnt die
Referenz mit spekulativem Dekodieren ab.

c7 schickte in `multi` nur die ersten Einträge der Sampling-Mischung
zusammen, so viele wie `max_num_seqs`. c7b lief mit der ganzen Mischung in
Gruppen zu `max_num_seqs` (Phase 5, Baustein 2). Er ergab dieselben 131
Spezialisierungen wie c7, alle byte-identisch mit dem Referenz-Cache,
und dieselben 25 Humming-Kernel.

Die Phase `multi` von `capture/workload.py` schickt bis zu vier Anfragen
zugleich. Das Schedule-Tape von c7 (`rust/parity/probes/`) zeigt:
- Schritte mit 1 bis 4 Anfragen;
- 71 Schritte mit Prefill und Decode zusammen;
- bis zu vier Prefills in einem Schritt;
- sieben Präfix-Treffer von 2 112 und 4 224 Token.

Die Läufe mit DFlash2 haben je 4 603 bis 4 732 Schritte, davon 111 bis 183
mit vier Anfragen und 49 bis 62 mit Prefill und Decode zusammen.

Der längste Prompt hat 262 080 Token, mit DFlash2 262 104.

## Inhalt

- `triton/specs.jsonl`: 309 Spezialisierungen von 84 Kerneln, denselben
  Kerneln wie in der Route `dflash2-fp8kv-1x1M-text-image`. Jede trägt
  unter `expected` Cache-Schlüssel und SHA-256 der Referenz-Cubin. Alle 309
  lagen im Referenz-Cache und waren nachgebaut byte-identisch
  (`triton/build.py --require-reference`).
  - `parity` nutzt 131 davon (65 Kernel), 43 kommen nur dort vor.
  - `safe` und `normal` mit DFlash2 nutzen dieselben 170. `aggressive` nutzt
    168 davon und zwei, die es mit `fast` teilt: Im vollen Graphen des
    Zielmodells haben die Zustandsindizes der PLE-Faltung den Abstand 1.
  - `fast` nutzt 259, davon 94 allein: 47 Kontextlängen des
    SM75-Kurz-Prefills in zwei Kerneln.
  - Im Modus `parity` kommen gegenüber der Route
    `dflash2-fp8kv-1x1M-text-image` 27 dazu, 12 fallen weg.
  - Unterschiede aus `max_model_len`:
    - die QSA-Kernel rechnen mit 126 statt 498 Spalten der Blocktabelle
      (`parity`; mit DFlash2 sind es 114);
    - der Split-K-Kernel nutzt dazu andere Kachelzahlen.
  - Unterschiede aus `max_num_seqs` = 4:
    - Ganzzahlen, die bei einer Sequenz den Wert 1 haben (`max_num_reqs`,
      Strides), spezialisiert Triton dort als Konstante, hier nicht;
    - `REQUEST_SCAN_SIZE` ist 4 statt 1.
  - Im Modus `parity` neu sind die Kernel für `align`:
    - Blocktabelle;
    - Zustandsindizes;
    - Vor- und Nachbereitung der Mamba-Zustände.

    Dazu kommen Varianten der Conv-, PLE-, QSA- und Top-p-Kernel mit mehreren Anfragen.
- `triton/rules.json`: Werte für sechs Kernel, wie in der Route
  `dflash2-fp8kv-1x1M-text-image`, mit Quellstelle. Die Regel für
  `logprob_token_ids` deckt hier auch Anfragen ab, neben denen eine andere
  `top_logprobs` verlangt. Dazu eine Regel für die PLE-Faltung, die es nur mit
  mehreren Anfragen und DFlash2 braucht (docs/rust-port/BEFUND-PHASE6.md §11.3
  und §13.3).
- `humming/`: 25 Humming-Kernel (`humming/README.md`). Dazu
  `moe-tables.json`.

## Vollbau

`kernels-aot/build.sh` baute auf ki-rig ohne GPU (2026-12-25, 10 Prozesse, 3
Minuten):
- 8 679 Triton-Varianten, 238 MB Cubins: die 309 erfassten und 8 370 von
  `enumerate.py` ergänzte, in 18 Kerneln. 8 034 davon sind Kontextlängen des
  Kurz-Prefills (`_masked_softmax`, `_fill_selection_mask`, nur `fast`);
- die 25 Humming-Kernel, alle identisch mit dem Mitschnitt.

Der Test `triton_cache` (vllm-sys) prüft den Bau: `TritonCache` wählt jede
erreichbare Variante über ihre eigenen Argumente.

Nicht enthalten sind die Varianten der QSA-Kernel für eine KV-Blockzahl, die
ein Vielfaches von 16 ist: Kein Mitschnitt hatte eine. Der Port weicht einer
solchen Zahl aus (`aot_block_count` in `vllm-runner/src/rank.rs`).
