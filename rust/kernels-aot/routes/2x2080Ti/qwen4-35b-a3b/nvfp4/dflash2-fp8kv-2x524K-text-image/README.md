# Kernel-Rezept: 2x2080Ti / qwen4-35b-a3b / nvfp4 / dflash2-fp8kv-2x524K-text-image

Route: Profil `profiles/2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-2x524K-text-image.env`

| Merkmal | Wert |
|---|---|
| Parallelität | TP2 |
| Spekulatives Dekodieren | DFlash2 mit n = 7 |
| KV-Cache | FP8 |
| max. Kontext | 524 288 |
| max. Batch-Tokens | 4096 |
| max. Sequenzen | 2 |

Die Referenz ist v0.3.5-post8 (Fork-Commit e2682f08c7a4), Image
`vllm-2080ti:0.3.5-post8-vllm0.34.0`.

## Herkunft

Erfasst sind die vier Modi des Launchers mit DFlash2 (Phase 6, Baustein 1) und
der Modus `parity` (Phase 5, Baustein 1). `parity` heißt:
- Modus `safe` ohne spekulatives Dekodieren (Abweichung A2 in
  `docs/rust-port/PHASENPLAN.md`);
- Präfix-Caching wie im Launcher an, mit `--mamba-cache-mode align`
  (Entscheidung 4 in `docs/rust-port/PLAN-PHASE5.md`);
- `rust/parity/routes.sh`, Route `fp8kv2x`.

Mit `align` setzt die Referenz die Blockgröße auf 2 112 Token, mit DFlash2 auf
2 304. Prefill-Chunks enden dann auf einer Blockgrenze und sind meist einen
Block statt 4 096 Token lang.

| Lauf | Modus | Anfragen (davon Fehler) |
|---|---|---|
| c9 (2026-12-21) | `parity`, alle Phasen samt `multi` | 143 (0) |
| c9b (2026-12-21) | ebenso, mit der ganzen Sampling-Mischung in `multi` | 147 (0) |
| c15 (2026-12-24) | `fast` mit DFlash2, alle Phasen | 177 (4) |
| c20 (2026-12-24) | `normal` mit DFlash2, alle Phasen | 177 (4) |
| c25 (2026-12-24) | `aggressive` mit DFlash2, alle Phasen | 177 (4) |
| c30 (2026-12-24) | `safe` mit DFlash2, alle Phasen | 177 (4) |

**Der Launcher der Referenz lehnt die Route mit DFlash2 auf ki-rig ab**, in
allen vier Modi: Der KV-Cache fasst 967 321 bis 1 042 772 Token, verlangt sind
2 × 524 288. c15, c20, c25 und c30 liefen deshalb mit abgeschalteter
Startprüfung (`rust/parity/allow_tight_kv.sh`, nur in der Paritätskopie;
`docs/rust-port/BEFUND-PHASE6.md`, §4). Eine ausgelieferte Konfiguration ist
das nicht.

Die vier Fehler je Lauf sind HTTP 400: `min_p` und `logit_bias` lehnt die
Referenz mit spekulativem Dekodieren ab.

Für `parity` stammt das Rezept aus c9b. c9 schickte in `multi` nur die ersten zwei
Einträge der Sampling-Mischung zusammen, beide mit `top_k` 20. Ihm fehlten
deshalb die vier Varianten der Top-p-Kernel mit `HAS_K=true`, die erst ein
Top-k-Request neben einem reinen Top-p-Request auslöst. Sonst ist c9 in c9b
enthalten.

Das Schedule-Tape von c9b (`rust/parity/probes/`) zeigt:
- Schritte mit 1 und 2 Anfragen;
- 55 Schritte mit Prefill und Decode zusammen;
- bis zu zwei Prefills in einem Schritt;
- sechs Präfix-Treffer von 2 112 und 4 224 Token.

Die Läufe mit DFlash2 haben je 4 376 bis 4 576 Schritte, davon 288 bis 380
mit zwei Anfragen und 31 bis 50 mit Prefill und Decode zusammen.

Der längste Prompt hat 524 224 Token, mit DFlash2 524 248.

## Inhalt

- `triton/specs.jsonl`: 323 Spezialisierungen von 84 Kerneln, denselben
  Kerneln wie in der Route `dflash2-fp8kv-1x1M-text-image`. Jede trägt
  unter `expected` Cache-Schlüssel und SHA-256 der Referenz-Cubin. Alle 323
  lagen im Referenz-Cache und waren nachgebaut byte-identisch
  (`triton/build.py --require-reference`).
  - `parity` nutzt 136 davon (65 Kernel), 52 kommen nur dort vor.
  - `safe` und `normal` mit DFlash2 nutzen dieselben 165. `aggressive` nutzt
    163 davon und zwei, die es mit `fast` teilt: Im vollen Graphen des
    Zielmodells haben die Zustandsindizes der PLE-Faltung den Abstand 1.
  - `fast` nutzt 263, davon 104 allein: 52 Kontextlängen des
    SM75-Kurz-Prefills in zwei Kerneln.
  - Im Modus `parity` kommen gegenüber der Route
    `dflash2-fp8kv-4x262K-text-image` 16 dazu, 11 fallen weg.
  - Unterschiede aus `max_model_len`: Die Blocktabelle hat in `parity` 250
    statt 126 Spalten, mit DFlash2 228.
  - Unterschiede aus `max_num_seqs` = 2: `REQUEST_SCAN_SIZE` ist 2 statt 4;
    der Stride der Zustandsindizes in
    `get_aligned_state_indices_multi_group_kernel` ist 2.
  - Anders als auf der Route 4x262K: Zeiger auf Zustandsindizes, die nicht
    auf 16 Byte ausgerichtet sind, schon beim Start. Betroffen sind die
    Conv-Kernel (Prefill und Decode) und beide Kernel der Delta-Regel.
    `aligned_state_indices` hat die Form [Gruppen, `max_num_seqs`, 1]
    (`v1/worker/mamba_utils.py:1086-1117`); die Zeile der Gruppe g beginnt
    bei g · 2 · 4 Byte.
- `triton/rules.json`: Werte für sechs Kernel, wie in der Route
  `dflash2-fp8kv-1x1M-text-image`, mit Quellstelle. Die Regel für
  `logprob_token_ids` deckt hier auch Anfragen ab, neben denen eine andere
  `top_logprobs` verlangt. Dazu eine Regel für die PLE-Faltung, die es nur mit
  mehreren Anfragen und DFlash2 braucht (docs/rust-port/BEFUND-PHASE6.md §11.3
  und §13.3).
- `humming/`: 25 Humming-Kernel (`humming/README.md`), byte-identisch mit der
  Route 4x262K. Dazu `moe-tables.json`.

## Vollbau

`kernels-aot/build.sh` baute auf ki-rig ohne GPU (2026-12-25, 10 Prozesse, 3
Minuten):
- 8 690 Triton-Varianten, 239 MB Cubins: die 323 erfassten und 8 367 von
  `enumerate.py` ergänzte, in 21 Kerneln. 8 024 davon sind Kontextlängen des
  Kurz-Prefills (`_masked_softmax`, `_fill_selection_mask`, nur `fast`);
- die 25 Humming-Kernel, alle identisch mit dem Mitschnitt.

Der Test `triton_cache` (vllm-sys) prüft den Bau: `TritonCache` wählt jede
erreichbare Variante über ihre eigenen Argumente.

Nicht enthalten sind die Varianten der QSA-Kernel für eine KV-Blockzahl, die
ein Vielfaches von 16 ist: Kein Mitschnitt hatte eine. Der Port weicht einer
solchen Zahl aus (`aot_block_count` in `vllm-runner/src/rank.rs`).
