# Kernel-Rezept: 2x2080Ti / qwen4-35b-a3b / nvfp4 / dflash2-fp8kv-3x300K-text-image

Route: Profil `profiles/2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-3x300K-text-image.env`

| Merkmal | Wert |
|---|---|
| Parallelität | TP2 |
| Spekulatives Dekodieren | DFlash2 mit n = 7 |
| KV-Cache | FP8 |
| max. Kontext | 300 000 |
| max. Batch-Tokens | 4096 |
| max. Sequenzen | 3 |

Die Referenz ist v0.3.5-post8 (Fork-Commit e2682f08c7a4), Image
`vllm-2080ti:0.3.5-post8-vllm0.34.0`.

## Herkunft

Erfasst sind die vier Modi des Launchers mit DFlash2 (Phase 6, Baustein 1) und
der Modus `parity` (Phase 5, Bausteine 1 und 2). `parity` heißt:
- Modus `safe` ohne spekulatives Dekodieren (Abweichung A2 in
  `docs/rust-port/PHASENPLAN.md`);
- Präfix-Caching wie im Launcher an, mit `--mamba-cache-mode align`
  (Entscheidung 4 in `docs/rust-port/PLAN-PHASE5.md`);
- `rust/parity/routes.sh`, Route `fp8kv3x`.

Mit `align` setzt die Referenz die Blockgröße auf 2 112 Token, mit DFlash2 auf
2 304. Prefill-Chunks enden dann auf einer Blockgrenze und sind meist einen
Block statt 4 096 Token lang.

| Lauf | Modus | Anfragen (davon Fehler) |
|---|---|---|
| c8 (2026-12-21) | `parity`, alle Phasen samt `multi` | 166 (0) |
| c8b (2026-12-21) | ebenso, mit der ganzen Sampling-Mischung in `multi` | 169 (0) |
| c14 (2026-12-24) | `fast` mit DFlash2, alle Phasen | 202 (4) |
| c19 (2026-12-24) | `normal` mit DFlash2, alle Phasen | 202 (4) |
| c24 (2026-12-24) | `aggressive` mit DFlash2, alle Phasen | 202 (4) |
| c29 (2026-12-24) | `safe` mit DFlash2, alle Phasen | 202 (4) |

**Der Launcher der Referenz lehnt die Route mit DFlash2 auf ki-rig in `normal`
und `aggressive` ab**: Der KV-Cache fasst dort 870 689 und 855 172 Token,
verlangt sind 3 × 300 000. In `fast` (924 137) und `safe` (929 310) nimmt er sie
an. Alle vier Läufe hatten die Startprüfung abgeschaltet
(`rust/parity/allow_tight_kv.sh`, nur in der Paritätskopie;
`docs/rust-port/BEFUND-PHASE6.md`, §4).

Die vier Fehler je Lauf sind HTTP 400: `min_p` und `logit_bias` lehnt die
Referenz mit spekulativem Dekodieren ab.

c8 schickte in `multi` nur die ersten Einträge der Sampling-Mischung
zusammen, so viele wie `max_num_seqs`. c8b lief mit der ganzen Mischung in
Gruppen zu `max_num_seqs` (Phase 5, Baustein 2). Er ergab dieselben 136
Spezialisierungen wie c8, alle byte-identisch mit dem Referenz-Cache,
und dieselben 25 Humming-Kernel.

Die Phase `multi` von `capture/workload.py` schickt bis zu drei Anfragen
zugleich. Das Schedule-Tape von c8 (`rust/parity/probes/`) zeigt:
- Schritte mit 1 bis 3 Anfragen;
- 61 Schritte mit Prefill und Decode zusammen;
- bis zu drei Prefills in einem Schritt;
- acht Präfix-Treffer von 2 112 und 4 224 Token.

Die Läufe mit DFlash2 haben je 4 630 bis 4 845 Schritte, davon 237 bis 263
mit drei Anfragen und 53 bis 57 mit Prefill und Decode zusammen.

Der längste Prompt hat 299 936 Token, mit DFlash2 299 960.

## Inhalt

- `triton/specs.jsonl`: 339 Spezialisierungen von 84 Kerneln, denselben
  Kerneln wie in der Route `dflash2-fp8kv-1x1M-text-image`. Jede trägt
  unter `expected` Cache-Schlüssel und SHA-256 der Referenz-Cubin. Alle 339
  lagen im Referenz-Cache und waren nachgebaut byte-identisch
  (`triton/build.py --require-reference`).
  - `parity` nutzt 136 davon (65 Kernel), 48 kommen nur dort vor.
  - `fast` nutzt 261, davon 98 allein: 49 Kontextlängen des
    SM75-Kurz-Prefills in zwei Kerneln.
  - `safe` nutzt 169, `normal` 170, `aggressive` 185.
  - 21 Varianten der QSA-Kernel kommen nur in `aggressive` vor. Dort hatte der
    KV-Cache 496 Blöcke, ein Vielfaches von 16, in den anderen Läufen nicht.
    Triton spezialisiert auch die Blockzahl auf Teilbarkeit durch 16.
  - Im Modus `parity` kommen gegenüber der Route
    `dflash2-fp8kv-4x262K-text-image` 18 dazu, 13 fallen weg.
  - Unterschiede aus `max_model_len`: Die Blocktabelle hat in `parity` 144
    statt 126 Spalten, mit DFlash2 131. 144 ist durch 16 teilbar, deshalb tragen die Strides der
    QSA-Kernel hier das Teilbarkeitsattribut.
  - Unterschiede aus `max_num_seqs` = 3: der Stride der Zustandsindizes in
    `get_aligned_state_indices_multi_group_kernel`.
  - Anders als auf der Route 4x262K: Zeiger auf Zustandsindizes, die nicht
    auf 16 Byte ausgerichtet sind, schon beim Start. Betroffen sind die
    Conv-Kernel (Prefill und Decode) und beide Kernel der Delta-Regel.
    - Das passt zur Ablage der Indizes: `aligned_state_indices` hat die Form
      [Gruppen, `max_num_seqs`, 1] (`v1/worker/mamba_utils.py:1086-1117`).
      Die Zeile der Gruppe g beginnt bei g · 3 · 4 Byte.
    - Mit vier Sequenzen (Route 4x262K) ist der Versatz stets durch 16
      teilbar, mit dreien nicht.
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
- 8 740 Triton-Varianten, 245 MB Cubins: die 339 erfassten und 8 401 von
  `enumerate.py` ergänzte, in 23 Kerneln. 8 030 davon sind Kontextlängen des
  Kurz-Prefills (`_masked_softmax`, `_fill_selection_mask`, nur `fast`);
- die 25 Humming-Kernel, alle identisch mit dem Mitschnitt.

Der Test `triton_cache` (vllm-sys) prüft den Bau: `TritonCache` wählt jede
erreichbare Variante über ihre eigenen Argumente.
