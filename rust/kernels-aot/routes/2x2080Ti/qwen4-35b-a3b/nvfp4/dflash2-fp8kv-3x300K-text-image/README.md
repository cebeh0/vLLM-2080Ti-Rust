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

Erfasst ist nur der Modus `parity` (Phase 5, Bausteine 1 und 2):
- Modus `safe` ohne spekulatives Dekodieren (Abweichung A2 in
  `docs/rust-port/PHASENPLAN.md`);
- Präfix-Caching wie im Launcher an, mit `--mamba-cache-mode align`
  (Entscheidung 4 in `docs/rust-port/PLAN-PHASE5.md`);
- `rust/parity/routes.sh`, Route `fp8kv3x`.

Mit `align` setzt die Referenz die Blockgröße auf 2 112 Token. Prefill-Chunks
enden dann auf einer Blockgrenze und sind meist 2 112 statt 4 096 Token lang.

| Lauf | Modus | Anfragen (davon Fehler) |
|---|---|---|
| c8 (2026-12-21) | `parity`, alle Phasen samt `multi` | 166 (0) |
| c8b (2026-12-21) | ebenso, mit der ganzen Sampling-Mischung in `multi` | 169 (0) |

c8 schickte in `multi` nur die ersten Einträge der Sampling-Mischung
zusammen, so viele wie `max_num_seqs`. c8b lief mit der ganzen Mischung in
Gruppen zu `max_num_seqs` (Phase 5, Baustein 2). Er ergab dieselben 136
Spezialisierungen wie c8, alle byte-identisch mit dem Referenz-Cache,
und dieselben 25 Humming-Kernel. Das Rezept ist deshalb unverändert. Die
Zahlen unten stammen aus c8.

Die Phase `multi` von `capture/workload.py` schickt bis zu drei Anfragen
zugleich. Das Schedule-Tape des Laufs (`rust/parity/probes/`) zeigt:
- Schritte mit 1 bis 3 Anfragen;
- 61 Schritte mit Prefill und Decode zusammen;
- bis zu drei Prefills in einem Schritt;
- acht Präfix-Treffer von 2 112 und 4 224 Token.

Der längste Prompt hat 299 936 Token.

## Inhalt

- `triton/specs.jsonl`: 136 Spezialisierungen von 65 Kerneln. Jede trägt
  unter `expected` Cache-Schlüssel und SHA-256 der Referenz-Cubin. Alle 136
  lagen im Referenz-Cache und waren nachgebaut byte-identisch
  (`triton/build.py --require-reference`).
  - Gegenüber der Route `dflash2-fp8kv-4x262K-text-image` kommen 18 dazu,
    13 fallen weg. Neue Kernel gibt es nicht.
  - Unterschiede aus `max_model_len`: Die Blocktabelle hat 144 statt 126
    Spalten. 144 ist durch 16 teilbar, deshalb tragen die Strides der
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
- `triton/rules.json`: Constexpr-Werte für `_topk_log_softmax_kernel`, wie in
  den anderen Routen; der Grund steht dort.
- `humming/`: 25 Humming-Kernel (`humming/README.md`), byte-identisch mit der
  Route 4x262K. Dazu `moe-tables.json`.

## Vollbau

`kernels-aot/build.sh` baute auf ki-rig ohne GPU:
- 174 Triton-Varianten: die 136 erfassten und 38 von `enumerate.py`
  ergänzte, in 11 Kerneln;
- die 25 Humming-Kernel, alle identisch mit dem Mitschnitt.

Der Test `triton_cache` (vllm-sys) prüft den Bau: `TritonCache` wählt 170
Varianten über ihre eigenen Argumente. Vier Varianten kann Triton nicht
erreichen.
