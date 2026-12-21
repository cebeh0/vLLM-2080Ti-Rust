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

Erfasst ist nur der Modus `parity` (Phase 5, Baustein 1):
- Modus `safe` ohne spekulatives Dekodieren (Abweichung A2 in
  `docs/rust-port/PHASENPLAN.md`);
- Präfix-Caching wie im Launcher an, mit `--mamba-cache-mode align`
  (Entscheidung 4 in `docs/rust-port/PLAN-PHASE5.md`);
- `rust/parity/routes.sh`, Route `fp8kv2x`.

Mit `align` setzt die Referenz die Blockgröße auf 2 112 Token. Prefill-Chunks
enden dann auf einer Blockgrenze und sind meist 2 112 statt 4 096 Token lang.

| Lauf | Modus | Anfragen (davon Fehler) |
|---|---|---|
| c9 (2026-12-21) | `parity`, alle Phasen samt `multi` | 143 (0) |
| c9b (2026-12-21) | ebenso, mit der ganzen Sampling-Mischung in `multi` | 147 (0) |

Das Rezept stammt aus c9b. c9 schickte in `multi` nur die ersten zwei
Einträge der Sampling-Mischung zusammen, beide mit `top_k` 20. Ihm fehlten
deshalb die vier Varianten der Top-p-Kernel mit `HAS_K=true`, die erst ein
Top-k-Request neben einem reinen Top-p-Request auslöst. Sonst ist c9 in c9b
enthalten.

Das Schedule-Tape von c9b (`rust/parity/probes/`) zeigt:
- Schritte mit 1 und 2 Anfragen;
- 55 Schritte mit Prefill und Decode zusammen;
- bis zu zwei Prefills in einem Schritt;
- sechs Präfix-Treffer von 2 112 und 4 224 Token.

Der längste Prompt hat 524 224 Token.

## Inhalt

- `triton/specs.jsonl`: 136 Spezialisierungen von 65 Kerneln. Jede trägt
  unter `expected` Cache-Schlüssel und SHA-256 der Referenz-Cubin. Alle 136
  lagen im Referenz-Cache und waren nachgebaut byte-identisch
  (`triton/build.py --require-reference`).
  - Gegenüber der Route `dflash2-fp8kv-4x262K-text-image` kommen 16 dazu,
    11 fallen weg. Neue Kernel gibt es nicht.
  - Unterschiede aus `max_model_len`: Die Blocktabelle hat 250 statt 126
    Spalten.
  - Unterschiede aus `max_num_seqs` = 2: `REQUEST_SCAN_SIZE` ist 2 statt 4;
    der Stride der Zustandsindizes in
    `get_aligned_state_indices_multi_group_kernel` ist 2.
  - Anders als auf der Route 4x262K: Zeiger auf Zustandsindizes, die nicht
    auf 16 Byte ausgerichtet sind, schon beim Start. Betroffen sind die
    Conv-Kernel (Prefill und Decode) und beide Kernel der Delta-Regel.
    `aligned_state_indices` hat die Form [Gruppen, `max_num_seqs`, 1]
    (`v1/worker/mamba_utils.py:1086-1117`); die Zeile der Gruppe g beginnt
    bei g · 2 · 4 Byte.
- `triton/rules.json`: Constexpr-Werte für `_topk_log_softmax_kernel`, wie in
  den anderen Routen; der Grund steht dort.
- `humming/`: 25 Humming-Kernel (`humming/README.md`), byte-identisch mit der
  Route 4x262K. Die MoE-Tabellen folgen in Baustein 2.

## Vollbau

`kernels-aot/build.sh` baute auf ki-rig ohne GPU:
- 178 Triton-Varianten: die 136 erfassten und 42 von `enumerate.py`
  ergänzte, in 11 Kerneln;
- die 25 Humming-Kernel, alle identisch mit dem Mitschnitt.

Der Test `triton_cache` (vllm-sys) prüft den Bau: `TritonCache` wählt 174
Varianten über ihre eigenen Argumente. Vier Varianten kann Triton nicht
erreichen.
