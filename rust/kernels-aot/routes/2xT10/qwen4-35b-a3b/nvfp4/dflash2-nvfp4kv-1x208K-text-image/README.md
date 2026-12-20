# Kernel-Rezept: 2xT10 / qwen4-35b-a3b / nvfp4 / dflash2-nvfp4kv-1x208K-text-image

Route: Profil `profiles/2xT10/qwen4-35b-a3b/nvfp4/dflash2-nvfp4kv-1x208K-text-image.env`

| Merkmal | Wert |
|---|---|
| Parallelität | TP2 |
| Spekulatives Dekodieren | DFlash2 mit n = 7 |
| KV-Cache | NVFP4 (QSA-Hauptcache), Rest wie FP8-Route |
| max. Kontext | 208 896 |
| max. Batch-Tokens | 2048 |
| max. Sequenzen | 1 |

Die Referenz ist v0.3.5-post8 (Fork-Commit e2682f08c7a4), Image
`vllm-2080ti:0.3.5-post8-vllm0.34.0`. Das Profil ist für 2 × Tesla T10
geschrieben; erfasst wurde auf 2 × RTX 2080 Ti (ki-rig). Status:
„Parität auf 2 × 2080 Ti gemessen, auf 2 × T10 nicht validiert“.

## Herkunft

Erfasst ist nur der Modus `parity`: `safe` ohne spekulatives Dekodieren und
ohne Prefix-Caching (Abweichung A2 in `docs/rust-port/PHASENPLAN.md`). Der
Launcher der Referenz lässt NVFP4-KV nur in `fast` mit DFlash2 zu. Die
Paritätskopie der Referenz überspringt diese Prüfung
(`rust/parity/allow_nvfp4kv_safe.sh`, `RUSTPORT_ROUTE=nvfp4kv`), sonst ist
sie unverändert. Diese Einstellung lässt der Launcher der Referenz also nicht
zu (`docs/rust-port/BEFUND-PHASE3.md`, Baustein 9).

| Lauf | Modus | Anfragen (davon Fehler) |
|---|---|---|
| c5 (2026-12-20) | `parity`, alle Phasen | 110 (0) |

Die Langkontext-Phase lässt Prompts über `MAX_MODEL_LEN` aus
(`capture/workload.py --max-model-len`); der längste Prompt hat 208 832
Tokens.

## Inhalt

- `triton/specs.jsonl`: 114 Spezialisierungen von 61 Kerneln. Jede trägt
  unter `expected` Cache-Schlüssel und SHA-256 der Referenz-Cubin. Alle 114
  lagen im Referenz-Cache und waren nachgebaut byte-identisch
  (`triton/build.py --require-reference`).
  - Neu gegenüber der FP8-KV-Route ist ein Kernel:
    `qsa_nvfp4._store_nvfp4` (`PAGE_SIZE` 2112, `HEAD_DIM` 256).
  - 19 Spezialisierungen bekannter Kernel kommen dazu, weil die NVFP4-Seiten
    andere Strides und Teilbarkeiten haben, darunter 6 des QSA-Split-K-Kernels
    mit `NVFP4=True`.
- `triton/rules.json`: Constexpr-Werte für `_topk_log_softmax_kernel`, wie in
  der FP8-KV-Route. Die übrigen Regeln der FP8-KV-Route fehlen mit Absicht:
  `DECODE_QUERY_LEN` über 1 erreicht nur das spekulative Dekodieren, und der
  SM75-Kurz-Prefill (`_masked_softmax`, `_fill_selection_mask`) läuft nur in
  `fast`. Beide Modi kommen mit Phase 6.
- `humming/`: dieselben 25 Humming-Kernel wie in der FP8-KV-Route (gleiche
  Hashes und Cubins); `runtime.json` nennt nur den Modus `parity`. Die
  MoE-Tabellen (`humming/moe-tables.json`) stammen aus dem Tape-Lauf
  `p3-tape-nvfp4kv` und gleichen denen der FP8-KV-Route.

`kernels-aot/build.sh` baut daraus 136 Triton-Varianten: die 114 erfassten
und 22 ergänzte in 6 Kerneln (Teilbarkeit von Laufzeit-Argumenten und
`TOPK_BLOCK_SIZE`). Die 25 Humming-Cubins sind byte-identisch mit
`expected.jsonl`.
