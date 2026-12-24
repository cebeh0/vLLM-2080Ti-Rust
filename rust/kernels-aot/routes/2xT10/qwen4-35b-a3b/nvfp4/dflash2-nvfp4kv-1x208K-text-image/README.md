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

Erfasst sind zwei Modi. `fast` ist der einzige, den der Launcher der Referenz
für NVFP4-KV zulässt (Phase 6, mit DFlash2). `parity` ist `safe` ohne
spekulatives Dekodieren und ohne Prefix-Caching (Abweichung A2 in
`docs/rust-port/PHASENPLAN.md`). Die
Paritätskopie der Referenz überspringt diese Prüfung
(`rust/parity/allow_nvfp4kv_safe.sh`, `RUSTPORT_ROUTE=nvfp4kv`), sonst ist
sie unverändert. `parity` lässt der Launcher der Referenz also nicht
zu (`docs/rust-port/BEFUND-PHASE3.md`, Baustein 9).

| Lauf | Modus | Anfragen (davon Fehler) |
|---|---|---|
| c5 (2026-12-20) | `parity`, alle Phasen | 110 (0) |
| c12 (2026-12-23) | `fast` mit DFlash2, alle Phasen | 139 (3) |

Die drei Fehler in c12 sind HTTP 400: `min_p` (ohne und mit Seed) und
`logit_bias`. Die Referenz lehnt beide mit spekulativem Dekodieren ab.

Die Langkontext-Phase lässt Prompts über `MAX_MODEL_LEN` aus
(`capture/workload.py --max-model-len`); der längste Prompt hat 208 832
Tokens.

## Inhalt

- `triton/specs.jsonl`: 315 Spezialisierungen von 81 Kerneln, 34 nur in
  `parity`, 201 nur in `fast`, 80 in beiden. Jede trägt unter `expected`
  Cache-Schlüssel und SHA-256 der Referenz-Cubin. Alle 315 lagen im
  Referenz-Cache und waren nachgebaut byte-identisch
  (`triton/build.py --require-reference`).
  - Zwei Kernel hat die FP8-KV-Route 1×1M nicht: `qsa_nvfp4._store_nvfp4` und,
    nur in `fast`, `qsa_nvfp4._unpack_rows`, das im SM75-Kurz-Prefill die
    NVFP4-Zeilen auspackt.
  - 20 der 81 Kernel kommen erst mit `fast` dazu: Draft-Modell und Pfadwahl,
    Rejection-Sampler, Kurz-Prefill.
  - Mit DFlash2 hat ein Block 2 304 Token statt 2 112. Kernel mit der
    Seitengröße als Constexpr haben deshalb je Modus eigene Varianten.
- `triton/rules.json`: Constexpr-Werte für sechs Kernel, mit Quellstelle: die
  vier Regeln der FP8-KV-Route, `_unpack_rows` mit `ROWS` 33 bis 4 096 und der
  sparse QSA-Kernel mit den Blöcken von DFlash2. Die letzte Regel braucht nur
  der Paritätsvergleich in `safe`; der Launcher lässt die Route nur in `fast`
  zu (docs/rust-port/BEFUND-PHASE6.md §11.3).
- `humming/`: dieselben 25 Humming-Kernel wie in der FP8-KV-Route (gleiche
  Hashes und Cubins); `runtime.json` nennt die Modi, die sie laden. Die
  MoE-Tabellen (`humming/moe-tables.json`) gelten für `parity` und `fast`: In
  c12 startet jede Schicht dieselben Kernel mit denselben Parametern wie im
  Tape-Lauf `p3-tape-nvfp4kv`.

`kernels-aot/build.sh` baut daraus 12 559 Triton-Varianten: die 315 erfassten
und 12 244 ergänzte in 17 Kerneln. Davon sind 12 060 Kontextlängen des
Kurz-Prefills (`_masked_softmax`, `_fill_selection_mask`, `_unpack_rows`). Alle
ließen sich bauen (2026-12-24, 432 MB Cubins, 8,5 Minuten). Die
25 Humming-Cubins sind byte-identisch mit `expected.jsonl`.
