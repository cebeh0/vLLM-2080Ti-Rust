# Kernel-Rezept: 2xT10 / qwen4-35b-a3b / int4 / dflash2-fp8kv-1x420K-text-image

Route: Profil `profiles/2xT10/qwen4-35b-a3b/int4/dflash2-fp8kv-1x420K-text-image.env`

| Merkmal | Wert |
|---|---|
| Gewichte | INT4 W4A16 (AutoRound, `compressed-tensors`, Gruppen zu 128) |
| Parallelität | TP2 |
| Spekulatives Dekodieren | DFlash2 mit n = 7 |
| KV-Cache | FP8 |
| max. Kontext | 420 000 |
| max. Batch-Tokens | 4096 |
| max. Sequenzen | 1 |

Die Referenz ist v0.3.5-post8 (Fork-Commit e2682f08c7a4), Image
`vllm-2080ti:0.3.5-post8-vllm0.34.0`. Das Profil ist für 2 × Tesla T10
geschrieben; erfasst wurde auf 2 × RTX 2080 Ti (ki-rig). Status:
„Parität auf 2 × 2080 Ti gemessen, auf 2 × T10 nicht validiert“.

## Herkunft

Erfasst sind die vier Modi des Launchers mit DFlash2 (Phase 6, Baustein 1) und
der Modus `parity`: `safe` ohne spekulatives Dekodieren
(Abweichung A2 in `docs/rust-port/PHASENPLAN.md`), in Lauf c6 auch ohne
Prefix-Caching, in Lauf c11 mit dem des Launchers (`MAMBA_CACHE_MODE=align`,
Route `int4align` in `rust/parity/routes.sh`). Die Läufe mit DFlash2 haben
das Prefix-Caching des Launchers. Die
Referenz läuft in allen Läufen mit `GPU_UTIL=0.95` statt der 0,9685 des Profils
(`rust/parity/routes.sh`): Mit 0,9685 brach der erste Prefill gewöhnlichen
Texts ab etwa 3 000 Token mit CUDA-OOM ab (`docs/rust-port/BEFUND-PHASE3.md`,
Baustein 10). Der Wert ändert nur die Größe des KV-Caches; alle Profile
dieses Modells für 2 × 2080 Ti nutzen 0,95.

Der Modellordner der Referenz enthält Hardlinks auf Gewichte und
Konfiguration des INT4-Downloads, dazu die vier `.py`-Dateien des
NVFP4-Checkpoints (byte-gleich geprüft). Code aus dem Download läuft nicht.

| Lauf | Modus | Anfragen (davon Fehler) |
|---|---|---|
| c6 (2026-12-21) | `parity`, alle Phasen | 111 (0) |
| c11 (2026-12-22) | `parity` mit Präfix-Caching, alle Phasen | 111 (0) |
| c16 (2026-12-24) | `fast` mit DFlash2, alle Phasen | 139 (3) |
| c21 (2026-12-24) | `normal` mit DFlash2, alle Phasen | 139 (3) |
| c26 (2026-12-24) | `aggressive` mit DFlash2, alle Phasen | 139 (3) |
| c31 (2026-12-24) | `safe` mit DFlash2, alle Phasen | 139 (3) |

Die drei Fehler je Lauf sind HTTP 400: `min_p` (ohne und mit Seed) und
`logit_bias` lehnt die Referenz mit spekulativem Dekodieren ab.

Der längste Prompt hat in c6 und c11 419 936 Token, mit DFlash2 419 960.

## Inhalt

- `triton/specs.jsonl`: 305 Spezialisierungen von 84 Kerneln, denselben
  Kerneln wie in der Route `dflash2-fp8kv-1x1M-text-image`. Jede trägt
  unter `expected` Cache-Schlüssel und SHA-256 der Referenz-Cubin. Alle 305
  lagen im Referenz-Cache und waren nachgebaut byte-identisch
  (`triton/build.py --require-reference`).
  - `parity` nutzt 123 davon (65 Kernel), 40 kommen nur dort vor.
  - `safe` nutzt 155, `normal` und `aggressive` je 171, `fast` 248. Davon hat
    nur `fast` 92: 46 Kontextlängen des SM75-Kurz-Prefills in zwei Kerneln.
  - Neun der 123 kamen mit c11 dazu: die fünf Kernel, die mit `align` die
    Zustände der Gruppen verwalten, und je eine Variante der vier Kernel, die
    Zustandsindizes lesen. Die Indizes der Gruppen liegen dann 4 Byte
    auseinander, nicht mehr auf 16 Byte ausgerichtet.
  - Kernel und Zahl der übrigen 114 in `parity` gleichen der FP8-KV-Route
    (Modus `parity` ohne Präfix-Caching). Zehn Spezialisierungen haben andere Konstanten:
    - `moe_fused_mul_sum_kernel` mit `already_weighted=False`: Die
      INT4-Experten gewichten erst in der Summe;
    - drei QSA-Kernel (`_build_qsa_metadata_kernel`, 7 des
      Split-K-Kernels, `_qsa_mqa_paged_uniform_kernel`) mit 200 statt 498
      Verlaufsblöcken, aus dem kleineren `max_model_len`.
- `triton/rules.json`: Werte für fünf Kernel, wie in der Route
  `dflash2-fp8kv-1x1M-text-image`, mit Quellstelle. Den Rejection-Sampler auf
  ungefilterten Logits hat hier schon der Mitschnitt, die Regel dafür entfällt.
- `humming/`: 59 Humming-Kernel (`humming/README.md`), in allen Modi
  dieselben, dazu die Dispatch-Tabellen aus dem Tape-Lauf `p3-tape-int4`:
  - `moe-tables.json` (w13, w2, process_input);
  - `dense-tables.json`: je Schichtform der INT4-Linearschichten eine
    Tabelle.

`kernels-aot/build.sh` baut daraus 8 458 Triton-Varianten (2026-12-25, 244 MB
Cubins, 3 Minuten mit 10 Prozessen): die 305 erfassten und 8 153 ergänzte in 19
Kerneln. 8 036 davon sind Kontextlängen des Kurz-Prefills (`_masked_softmax`,
`_fill_selection_mask`, nur `fast`). Die 59 Humming-Cubins sind byte-identisch
mit `expected.jsonl`. Der Test `triton_cache` (vllm-sys) wählt jede erreichbare
Variante über ihre eigenen Argumente.

Nicht enthalten sind die Varianten der QSA-Kernel für eine KV-Blockzahl, die
ein Vielfaches von 16 ist: Kein Mitschnitt hatte eine. Der Port weicht einer
solchen Zahl aus (`aot_block_count` in `vllm-runner/src/rank.rs`).
