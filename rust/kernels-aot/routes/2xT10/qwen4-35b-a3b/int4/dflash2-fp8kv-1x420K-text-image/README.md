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

Erfasst ist nur der Modus `parity`: `safe` ohne spekulatives Dekodieren
(Abweichung A2 in `docs/rust-port/PHASENPLAN.md`), in Lauf c6 auch ohne
Prefix-Caching, in Lauf c11 mit dem des Launchers (`MAMBA_CACHE_MODE=align`,
Route `int4align` in `rust/parity/routes.sh`). Die
Referenz läuft dabei mit `GPU_UTIL=0.95` statt der 0,9685 des Profils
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

Der längste Prompt hat in beiden Läufen 419 936 Token.

## Inhalt

- `triton/specs.jsonl`: 123 Spezialisierungen von 65 Kerneln. Jede trägt
  unter `expected` Cache-Schlüssel und SHA-256 der Referenz-Cubin. Alle 123
  lagen im Referenz-Cache und waren nachgebaut byte-identisch
  (`triton/build.py --require-reference`).
  - Neun davon kamen mit c11 dazu: die fünf Kernel, die mit `align` die
    Zustände der Gruppen verwalten, und je eine Variante der vier Kernel, die
    Zustandsindizes lesen. Die Indizes der Gruppen liegen dann 4 Byte
    auseinander, nicht mehr auf 16 Byte ausgerichtet.
  - Kernel und Zahl der übrigen 114 gleichen der FP8-KV-Route
    (Modus `parity` ohne Präfix-Caching). Zehn Spezialisierungen haben andere Konstanten:
    - `moe_fused_mul_sum_kernel` mit `already_weighted=False`: Die
      INT4-Experten gewichten erst in der Summe;
    - drei QSA-Kernel (`_build_qsa_metadata_kernel`, 7 des
      Split-K-Kernels, `_qsa_mqa_paged_uniform_kernel`) mit 200 statt 498
      Verlaufsblöcken, aus dem kleineren `max_model_len`.
- `triton/rules.json`: Constexpr-Werte für `_topk_log_softmax_kernel`, wie in
  der NVFP4-KV-Route; der Grund steht dort.
- `humming/`: 59 Humming-Kernel (`humming/README.md`), dazu die
  Dispatch-Tabellen aus dem Tape-Lauf `p3-tape-int4`:
  - `moe-tables.json` (w13, w2, process_input);
  - `dense-tables.json`: je Schichtform der INT4-Linearschichten eine
    Tabelle.

`kernels-aot/build.sh` baut daraus 144 Triton-Varianten: die 123 erfassten
und 21 ergänzte in 6 Kerneln. Die 59 Humming-Cubins sind byte-identisch mit
`expected.jsonl`.
