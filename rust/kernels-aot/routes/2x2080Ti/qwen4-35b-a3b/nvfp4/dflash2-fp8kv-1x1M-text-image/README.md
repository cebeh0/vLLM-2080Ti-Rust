# Kernel-Rezept: 2x2080Ti / qwen4-35b-a3b / nvfp4 / dflash2-fp8kv-1x1M-text-image

Route: Profil `profiles/2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-1x1M-text-image.env`

| Merkmal | Wert |
|---|---|
| Parallelität | TP2 |
| Spekulatives Dekodieren | DFlash2 mit n = 7 |
| KV-Cache | FP8 |
| max. Kontext | 1 048 576 |
| max. Sequenzen | 1 |

Die Referenz ist v0.3.5-post8 (Fork-Commit e2682f08c7a4), Image
`vllm-2080ti:0.3.5-post8-vllm0.34.0`.

## Herkunft

Am 2026-12-19 lief auf ki-rig je Modus eine Erfassung mit
`kernels-aot/capture/capture.sh`:

| Lauf | Modus | Anfragen (davon HTTP 400) |
|---|---|---|
| c1 | `safe` | 86 (2) |
| c2 | `fast` | 99 (2) |
| c2 | `normal` | 99 (2) |
| c2 | `aggressive` | 99 (2) |

Die beiden HTTP-400-Antworten sind in jedem Lauf dieselben: `min_p` und
`logit_bias`. Die Referenz lehnt beide zusammen mit spekulativem Dekodieren
ab. Lauf c1 hatte noch den Hook ohne Humming-Ereignisse. Sein Humming-Cache
hat dieselben 25 Hashes und Cubins wie die übrigen Läufe.

## Inhalt

- `triton/specs.jsonl`: 249 Spezialisierungen von 77 Kernels. Jede trägt
  unter `expected` Cache-Schlüssel und SHA-256 der Referenz-Cubin. Alle 249
  lagen im Referenz-Cache und waren nachgebaut byte-identisch. `modes` und
  `phases` sagen, in welchem Modus und in welcher Phase der Erfassung die
  Variante vorkam.
- `triton/rules.json`: Constexpr-Werte für vier Kernel, mit Quellstelle.
- `humming/`: 25 Humming-Kernel, ohne `patch_cubin` (die Route nutzt keine
  der Patch-Modi).

`kernels-aot/build.sh` baut daraus zusätzlich 8096 ergänzte Triton-Varianten.
Davon sind 8042 Kontextlängen des SM75-Kurz-Prefills (`_masked_softmax`,
`_fill_selection_mask`, nur `fast`). Zahlen zu Größe und Bauzeit stehen in
`docs/rust-port/BEFUND-PHASE1.md`.
