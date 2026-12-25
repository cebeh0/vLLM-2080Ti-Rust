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

Erfasst sind die vier Modi des Launchers mit DFlash2 und der Modus `parity`,
alle auf ki-rig mit `kernels-aot/capture/capture.sh`:

| Lauf | Modus | Anfragen (davon HTTP 400) |
|---|---|---|
| c1 | `safe` | 86 (2) |
| c2 | `fast` | 99 (2) |
| c2 | `normal` | 99 (2) |
| c2 | `aggressive` | 99 (2) |
| c3 | `parity` | 99 (0) |
| c4 | `parity`, nur Phasen `sampling` und `chat` | 34 (0) |
| c10 | `parity` mit Präfix-Caching, alle Phasen | 111 (0) |
| c17 (2026-12-24) | `fast`, kürzerer Satz | 73 (3) |
| c22 (2026-12-24) | `normal`, kürzerer Satz | 73 (3) |
| c27 (2026-12-24) | `aggressive`, kürzerer Satz | 73 (3) |
| c32 (2026-12-24) | `safe`, kürzerer Satz | 73 (3) |

c1 und c2 sind vom 2026-12-19.

Die beiden HTTP-400-Antworten sind in den Läufen c1 und c2 dieselben: `min_p`
und `logit_bias`. Die Referenz lehnt beide zusammen mit spekulativem Dekodieren
ab. Lauf c1 hatte noch den Hook ohne Humming-Ereignisse. Sein Humming-Cache
hat dieselben 25 Hashes und Cubins wie die übrigen Läufe.

Lauf c3 (2026-12-20) ist die Paritätsreferenz der Phasen 2 bis 5: Modus `safe`
ohne spekulatives Dekodieren und ohne Prefix-Caching (Abweichung A2 in
`docs/rust-port/PHASENPLAN.md`). Ihr Decode rechnet einen Token je Schritt
statt acht. Das ergibt 32 Varianten, die kein anderer Lauf erreicht, in 14
Kerneln, darunter den GDN-Decode
`fused_recurrent_gated_delta_rule_packed_decode_kernel`. Humming-Kernel kommen
nicht dazu.

Lauf c4 (2026-12-20) ergänzt für Phase 3 die Sampling-Pfade, die c1 bis c3
nicht erreichten (`docs/rust-port/BEFUND-PHASE3.md`, Abschnitt 7):
- Top-p ohne Top-k, Top-k ohne Top-p und `min_p`, jeweils mit Seed;
- `bad_words`, `allowed_token_ids`, `thinking_token_budget` und
  `logprob_token_ids`.

Die Route setzt `--generation-config auto`. Eine Anfrage ohne `top_k` oder
`top_p` bekommt daher `top_k` 20 und `top_p` 0,95 aus dem Checkpoint. Top-p
allein braucht `top_k=0`, sonst läuft immer der kombinierte Filter. Das ergibt
8 neue Varianten in 7 Kerneln, davon 6 bisher nicht im Rezept:
- `_topp_sb_stats_kernel`, `_topp_sb_step_kernel` (2), `_topp_sb_mask_kernel`
  und eine weitere von `_topk_topp_kernel`;
- `_thinking_budget_kernel`, `_update_committed_marker_cache_kernel`;
- `_fill_logprob_token_ids_kernel`.

Humming-Kernel kommen nicht dazu.

Lauf c10 (2026-12-22) ist die Referenz, wie sie der Port ab Phase 5 bedient:
Modus `safe` ohne spekulatives Dekodieren, aber mit dem Präfix-Caching des
Launchers (`MAMBA_CACHE_MODE=align`, Route `fp8kv1x` in
`rust/parity/routes.sh`). Der längste Prompt hat 1 048 512 Token. Das ergibt 8
neue Varianten in 8 Kerneln, die alle schon im Rezept waren. Sie haben zwei
Gründe:
- Ein Block der Zustandsgruppen hat ohne DFlash2 2 112 Token statt 2 304, und
  je Gruppe gibt es einen Zustandsplatz statt acht:
  `preprocess_mamba_align_fused_kernel`, `postprocess_mamba_fused_kernel`,
  `get_aligned_state_indices_multi_group_kernel` und
  `_mamba_align_block_table_kernel`.
- Mit einem Platz je Gruppe liegen die Zustandsindizes der Gruppen 4 Byte
  auseinander. Triton übersetzt für Zeiger, die nicht auf 16 Byte ausgerichtet
  sind, eine eigene Variante: `_gather_initial_states_kernel`,
  `_causal_conv1d_fwd_kernel`, `_causal_conv1d_update_kernel` und
  `fused_recurrent_gated_delta_rule_packed_decode_kernel`.

Humming-Kernel kommen nicht dazu.

Die Läufe c17, c22, c27 und c32 (Phase 6, Baustein 1) liefern die
MoE-Dispatch-Tabellen der vier Modi mit DFlash2: c1 und c2 schrieben sie noch
nicht mit. Der kürzere Satz hat die Phasen `decode`, `prefix`, `sampling`,
`chat`, `spec` und `end`; der längste Prompt hat 1 048 536 Token. Zu `min_p`
und `logit_bias` kommt `min_p` mit Seed als dritte Anfrage, die die Referenz
mit HTTP 400 ablehnt. Das ergibt 7 neue Varianten, die `enumerate.py` alle schon
ergänzt hatte:
- drei Kontextlängen des Kurz-Prefills in zwei Kerneln (`fast`);
- eine von `_topk_topp_kernel`, in allen vier Modi.

## Inhalt

- `triton/specs.jsonl`: 304 Spezialisierungen von 84 Kerneln. Jede trägt
  unter `expected` Cache-Schlüssel und SHA-256 der Referenz-Cubin. Alle 304
  lagen im Referenz-Cache und waren nachgebaut byte-identisch. `modes` und
  `phases` sagen, in welchem Modus und in welcher Phase der Erfassung die
  Variante vorkam.
  - `parity` nutzt 123 davon (65 Kernel), 40 kommen nur dort vor.
  - `safe` nutzt 151, `normal` und `aggressive` je 170, `fast` 247. Davon hat
    nur `fast` 92: 46 Kontextlängen des SM75-Kurz-Prefills in zwei Kerneln.
- `triton/rules.json`: Werte für sechs Kernel, mit Quellstelle. Zwei Regeln kamen
  in Phase 6 dazu (docs/rust-port/BEFUND-PHASE6.md §13.3): die Spalten von
  `logprob_token_ids` und der Rejection-Sampler auf ungefilterten Logits.
- `humming/`: 25 Humming-Kernel, ohne `patch_cubin` (die Route nutzt keine
  der Patch-Modi).

`kernels-aot/build.sh` baut daraus 8 458 Triton-Varianten (2026-12-25, 244 MB
Cubins, 3 Minuten mit 10 Prozessen): die 304 erfassten und 8 154 ergänzte in 20
Kerneln. 8 036 davon sind Kontextlängen des Kurz-Prefills (`_masked_softmax`,
`_fill_selection_mask`, nur `fast`). Der Test `triton_cache` (vllm-sys) wählt
jede erreichbare Variante über ihre eigenen Argumente.
