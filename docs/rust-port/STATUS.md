<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

# Stand des Rust-Ports je Profil

Stand: 2026-12-23, Phase 5 nach Baustein 13 (Vision-Turm). Die Seite entstand in Baustein 10 ([PLAN-PHASE4.md](PLAN-PHASE4.md) §5). Sie wird mit jeder Phase nachgeführt.

Umfang sind die 12 validierten Profile von Qwen4-35B-A3B unter `profiles/` der Referenz v0.3.5-post8 (Tag `v0.3.5-post8`; der Arbeitsbaum ist neuer). Andere Modellfamilien gehören nicht zum Auftrag. Die Profile selbst und ihre Messwerte beschreiben die READMEs unter `profiles/`; sie gelten für die Referenz, nicht für den Port.

## Begriffe

- **Parität gemessen:** Der Port lief auf der genannten Hardware gegen die Referenz, mit dem Paritätssatz nach Abweichung A6 aus [PHASENPLAN.md](PHASENPLAN.md): bis 2 048 Token Kontext gleiche Token unter Greedy und Logits in Dtype-Toleranz; darüber Wiedergabe je Modul und Ende zu Ende nicht weiter abweichend als die Referenz gegen sich selbst. Gemessen ist immer im Modus `safe` ohne Spec-Decode (Abweichung A2).
- **gebaut, nicht validiert:** Der Port hat die Teile, die das Profil über die Paritätsroute hinaus braucht. Sie sind gegen die Referenz geprüft, mit Golden-Tests oder einem simulierten Lauf. Ein Lauf auf der Zielhardware fehlt.
- **noch nicht gebaut:** Dem Port fehlen Teile für das Profil. Die Tabelle nennt die Phase, die sie bringt.

## Was allen Profilen noch fehlt

Kein Profil läuft heute als Ganzes im Port. Der Stand in den Tabellen gilt für Text; für Bilder steht er im nächsten Punkt. Auf den Profilen für zwei Karten ist er über den HTTP-Server `rustport-server` gemessen, mit denselben Anfragen wie an die Referenz ([BEFUND-PHASE5](BEFUND-PHASE5.md) §17). Es fehlen noch:

- **Phase 5:** die Parität mit Bildern über HTTP auf allen Routen und die Benchmarks. Chats mit Bildern beantwortet der Server. Geprüft ist das auf der Route 1×1M mit 17 Chats, eine Anfrage nach der anderen: Pixel, Bild-Einbettungen und Modul-Ausgänge sind bitgleich zur Referenz ([BEFUND-PHASE5](BEFUND-PHASE5.md) §18 und §19). Scheduler mit mehreren Anfragen je Schritt und Präfix-Caching sind gebaut und gegen die Referenz geprüft. Der Server bedient Text über `/v1/completions` und `/v1/chat/completions`, ganz und als Strom, mit Denk- und Werkzeug-Parser ([BEFUND-PHASE5](BEFUND-PHASE5.md) §13 bis §16). Beam Search und alles, was eine Grammatik erzwingen müsste, lehnt er mit HTTP 400 ab (§16.5), ebenso Videos und Bildformate außer PNG, JPEG, WebP, GIF und BMP (§18.5);
- **Phase 6:** DFlash2 (alle 12 Profile nutzen es), die Modi `fast`, `normal` und `aggressive`, CUDA-Graphen;
- **Phase 7:** der Launcher, der `profiles/` liest.

Solange DFlash2 fehlt, ist die Parität nur gegen die Referenz in `safe` ohne Spec-Decode gemessen, nicht in der Einstellung, mit der die Profile ausgeliefert werden.

## 2 × RTX 2080 Ti (TP2)

| Profil | Gewichte / KV | Anfragen × Kontext | Stand | Profilbezogen offen | Belege |
|---|---|---|---|---|---|
| `nvfp4/dflash2-fp8kv-1x1M-text-image` | NVFP4 / FP8 | 1 × 1 048 576 | **Parität gemessen** auf 2 × 2080 Ti: 50 Prompts, bis 2 048 Token 32/32 bitgleich, darüber 18/18 in der Streuung; Sampling mit Seed ebenso. Über HTTP mit Präfix-Caching dasselbe Ergebnis, 56 Einzelanfragen gleich | – | [BEFUND-PHASE2](BEFUND-PHASE2.md) §8, [BEFUND-PHASE3](BEFUND-PHASE3.md) §8, [BEFUND-PHASE5](BEFUND-PHASE5.md) §17 |
| `nvfp4/dflash2-fp8kv-2x524K-text-image` | NVFP4 / FP8 | 2 × 524 288 | **Parität gemessen** auf 2 × 2080 Ti. Über HTTP: 50 Prompts, bis 2 048 Token 32/32 bitgleich, darüber 18/18 in der Streuung; 56 Einzelanfragen gleich. Engine mit mehreren Anfragen zugleich: 84 Anfragen, Schedule gleich; bis 2 048 Token 43/43 bitgleich, darüber 39/39 mit der Blockauswahl der Referenz, sonst in der Streuung | – | [BEFUND-PHASE5](BEFUND-PHASE5.md) §12, §17 |
| `nvfp4/dflash2-fp8kv-3x300K-text-image` | NVFP4 / FP8 | 3 × 300 000 | **Parität gemessen** auf 2 × 2080 Ti. Über HTTP: 50 Prompts, bis 2 048 Token 32/32 bitgleich, darüber 18/18 in der Streuung; 56 Einzelanfragen gleich. Engine mit mehreren Anfragen zugleich: 84 Anfragen, Schedule gleich; bis 2 048 Token 43/43 bitgleich, darüber 39/39 mit der Blockauswahl der Referenz, sonst in der Streuung | – | [BEFUND-PHASE5](BEFUND-PHASE5.md) §12, §17 |
| `nvfp4/dflash2-fp8kv-4x262K-text-image` | NVFP4 / FP8 | 4 × 262 144 | **Parität gemessen** auf 2 × 2080 Ti. Über HTTP: 50 Prompts, bis 2 048 Token 32/32 bitgleich, darüber 18/18 in der Streuung; 56 Einzelanfragen gleich. Engine mit mehreren Anfragen zugleich: 84 Anfragen, Schedule gleich; bis 2 048 Token 43/43 bitgleich, darüber 39/39 mit der Blockauswahl der Referenz, sonst in der Streuung | – | [BEFUND-PHASE5](BEFUND-PHASE5.md) §12, §17 |

Die drei Profile mit mehreren Anfragen rechnen mit denselben Gewichten und demselben KV wie das 1×1M-Profil. Ein Schritt mit mehreren Anfragen braucht aber andere Kernel-Spezialisierungen und den Scheduler. Beides ist seit Phase 5, Baustein 6 geprüft, mit fester Blockzahl (550) auf beiden Seiten.

## 2 × T10 (TP2)

| Profil | Gewichte / KV | Anfragen × Kontext | Stand | Profilbezogen offen | Belege |
|---|---|---|---|---|---|
| `nvfp4/dflash2-nvfp4kv-1x208K-text-image` | NVFP4 / NVFP4 | 1 × 208 896 | **Parität gemessen in `safe` ohne Spec-Decode auf 2 × 2080 Ti**; diese Einstellung lässt der Launcher der Referenz nicht zu. 49 Prompts, bis 2 048 Token 32/32 bitgleich, darüber 17/17 in der Streuung; über HTTP dasselbe Ergebnis, 56 Einzelanfragen gleich. **Auf 2 × T10 nicht validiert** | Lauf auf 2 × T10; der Kurz-Prefill und der WMMA-Weg für NVFP4-KV, die es nur in `fast` gibt (Phase 6) | [BEFUND-PHASE3](BEFUND-PHASE3.md) Baustein 9, §8, [BEFUND-PHASE5](BEFUND-PHASE5.md) §17 |
| `int4/dflash2-fp8kv-1x420K-text-image` | INT4 W4A16 / FP8 | 1 × 420 000 | **Parität auf 2 × 2080 Ti gemessen**, unter Vorbehalt: Der Port liegt bei jeder Kontextlänge in der Streuung der Referenz, die sich selbst nicht reproduziert; über HTTP mit Präfix-Caching dasselbe Ergebnis. **Auf 2 × T10 nicht validiert** | Lauf auf 2 × T10; offene Bestätigungen: `GPU_UTIL` 0,95 statt 0,9685 im Paritätslauf und das Streuungskriterium unter 2 048 Token | [BEFUND-PHASE3](BEFUND-PHASE3.md) Baustein 10, §8, [BEFUND-PHASE5](BEFUND-PHASE5.md) §17 |

## 4 × T10 (TP4, DCP2)

Alle sechs Profile tragen den Stand **gebaut, nicht validiert**. Ohne vier SM75-GPUs mit mindestens 16 GB lässt sich keines gegen eine echte TP4-Referenz messen (Entscheidung 1 in PLAN-PHASE4 §7).

Was für alle sechs Profile gebaut und gegen die Referenz geprüft ist ([BEFUND-PHASE4](BEFUND-PHASE4.md) §2–§8):

- Gewichtsschnitte für TP4 in allen vier Rängen, byte-gleich zu den Ladern der Referenz: NVFP4 mit dem echten Checkpoint, FP8-Experten auf synthetischen Gewichten;
- DCP-Gruppen und ihre Kollektive, bitgleich zur DCP-Gruppe der Referenz;
- QSA-Attention mit DCP2 und der Indexer mit DCP2, bitgleich auf synthetischen Daten (beim Indexer bis auf Gleichstände, die die Referenz selbst nicht wiederholt);
- KV-Layout, Blocktabelle und Slot-Mapping, gleich dem Planer und dem Slot-Kernel der Referenz;
- Humming-Kernel und Tabellen der Experten in TP4-Form, für 68 SMs (2080 Ti): NVFP4 bitgleich, FP8 so weit, wie die Referenz sich selbst reproduziert.

| Profil | Gewichte / KV | Anfragen × Kontext | Stand | Profilbezogen offen | Belege |
|---|---|---|---|---|---|
| `nvfp4/dflash2-fp8kv-1x1M-text-image` | NVFP4 / FP8 | 1 × 1 048 576 | **gebaut, nicht validiert.** Dazu ein simulierter Lauf auf 2 × 2080 Ti: vier Ränge auf zwei GPUs gegen die ebenso simulierte Referenz, 32 Prompts bis 2 048 Token, 8 446/8 446 Token bitgleich. Der Lauf hatte `max_model_len` 262 144 und 1 GiB KV je Rang | Lauf auf 4 × T10 (Baustein 9) | [BEFUND-PHASE4](BEFUND-PHASE4.md) §8 |
| `nvfp4/dflash2-fp8kv-2x524K-text-image` | NVFP4 / FP8 | 2 × 524 288 | **gebaut, nicht validiert** (TP4/DCP2 wie 1×1M) | mehrere Anfragen je Schritt (Phase 5); Lauf auf 4 × T10 | BEFUND-PHASE4 §2–§8 |
| `nvfp4/dflash2-fp8kv-4x262K-text-image` | NVFP4 / FP8 | 4 × 262 144 | **gebaut, nicht validiert** (TP4/DCP2 wie 1×1M) | mehrere Anfragen je Schritt und Prefill-Grenze `LONG_PREFILL_TOKEN_THRESHOLD=1024` (Phase 5); Lauf auf 4 × T10 | BEFUND-PHASE4 §2–§8 |
| `fp8/dflash2-fp8kv-1x850K-text-image` | FP8 / FP8 | 1 × 850 000 | **gebaut, nicht validiert**, ohne Checkpoint nur Kernel für Kernel geprüft | FP8-Checkpoint (Entscheidung 4): Lader im Ganzen, Datentypen und Formen, `architectures`; Lauf auf 4 × T10 | [BEFUND-PHASE3](BEFUND-PHASE3.md) Baustein 11, BEFUND-PHASE4 §2 |
| `fp8/dflash2-fp8kv-2x360K-text-image` | FP8 / FP8 | 2 × 360 000 | **gebaut, nicht validiert**, ohne Checkpoint nur Kernel für Kernel geprüft | wie 1×850K, dazu mehrere Anfragen je Schritt (Phase 5) | wie 1×850K |
| `fp8/dflash2-fp8kv-3x200K-text-image` | FP8 / FP8 | 3 × 200 000 | **gebaut, nicht validiert**, ohne Checkpoint nur Kernel für Kernel geprüft | wie 1×850K, dazu mehrere Anfragen je Schritt (Phase 5) | wie 1×850K |

Was erst auf 4 × T10 prüfbar ist (Baustein 9; offene Fragen in BEFUND-PHASE4 §1.10):

- das fp16-All-Reduce über NCCL auf vier PCIe-GPUs: Seine Reihenfolge bestimmt die Bits. Der simulierte Lauf summiert in Referenz und Port über den Host;
- Humming-Kernel und Tabellen für die SM-Zahl der T10;
- Blockzahl des KV-Caches und ob der erweiterbare KV-Cache dort an bleibt;
- Mitschnitt, Rezept und Tape einer echten TP4-Referenz.

## Experimentelle Profile

Die sechs Qwen4-Profile unter `profiles/experimental/` (DCP1 und Looped Qwen4 mit AR, je 4 × T10) führt die Referenz als experimentell. Der Port übernimmt diesen Status und baut sie nicht eigens. Geprüft ist für sie nichts.
