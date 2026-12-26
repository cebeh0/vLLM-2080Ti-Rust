<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

# Stand des Rust-Ports je Profil

Stand: 2026-12-26, Phase 6 nach den Bausteinen 1 bis 17. Alle sechs Profile für zwei Karten sind mit DFlash2 gegen die Referenz gemessen, in `safe` und in der ausgelieferten Einstellung `fast` ([BEFUND-PHASE6.md](BEFUND-PHASE6.md) §15 und §21), dazu in `normal` und `aggressive`, wo das Profil sie zulässt (§23). Die Seite entstand in Baustein 10 ([PLAN-PHASE4.md](PLAN-PHASE4.md) §5). Sie wird mit jeder Phase nachgeführt.

Umfang sind die 12 validierten Profile von Qwen4-35B-A3B unter `profiles/` der Referenz v0.3.5-post8 (Tag `v0.3.5-post8`; der Arbeitsbaum ist neuer). Andere Modellfamilien gehören nicht zum Auftrag. Die Profile selbst und ihre Messwerte beschreiben die READMEs unter `profiles/`; sie gelten für die Referenz, nicht für den Port.

## Begriffe

- **Parität gemessen:** Der Port lief auf der genannten Hardware gegen die Referenz, mit dem Paritätssatz nach Abweichung A6 aus [PHASENPLAN.md](PHASENPLAN.md): bis 2 048 Token Kontext gleiche Token unter Greedy und Logits in Dtype-Toleranz; darüber Wiedergabe je Modul und Ende zu Ende nicht weiter abweichend als die Referenz gegen sich selbst. Für INT4 gilt bei jeder Länge die Streuung der Referenz (entschieden am 2026-12-23, [PLAN-PHASE6.md](PLAN-PHASE6.md) §9). Gemessen ist auf zwei Karten ohne DFlash2 im Modus `safe`, mit DFlash2 in allen vier Modi. Die Tiefe je Route und Modus steht in [PLAN-PHASE6.md](PLAN-PHASE6.md) §4. Mit DFlash2 müssen auch die angenommenen Drafts jedes Schritts gleich sein.
- **gebaut, nicht validiert:** Der Port hat die Teile, die das Profil über die Paritätsroute hinaus braucht. Sie sind gegen die Referenz geprüft, mit Golden-Tests oder einem simulierten Lauf. Ein Lauf auf der Zielhardware fehlt.
- **noch nicht gebaut:** Dem Port fehlen Teile für das Profil. Die Tabelle nennt die Phase, die sie bringt.

## Was allen Profilen noch fehlt

Die sechs Profile für zwei Karten halten die Parität auch in der ausgelieferten Einstellung, `fast` mit DFlash2. Gemessen ist das auf 2 × 2080 Ti mit fester Blockzahl; ihre Geschwindigkeit in dieser Einstellung fehlt noch. Der Port läuft über den HTTP-Server `rustport-server`, mit Text und Bildern und mit denselben Anfragen wie an die Referenz ([BEFUND-PHASE5](BEFUND-PHASE5.md) §17 und §20).

Was der Server kann:

- `/v1/completions` und `/v1/chat/completions`, ganz und als Strom, mit Denk- und Werkzeug-Parser, dazu `/tokenize` und `/metrics` ([BEFUND-PHASE5](BEFUND-PHASE5.md) §13 bis §16);
- mehrere Anfragen zugleich und Präfix-Caching, wie das Profil und der Launcher es einstellen (§9 bis §12);
- Bilder in PNG, JPEG, WebP, GIF und BMP, als `data:`-URL oder über `http` und `https` (§18, §19);
- mindestens so viele KV-Blöcke wie die Referenz auf den vier FP8-KV-Routen, auf 1×1M 679 statt 668. Dafür schaltet er erweiterbare Segmente im Speicher-Allokator ein, die die Referenz auf zwei Karten nicht nutzt (§23.7).

Beam Search und alles, was eine Grammatik erzwingen müsste, lehnt er mit HTTP 400 ab (§16.5), ebenso Videos und andere Bildformate (§18.5).

Es fehlen noch:

- **Phase 6:** die Geschwindigkeit mit DFlash2, in allen Modi;
- **Phase 7:** der Launcher, der `profiles/` liest.

## Geschwindigkeit

Leistungstest des Launchers auf 2 × 2080 Ti bei 260 W, eine Anfrage zugleich, Median in Token/s als Prefill / Decode bei 4 096/128 ([BEFUND-PHASE5](BEFUND-PHASE5.md) §21, dort auch 32 768/512, Latenz, Start und Speicher). Port und `safe` rechnen dieselbe Einstellung; `fast` ohne Draft zeigt, was die CUDA-Graphen bringen. Die Werte des Ports stammen aus Läufen ohne erweiterbare Segmente. Mit ihnen, der heutigen Voreinstellung des Servers, ist die Geschwindigkeit im direkten Vergleich gleich, nur der Prefill auf INT4 bei 4 096 Token rund 1,5 % niedriger (§23.9).

| Route | Port | Referenz `safe` ohne Draft | Referenz `fast` ohne Draft |
|---|---|---|---|
| NVFP4, FP8-KV 1×1M | 3 428 / 50,9 | 3 433 / 13,3 | 3 409 / 87,4 |
| NVFP4, FP8-KV 2×524K | 3 418 / 50,7 | 3 417 / 13,2 | 3 382 / 88,1 |
| NVFP4, FP8-KV 3×300K | 3 442 / 50,2 | 3 389 / 13,4 | 3 433 / 88,2 |
| NVFP4, FP8-KV 4×262K | 3 446 / 51,0 | 3 405 / 13,4 | 3 404 / 88,3 |
| INT4, FP8-KV 1×420K (T10-Profil, auf 2080 Ti gemessen) | 3 385 / 49,7 | 3 422 / 12,6 | 3 376 / 100,4 |
| NVFP4, NVFP4-KV 1×208K (T10-Profil, auf 2080 Ti gemessen) | 835 / 50,4 | 832 / 13,5 | 833 / 86,9 |

Das ausgelieferte 1×1M-Profil (`fast` mit DFlash2) erreicht mit der Referenz am selben Tag 6 144 / 412,7. Die Host-Zielwerte aus [PHASENPLAN.md](PHASENPLAN.md) weist Phase 6 nach.

## 2 × RTX 2080 Ti (TP2)

| Profil | Gewichte / KV | Anfragen × Kontext | Stand | Profilbezogen offen | Belege |
|---|---|---|---|---|---|
| `nvfp4/dflash2-fp8kv-1x1M-text-image` | NVFP4 / FP8 | 1 × 1 048 576 | **Parität gemessen** auf 2 × 2080 Ti: 50 Prompts, bis 2 048 Token 32/32 bitgleich, darüber 18/18 in der Streuung; Sampling mit Seed ebenso. Über HTTP mit Präfix-Caching dasselbe Ergebnis, 56 Einzelanfragen gleich. Mit Bildern: 57 Chats, bis 2 048 Token 37/37 bitgleich, darüber in der Streuung; 27 Einzelanfragen gleich. **Mit DFlash2, in allen vier Modi:** dieselben 50 Prompts und 57 Bild-Chats über HTTP, 32/32 und 37/37 bitgleich samt Drafts, darüber in der Streuung; Sampling mit Seed 25/25, 61 und 27 Einzelanfragen gleich. Engine, 81 Anfragen nacheinander: Drafts gleich, 79/79 bitgleich, zwei ohne Seed ausgenommen | – | [BEFUND-PHASE2](BEFUND-PHASE2.md) §8, [BEFUND-PHASE3](BEFUND-PHASE3.md) §8, [BEFUND-PHASE5](BEFUND-PHASE5.md) §17, §20, [BEFUND-PHASE6](BEFUND-PHASE6.md) §15, §21, §23 |
| `nvfp4/dflash2-fp8kv-2x524K-text-image` | NVFP4 / FP8 | 2 × 524 288 | **Parität gemessen** auf 2 × 2080 Ti. Über HTTP: 50 Prompts, bis 2 048 Token 32/32 bitgleich, darüber 18/18 in der Streuung; 56 Einzelanfragen gleich. Engine mit mehreren Anfragen zugleich: 84 Anfragen, Schedule gleich; bis 2 048 Token 43/43 bitgleich, darüber 39/39 mit der Blockauswahl der Referenz, sonst in der Streuung. Mit Bildern: 57 Chats, bis 2 048 Token 37/37 bitgleich, darüber in der Streuung; mehrere zugleich 32/32 bitgleich; 27 Einzelanfragen gleich. **Mit DFlash2, in `fast`:** dieselben 50 Prompts und 57 Bild-Chats über HTTP, 32/32 und 37/37 bitgleich samt Drafts, darüber in der Streuung; mehrere Bild-Chats zugleich 32/32 bitgleich; Sampling mit Seed 25/25, 61 und 27 Einzelanfragen gleich. In `safe`, `normal` und `aggressive` der kurze Satz ohne Bilder, mit demselben Ergebnis. Engine, 84 Anfragen zugleich, in `safe` und `fast`: Schedule und Drafts gleich, 82/82 bitgleich, zwei ohne Seed ausgenommen; in `normal` und `aggressive` nur die kurzen, 43/43 bitgleich | – | [BEFUND-PHASE5](BEFUND-PHASE5.md) §12, §17, §20, [BEFUND-PHASE6](BEFUND-PHASE6.md) §15, §21, §23 |
| `nvfp4/dflash2-fp8kv-3x300K-text-image` | NVFP4 / FP8 | 3 × 300 000 | **Parität gemessen** auf 2 × 2080 Ti. Über HTTP: 50 Prompts, bis 2 048 Token 32/32 bitgleich, darüber 18/18 in der Streuung; 56 Einzelanfragen gleich. Engine mit mehreren Anfragen zugleich: 84 Anfragen, Schedule gleich; bis 2 048 Token 43/43 bitgleich, darüber 39/39 mit der Blockauswahl der Referenz, sonst in der Streuung. Mit Bildern: 57 Chats, bis 2 048 Token 37/37 bitgleich, darüber in der Streuung; mehrere zugleich 32/32 bitgleich; 27 Einzelanfragen gleich. **Mit DFlash2, in `fast`:** dieselben 50 Prompts und 57 Bild-Chats über HTTP, 32/32 und 37/37 bitgleich samt Drafts, darüber in der Streuung; mehrere Bild-Chats zugleich 32/32 bitgleich; Sampling mit Seed 25/25, 61 und 27 Einzelanfragen gleich. In `safe`, `normal` und `aggressive` der kurze Satz ohne Bilder, mit demselben Ergebnis. Engine, 84 Anfragen zugleich, in `safe` und `fast`: Schedule und Drafts gleich, 82/82 bitgleich, zwei ohne Seed ausgenommen; in `normal` und `aggressive` nur die kurzen, 43/43 bitgleich | – | [BEFUND-PHASE5](BEFUND-PHASE5.md) §12, §17, §20, [BEFUND-PHASE6](BEFUND-PHASE6.md) §15, §21, §23 |
| `nvfp4/dflash2-fp8kv-4x262K-text-image` | NVFP4 / FP8 | 4 × 262 144 | **Parität gemessen** auf 2 × 2080 Ti. Über HTTP: 50 Prompts, bis 2 048 Token 32/32 bitgleich, darüber 18/18 in der Streuung; 56 Einzelanfragen gleich. Engine mit mehreren Anfragen zugleich: 84 Anfragen, Schedule gleich; bis 2 048 Token 43/43 bitgleich, darüber 39/39 mit der Blockauswahl der Referenz, sonst in der Streuung. Mit Bildern: 57 Chats, bis 2 048 Token 37/37 bitgleich, darüber in der Streuung; mehrere zugleich 32/32 bitgleich; 27 Einzelanfragen gleich. **Mit DFlash2, in allen vier Modi:** dieselben 50 Prompts und 57 Bild-Chats über HTTP, 32/32 und 37/37 bitgleich samt Drafts, darüber in der Streuung; Sampling mit Seed 25/25, 61 und 27 Einzelanfragen gleich. 37 Bild-Chats zugleich, bis 2 048 Token 32/32 bitgleich. Engine, 84 Anfragen zugleich: Schedule und Drafts gleich, 82/82 bitgleich, zwei ohne Seed ausgenommen; mit Verdrängung 11/11 | – | [BEFUND-PHASE5](BEFUND-PHASE5.md) §12, §17, §20, [BEFUND-PHASE6](BEFUND-PHASE6.md) §15, §21, §23 |

Die drei Profile mit mehreren Anfragen rechnen mit denselben Gewichten und demselben KV wie das 1×1M-Profil. Ein Schritt mit mehreren Anfragen braucht aber andere Kernel-Spezialisierungen und den Scheduler. Beides ist seit Phase 5, Baustein 6 geprüft. Alle Paritätsläufe über HTTP haben auf beiden Seiten eine feste Blockzahl: 550 ohne DFlash2, 399 mit, auf 1×1M 510.

**So wie ausgeliefert, mit DFlash2, startet die Referenz diese drei Profile auf dem Prüfrechner nur zum Teil:** Der KV-Cache fasst dort nicht alle Anfragen in voller Länge, und der Launcher bricht ab. Es starten nur 3×300K in `fast` und `safe`; 2×524K und 4×262K starten in keinem Modus ([BEFUND-PHASE6](BEFUND-PHASE6.md) §4). Der Port prüft genauso, mit seiner eigenen Blockzahl (entschieden am 2026-12-24, [PLAN-PHASE6.md](PLAN-PHASE6.md) §9). Mit DFlash2 startet er auf 2×524K in `safe` und `fast`, auf 3×300K in allen vier Modi, und lehnt 4×262K in jedem Modus ab ([BEFUND-PHASE6](BEFUND-PHASE6.md) §22.4).

## 2 × T10 (TP2)

| Profil | Gewichte / KV | Anfragen × Kontext | Stand | Profilbezogen offen | Belege |
|---|---|---|---|---|---|
| `nvfp4/dflash2-nvfp4kv-1x208K-text-image` | NVFP4 / NVFP4 | 1 × 208 896 | **Parität gemessen in `safe` ohne Spec-Decode auf 2 × 2080 Ti**; diese Einstellung lässt der Launcher der Referenz nicht zu. 49 Prompts, bis 2 048 Token 32/32 bitgleich, darüber 17/17 in der Streuung; über HTTP dasselbe Ergebnis, 56 Einzelanfragen gleich. Mit Bildern: 52 Chats, bis 2 048 Token 40/40 bitgleich, darüber in der Streuung; 27 Einzelanfragen gleich. **Auf 2 × T10 nicht validiert**. **Mit DFlash2, in `fast`:** dieselben 49 Prompts und 52 Bild-Chats über HTTP, 32/32 und 40/40 bitgleich samt Drafts, darüber in der Streuung; Sampling mit Seed 25/25, 61 und 27 Einzelanfragen gleich. In `safe` der kurze Satz ohne Bilder, mit demselben Ergebnis | Lauf auf 2 × T10 | [BEFUND-PHASE3](BEFUND-PHASE3.md) Baustein 9, §8, [BEFUND-PHASE5](BEFUND-PHASE5.md) §17, §20, [BEFUND-PHASE6](BEFUND-PHASE6.md) §15, §21 |
| `int4/dflash2-fp8kv-1x420K-text-image` | INT4 W4A16 / FP8 | 1 × 420 000 | **Parität auf 2 × 2080 Ti gemessen**, nach dem Kriterium für INT4: Der Port liegt bei jeder Kontextlänge in der Streuung der Referenz, die sich selbst nicht reproduziert (gemessen mit `GPU_UTIL` 0,95 statt 0,9685); über HTTP mit Präfix-Caching dasselbe Ergebnis, ebenso mit 57 Bild-Chats. **Auf 2 × T10 nicht validiert**. **Mit DFlash2, in `fast`:** 50 Prompts, 25 mit Sampling und 57 Bild-Chats in der Streuung der Referenzläufe; in `safe`, `normal` und `aggressive` der kurze Satz ohne Bilder ebenso | Lauf auf 2 × T10 | [BEFUND-PHASE3](BEFUND-PHASE3.md) Baustein 10, §8, [BEFUND-PHASE5](BEFUND-PHASE5.md) §17, §20, [BEFUND-PHASE6](BEFUND-PHASE6.md) §15, §21, §23 |

## 4 × T10 (TP4, DCP2)

Alle sechs Profile tragen den Stand **gebaut, nicht validiert**. Ohne vier SM75-GPUs mit mindestens 16 GB lässt sich keines gegen eine echte TP4-Referenz messen (Entscheidung 1 in PLAN-PHASE4 §7).

Was für alle sechs Profile gebaut und gegen die Referenz geprüft ist ([BEFUND-PHASE4](BEFUND-PHASE4.md) §2–§8):

- Gewichtsschnitte für TP4 in allen vier Rängen, byte-gleich zu den Ladern der Referenz: NVFP4 mit dem echten Checkpoint, FP8-Experten auf synthetischen Gewichten;
- DCP-Gruppen und ihre Kollektive, bitgleich zur DCP-Gruppe der Referenz;
- QSA-Attention mit DCP2 und der Indexer mit DCP2, bitgleich auf synthetischen Daten (beim Indexer bis auf Gleichstände, die die Referenz selbst nicht wiederholt);
- KV-Layout, Blocktabelle und Slot-Mapping, gleich dem Planer und dem Slot-Kernel der Referenz;
- Humming-Kernel und Tabellen der Experten in TP4-Form, für 68 SMs (2080 Ti): NVFP4 bitgleich, FP8 so weit, wie die Referenz sich selbst reproduziert.

Aus Phase 5 dazugekommen, aber nur mit zwei Karten geprüft: der Scheduler mit mehreren Anfragen je Schritt und der Grenze für lange Prefills, der HTTP-Server und der Vision-Turm. Auf vier Rängen sind vom Turm die Gewichte verglichen ([BEFUND-PHASE5](BEFUND-PHASE5.md) §19.7). Präfix-Caching zusammen mit DCP weist die Engine ab, und `rustport-server` hat noch keine Route für ein Profil mit vier Karten.

| Profil | Gewichte / KV | Anfragen × Kontext | Stand | Profilbezogen offen | Belege |
|---|---|---|---|---|---|
| `nvfp4/dflash2-fp8kv-1x1M-text-image` | NVFP4 / FP8 | 1 × 1 048 576 | **gebaut, nicht validiert.** Dazu ein simulierter Lauf auf 2 × 2080 Ti: vier Ränge auf zwei GPUs gegen die ebenso simulierte Referenz, 32 Prompts bis 2 048 Token, 8 446/8 446 Token bitgleich. Der Lauf hatte `max_model_len` 262 144 und 1 GiB KV je Rang | Lauf auf 4 × T10 (Baustein 9) | [BEFUND-PHASE4](BEFUND-PHASE4.md) §8 |
| `nvfp4/dflash2-fp8kv-2x524K-text-image` | NVFP4 / FP8 | 2 × 524 288 | **gebaut, nicht validiert** (TP4/DCP2 wie 1×1M) | mehrere Anfragen je Schritt mit TP4 und DCP2; Lauf auf 4 × T10 | BEFUND-PHASE4 §2–§8 |
| `nvfp4/dflash2-fp8kv-4x262K-text-image` | NVFP4 / FP8 | 4 × 262 144 | **gebaut, nicht validiert** (TP4/DCP2 wie 1×1M) | mehrere Anfragen je Schritt mit TP4 und DCP2, dabei `LONG_PREFILL_TOKEN_THRESHOLD=1024`; Lauf auf 4 × T10 | BEFUND-PHASE4 §2–§8 |
| `fp8/dflash2-fp8kv-1x850K-text-image` | FP8 / FP8 | 1 × 850 000 | **gebaut, nicht validiert**, ohne Checkpoint nur Kernel für Kernel geprüft | FP8-Checkpoint (Entscheidung 4): Lader im Ganzen, Datentypen und Formen, `architectures`; Lauf auf 4 × T10 | [BEFUND-PHASE3](BEFUND-PHASE3.md) Baustein 11, BEFUND-PHASE4 §2 |
| `fp8/dflash2-fp8kv-2x360K-text-image` | FP8 / FP8 | 2 × 360 000 | **gebaut, nicht validiert**, ohne Checkpoint nur Kernel für Kernel geprüft | wie 1×850K, dazu mehrere Anfragen je Schritt mit TP4 und DCP2 | wie 1×850K |
| `fp8/dflash2-fp8kv-3x200K-text-image` | FP8 / FP8 | 3 × 200 000 | **gebaut, nicht validiert**, ohne Checkpoint nur Kernel für Kernel geprüft | wie 1×850K, dazu mehrere Anfragen je Schritt mit TP4 und DCP2 | wie 1×850K |

Was erst auf 4 × T10 prüfbar ist (Baustein 9; offene Fragen in BEFUND-PHASE4 §1.10):

- das fp16-All-Reduce über NCCL auf vier PCIe-GPUs: Seine Reihenfolge bestimmt die Bits. Der simulierte Lauf summiert in Referenz und Port über den Host;
- Humming-Kernel und Tabellen für die SM-Zahl der T10;
- Blockzahl des KV-Caches und ob der erweiterbare KV-Cache dort an bleibt;
- Mitschnitt, Rezept und Tape einer echten TP4-Referenz.

## Experimentelle Profile

Die sechs Qwen4-Profile unter `profiles/experimental/` (DCP1 und Looped Qwen4 mit AR, je 4 × T10) führt die Referenz als experimentell. Der Port übernimmt diesen Status und baut sie nicht eigens. Geprüft ist für sie nichts.
