<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

# Phase 4 – TP4 / DCP2: Plan

Stand: 2026-12-21. Der Nutzer hat den Plan am 2026-12-21 mit allen Vorschlägen freigegeben (Abschnitt 7). Phase 4 ist am selben Tag abgeschlossen worden ([BEFUND-PHASE4.md](BEFUND-PHASE4.md), Abschnitt 10). Er entstand ohne GPU-Läufe. Grundlage sind:
- der Code der Referenz v0.3.5-post8 (Image `vllm-2080ti:0.3.5-post8-vllm0.34.0`): `vllm/models/qwen4_exp/`, `vllm/config/parallel.py`, `vllm/v1/attention/ops/dcp.py`;
- `launcher.sh`;
- die Profile unter `profiles/4xT10/qwen4-35b-a3b/`.

Was dieser Entwurf über die Referenz sagt, ist aus dem Code gelesen und nicht gemessen. Messen lässt es sich erst auf vier GPUs.

## 1. Umfang

Phase 4 betrifft die sechs 4×T10-Profile von Qwen4-35B-A3B. Alle laufen mit TP4, `DECODE_CONTEXT_PARALLEL_SIZE=2`, FP8-KV, DFlash2 und Chunks von 4 096 Token:

| Gewichte | Profile | `MAX_NUM_SEQS` | `GPU_UTIL` |
|---|---|---|---|
| NVFP4 (`modelopt_mixed`) | 1×1M, 2×524K, 4×262K | 1 / 2 / 4 | 0,95 / 0,95 / 0,96 |
| FP8 (`fp8`) | 1×850K, 2×360K, 3×200K | 1 / 2 / 3 | 0,96 |

Laut Profil-README stammen die Messwerte der Profile aus v0.3.5-post4. Unsere Referenz ist post8.

Nach [PHASENPLAN.md](PHASENPLAN.md) gilt: Ohne Zugang zu 4 × T10 wird die Phase gebaut und als „nicht validiert“ geführt.

## 2. Was TP4 und DCP2 in der Referenz ändern

### 2.1 Launcher

- DCP2 setzt TP4, PP1, FP8-KV und das KV-Layout `BLNHC` voraus, dazu DFlash2 oder das geschleifte Qwen4 mit AR. Andernfalls bricht der Launcher ab: „This context-parallel route requires Qwen4, FP8 KV, TP4 × PP1, DCP2, BLNHC, and DFlash2 or Looped Qwen4 AR.“
- ~~Die 4×T10-DCP2-Profile laufen mit statischem KV (`--no-enable-extensible-kv-cache`).~~ Korrigiert durch die Inventur ([BEFUND-PHASE4.md](BEFUND-PHASE4.md), 1.2): Statischen KV gibt es nur im Modus `fast`. In `safe` ist der erweiterbare KV-Cache an.
- Nur im Modus `fast` setzt der Launcher bei TP4 `QWEN4_SM75_TUNING=1` und `--enable-hc-sp`. Im Modus `safe`, der Paritätsreferenz nach A2, sind beide aus.

### 2.2 Aufteilung bei TP4

- **GDN:** 16 Key-Köpfe und 32 Value-Köpfe, je Rang 4 und 8.
- **QSA:**
  - 16 Query-Köpfe, je Rang 4.
  - Es gibt nur 2 KV-Köpfe. Jeder liegt deshalb auf zwei Rängen (Replikationsfaktor 2).
  - DCP2 teilt die Token eines KV-Kopfs auf diese zwei Ränge auf. Laut `parallel.py` muss `tp_size` durch `dcp_size` teilbar sein.
  - Mit 2 KV-Köpfen ergibt DCP2 erst ab TP4 Sinn: Bei TP2 hält jeder Rang genau einen Kopf, und es gibt keine Replik zum Teilen.
- **MoE:**
  - `moe_intermediate_size` 512, je Rang 128. Der Shared Expert ist ebenso aufgeteilt.
  - FP8-Blöcke 128 × 128 teilen 128 weiterhin glatt, `resolve_fp8_moe_weight_block_shape` verfeinert also nichts.
- **Vokabular:** Einbettung und LM-Head werden vierfach geteilt.
- **Kollektive:**
  - Custom-Allreduce mit Weltgröße 4 (in `_SUPPORTED_WORLD_SIZES`).
  - Neu sind NCCL-Untergruppen für DCP: je zwei Ränge mit demselben KV-Kopf.

### 2.3 DCP2 in der QSA, Pfad im Modus `safe` (`nvidia/qsa.py`)

1. Die KV-Token werden reihum auf die Ränge der DCP-Gruppe verteilt: Token *t* landet auf Rang *t* mod 2. Das ergibt sich aus `cp_kv_cache_interleave_size`, Standard 1.
2. `qsa_localize_dcp_indices` (Triton, `ops/qsa_dcp.py`) rechnet die ausgewählten logischen Blöcke in lokale Indizes um.
3. Die Query wird über die DCP-Gruppe gesammelt: `all_gather(query, dim=1)`, also 4 → 8 Köpfe.
4. `qsa_sparse_paged_attention` rechnet mit `return_lse=True` auf der lokalen Hälfte der Token.
5. `cp_lse_ag_out_rs` (`v1/attention/ops/dcp.py`) sammelt die LSE, korrigiert die Teilausgaben und verteilt sie per Reduce-Scatter auf die 4 Köpfe des Rangs. Der Standard-Backend ist `ag_rs`.
6. Danach folgt das Ausgangs-Gate (`sigmoid(output_gate)`).

### 2.4 Indexer mit DCP (`common/qsa_indexer.py`)

Der Indexer-Cache arbeitet mit der Blockgröße × `dcp_size` und mit `dcp_sharded=False`. Laut Inventur ([BEFUND-PHASE4.md](BEFUND-PHASE4.md), 1.6) speichert jeder Rang alle Zeilen und rechnet die Auswahl selbst. Nichts erzwingt, dass beide Ränge eines Paars dieselbe Auswahl treffen.

### 2.5 Nur im Modus `fast` (gehört zu Phase 6)

- `qsa_short_prefill_rows`, `grouped_qsa_prefill` (`qwen4_sm75_qsa_wmma.so`) und `qsa_short_prefill` für DCP2-Prefill.
- Der direkte DCP2-Merge über symmetrischen Speicher (`qwen4_sm75_dcp_direct_fp32.so`). Er braucht `has_usable_symm_mem`. Auf SM 7.5 ist symmetrischer Speicher nach unserem Befund aus Phase 2 aus, der Merge entfällt dort also voraussichtlich. Das ist auf T10 zu bestätigen.
- Die Aufteilung der Indexer-Decode-Queries auf die DCP-Ränge (`ops/qsa_indexer.py`, nur mit `tune_sm75`).
- HC-Sequenzparallelität (`sp_all_gather`/`sp_reduce_scatter` in Modell, PLE und N-Gramm-Einbettung, `--enable-hc-sp`).

## 3. Das Problem der Paritätsreferenz

A2 legt als Referenz für Phase 2–5 dieselbe Route im Modus `safe` ohne Spec-Decode fest. Für DCP2 gibt es diese Referenz im Launcher nicht, denn er lehnt DCP2 ohne DFlash2 ab (2.1). Ob der DCP-Pfad der Referenz mit einer Decode-Query je Schritt richtig rechnet, ist offen. Die Prüfung des Launchers deutet darauf hin, dass die Kombination nie validiert wurde.

Es gibt drei Möglichkeiten:

- **(a) Sperre umgehen**, nur in der Paritätskopie und wie in Baustein 9. Die Referenz ist dann der Modus `safe` mit DCP2 ohne DFlash2. Weicht sie gegen sich selbst oder gegen TP4 mit DCP1 auffällig ab, wird das als Befund dokumentiert, und die Referenz gilt nicht.
- **(b) Referenz mit DFlash2** im Modus `safe`. Dafür braucht der Port den Spec-Decode aus Phase 6, Phase 4 würde also nach Phase 6 abgenommen.
- **(c) TP4 ohne DCP (DCP1)** als Zwischenreferenz. Die DCP1-Profile liegen unter `profiles/experimental/` und werden dort als experimentell geführt. Diesen Status übernehmen wir, und wir reparieren nichts nebenbei.

**Vorschlag:** (a) zuerst, sobald es vier GPUs gibt. Scheitert (a), dann (b).

## 4. Was auf ki-rig (2 × 2080 Ti) geht und was nicht

- **Nicht:**
  - Kein Referenzlauf mit TP4. Die Referenz startet einen Worker je GPU, und NCCL lehnt zwei Ränge eines Communicators auf derselben GPU ab.
  - Damit gibt es weder Mitschnitt noch Kernel-Rezept noch Tape für TP4/DCP2 aus einem echten Lauf.
- **Geht:**
  1. **Lader für TP4**:
     - Die Gewichts-Lader der Referenz (`weight_loader` der Parameter) laufen auf der CPU mit vorgetäuschtem TP-Rang.
     - Die Schnitte des Ports werden byteweise gegen diese Schnitte geprüft, für alle vier Ränge.
     - Das gilt für NVFP4 und INT4. Für FP8 nur auf synthetischen Gewichten, da es kein Checkpoint gibt.
  2. **Goldens je Kernel** auf einer GPU mit synthetischen Eingaben in den Formen von TP4/DCP2:
     - `qsa_localize_dcp_indices`;
     - `qsa_sparse_paged_attention` mit 8 Köpfen und LSE;
     - die LSE-Korrektur aus `cp_lse_ag_out_rs`, deren Kollektive im Testgerüst nachgebildet werden;
     - die Humming-GEMMs in den TP4-Formen (w13 n = 256, w2 k = 128; dicht nach Schichtform).
     Die Spezialisierungen kommen dann aus dem Testgerüst statt aus einem Serverlauf. Das Rezept bekommt den Status „aus Testgerüst, nicht validiert“.
  3. **Humming-Tabellen für TP4-Formen**: `get_heuristics_config` lässt sich ohne Lauf aufrufen. Wie in Baustein 10 zu sehen, setzt das Modell Stream-K nachträglich je nach Route. Die Tabellen sind deshalb gegen den Code von `fused_humming_moe.py` zu prüfen.
  4. **Simuliertes TP4 auf zwei GPUs** (Freigabefrage 3):
     - Vier Rang-Instanzen des Ports laufen, zwei je GPU, mit einem Kommunikator nur für Tests. Er bildet die Kollektive mit Gerätekopien nach, ohne NCCL.
     - Das prüft die Verdrahtung von TP4/DCP2 Ende zu Ende gegen den TP2-Lauf des Ports und gegen die TP2-Referenz.
     - Gegen eine TP4-Referenz prüft es nichts. Wegen anderer Reduktionsreihenfolgen wird nur mit Toleranz verglichen. Gierige Token müssen nicht gleich sein, die Übereinstimmung wird berichtet.

## 5. Bausteine

1. **Inventur**: alle Stellen, die von `tp_size`, `dcp_size` und der Verschränkung abhängen.
   - Im Modell: QSA, Indexer, GDN, MoE, PLE, N-Gramm.
   - Im Kern: DCP-Gruppe in `parallel_state`, Slot-Mapping und Blocktabellen mit DCP in `v1/worker/block_table.py`, `dcp_local_seq_lens` in den Attention-Metadaten, `cp_lse_ag_out_rs`.
   - Ergebnis ist eine Tabelle wie [INVENTORY.md](INVENTORY.md).
2. **Lader TP4**: Schnitte für `tp_size` 4 und KV-Köpfe mit Replikation. Goldens gegen die Referenz-Lader nach 4.1.
3. **Kollektive**:
   - DCP-Untergruppen über NCCL;
   - `all_gather` entlang der Kopf-Achse, `reduce_scatter`;
   - Custom-Allreduce mit 4 Rängen (PCIe-P2P unter einem Switch).
   Der Kommunikator nur für Tests nach 4.4 kommt hinzu, falls er freigegeben wird.
4. **QSA mit DCP2 im Modus `safe`**: Lokalisierung, Attention mit LSE, Korrektur und Reduce-Scatter. Goldens nach 4.2.
5. **Indexer mit DCP**: Cache-Größe, Seiten und Auswahl.
6. **KV und Slot-Mapping mit DCP** im Runner, mit statischem KV. Der Block-Manager selbst kommt in Phase 5.
7. **Humming-Tabellen und Kernel** für die TP4-Formen: NVFP4-Experten, FP8-Experten, dichte fp16-Schichten über cuBLAS.
   - Die FP8-Experten rechnet der Golden-Test aus Baustein 11 schon in den Formen eines TP4-Rangs (I = 128), gegen die Referenz auf ki-rig. Seine Dispatch-Tabellen gelten aber für 68 SMs (2080 Ti). Hummings Tuner liest SM-Zahl und L2-Größe vom Gerät, die Tabellen der T10 entstehen deshalb erst in Baustein 9.
   - *Korrektur (Baustein 7):* Hier stand zuvor „T10 (40 SMs)“. Das war nicht belegt. Öffentliche Angaben zur SM-Zahl der T10 widersprechen sich (48, 56 oder 72). Maßgeblich ist der Wert, den die Hardware meldet (BEFUND-PHASE4 §7).
8. **Simuliertes TP4** auf ki-rig, Smoke-Test über die Prompts des Paritätssatzes bis 2 048 Token.
   - *Entscheidung (Baustein 8):* Abweichend von 4.4 läuft auch die Referenz als simuliertes TP4/DCP2 (vier Worker auf zwei GPUs, TP-Kollektive über den Host). Der Smoke-Test vergleicht Port und Referenz damit exakt (BEFUND-PHASE4 §8).
9. **Mit Zugang zu 4 × T10**:
   - Mitschnitt, Rezept und Tape für TP4/DCP2;
   - Paritätssatz nach A6 mit der Referenz aus Abschnitt 3;
   - danach Durchsatz bei 260 W bzw. nach der Leistungsgrenze der T10, nur nach Freigabe.
10. **Doku und Status** je Profil: „gebaut, nicht validiert“ oder „Parität auf 4 × T10 gemessen“.

## 6. Abnahme

- **Ohne vier GPUs (Bausteine 1–8 und 10):**
  - `cargo clippy -- -D warnings`, `cargo fmt --check` und `cargo test` sind grün.
  - Die Lader-Schnitte sind byte-gleich zu den Referenz-Ladern, für alle vier Ränge.
  - Die Goldens je Kernel sind bitgleich. Wo die Referenz selbst nicht deterministisch ist, gilt eine dokumentierte Schranke wie in Baustein 10.
  - Der Smoke-Test mit simuliertem TP4 wird berichtet.
  - Status: „gebaut, nicht validiert“.
- **Mit vier GPUs:** Es gelten die Kriterien von Phase 2/3 nach A6. Logits liegen in Dtype-Toleranz, gierige Token sind bis 2 048 Token Kontext exakt, darüber gelten Wiedergabe und Streuung.

## 7. Freigabefragen und Entscheidungen

Der Nutzer hat am 2026-12-21 alle fünf Fragen wie vorgeschlagen entschieden:

- **Zu 1:** Es gibt keinen Zugang zu vier SM75-GPUs. Phase 4 endet auf ki-rig mit „gebaut, nicht validiert“.
- **Zu 2:** (a), die Sperre nur in der Paritätskopie umgehen. Reproduziert sich diese Referenz nicht, wird das dokumentiert, und es folgt (b).
- **Zu 3:** Ja, der Test-Kommunikator kommt nur in den Test-Build.
- **Zu 4:** Kein Download des FP8-Checkpoints. Freigegeben ist allein seine `model.safetensors.index.json`, um die Tensornamen zu prüfen (offener Punkt 3 aus [BEFUND-PHASE3.md](BEFUND-PHASE3.md), Abschnitt 8).
- **Zu 5:** Die Bausteine 1 bis 8 und 10 werden auf ki-rig gebaut, danach beginnt Phase 5. Baustein 9 folgt, sobald es Hardware gibt.

Die Fragen im Wortlaut:

1. **Hardware**: Gibt es Zugang zu 4 × T10 oder zu vier SM75-GPUs mit mindestens 16 GB? Ohne ihn endet Phase 4 mit „gebaut, nicht validiert“.
2. **Paritätsreferenz für DCP2**: (a) Sperre in der Paritätskopie umgehen (Vorschlag), (b) Referenz mit DFlash2 nach Phase 6, oder (c) DCP1 als experimentelle Zwischenreferenz.
3. **Simuliertes TP4 auf zwei GPUs**: ein Test-Kommunikator ohne NCCL mit zwei Rängen je GPU. Vorschlag: ja, und nur im Test-Build.
4. **FP8-Profile**: Ihre Parität hängt am FP8-Checkpoint. Laut dessen `config.json` sind allein die gerouteten Experten rund 32 GB in FP8, der Rest liegt in BF16. Der Download braucht eine Freigabe. Ohne ihn bleiben die FP8-Profile auf dem Stand von Baustein 11 (kernelweise, „nicht validiert“).
5. **Reihenfolge**: Vorschlag ist, Phase 4 nur bis Baustein 8 auf ki-rig zu bauen, dann Phase 5 (Scheduler und HTTP) zu beginnen und Baustein 9 nachzuziehen, sobald es Hardware gibt.
