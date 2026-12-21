# Befund Phase 4 – TP4 / DCP2

Rust-Port von vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
basierend auf Upstream-vLLM. Lizenz: Apache-2.0.

Stand: 2026-12-21. Phase 4 hat begonnen; Plan und Entscheidungen stehen in [PLAN-PHASE4.md](PLAN-PHASE4.md). Dieser Bericht hält zuerst die Inventur fest (Baustein 1) und wird je Baustein ergänzt.

Ohne vier GPUs ist hier nichts gemessen. Alles über die Referenz ist aus ihrem Code gelesen.

## 1. Inventur (Baustein 1)

### 1.1 Methode

- **Quellen der Referenz:**
  - die Python-Quellen von vLLM aus dem Image `vllm-2080ti:0.3.5-post8-vllm0.34.0` (`/usr/local/lib/python3.12/dist-packages/vllm`, 3 673 Dateien). Ausgepackt liegen sie auf ki-rig unter `~/rustport/ref-vllm/`, nicht im Repository;
  - `launcher.sh` und `tools/docker_runtime.sh` am Tag `v0.3.5-post8`. Der Arbeitsstand des Repositorys ist neuer; für Qwen4 mit TP4 sind die Regeln aber gleich.
  - Zeilenangaben beziehen sich auf diese Stände. Pfade ohne Präfix liegen unter `vllm/`.
- **Vorgehen:**
  - Zwei Hilfsagenten haben Kern und Modell gelesen.
  - Die tragenden Stellen habe ich selbst nachgelesen: Startregeln, DCP-Gruppen, Slot-Mapping, Custom-Allreduce, QSA-DCP-Pfad, `tune_sm75`, GQA-Grenzen und Indexer-Spezifikation.
  - Was nur erschlossen und nicht gelesen ist, steht als „erschlossen“ da.
- **Route:** die 4×T10-Profile von Qwen4-35B-A3B im Modus `safe` ohne Spec-Decode. So verlangt es A2 für die Paritätsreferenz, nach Entscheidung (a) mit umgangener Sperre in der Paritätskopie.

### 1.2 Startregeln: TP2-Paritätsroute gegen TP4/DCP2 in `safe`

| Einstellung | TP2-Route (Phasen 2 und 3) | TP4/DCP2 in `safe` | Quelle (Tag `v0.3.5-post8`) |
|---|---|---|---|
| `QWEN4_SM75_TUNING`, `--enable-hc-sp` | aus | aus. Beides gibt es nur im Modus `fast` | `launcher.sh:5309-5332` |
| `--no-enable-extensible-kv-cache` | gesetzt (Qwen4 mit TP2) | **nicht gesetzt.** Statischen KV gibt es bei DCP2 nur mit Tuning, also in `fast` (`is_qwen4_t10_dcp2_static_kv_profile`) | `launcher.sh:1487-1498, 5365-5369` |
| Erweiterbarer KV-Cache | aus | **an**: `_resolve_extensible_kv_cache` schaltet ihn ein, wenn nichts dagegen spricht | `config/vllm.py:3195-3299` |
| `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` | 32 (nur Qwen4 mit TP2 oder mit Tuning) | Standard **512** | `docker_runtime.sh:152-177`, `envs.py:1153` |
| `VLLM_SM75_QSA_INDEXER_CUBLAS`, `VLLM_SM75_QSA_ATTN_CUDA` | aus | aus. Gesetzt werden sie nur für FP8-Profile mit statischem KV, also in `fast` | `docker_runtime.sh:165-171` |
| `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC` | aus | aus. Standard 0; gesetzt wird es nur mit Tuning oder bei flash-next | `docker_runtime.sh:114-155`, `envs.py:2081` |
| `VLLM_KV_CACHE_LAYOUT` | `BLNHC` | `BLNHC` | `docker_runtime.sh:56-68` |
| `VLLM_SM75_PREFER_HUMMING` | 1 | 1 | `launcher.sh:5259-5266` |
| `--decode-context-parallel-size` | – | 2 | Profil |
| Chunks (`MAX_BATCHED_TOKENS`) | laut TP2-Profil | 4 096 | Profil |

**Korrektur des Plans:** Abschnitt 2.1 von PLAN-PHASE4 sagt, die DCP2-Profile liefen mit statischem KV. Das gilt nur im Modus `fast`. Die Paritätsreferenz in `safe` hat den erweiterbaren KV-Cache. Der ändert nach dem Code nur Speicherort und Blockzahl, nicht die Rechnung je Token (erschlossen, `v1/worker/extensible_kv_cache.py`). Die Blockzahl misst die Referenz nach dem Aufwärmen; der Port bekommt sie wie bisher übergeben.

### 1.3 Kern: Gruppen und Kollektive

- **DCP-Gruppen** (`distributed/parallel_state.py:2254-2273`, nachgelesen): Die Gruppen sind **{0, 1} und {2, 3}**. Die Ränge werden transponiert, in Paare umgeformt und sortiert; der DCP-Rang ist `tp_rank % 2`.
- **KV-Köpfe** (`model_executor/layers/linear.py:1114-1116, 1356`): Bei 2 KV-Köpfen und TP4 hält jeder Rang einen Kopf, mit `tp_rank // 2`. Die Ränge 0 und 1 halten Kopf 0, die Ränge 2 und 3 Kopf 1. Eine DCP-Gruppe ist also genau ein Replikat-Paar, und DCP teilt dessen Token, statt sie doppelt zu speichern.
- **GQA-Grenzen** (`config/model.py:1606-1634`, nachgelesen):
  - TP muss größer als die Zahl der KV-Köpfe sein;
  - DCP darf höchstens TP / KV-Köpfe betragen;
  - die Query-Köpfe je KV-Kopf (hier 8) müssen durch DCP teilbar sein.
- **DCP-Backend:** `ag_rs` (`config/parallel.py:686-699`, `config/vllm.py:1506`). Das zweite Backend `a2a` wählen nur andere Modelle.
- **Custom-Allreduce bei TP4** (`distributed/device_communicators/custom_all_reduce.py:254-274`, `platforms/cuda.py:858-879`, nachgelesen):
  - Sind es mehr als zwei GPUs und nicht alle paarweise über NVLink verbunden, schaltet die Referenz den Custom-AR ab.
  - Die T10 haben kein NVLink. **Alle TP-All-Reduces laufen dort über NCCL (pynccl).**
  - Symm-Mem und FlashInfer-AR sind auf SM 7.5 ebenfalls aus; PCIe-IPC ist nicht gesetzt (1.2).
  - Der Port bildet diese Regel schon ab (`vllm-sys/src/dist.rs`, `world_size > 2 && !fully_connected`).
- **Welcher Kommunikator** (`cuda_communicator.py:57-88`): Nur die Gruppe `tp` darf Custom-AR und ähnliche nutzen. Die DCP-Gruppe nutzt nur pynccl.
- **Formen der Kollektive** (`cuda_communicator.py:498-598`):
  - `all_gather(x, dim)`: pynccl über dim 0, danach `movedim` und `reshape`.
  - `reduce_scatter(x, dim)`: `movedim(0, dim)`, `contiguous`, pynccl SUM über dim 0, dann zurück.
- **Logits:** Das All-Gather über TP bleibt wie bei TP2 (`model_executor/layers/logits_processor.py:122-134`).

### 1.4 Kern: KV-Cache, Blocktabellen und Slot-Mapping mit DCP

Notation: B ist die Blockgröße je Rang in Token (`cache_config.block_size`), I die Verschränkung `cp_kv_cache_interleave_size`. Sie ist hier 1, der Standard (`config/parallel.py:461`).

- **Scheduler gegen Worker:**
  - Für DCP-geteilte Spezifikationen rechnen Scheduler und KV-Manager mit virtuellen Blöcken von B · 2 Token (`v1/core/single_type_kv_cache_manager.py:108-110`, `v1/core/kv_cache_utils.py:736-755`).
  - Seite, `spec.block_size` und Kernelblock im Worker bleiben B.
  - Die Breite der Blocktabelle ist `cdiv(max_len, 2B)` (`v1/kv_cache_interface.py:626-631`).
- **Was geteilt wird:**
  - Der Haupt-KV der QSA ist DCP-geteilt (`AttentionSpec.dcp_sharded=True`, `kv_cache_interface.py:565`).
  - Die GDN-Zustände sind auf beiden DCP-Rängen gleich (repliziert, `kv_cache_interface.py:1181-1191`).
  - Zum Indexer siehe 1.6.
- **Slot-Mapping** (`v1/worker/gpu/block_table.py:385-412`, nachgelesen). Der Triton-Kernel `_compute_slot_mappings_kernel` rechnet für eine Position p:
  - virtueller Block `p // 2B`, Versatz `o = p % 2B`;
  - lokal, wenn `(o // I) % 2 == dcp_rank`;
  - lokaler Versatz `(o // 2I) · I + o % I`, bei I = 1 also `o // 2`;
  - Slot `block_table[p // 2B] · B + lokaler Versatz`;
  - Token anderer Ränge bekommen −1 (PAD).

  Bei I = 1 schreibt Rang 0 die geraden, Rang 1 die ungeraden Positionen. Beide nutzen dieselbe Block-ID, jeder in seiner eigenen Seite. Für replizierte Gruppen gilt die globale Position.
- **`dcp_local_seq_lens`** (`v1/worker/gpu/cp_utils.py:8-63`): Der Triton-Kernel `_dcp_local_seq_lens_kernel` rechnet die lokale Länge, bei I = 1 also `ceil(L/2)` auf Rang 0 und `floor(L/2)` auf Rang 1. Sie geht in die Attention-Metadaten, aber kein Qwen4-Modul liest sie (erschlossen; die QSA lokalisiert ihre Indizes selbst, 1.5).
- **Blockzahl:** `num_blocks = verfügbar // Bytes je Block`, ohne DCP-Faktor (`v1/core/kv_cache_planning.py:797-798`). Je Anfrage braucht die Attention halb so viele Blöcke, Kapazität und Parallelität steigen.
- **Kompakter QSA-KV** (`VLLM_QWEN_AUDIT_COMPACT_KV`): ist aus. Mit dem erweiterbaren KV-Cache wäre er ohnehin unzulässig (`kv_cache_planning.py:1693-1730`).

### 1.5 Modell: QSA mit DCP2 in `safe` (nachgelesen: `models/qwen4_exp/nvidia/qsa.py:306-321, 426-519, 672-700`)

1. **Q, K, V und Gate:** wie bei TP2 mit `fused_qk_rmsnorm_rope_gate`. Je Rang sind es 4 Query-Köpfe zu 256 und 1 KV-Kopf.
2. **KV schreiben:** `reshape_and_cache_flash` (FP8) mit dem Slot-Mapping aus 1.4. Dass der Op Slots < 0 überspringt, ist erschlossen; der C++-Quelltext liegt nicht im Image.
3. **Auswahl:** Der Indexer füllt `topk_indices_buffer` mit globalen Token-Indizes der Anfrage und einer Zählspalte (1.6).
4. **`qsa_localize_dcp_indices`** (Triton `_qsa_localize_dcp_kernel`, `ops/qsa_dcp.py`):
   - behält die Indizes g dieses Rangs (`(g // I) % 2 == dcp_rank`);
   - schreibt `(g // 2I) · I + g % I`, nach vorn verdichtet, Rest −1;
   - setzt eine neue Zählspalte.
5. **Query über die DCP-Gruppe sammeln:** `all_gather(query, dim=1)`, also [T, 4, 256] → [T, 8, 256] fp16, in Rangfolge.
6. **Attention:** `qsa_sparse_paged_attention(..., return_lse=True)` auf der eigenen Hälfte der Token:
   - Kernel `_qsa_sparse_paged_gqa_splitk_kernel` mit `RETURN_LSE`, bei mehreren Splits dazu `_qsa_merge_splitk_kernel` ohne Gate;
   - Ausgang fp32 [T, 8, 256] ohne Gate, LSE zur Basis 2 [T, 8];
   - eine leere Hälfte gibt 0 und −∞.
7. **Zusammenführen:** `cp_lse_ag_out_rs` (`v1/attention/ops/dcp.py:471-500`):
   - LSE über DCP sammeln (dim 0);
   - Triton `CorrectAttnCPOutKernel` (`dcp.py:120-218`) skaliert in fp32 mit `2^(lse_lokal − lse_gesamt)`, in place;
   - Reduce-Scatter fp32 über DCP auf dim 1 gibt jedem Rang seine 4 Köpfe zurück.
   - Ohne `seq_lens` gibt es keine Maske für leere Hälften.
8. **Gate:** `output.copy_(merged * sigmoid(gate.float()))`, in fp32 gerechnet, einmal nach fp16 gewandelt. Danach `o_proj` mit All-Reduce über TP.

Alle Zweige mit `VLLM_QWEN4_SM75_TUNING` sind in `safe` aus. Dazu gehören die gruppierte Prefill-Attention (`qsa.py:435-485`) und der direkte DCP2-Merge über symmetrischen Speicher (`qsa.py:676-700`).

**Unterschied zu TP2 über die Formen hinaus** (laut Hilfsagent, `ops/qsa.py:252, 337`): Bei TP2 wendet der Attention-Kernel das Gate selbst an und rundet vorher auf fp16. Bei DCP2 wird in fp32 zusammengeführt und gegatet. TP4 ist gegen TP2 also auch numerisch nicht bitgleich. Das simulierte TP4 (Baustein 8) vergleicht deshalb mit Toleranz.

### 1.6 Modell: Indexer mit DCP2

- **Caches** (`common/qsa_indexer.py:850-890`, nachgelesen):
  - Der Rohschlüssel-Ring ist ein `CircularBufferSpec` ohne DCP-Teilung.
  - Der komprimierte Cache (`_QSACompressedKeySpec`) hat die Blockgröße **B · dcp_size** und `dcp_sharded = (dcp_size == 1)`, bei DCP2 also nicht geteilt. Jeder der vier Ränge speichert alle Zeilen, und eine Seite hält 2B/c Zeilen statt B/c (c = `compress_ratio`).
  - Das ändert die Konstanten `PAGE_SIZE` und `PAGE_TABLE_WIDTH` der Indexer- und Metadaten-Kernel, also neue Spezialisierungen.
- **Slots des Indexers:** Sein eigener `_build_qsa_metadata_kernel` rechnet sie aus globalen Positionen. Das DCP-Slot-Mapping des Runners nutzt er nicht.
- **Auswahl:** Jeder Rang rechnet sie selbst, mit denselben Kerneln wie bei TP2, `persistent_topk` eingeschlossen. In `safe` gibt es dafür keinen Broadcast und kein All-Gather.
- **Teilung der Prefill-Zeilen** (`ops/qsa_indexer.py:742-759`, nachgelesen):
  - `tune_sm75` hängt nicht an der Umgebungsvariablen, sondern an SM 7.5 mit fp16 und der Architektur `Qwen4MoeForConditionalGeneration` (`nvidia/qsa_indexer.py:120-124`). Es ist also auch in `safe` aktiv.
  - Ab 1 024 Zeilen (durch 64 teilbar) und `max_seq_len` ≥ 16 384 teilen sich die TP-Ränge die Zeilen, bei TP4 vierfach. Danach werden die Blockindizes über TP gesammelt.
  - Der Port hat diese Teilung für 2 und 4 Ränge schon (`vllm-model/src/qsa.rs`, `TUNE_SM75`).
- **Decode-Teilung über DCP** (`ops/qsa_indexer.py:620-641`): gibt es nur mit Decode-Länge 8, also mit Spec-Decode (Phase 6).

**Folge für die Parität:** Nach Phase 2 ist `persistent_topk` oberhalb des Budgets von 2 048 Token nicht deterministisch (BEFUND-PHASE2, Abschnitt 1). Mit DCP2 läuft die Auswahl auf beiden Rängen eines Paars unabhängig. Nichts im Code erzwingt, dass beide dieselben Blöcke wählen. Über 2 048 Token können die zwei Hälften einer Attention also verschiedene Auswahlen zusammenführen.
- Das ist Verhalten der Referenz; der Port übernimmt es und repariert nichts.
- Für den Wiedergabetest nach A6 heißt das: Das Tape muss die Auswahl **je Rang** aufzeichnen und einspielen, nicht je Paar.

### 1.7 Übrige Module bei TP4 (laut Hilfsagent, ohne DCP-Bezug)

| Modul | Je Rang bei TP4 | Kollektiv | Stelle |
|---|---|---|---|
| Token-Einbettung | Vokabular geteilt, [62 080, 2 048] | All-Reduce (TP) | `nvidia/model.py:593`, `vocab_parallel_embedding.py:563-567` |
| HC | repliziert, auf jedem Rang gerechnet | – | `nvidia/hyperconnection.py:103-138` |
| HC-Sequenzparallelität | aus (`--enable-hc-sp` fehlt) | – | `common/hyperconnection.py:41-46` |
| QSA-QKV mit Indexer-Projektion | Q+Gate 4 × (256 + 256), K 256, V 256, Indexer repliziert | – | `nvidia/qsa.py:77-127` |
| QSA `o_proj` | [2 048, 1 024] | All-Reduce (TP) | `nvidia/qsa.py:613-620` |
| GDN | 4 Key- und 8 Value-Köpfe, `in_proj_qkvz` [3 072, 2 048], Zustand [8, 128, 128], `out_proj` [2 048, 1 024]; kein DCP | All-Reduce (TP) | `model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` |
| Router, `shared_expert_gate` | repliziert | – | `model_executor/models/qwen3_next.py:202-214` |
| Geroutete Experten | alle 256 auf jedem Rang, I = 128 | ein All-Reduce zusammen mit dem Shared Expert | `qwen3_next.py:234-257`, `fused_moe/runner/moe_runner.py:504-525` |
| Shared Expert | I = 128, `reduce_results=False` | (s. o.) | `qwen3_next.py:166-186` |
| PLE und N-Gramm | repliziert; jeder Rang liest die Zeilen selbst von der Platte | – | `nvidia/ple_layer.py`, `nvidia/ngram_embedding.py:556-574` |
| LM-Head | Vokabular geteilt, [62 080, 2 048] | All-Gather (TP) | `logits_processor.py:122-134` |

### 1.8 Neue Kernel und Kollektive für TP4/DCP2 in `safe`

- **Triton:**
  - `_qsa_localize_dcp_kernel`;
  - `_qsa_sparse_paged_gqa_splitk_kernel` mit `RETURN_LSE`, `_qsa_merge_splitk_kernel` ohne Gate;
  - `CorrectAttnCPOutKernel.kernel`;
  - neue Spezialisierungen der Indexer- und Metadaten-Kernel für 2B/c Zeilen je Seite;
  - Humming-Kernel und Tabellen für die TP4-Formen (Baustein 7).
- **Im Runner der Referenz Triton, im Port auf dem Host** (wie in Phase 2): der DCP-Zweig von `_compute_slot_mappings_kernel`. `_dcp_local_seq_lens_kernel` braucht der Port nicht, solange kein Modul die Werte liest.
- **NCCL auf der DCP-Gruppe:**
  - All-Gather fp16 (Query, dim 1);
  - All-Gather fp32 (LSE, dim 0);
  - Reduce-Scatter fp32 (Ausgang, dim 1).
- **NCCL auf der TP-Gruppe:** alle All-Reduces und das All-Gather der Logits; dazu das All-Gather der Blockindizes bei geteiltem Indexer-Prefill.
- **Nicht nötig in `safe`:** Kurz-Prefill, WMMA, der direkte DCP-Merge, cuBLAS-Indexer, die CUDA-Attention der FP8-Profile und das Backend `a2a`.

### 1.9 Stand des Ports gegen diese Inventur

| Bereich | Stand | Baustein |
|---|---|---|
| Rangstart | `run_ranks(n)` startet n Prozesse, einen je Gerät. Zwei Ränge je GPU (simuliertes TP4) brauchen den Test-Kommunikator, da NCCL das ablehnt | 3, 8 |
| Gewichtsschnitte | über `tp.world` allgemein. KV-Replikation `tp.rank / (world / kv_heads)` wie `linear.py:1356` | 2 (prüfen) |
| Custom-AR-Regel für mehr als 2 GPUs | vorhanden | – |
| Untergruppen (DCP) | fehlen: `TpCommunicator` kennt nur die ganze TP-Gruppe | 3 |
| `all_gather` auf dim 1, `reduce_scatter` | fehlen | 3 |
| QSA mit DCP | fehlt. QSA verlangt heute genau einen KV-Kopf je Rang; das passt zu TP4 | 4 |
| Indexer | `tune_sm75`-Teilung für 2 und 4 Ränge vorhanden. Das Logits-Budget ist fest 32 MB (`qsa.rs`, `MAX_LOGITS_BYTES`); TP4 in `safe` braucht 512 MB. Der Kommentar dort („unset on the route“) stimmt nicht: 32 setzt `docker_runtime.sh` für TP2 | 5 |
| Slot-Mapping mit DCP, Blocktabelle mit 2B | fehlt | 6 |
| Humming-Tabellen TP4 | nur für die TP2-Formen; die FP8-Experten aus Baustein 11 in TP4-Form für 68 SMs | 7 |
| DCP im Code | keine Treffer | – |

### 1.10 Offene Fragen

1. **Blockgröße B und Gruppenaufteilung des hybriden KV:** B (QSA-Kernelblock `MultipleOf(16)`) und die Scheduler-Blockgröße (kleinstes gemeinsames Vielfaches über GDN, QSA und Indexer) ergeben sich zur Laufzeit. Baustein 6 rechnet sie mit dem Planer der Referenz auf der CPU nach, soweit das ohne GPU geht.
2. **Präfix-Caching** auf der TP4-Route: Es betrifft den Hash-Block und den GDN-Modus `align`. Das gehört zu Phase 5.
3. **VMM auf der T10:** ob der erweiterbare KV-Cache dort zur Laufzeit an bleibt (`v1/engine/core.py:308-313`). Das lässt sich nur auf der Hardware prüfen.
4. **NCCL-Algorithmus** für das fp16-All-Reduce über 4 PCIe-GPUs: Er bestimmt die Reduktionsreihenfolge und damit die Bits. Der Port ruft dieselbe NCCL-Version mit derselben Operation. Gleiche Wahl bei gleicher Topologie ist erschlossen und erst auf 4 × T10 prüfbar.
5. **`reshape_and_cache_flash` und Slot −1:** dass PAD-Slots übersprungen werden, ist erschlossen. Ein Golden-Test in Baustein 4 prüft es.
6. **Architektur des FP8-Checkpoints:** `tune_sm75` verlangt `Qwen4MoeForConditionalGeneration`. Der NVFP4- und der INT4-Checkpoint tragen genau diesen Eintrag in `architectures` (auf ki-rig gelesen). Für den FP8-Checkpoint ist er nicht geprüft.
