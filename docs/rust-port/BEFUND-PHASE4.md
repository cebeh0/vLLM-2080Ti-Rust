# Befund Phase 4 – TP4 / DCP2

Rust-Port von vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
basierend auf Upstream-vLLM. Lizenz: Apache-2.0.

Stand: 2026-12-21. **Phase 4 ist abgeschlossen** (§10), mit dem Status „gebaut, nicht validiert“. Die Bausteine 1 bis 8 und 10 sind erledigt; Baustein 9 wartet auf vier GPUs. Plan und Entscheidungen stehen in [PLAN-PHASE4.md](PLAN-PHASE4.md). Der Bericht hält zuerst die Inventur fest (Baustein 1). Baustein 2 (Lader TP4) steht in §2, Baustein 3 (Kollektive) in §3, Baustein 4 (QSA mit DCP2) in §4, Baustein 5 (Indexer mit DCP2) in §5, Baustein 6 (KV und Slot-Mapping mit DCP im Runner) in §6, Baustein 7 (Humming-Tabellen und Kernel für TP4) in §7, Baustein 8 (simuliertes TP4 auf ki-rig) in §8, Baustein 10 (Doku und Status je Profil) in §9.

Auf vier GPUs ist nichts gemessen. Die Inventur (§1) ist aus dem Code der Referenz gelesen. Die Bausteine 2 bis 8 vergleichen mit Golden-Läufen der Referenz auf ki-rig (2 × 2080 Ti).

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
| Rangstart | `run_ranks(n)` startet n Prozesse, einen je Gerät. Zwei Ränge je GPU (simuliertes TP4) brauchen den Test-Kommunikator, da NCCL das ablehnt. Der Kommunikator ist da (§3.3) und im Runner verdrahtet, nur mit Feature `sim-tp` (§8) | 3, 8 |
| Gewichtsschnitte | über `tp.world` allgemein. KV-Replikation `tp.rank / (world / kv_heads)` wie `linear.py:1356`. Für NVFP4 und INT4 in allen vier Rängen byteweise bestätigt (§2) | 2 |
| Custom-AR-Regel für mehr als 2 GPUs | vorhanden | – |
| Untergruppen (DCP) | vorhanden: `dcp_group_ranks`, `GroupCommunicator` (§3.1) | 3 |
| `all_gather` auf dim 1, `reduce_scatter` | vorhanden, bitgleich zur DCP-Gruppe der Referenz (§3.1) | 3 |
| QSA mit DCP | vorhanden: `forward_qsa_dcp` und `dcp.rs`, bitgleich zur Referenz auf synthetischen Daten (§4). `QsaLayer` leitet mit DCP dorthin (§6). Mit Modellgewichten im simulierten TP4 bitgleich zur simulierten Referenz, mit dem Kontext der Korrektur wie im Server (§8) | 4, 6, 8 |
| Indexer | vorhanden: komprimierter Cache mit 2B/c Zeilen je Block, Slots, Logits-Budget je TP-Größe (32 MB bei TP2, 512 MB bei TP4), Auswahl mit `tune_sm75`-Teilung für 2 und 4 Ränge; bitgleich zur Referenz bis auf die Gleichstände von `persistent_topk` (§5). Im Runner verdrahtet: komprimierte Seite und Slots mit DCP aus dem KV-Layout (§6), in Kernel-Seiten zu B/c Zeilen wie der Server (§8.2) | 5, 6, 8 |
| Slot-Mapping mit DCP, Blocktabelle mit 2B | vorhanden: KV-Layout, Blocktabelle und Slot-Mapping gleich dem Planer und dem Slot-Kernel der Referenz für TP4/DCP2 (§6). Die Blockzahl bleibt vorgegeben (statischer KV) | 6 |
| Humming-Tabellen TP4 | NVFP4-Experten in TP4-Form: Rezept, 25 Kernel und Tabellen aus einem Golden-Lauf, bitgleich zur Referenz (§7); FP8-Experten aus Phase 3, Baustein 11. Beide für 68 SMs (2080 Ti); die Tabellen der T10 folgen in Baustein 9 | 7, 9 |
| DCP im Code | Gruppen und Kollektive (§3), QSA-Attention (§4), Indexer (§5), KV-Layout, Slot-Mapping, DCP-Gruppe in Rang und Runner (§6) | 3–6 |

### 1.10 Offene Fragen

1. **Blockgröße B und Gruppenaufteilung des hybriden KV:** B (QSA-Kernelblock `MultipleOf(16)`) und die Scheduler-Blockgröße (kleinstes gemeinsames Vielfaches über GDN, QSA und Indexer) ergeben sich zur Laufzeit. ~~Baustein 6 rechnet sie mit dem Planer der Referenz auf der CPU nach~~ geklärt in §6: Der Planer der Referenz gibt für einen TP4/DCP2-Rang B = 1 088 und für die Hauptgruppe einen Scheduler-Block von 2 176 Token. Er lief auf einer GPU, weil er das Modell baut.
2. **Präfix-Caching** auf der TP4-Route: Es betrifft den Hash-Block und den GDN-Modus `align`. Das gehört zu Phase 5.
3. **VMM auf der T10:** ob der erweiterbare KV-Cache dort zur Laufzeit an bleibt (`v1/engine/core.py:308-313`). Das lässt sich nur auf der Hardware prüfen.
4. **NCCL-Algorithmus** für das fp16-All-Reduce über 4 PCIe-GPUs: Er bestimmt die Reduktionsreihenfolge und damit die Bits. Der Port ruft dieselbe NCCL-Version mit derselben Operation. Gleiche Wahl bei gleicher Topologie ist erschlossen und erst auf 4 × T10 prüfbar.
5. **`reshape_and_cache_flash` und Slot −1:** ~~erschlossen~~ geklärt in §4.3: Die Referenz überspringt Slot −1.
6. **Architektur des FP8-Checkpoints:** `tune_sm75` verlangt `Qwen4MoeForConditionalGeneration`. Der NVFP4- und der INT4-Checkpoint tragen genau diesen Eintrag in `architectures` (auf ki-rig gelesen). Für den FP8-Checkpoint ist er nicht geprüft.

## 2. Lader TP4 (Baustein 2)

### 2.1 Methode

- **Abweichung vom Plan:** Abschnitt 4 des Plans sieht die Lader der Referenz auf der CPU vor. Sie laufen hier auf einer GPU. Die Referenz packt die Humming-Gewichte nach dem Laden auf der GPU um (`process_weights_after_loading`). Mit GPU deckt der Golden diesen Schritt mit ab, wie das Manifest aus Phase 2.
- **Skript:** `rust/kernels-aot/golden/tp_weights.py` baut das Modell der Referenz in einem Prozess auf einer GPU so, wie Rang r einer Gruppe von 4 mit DCP 2 es täte. Es läuft im Image der Referenz, ohne Mitschnitt-Hooks, ein Container je Rang (`tp_weights.sh`).
- **Wie der Rang vorgetäuscht wird:**
  - Die Engine-Konfiguration ist die der Paritätsreferenz (die „non-default args“ des TP2-Mitschnitts), mit `tensor_parallel_size` 4 und `decode_context_parallel_size` 2.
  - torch.distributed läuft mit einem Prozess, die Gruppen mit je einem Rang (`initialize_model_parallel(1, 1)`). Für diesen Aufruf stehen TP und DCP der Konfiguration kurz auf 1, weil er daraus die Engram-Gruppe bemisst. Die Engram-TP-Gruppe ist danach die TP-Gruppe selbst.
  - Danach meldet die TP-Gruppe 4 Ränge mit Rang r, die DCP-Gruppe die Paare {0, 1} und {2, 3}.
  - Jedes Kollektiv beider Gruppen wirft eine Ausnahme. Keiner der Läufe hat eines gerufen.
  - Dann lädt der Lader des Workers (`get_model`): Modell bauen, Checkpoint laden, `process_weights_after_loading`.
- **Ausgabe:** das Manifest im Format des Mitschnitts (`_dump_model`): jeder Parameter und Puffer mit Form, Strides, dtype, Alias-Kennung und SHA-256 der Bytes. Es liegt auf ki-rig unter `~/rustport/golden/<lauf>/out/weights/rank<r>.jsonl`, nicht im Repository. `compare_manifests.py` vergleicht zwei Manifeste.
- **Routen:**
  - NVFP4: `modelopt_mixed`, `max_model_len` 1 048 576 wie das Profil `4xT10/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-1x1M-text-image`.
  - INT4: `compressed-tensors`, `max_model_len` 420 000 wie das 2×T10-Profil. **Für INT4 hat die Referenz kein 4×T10-Profil.** Der INT4-Golden prüft nur den Lader, in der Form der NVFP4-TP4-Profile (TP4, DCP2). Eine Route INT4 mit TP4 behauptet er nicht.

### 2.2 Prüfung der Methode an echten TP2-Läufen

Mit `--world 2 --dcp 1` muss die Methode genau das Manifest liefern, das die Referenz mit zwei Prozessen auf zwei GPUs geschrieben hat:

| Checkpoint | Echter Lauf | Ränge | Einträge je Rang | Unterschiede |
|---|---|---|---|---|
| NVFP4 | `p2-tape` | 0, 1 | 1 601 | 0 |
| INT4 W4A16 | `p3-tape-int4` | 0, 1 | 1 851 | 0 |

Verglichen sind alle Einträge, auch Vision-Tower und Puffer: Name, Art, Form, Strides, dtype, Alias-Kennung und SHA-256. Für TP4 ist die Übertragbarkeit erschlossen. Einen echten TP4-Lauf gibt es ohne vier GPUs nicht.

### 2.3 Goldens TP4/DCP2

| Lauf | Checkpoint | Einträge je Rang | auf allen Rängen gleich | auf allen verschieden | Spitze je Rang |
|---|---|---|---|---|---|
| `tp4-nvfp4` | NVFP4 | 1 601 | 914 | 687 | 6,6 GiB |
| `tp4-int4` | INT4 W4A16 | 1 851 | 924 | 927 | 5,8 GiB |

- Alle vier Ränge haben dieselben Namen.
- Kein Tensor ist nur paarweise gleich. K und V stecken in `qkv_proj`, dessen Q-Zeilen sich je Rang unterscheiden. Die KV-Replikation zeigt sich deshalb erst im Vergleich mit dem Port (§2.4).
- SHA-256 der Manifeste, zur Herkunft:

| Datei | SHA-256 |
|---|---|
| `tp4-nvfp4/out/weights/rank0.jsonl` | `020461e3fbfe48450f24d29acd073b668d24498adce616ad9b044094f1e0ea09` |
| `tp4-nvfp4/out/weights/rank1.jsonl` | `320eba8685e26231a3031a157bb73d81c35ab53b85183b8620ec565b9f7c43cd` |
| `tp4-nvfp4/out/weights/rank2.jsonl` | `e006bd7cddef56d26cde67be08fe1d3e86636656ce13434d28fc3057ed5d39fc` |
| `tp4-nvfp4/out/weights/rank3.jsonl` | `ef65e8721726e340edb5cac9b4d084f90e0cd274d2e1984c1fd4e490beb52f87` |
| `tp4-int4/out/weights/rank0.jsonl` | `1a0e98c58594c7245f12bb8795e12dfecf40bb10de1de2b34e2d383c994a9bac` |
| `tp4-int4/out/weights/rank1.jsonl` | `121e9ca8e14d38c4ee3208fb8cd213b0b48267089861fe90e8476c1d44abadca` |
| `tp4-int4/out/weights/rank2.jsonl` | `d175b2fee4a6ba7c20ed429938c54381c7da45c5f736e7d72f052829a9f640d4` |
| `tp4-int4/out/weights/rank3.jsonl` | `cd0d81641e5349f148e027cf0c12556af3e015607ac57ae7fd4922c9376b5ae2` |

### 2.4 Port gegen die Goldens

- **Tests:** `tp4_weights_match_reference` und `tp4_int4_weights_match_reference` in `rust/crates/vllm-model/tests/weights.rs`.
  - Rang r lädt auf GPU r % 2: erst die Ränge 0 und 1, dann 2 und 3.
  - Der Vergleich ist derselbe wie bei TP2. Nicht verglichen werden Aliase, `visual.*`, die stillgelegten Eingangsskalen der gerouteten Experten und die `weight_shape`-Puffer.
- **Ergebnis** (ki-rig, `--release`, ein Test nach dem anderen):

| Test | Ränge | Tensoren je Rang | Probleme |
|---|---|---|---|
| `tp4_weights_match_reference` (NVFP4) | 0–3 | 966 | 0 |
| `tp4_int4_weights_match_reference` (INT4) | 0–3 | 976 | 0 |
| `weights_match_reference` (NVFP4, TP2) | 0, 1 | 966 | 0 |
| `int4_weights_match_reference` (INT4, TP2) | 0, 1 | 976 | 0 |

- **Lader des Ports:** für NVFP4 und INT4 unverändert. Die Schnitte über `tp.world` und die KV-Replikation (`weights.rs:773-790`) stimmen für TP4 schon. Geändert sind nur der Test, die Hilfsfunktionen der Tests und das Einhängen der Golden-Läufe in `scripts/cargo-in-reference.sh` (`RUSTPORT_GOLDEN_DIR`).
- **FP8:** §2.5. Der Golden aus Phase 3 (Baustein 11) prüft die Experten nur in der Form eines TP4-Rangs, nicht den Schnitt aus den vollen Tensoren.

### 2.5 FP8-Experten auf synthetischen Gewichten

Ein FP8-Checkpoint fehlt (Entscheidung 4). Im FP8-Checkpoint tragen nur die gerouteten und die MTP-Experten FP8-Skalen. Die übrigen 1 356 Namen ohne Experten und MTP sind dieselben wie im NVFP4-Checkpoint, dessen Schnitte §2.4 prüft. dtypes und Formen dieser Tensoren stehen nicht im Index; gleiche Schnitte sind deshalb erschlossen. Offen war vor allem der Schnitt der FP8-Experten.

- **Golden:** `rust/kernels-aot/golden/fp8_slices.py` (über `run.sh`, GPU 0). Lauf `fp8-slices`:
  - Synthetischer Checkpoint mit den Namen und vollen Formen des FP8-Checkpoints: 4 Experten, H 2 048, I 512 (die Maße des Modells). Je Experte `gate_proj`, `up_proj`, `down_proj` als `float8_e4m3fn` mit `weight_scale_inv` in 128×128-Blöcken, erzeugt wie in Phase 3 (`synthetic_fp8`).
  - Je Rang von TP2 und TP4: TP-Gruppe vorgetäuscht wie in §2.1, `FusedMoEFactory` mit `Fp8Config` (Blöcke 128×128), dann `RoutedExperts.load_weights` mit den Checkpoint-Namen, wie `AutoWeightsLoader` es ruft. Alle 24 Tensoren (4 Experten × 6) werden je Rang geladen.
  - Festgehalten sind die vier Parameter nach dem Laden, vor `process_weights_after_loading`. Die Umwandlung danach prüft Phase 3.
  - Formen je Rang in TP4: `w13` [4, 256, 2 048], `w13_weight_scale_inv` [4, 2, 16], `w2` [4, 2 048, 128], `w2_weight_scale_inv` [4, 16, 1]. Jeder Rang hält damit genau einen Skalenblock der Zwischendimension.
- **Port:** Der Schnitt aus `load_fp8_experts` ist jetzt die öffentliche Funktion `fp8_expert_slices` (`vllm-model/src/weights.rs`), ohne Änderung des Verhaltens. Die Prüfung der Quantisierungskonfiguration bleibt in `load_fp8_experts` und läuft jetzt für alle Experten vor dem Lesen.
- **Test:** `fp8_expert_slices_match_the_reference_loader` in `rust/crates/vllm-model/tests/fp8_experts.rs`, ohne GPU-Rechnung: TP2 (2 Ränge) und TP4 (4 Ränge), je vier Parameter, **byteweise gleich**. Der Test aus Phase 3 im selben Binary bleibt grün, unverändert 8 von 13 Fällen bitgleich.
- **Nicht geprüft:** der Weg durch `ModelWeights::load` mit FP8. Dafür bräuchte es den Checkpoint. Die MTP-Experten (je Experte in FP8) gehören zu Phase 6.
- SHA-256 auf ki-rig unter `~/rustport/golden/fp8-slices/out`: `ckpt/model.safetensors` `e7a683e06f02d65ae0d570db7824237eae45686d544351a8ed1134f44d04e1c8`, `slices.safetensors` `f50ce8ef7ab5aae378d52d902fc18562d76356d8742a6cf6c980e725b7e7cb71`.

### 2.6 Ergebnis Baustein 2

- Die Schnitte des Ports für TP4 mit DCP 2 stimmen in allen vier Rängen byteweise mit den Ladern der Referenz überein:
  - NVFP4 und INT4 mit den echten Checkpoints;
  - FP8-Experten auf synthetischen Gewichten.
- Der Lader brauchte keine Änderung. Die KV-Replikation (`tp.rank / 2`) war schon richtig.
- Die Methode ist an zwei echten TP2-Läufen geprüft. Ein echter TP4-Lauf der Referenz bleibt bis zur Hardware aus (Entscheidung 1).

## 3. Kollektive (Baustein 3)

### 3.1 DCP-Gruppen und Kollektive über NCCL

- **Gruppen:** `dcp_group_ranks` (`vllm-sys/src/dist.rs`) bildet `parallel_state.py:2254-2273` nach.
  - Ohne DP, PP und PCP ändert die Transposition keine Reihenfolge. Die Gruppen sind deshalb aufeinanderfolgende Läufe von `dcp_size` Rängen.
  - TP4 mit DCP2 ergibt {0, 1} und {2, 3}, TP8 mit DCP2 vier Paare.
  - Ein Unit-Test prüft das. Aus einem Lauf der Referenz bestätigen lässt es sich erst mit vier GPUs.
- **Kommunikator:** `GroupCommunicator` ist `CudaCommunicator` einer Gruppe außer `tp`. Solche Gruppen bekommen in der Referenz nur PyNccl (`cuda_communicator.py:57-63, 106-111`).
  - `all_gather(x, dim)` geht denselben Weg wie bei TP (`cuda_communicator.py:498-535`). Der Code dafür ist jetzt für beide Kommunikatoren derselbe.
  - `reduce_scatter(x, dim)` folgt `cuda_communicator.py:563-598`: `movedim(0, dim).contiguous()`, dann `ncclReduceScatter` mit Summe, dann wieder `movedim(0, dim).contiguous()`. Die Referenz kehrt die Achsen mit demselben Aufruf zurück. Das ist nur für dim 0 und 1 die Umkehrung; der Port übernimmt es wörtlich.
  - `PyNccl::new_in` baut den Kommunikator einer Teilgruppe. Die ID erzeugt der erste Rang der Gruppe; sie geht über die ganze Welt, die Referenz sendet sie nur in der Gruppe. Das Ergebnis ist dasselbe.
  - Der Shim hat jetzt `ncclReduceScatter`.
- **Golden:** `vllm-sys/tests/golden/dcp_comm_reference.py`.
  - Die Referenz läuft mit TP2 und DCP2 auf zwei GPUs, also mit einer DCP-Gruppe {0, 1}.
  - Der Lauf bestätigt: Die Gruppe hat PyNccl und keinen Custom-AR.
  - 12 Fälle in den Formen des QSA-DCP-Pfads:
    - Query `[T, 4, 256]` fp16, All-Gather auf dim 1, T = 1, 37 und 4 096;
    - LSE `[T, 8]` fp32, All-Gather auf dim 0;
    - Ausgabe `[T, 8, 256]` fp32, Reduce-Scatter auf dim 1, T = 1, 37 und 4 096;
    - dazu fp16 auf dim 1, dim 0 und negative Achsen.
- **Test:** `vllm-sys/tests/dcp_comm.rs`. Vier Rangprozesse laufen auf zwei GPUs, Rang r auf GPU r % 2, sodass jedes DCP-Paar beide GPUs belegt. Jedes Paar bekommt die Eingaben der Referenz.
- **Ergebnis:** In allen 12 Fällen sind alle vier Ränge **bytegleich** zur Referenz, in Form, dtype und Bytes. Der TP2-Test `tp_comm` bleibt grün.
- **Grenze:** Bei zwei Rängen ist die Summe `a + b` von der Reihenfolge unabhängig. Der Reduce-Scatter der DCP-Paare ist deshalb auch gegen einen echten TP4-Lauf bitgleich zu erwarten. Geprüft ist das nicht.

### 3.2 Custom-Allreduce mit vier Rängen

- Der Plan nennt für Baustein 3 den Custom-Allreduce mit 4 Rängen (PCIe-P2P unter einem Switch).
- Nach der Inventur (§1.3) schaltet die Referenz ihn bei mehr als zwei GPUs ohne durchgehendes NVLink ab. Die T10 haben kein NVLink, also laufen alle TP4-All-Reduces über NCCL.
- Der Port hat dieselbe Regel (`CustomAllReduce::new`). Zu bauen gab es nichts.
- Der FlashInfer-PCIe-IPC-All-Reduce ist auf der Route in `safe` ebenfalls aus (§1.2).
- Auf ki-rig lässt sich das nicht prüfen. In Baustein 9 ist festzuhalten, welche Backends die Referenz auf 4 × T10 für die TP-Gruppe meldet.

### 3.3 Simulierter TP-Kommunikator (nur Tests)

- **Entscheidung 3:** zwei Ränge je GPU, ohne NCCL, nur im Test-Build.
- **Umsetzung:** Feature `sim-tp` von `vllm-sys`. Es ist standardmäßig aus, und keine Laufzeit-Crate schaltet es ein. `TpCommunicator::new_simulated` (`vllm-sys/src/sim_tp.rs`):
  - Jeder Rang kopiert seinen Tensor auf den Host. Die Ränge tauschen die Bytes über ihre `ProcessGroup`-Verbindungen, dann kopiert jeder Rang alle Teile auf sein Gerät.
  - All-Gather: Teile in Rangreihenfolge, danach derselbe Code wie auf dem NCCL-Weg (`reshape`, `movedim`).
  - All-Reduce: Summe in Rangreihenfolge mit `aten::add`.
- **Abweichung vom Plan:** Abschnitt 4.4 spricht von Gerätekopien. Host-Kopien halten das Werkzeug klein und brauchen keine Peer-Abbildungen zwischen Prozessen. Für den Smoke-Test von Baustein 8 zählt die Geschwindigkeit nicht.
- **Test** `vllm-sys/tests/sim_tp.rs` (mit `--features sim-tp`):
  - TP2 auf zwei GPUs gegen die TP-Gruppe der Referenz (`tp_comm_reference.py`): alle 15 Fälle **bitgleich**, auch die, die in der Referenz über den Custom-AR laufen. Bei zwei Rängen runden alle drei Wege die exakte Summe einmal.
  - TP4 mit zwei Rängen je GPU:
    - All-Reduce fp16 `[T, 2048]` für T = 1, 7 und 2 048 sowie fp32: genau die Summe in Rangreihenfolge, auf allen Rängen gleich;
    - All-Gather auf der letzten Achse exakt;
    - die DCP-Paare über NCCL laufen daneben.
- **Nachtrag Baustein 5:** Seit `vllm-model` das Feature für seine Tests einschaltet (§5.4), läuft `sim_tp` in der Workspace-Suite im Release-Profil mit. Dort scheiterte der fp32-Fall des TP4-Tests, im Debug-Profil bestand er. Die im Test neu berechneten Eingaben der anderen Ränge wichen im letzten Bit von den gesendeten ab; vermutlich hat der Compiler `sin` mit festen Argumenten vorab gefaltet. Der Test rechnet die Erwartung seitdem aus den ausgetauschten Bytes und besteht in beiden Profilen. Der Kommunikator selbst ist unverändert.
- **Grenze:** Mit vier Rängen summiert NCCL in anderer Reihenfolge. Der simulierte Lauf ist deshalb gegen einen echten TP4-Lauf nur mit Toleranz vergleichbar, wie Abschnitt 4.4 des Plans sagt.

### 3.4 Ergebnis Baustein 3

- Die DCP-Gruppen und ihre Kollektive sind gebaut und bitgleich zur DCP-Gruppe der Referenz.
- Der Custom-AR bleibt bei TP4 auf der T10 aus, wie in der Referenz.
- Der Test-Kommunikator für simuliertes TP4 ist da. Der Runner nutzt ihn ab Baustein 8.
- Offen bis zur Hardware (Baustein 9): DCP-Gruppen und Backends aus einem echten TP4-Lauf der Referenz.

## 4. QSA mit DCP2 im Modus `safe` (Baustein 4)

### 4.1 Port

- **`vllm-model/src/dcp.rs`:**
  - `localize_dcp_indices` (`_qsa_localize_dcp_kernel`);
  - `correct_attn_out` (`CorrectAttnCPOutKernel.kernel`);
  - `cp_lse_ag_out_rs`: LSE über DCP sammeln (dim 0), korrigieren, Reduce-Scatter auf dim 1.
- **`vllm-model/src/qsa.rs`:**
  - `forward_qsa_dcp` bildet den Zweig von `_forward_qsa_dcp` nach, den der Modus `safe` nimmt: Lokalisierung, `all_gather(query, dim=1)`, Attention mit LSE, Zusammenführen, dann `output.copy_(merged * sigmoid(gate.float()))`.
  - Die Attention ist jetzt eine freie Funktion wie `qsa_sparse_paged_attention`, mit zwei Ausgängen: gegatet (TP-Pfad, unverändert) und mit LSE (`RETURN_LSE`, fp32 ohne Gate, Merge ohne Gate).
  - Das FP8-KV-Schreiben ist als `reshape_and_cache_flash` herausgelöst.
- **Nicht nachgebildet**, weil im Modus `safe` aus:
  - die Zweige von `VLLM_QWEN4_SM75_TUNING`;
  - der direkte DCP2-Merge (`direct_sm75_dcp_workspace` ist in `safe` `None`);
  - die Maske leerer Hälften (die QSA übergibt keine `seq_lens`).
- **Noch nicht verdrahtet:** `QsaLayer::forward` ruft weiter die TP-Attention. Den DCP-Zweig schaltet Baustein 6 frei, zusammen mit Slot-Mapping und Blocktabelle des Rangs (erledigt, §6).

### 4.2 Golden-Lauf

- **Skript:** `kernels-aot/golden/qsa_dcp.py`, gestartet mit `golden/run.sh` (jetzt auch auf zwei GPUs, `RUSTPORT_GOLDEN_GPUS=0,1`).
  - Zwei Prozesse initialisieren TP2/DCP2 wie in §3.1, also eine echte DCP-Gruppe {0, 1} über NCCL.
  - Jeder ruft das echte `Qwen4ExpQSAImpl.do_kv_cache_update` und `_forward_qsa_dcp` auf, mit einem eigenen Impl je Fall (eigener `CPTritonContext`, wie je Schicht).
  - Hüllen um `qsa_localize_dcp_indices`, `qsa_sparse_paged_attention`, `correct_attn_out` und `cp_lse_ag_out_rs` halten die Zwischenstände fest.
- **Daten:** synthetisch in den Formen eines TP4-Rangs:
  - 4 Query-Köpfe zu 256 je Rang, 1 KV-Kopf, FP8-KV mit Host-Skalen k 0,0731 und v 0,0457 (fp32);
  - Auswahlbreite 2 051 (`indexer_budget` 2 048 + 3);
  - Seitengröße B = 1 088. Das ist `_align_hybrid_block_size` mit dem GDN-Zustand eines TP4-Rangs, nachgerechnet mit der Formel des Ports (`kv_cache.rs`): 64 · cdiv(536 576, 64 · 512). Gegen den Planer der Referenz prüft das erst Baustein 6 (bestätigt, §6).
  - Das Slot-Mapping folgt §1.4: Rang r behält die Positionen p mit p mod 2 = r, bei `block_table[p // 2B] · B + (p mod 2B) // 2`. Alle anderen bekommen −1.
- **Fälle:**

| Fall | Anfragen (berechnet + neu) | Konfiguration | Splits |
|---|---|---|---|
| `decode_t1` | 4 999 + 1 | Decode | 64 |
| `decode_batch` | 699 + 1, 2 999 + 1, 0 + 1, 3 999 + 1 (nur gerade Positionen gewählt) | Decode | 64 |
| `prefill_t37` | 100 + 20, 0 + 17 | Prefill | 8 |
| `prefill_t2100` | 0 + 2 100 | Prefill, mehr als 2 048 Programme | 1 |

  Rang 1 hat leere Hälften: 16 LSE-Einträge −∞ in `decode_batch`, je 8 in den Prefill-Fällen.
- **Triton:** `golden/triton.sh` baut die 12 erfassten Varianten. Alle 12 sind **bytegleich** zu den Cubins der Referenz:
  - `_qsa_localize_dcp_kernel`: 2, für RANK 0 und 1;
  - `_qsa_sparse_paged_gqa_splitk_kernel` mit `RETURN_LSE`: 4, nach Splits und Breite der Blocktabelle;
  - `_qsa_merge_splitk_kernel` ohne Gate: 2, für 64 und 8 Splits;
  - `CorrectAttnCPOutKernel.kernel`: 4, nach `lse_idx` und danach, ob der Rang-Stride der LSE durch 16 teilbar ist.
  - Die Liste liegt in `kernels-aot/golden/qsa-dcp/triton/specs.jsonl`. Ihr Status ist „aus Testgerüst, nicht validiert“ (Plan 4.2).

### 4.3 Ergebnis

- **Test** `vllm-model/tests/qsa_dcp.rs`: vier Rangprozesse auf zwei GPUs, Rang r auf GPU r mod 2. Beide DCP-Paare {0, 1} und {2, 3} bekommen die Eingaben des Golden-Paars.
- In allen 4 Fällen sind alle 4 Ränge **bitgleich** zur Referenz, in allen Stufen:
  - KV-Seiten nach dem Schreiben;
  - lokale Indizes;
  - Attention-Ausgang fp32 und LSE;
  - gesammelte LSE;
  - korrigierter Ausgang und LSE;
  - Ausgang nach dem Reduce-Scatter;
  - gegateter fp16-Ausgang.
- Die ganze Workspace-Suite bleibt grün: 141 Tests, darunter die Modelltests des TP2-Pfads, der die umgebaute Attention nutzt.
- **Slot −1 (offene Frage 5):** In den Seiten der Referenz ist jede Zeile, die kein Slot des Rangs nennt, null. Die Zahl der beschriebenen Zeilen ist gleich der Zahl der gültigen Slots. `reshape_and_cache_flash` überspringt −1 also.
- **`CPTritonContext`:** Die Referenz führt `CorrectAttnCPOutKernel` je Schicht mit der Variante des ersten Aufrufs aus, der Port wählte je Aufruf.
  - Der Golden-Lauf hat `decode_t1` mit dem Kontext von `prefill_t2100` wiederholt, dessen LSE-Stride durch 16 teilbar war. Das Ergebnis war auf beiden Rängen bitgleich zum frischen Kontext.
  - Der Test prüft diesen Befund mit.
  - *Nachtrag (Baustein 8):* Der Port hält den Kontext seither wie die Referenz, und der Test spielt die Wiederholung nach (§8.2).
- **Grenzen:**
  - Synthetische Daten, keine Modellgewichte und kein Lauf von TP4 der Referenz.
  - Die DCP-Gruppe der Referenz hat zwei Ränge, wie jedes Paar bei TP4/DCP2. Dass ein echter TP4-Lauf dieselben Gruppen bildet, ist erschlossen (§3.1).
  - B, die Breite der Blocktabelle und die Spezialisierungen der echten Route kommen erst mit Baustein 6 und 9.

## 5. Indexer mit DCP2 im Modus `safe` (Baustein 5)

### 5.1 Was DCP am Indexer ändert

Nachgelesen in `common/qsa_indexer.py` und `nvidia/ops/qsa_indexer.py`; die Spec-Werte hat der Golden-Lauf (§5.3) gemessen.

- **Komprimierter Cache:** `QSACompressedKeyCache.get_kv_cache_spec` gibt die Blockgröße B · dcp_size und `dcp_sharded` nur ohne DCP. Ein Block hält also die komprimierten Schlüssel aller 2B Token, die er überspannt, auf jedem Rang.

| DCP | Blockgröße der Spec | `dcp_sharded` | Zeilen je Block (`num_states`) | Bytes je Seite |
|---|---|---|---|---|
| 1 | 1 088 | ja | 272 | 69 632 |
| 2 | 2 176 | nein | 544 | 139 264 |

- **Slots:** `QSAIndexerMetadataBuilder` gibt `num_states` als `storage_block_size` an `_build_qsa_metadata_kernel`. Ein Token, der eine Gruppe schließt, schreibt nach `block_table[g // S] · S + g mod S` mit g = p // c und S = 544; Block 0 und Spalten hinter der Tabelle ergeben −1.
- **Raw-Key-Ring:** `CircularBufferSpec` ohne DCP-Teilung, unverändert.
- **Auswahl:** dieselben Kernel wie bei TP2, mit neuen Spezialisierungen für die Seitengröße. Jeder Rang wählt selbst. Die Teilung der Decode-Zeilen über das DCP-Paar gibt es nur mit Decode-Länge 8 (Phase 6).
- **Logits-Budget:** `docker_runtime.sh` setzt `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=32` nur für `qwen4_moe` mit TP2, mit `QWEN4_SM75_TUNING` (Modus `fast`) und für die Flash-Next-Routen. TP4 in `safe` rechnet also mit dem Standard 512 MB aus `envs.py`.
- **Erschlossen, in §6 bestätigt:** Der komprimierte Cache teilt sich mit DCP die Blocktabelle der Haupt-KV-Gruppe. Beide überspannen 2B Token je Block, und `is_uniform_type` erlaubt gemischte Teilung für Full-Attention-Specs mit eigenem Slot-Mapping. Baustein 6 prüft das gegen den Planer der Referenz.

### 5.2 Port

- **`vllm-model/src/qsa.rs`:**
  - `QsaCacheLayout::dcp_size` und `QsaDims::compressed_rows(block_size, dcp_size)` geben die Zeilen je Block; `QsaCache` sieht den komprimierten Cache mit dieser Seitengröße.
  - `compressed_slot` rechnet die Regel des Metadaten-Kernels auf dem Host, wie bisher in `QsaMetadata`.
  - `sparse_indexer_max_logits_bytes` gibt das Budget je TP-Größe; `QsaDims::max_logits_bytes` ersetzt die feste Konstante von 32 MB.
  - Die Auswahl ist in freie Funktionen nach den Funktionen der Referenz zerlegt: `decode_logits`, `select_paged_decode`, `prefill_logits`, `prefill_shard`, `select_paged_prefill`, `expand_block_indices`; `store_rows` ist öffentlich. `QsaLayer` ruft sie mit denselben Argumenten wie vorher auf.
  - `QsaMetadata::new` lehnt `dcp_size` ≠ 1 mit einem Fehler ab: Das Slot-Mapping der Haupt-KV mit DCP kommt mit Baustein 6.
- **`vllm-runner/src/kv_cache.rs`:** rechnet die Seite des komprimierten Caches über `compressed_rows`, mit `DCP_SIZE = 1` bis Baustein 6.

### 5.3 Golden-Lauf

- **Skript:** `kernels-aot/golden/qsa_indexer_dcp.py`, gestartet mit `golden/run.sh` auf GPU 0.
  - Es baut die Spec über das echte `QSACompressedKeyCache` mit DCP 1 und 2 und ruft danach die Funktionen der Referenz: `build_qsa_metadata_triton` mit `storage_block_size` = `num_states`, `qsa_store_cache_rows`, `qsa_select_paged_decode` bzw. `qsa_select_paged_prefill` mit `tune_sm75` und `expand_qsa_block_indices`.
  - Eine Hülle um `_topk` hält Scores und Auswahl jedes Aufrufs fest.
  - Die Auswahl läuft zweimal. Das Manifest hält fest, ob die Referenz dieselben Blöcke wählt, als Menge und in der Reihenfolge.
- **Daten:** synthetisch in den Formen eines TP4-Rangs: Indexer 4 × 128, Budget 2 048, Kompression 4, also 512 Blöcke; B = 1 088 wie in §4.2.
- **Fälle:**

| Fall | Anfragen (berechnet + neu) | Zeilen | Referenz zweimal: gleiche Reihenfolge / gleiche Mengen |
|---|---|---|---|
| `decode_batch` | 4 999 + 1, 699 + 1, 0 + 1, 2 175 + 1, 8 703 + 1 | 5 | nein / ja |
| `prefill_short` | 100 + 20, 0 + 17 | 37 | ja / ja |
| `prefill_over_budget` | 2 100 + 300 | 300 | nein / **nein** |
| `prefill_long` | 15 360 + 1 024 | 1 024 | nein / ja |

  `decode_batch` deckt Blockgrenzen ab (Positionen 2 175 und 8 703 schließen die letzte Gruppe eines Blocks). `prefill_long` ist der Fall, den TP4 auf seine Ränge teilt (mindestens 1 024 Zeilen, Kontext ab 16 384). Die Referenz rechnet ihn mit einer TP-Gruppe aus einem Rang, also alle Zeilen; das ist, was die vier Ränge zusammen ergeben müssen.
- **Triton:** `golden/triton.sh` baut 9 Varianten, alle 9 **bytegleich** zur Referenz:
  - `_store_qsa_rows_kernel` 2, `_qsa_mqa_paged_uniform_kernel` 1, `_qsa_mqa_paged_prefill_kernel` 1, `_expand_qsa_indices_kernel` 1;
  - `_build_qsa_metadata_kernel` 4; der Port rechnet die Metadaten auf dem Host und lädt sie nicht.
  - Die Liste liegt in `kernels-aot/golden/qsa-indexer-dcp/triton/specs.jsonl`, Status „aus Testgerüst, nicht validiert“.

### 5.4 Ergebnis

- **Test** `vllm-model/tests/qsa_indexer_dcp.rs`: vier Rangprozesse auf zwei GPUs mit dem simulierten TP4-Kommunikator (§3.3), `QsaDims` aus der Konfiguration des Checkpoints für TP4. `vllm-model` schaltet dafür das Feature `sim-tp` nur als Dev-Abhängigkeit ein; Laufzeit-Builds bleiben ohne.
- **Bitgleich auf allen vier Rängen:**
  - Zeilen und Seitenbytes des komprimierten Caches mit DCP 1 und 2 gegen die Spec der Referenz;
  - die komprimierten Slots aller Fälle;
  - die Seiten nach dem Speichern der Schlüssel;
  - die Decode-Scores ganz, die Prefill-Scores in den sichtbaren Spalten (siehe unten);
  - die Prefill-Scores des TP4-Anteils jedes Rangs (`prefill_long`, je 256 Zeilen);
  - die Expansion der Blöcke der Referenz zu Token-Indizes.
- **Befund Scores:** `_qsa_mqa_paged_prefill_kernel` schreibt nur die Spalten unterhalb der sichtbaren Blöcke, in einen Arbeitsbereich, der nie gelöscht wird (`new_empty`). Dahinter steht, was vorher im Speicher lag, in der Referenz wie im Port. `persistent_topk` liest nur die sichtbaren Spalten.
- **Auswahl:** In jeder Zeile ist die Auswahl des Ports wie die der Referenz ein gültiges Top-512 derselben Scores: keine gewählte Spalte schlechter als eine ausgelassene.
  - Andere Blöcke als die Referenz wählt der Port nur in `prefill_over_budget`: 39 bis 46 von 300 Zeilen je Rang. In diesem Fall haben 79 Zeilen einen Gleichstand an der Schwelle (Scores exakt 0, aus der Summe der ReLU über die Köpfe). Die Referenz wählt dort beim zweiten Lauf selbst andere Mengen.
  - In den anderen Fällen sind die Mengen gleich; die Reihenfolge wechselt wie in der Referenz.
  - Bei gleichen Blöcken sind auch die Token-Indizes gleich; die Zählspalte ist in allen Zeilen gleich.
  - Die TP4-Teilung (4 × 256 Zeilen, danach All-Gather über den simulierten Kommunikator) ergibt dieselbe Auswahl wie die ungeteilte Referenz.
- **Folge für §1.6:** Der Lauf zeigt den Mechanismus, den die Inventur erschlossen hat. Dieselbe Auswahl auf denselben Eingaben ergibt bei Gleichständen verschiedene Mengen. Die zwei Ränge eines DCP-Paars können also für dieselbe Zeile verschiedene Blöcke wählen. Gemessen an einem echten DCP-Paar ist das nicht.
- **Grenzen:**
  - synthetische Daten, keine Modellgewichte;
  - B = 1 088 und die gemeinsame Blocktabelle sind erschlossen (Baustein 6; bestätigt in §6);
  - das Budget von 32 MB im Modus `fast` bei TP4 kommt mit den Modi (Phase 6);
  - der Indexer läuft im Port noch nicht im DCP-Pfad des Modells; das Slot-Mapping der Haupt-KV mit DCP fehlt noch (Baustein 6; beides in §6 nachgezogen, mit Modellgewichten erst in Baustein 8).
  - *Nachtrag (Baustein 8):* Der Server adressiert den komprimierten Cache in Kernel-Seiten zu 272 Zeilen, nicht zu 544, mit einer Tabelle von 244 Spalten (§8.2). Die Goldens hier prüfen die Kernel mit der Seitengröße der Spec; sie bleiben als Kerneltests gültig.

## 6. KV und Slot-Mapping mit DCP im Runner (Baustein 6)

### 6.1 Was der Planer der Referenz tut

Die Wege sind in §1.4 beschrieben; hier nur, was der Golden-Lauf ausführt.

- **Worker:** Nach dem Laden ruft er `update_block_size_for_backend`. `_align_hybrid_block_size` (`platforms/interface.py:950-1060`) richtet B an der Seite eines GDN-Zustands aus. Ein DCP-Faktor geht dort nicht ein, nur die KV-Köpfe und der GDN-Zustand je Rang. Danach sammelt `get_kv_cache_spec` (`v1/worker/gpu/attn_utils.py:140`) die Specs der Schichten.
- **Engine-Kern** (`v1/engine/core.py:273-362`): `resolve_kv_cache_layout`, `get_global_kv_cache_groups` und `get_kv_cache_configs`.
  - `is_uniform_type` lässt in einer Gruppe Specs mit und ohne DCP-Teilung zu, wenn alle Full-Attention-Specs sind und jede geteilt ist oder ein eigenes Slot-Mapping hat. Der komprimierte Cache (`block_size` 2B, ungeteilt, eigenes Slot-Mapping) passt damit zur Haupt-KV (B, geteilt).
  - `adjust_dcp_kv_cache_interleave_size` wirkt nur mit KV-Transfer. Die Verschränkung bleibt 1.
- **Worker nach dem Plan:** Breite der Blocktabelle `get_block_table_width(max_num_blocks_per_req, B)`, mit `max_num_blocks_per_req = cdiv(max_len, 2B)` und der Ausrichtung `128 / ggT(128, B)`. Das Slot-Mapping rechnet `BlockTables.compute_slot_mappings` mit `_compute_slot_mappings_kernel`.

### 6.2 Golden-Lauf

- **Skript:** `kernels-aot/golden/kv_dcp.py`, gestartet mit `kv_dcp.sh` auf GPU 0, ein Container je Rang.
  - Es baut das Modell der Referenz wie `tp_weights.py` (§2.1) als Rang r einer Gruppe, mit gefälschten TP- und DCP-Gruppen. Die Gewichte sind `load_format="dummy"`, denn die Specs hängen nicht von ihnen ab.
  - Danach ruft es die Funktionen aus §6.1 in der Reihenfolge von Worker und Engine-Kern, mit `VLLM_KV_CACHE_LAYOUT=BLNHC` wie die Route.
  - Für die Slots baut es die echten `BlockTables` je DCP-Rang des Paars und ruft `compute_slot_mappings` für sieben Schritte einer Anfrage.
- **Läufe:** Route fp8-KV mit `max_model_len` 1 048 576, verfügbarer Speicher 8 131 300 160 B (ein Nennwert, keine Messung).
  - TP2 ohne DCP, Rang 0: die Methodenprobe; der Plan muss dem des TP2-Bandlaufs gleichen.
  - TP4 mit DCP2, Ränge 0 und 3: je ein Rang jedes DCP-Paars, mit den Slots beider Ränge des Paars.
- **Schritte (berechnet + neu):** 0 + 300, 2 100 + 200, 2 175 + 1, 2 176 + 1, 4 351 + 1, 4 352 + 1, 6 000 + 1 000. Sie decken die Grenzen der 2B-Blöcke bei TP4 ab. Die Anfrage hält die Blöcke 7, 3, 12, 5 der Hauptgruppe.
- **Ergebnis der Referenz:**

| | TP2, DCP 1 | TP4, DCP 2 |
|---|---|---|
| B vor / nach der Ausrichtung | 64 / 2 112 | 64 / 1 088 |
| gepolsterte GDN-Seite (Bytes) | 1 081 344 | 557 056 |
| Gruppen | 3 × GDN, PLE, Ring, Haupt | gleich |
| Hauptgruppe | 10 × Haupt-KV und 10 × komprimierte Schlüssel | gleich |
| Hauptgruppe geteilt / eigenes Slot-Mapping | ja / ja | ja / ja |
| Scheduler-Block der Hauptgruppe (Token) | 2 112 | 2 176 |
| Blöcke der Hauptgruppe für 1 M Token | 497 | 482 |
| Breite der Blocktabelle | 498 | 482 |
| komprimierte Schlüssel je Schicht und Block (Bytes) | 135 168 | 139 264 |
| Seite aller Gruppen in einem Block (Bytes) | 12 165 120 | 6 963 200 |
| Blockzahl beim Nennwert | 668 | 1 167 |

  - Die TP2-Spalte gleicht dem Bandlauf, auch die 668 Blöcke der Route.
  - Die Ränge 0 und 3 geben denselben Plan, bis auf den DCP-Rang.
  - Die 1 167 Blöcke bei TP4 folgen aus dem Nennwert. Die echte Zahl hängt vom freien Speicher der T10 ab (Baustein 9).
- **Prüfsummen (SHA-256):**

| Datei | SHA-256 |
|---|---|
| `kv-dcp/out/w2d1r0/plan.json` | `0b2fc4317b14d6e22543bf48445661d4c7b44bd53ec807b9739d9b4846989f86` |
| `kv-dcp/out/w4d2r0/plan.json` | `d9d505e8edb5573a6ca3ec8b1bc8af8ab635cd8d24ce1670a9420470b46c3fc9` |
| `kv-dcp/out/w4d2r3/plan.json` | `7aeafb2c2dd39b32ae33c0536382935483c22159c80b42781b14995bf32ddf46` |

### 6.3 Port

- **`vllm-runner/src/kv_cache.rs`:**
  - `KvLayout::new(config, tp, dcp_size, max_model_len, kv_dtype)` mit den Prüfungen der Referenz: TP durch DCP teilbar; für GQA TP über der Zahl der KV-Köpfe, DCP höchstens TP / KV-Köpfe, Query-Köpfe je KV-Kopf durch DCP teilbar; NVFP4-KV nur mit DCP 1.
  - Neue Felder `dcp_size` und `dcp_rank` (`tp_rank % dcp_size`).
  - `group_kind(g)`: Die Hauptgruppe wächst in Blöcken von B · DCP Token, wie der Scheduler sie vergibt. `blocks_per_request` und der Block-Pool rechnen damit.
  - Breite der Blocktabelle `cdiv(max_len, B · DCP)`, ausgerichtet mit B.
  - Seite der komprimierten Schlüssel über `compressed_rows(B, DCP)`.
  - Der kompakte Plan lehnt DCP ab; ihn nutzt nur die NVFP4-KV-Route.
  - `qsa_dims` und `qsa_layout` liegen jetzt am Layout, damit Tests ohne GPU sie lesen.
- **`vllm-model/src/qsa.rs`:**
  - `main_slot` rechnet den DCP-Zweig von `_compute_slot_mappings_kernel` auf dem Host. Ohne DCP ergibt er die bisherige Regel.
  - `QsaCacheLayout::dcp_rank`; die Prüfungen von `Qwen4ExpQSAImpl` (fp8-KV mit DCP, B durch die Verschränkung teilbar).
  - `QsaMetadata::new` nimmt DCP an und hält Größe und Rang, mit Zugriffen für Tests.
  - `QsaLayer::forward` bekommt die DCP-Gruppe. Sagen die Metadaten DCP > 1, ruft es nach dem Nullen der Ausgabe `forward_qsa_dcp`, wie `Qwen4ExpQSAImpl.forward`. Passen Gruppe und Metadaten nicht zusammen, gibt es einen Fehler.
- **`vllm-model/src/dcp.rs`:** `CP_KV_CACHE_INTERLEAVE_SIZE = 1`, der Standard. Weder der Launcher noch `docker_runtime.sh` setzen ihn.
- **`decoder.rs`, `model.rs`:** `MixerStep::Qsa` und `ModelStep` tragen die DCP-Gruppe.
- **`vllm-runner`:**
  - `Route::dcp_size`, für die drei bisherigen Routen 1. Die TP4-Route kommt mit Baustein 8.
  - `RankSetup::with_runner` baut die DCP-Gruppe nach der TP-Gruppe, wie `initialize_model_parallel`. Eine Gruppe aus einem Rang bekommt keinen Kommunikator.
  - `Runner::new` prüft, dass DCP-Gruppe und KV-Layout zusammenpassen, und gibt die Gruppe an jeden Schritt.

### 6.4 Ergebnis

- **Test** `vllm-runner/tests/kv_dcp.rs`, ohne GPU, auf ki-rig grün:
  - `layout_matches_the_reference_planner`: B, DCP-Rang, GDN-Seite, Rolle und Seite jeder Gruppe, Blöcke je Anfrage, Scheduler-Block, Breite der Blocktabelle, Seite des Pools und die Blockzahl beim Nennwert. Dazu Gruppe und Versatz jeder der 61 Caches (30 GDN, 1 PLE, je 10 Ring, komprimiert und Haupt-KV). Alles gleich für TP2 und beide TP4-Ränge.
  - `slot_mappings_match_the_reference_kernel`: alle 35 Slot-Mappings (7 bei TP2, je 14 für die zwei TP4-Läufe) gleich dem Kernel der Referenz. Dazu die Blocktabelle des Rangs.
  - `dcp_is_refused_where_the_reference_refuses_it`: die Ablehnungen aus §6.3.
- **Bestätigt:** B = 1 088 (§4.2) und die gemeinsame Blocktabelle der komprimierten Schlüssel (§5.1).
- **Grenzen:**
  - Statischer KV: Der Port bekommt die Blockzahl vorgegeben. Wie die Referenz sie aus dem freien Speicher misst, bildet er nicht nach. Für TP4 fehlt der Messwert (Baustein 9).
  - Die Abschnitte von `KVBlockZeroer` mit DCP sind nicht gegen die Referenz geprüft. Der Golden-Lauf erfasst sie nicht. Bei TP2 prüft sie weiter der Bandlauf.
  - Der DCP-Pfad von `QsaLayer` und der Runner mit DCP-Gruppe laufen noch nicht mit Modellgewichten. Das tut das simulierte TP4 in Baustein 8.
  - Die Verschränkung ist fest 1, wie in der Referenz ohne KV-Transfer.

## 7. Humming-Tabellen und Kernel für TP4 (Baustein 7)

### 7.1 Wie die Referenz die Tabellen baut

- `HummingExpertsBase.init_humming_moe` ruft beim Anlegen der Experten für w13 und w2 `humming.tune.get_heuristics_config` auf (`model_executor/layers/fused_moe/experts/fused_humming_moe.py:159-200`). Das Ergebnis sind Zeilen `(lo, hi, config)` über `valid_shape_m`. Wendet w2 die Router-Gewichte an, schaltet die Referenz Stream-K in allen Zeilen ab.
- Der Tuner liest die Geräteeigenschaften der GPU, auf der er läuft: SM-Zahl (`humming/tune/base.py:148, 503`) und für process_input SM-Zahl und L2-Größe (`tune/process_input.py:200-332`). Tabellen für ein anderes Gerät lassen sich auf ki-rig daher nicht herstellen.
- **Korrektur zum Plan:** PLAN-PHASE4 nannte für die T10 40 SMs, der FP8-Rezept-README aus Phase 3 ebenso. Belegt war das nicht. Öffentliche Datenblätter widersprechen sich: TechPowerUp führt die Tesla T10 16 GB mit 3 072 Shadern, HMC-tech mit 48 SMs, fpsbench mit 3 584 Shadern (56 SMs), sysrqmts die GRID RTX T10-16 mit 4 608 Shadern (72 SMs). Beide Stellen sind berichtigt. Die SM-Zahl liest Baustein 9 auf der Hardware ab.
- Dichte fp16-Schichten (Attention-, GDN- und Shared-Expert-Projektionen) laufen in der Referenz über `F.linear`, also cuBLAS. Der Port ruft dieselbe Operation derselben libtorch. Humming-Tabellen gibt es dafür nicht. Dichte Humming-Tabellen hat nur die INT4-Route, und für sie gibt es kein 4 × T10-Profil.

### 7.2 Golden-Lauf

- **Skript** `kernels-aot/golden/nvfp4_moe.py`:
  - baut das Modell aus dem NVFP4-Checkpoint (nur lesend eingehängt) mit den Argumenten der Paritätsreferenz als einen Rang mit gefälschten TP- und DCP-Gruppen, wie `tp_weights.py`;
  - rechnet in Schicht 0 `RoutedExperts.forward_modular` (Humming, `HummingIndexedExperts`) auf festen Eingaben und Routings. Jeder Fall läuft zweimal;
  - rechnet dazu den Shared Expert (fp16 über cuBLAS, `reduce_results` aus).
- **Fälle:** 1, 2, 3, 8, 16, 37, 64, 128, 256, 512, 1 024, 2 048 und 4 096 Token, wie im FP8-Golden aus Phase 3.
- **Hooks:** `golden/run.sh` lädt Mitschnitt und Op-Tape. Neu ist `RUSTPORT_GOLDEN_MODEL`: Es hängt den Checkpoint nur lesend ein und setzt das KV-Layout der Routen.
- **Methodenprobe:** Dasselbe Skript lief zusätzlich als Rang 0 von TP2 (`nvfp4-moe-tp2`). `recipe.sh` liefert daraus genau die Tabellen der Route `2x2080Ti/…/nvfp4/dflash2-fp8kv-1x1M-text-image` (w13 10, w2 12, process_input 4 Zeilen, Kernel und `num_sms` gleich). Die Route hatte sie aus 4 080 Aufrufen des Paritätslaufs. Auch die 25 Kernel und ihr `expected.jsonl` sind gleich. Der Golden-Lauf sieht also dieselben Tabellen wie der Server.
- **Läufe auf GPU 0 von ki-rig**, Rang 0, Schicht 0:

| | TP2 (`nvfp4-moe-tp2`) | TP4/DCP2 (`nvfp4-moe-tp4`) |
|---|---|---|
| I je Rang | 256 | 128 |
| Zweiter Durchlauf bitgleich | 13 von 13 | 13 von 13 |
| Kernel (alle byte-gleich nach `build.py`) | 25 | 25 |
| Cubin-Bytes | 7 573 080 | 7 507 160 |
| w13-Grenzen unter 1 840 | 8, 16, 32 | 16, 32, 64 |
| w2-Zeilen, `num_sms` | 12; 32, 64 und 68 | 12; gleiche Grenzen und SM-Zahlen |

- **Rezept** `kernels-aot/golden/nvfp4-experts-tp4/humming` (eingecheckt): 20 GEMM-Kernel mit float4e2m1-Gewichten, alle ohne Stream-K, dazu 4 `process_input`-Kernel und `weight_repack_nk<4, 16, …>`. `moe-tables.json` stammt aus 39 Aufrufen und hat den SHA-256 `aec7c611ba020b0e186e0de472f3ccdd3730a5f111d52b060f1a3fd530a2ccbd`.
- **Golden-Daten** auf ki-rig unter `~/rustport/golden/<lauf>/out`, je 97 MB, nicht eingecheckt:

| Datei | SHA-256 |
|---|---|
| `nvfp4-moe-tp2/out/golden.safetensors` | `3235af3d66006da6d13b13e9eb302e6b85a6abb411a85081cb6d0a8f8f33025c` |
| `nvfp4-moe-tp2/out/golden.json` | `bb2ece008d6aad34e8584947d53948829d6f734078c3e550b58cb1436d4291ff` |
| `nvfp4-moe-tp4/out/golden.safetensors` | `b130f67e77e56423f66317fc6492c72cec146cc1f9059cd8f8736384b0d5207d` |
| `nvfp4-moe-tp4/out/golden.json` | `b7b0aa6bac3c974c17557a72b511c66a371828f77d4231c8009769af3cac9ed0` |

### 7.3 Port

- Am Code der Experten ändert sich nichts. `MoeBlock` nimmt Kernel und Tabellen aus dem `humming/`-Verzeichnis, das man ihm übergibt. Für TP4 ist das `target/aot-nvfp4-tp4/humming`, gebaut aus dem Rezept, mit `RUSTPORT_AOT_NVFP4_TP4` im Test-Wrapper.
- `MoeBlock::shared_expert` ist jetzt öffentlich, damit der Test ihn einzeln prüfen kann.
- **Test** `vllm-model/tests/nvfp4_experts_tp4.rs`:
  - lädt Schicht 0 mit dem eigenen Lader des Ports als Rang 0 von TP2 bzw. TP4;
  - rechnet geroutete Experten und Shared Expert auf den Eingaben des Golden-Laufs;
  - verlangt Bitgleichheit, weil die Referenz sich selbst bitgleich reproduziert;
  - prüft TP2 mit Kernel und Tabellen der Route, TP4 mit denen des Rezepts.

### 7.4 Ergebnis

- **TP2 und TP4:** Geroutete Experten und Shared Expert sind in je 13 von 13 Fällen bitgleich zur Referenz.
- **Workspace** auf ki-rig: 148 Tests grün, `clippy -D warnings` und `fmt --check` sauber.
- **Bestätigt:**
  - Der Lader schneidet die NVFP4-Experten für TP4 richtig. Das galt nach §2 schon byteweise, jetzt gilt es auch für den Ausgang.
  - `routed_experts` und das Umpacken arbeiten mit I = 128.
  - Der Shared Expert gibt in TP4-Form über cuBLAS dieselben Bits wie die Referenz.
- **Grenzen:**
  - Die Tabellen gelten für 68 SMs. Für die T10 baut Baustein 9 Rezept und Tabellen auf der Hardware.
  - Geprüft ist Rang 0. Die anderen Ränge haben dieselben Formen und damit dieselben Kernel und Tabellen. Ihre Gewichtsschnitte sind byteweise bestätigt (§2).
  - Die FP8-Experten in TP4-Form deckt der Golden-Test aus Phase 3, Baustein 11 ab, ebenfalls für 68 SMs. Ein FP8-Checkpoint fehlt weiterhin (Entscheidung 4).
  - Die übrigen dichten Schichten in TP4-Form (QSA, GDN, Hyper-Connection, LM-Kopf) laufen erst im simulierten TP4 (Baustein 8) gegen die Referenz.

## 8. Simuliertes TP4 auf ki-rig (Baustein 8)

### 8.1 Entscheidung und Aufbau

- **Abweichung vom Plan:** PLAN-PHASE4 §4.4 sah nur den Port mit simuliertem Kommunikator vor, verglichen mit Toleranz gegen TP2. Entscheidung in diesem Baustein („Referenz simuliert“): Auch die Referenz läuft als TP4/DCP2 mit vier Workern, zwei je GPU. So vergleicht der Smoke-Test Port und Referenz in derselben Rechnung exakt und liefert die Triton-Varianten aller vier Ränge.
- **Referenz** (`parity/run_sim_tp4.sh`, nur in der Paritätskopie `~/rustport/ref-fork`):
  - `parity/allow_sim_tp4.sh`, aktiv nur mit `RUSTPORT_SIM_TP4=1`:
    - Der Launcher nimmt zwei GPUs für TP4 an (2 × GPUs = TP × PP).
    - Er umgeht die DCP-Sperre (Entscheidung 2, Variante a) und setzt `--distributed-executor-backend mp`.
    - `tools/docker_runtime.sh` prüft die Peers mit TP / 2. Sonst landet der `RuntimeError` der Prüfung im Server-Log, und `wait_for_ready` bricht den Start ab.
  - `parity/sim_tp4/sitecustomize.py` (`rp_simtp`):
    - Rang r läuft auf GPU r mod 2 (`get_local_gpu_index`).
    - Gruppen, deren Ränge sich eine GPU teilen, bekommen einen Host-Kommunikator. Das sind die TP- und die EP-Gruppe. All-Gather läuft über die CPU-Gruppe in Rangfolge, All-Reduce als Summe in Rangfolge. Das Log meldet „group tp:0 on devices [0, 1, 0, 1]: host collectives“, ebenso für ep:0.
    - Die DCP-Gruppen {0, 1} und {2, 3} spannen beide GPUs und bleiben bei NCCL.
  - **Speicher:**
    - Zwei Prozesse je GPU verfälschen die Speichermessung der Referenz. Sie meldet „Available KV cache memory: -6.63 GiB“, und der Start bricht ab.
    - Die Route `simtp4` (`parity/routes.sh`) setzt deshalb einen festen KV mit `--kv-cache-memory-bytes` 1 GiB je Rang, was die Messung überspringt.
    - Dazu kommen `MAX_MODEL_LEN` 262 144 statt 1 048 576 (3,4 GiB KV je Rang passen nicht zu zweit auf 22 GiB) und `GPU_UTIL` 0,47.
  - Profil `4xT10/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-1x1M-text-image.env`, Modus `safe` ohne Spec-Decode (A2), NVFP4-Checkpoint, 260 W.
  - **Start:**
    - Das Modell belegt 6,51 GiB je Rang.
    - 154 Blöcke zu 6 963 200 B (1 073 741 824 // 6 963 200); vLLM meldet „GPU KV cache size: 320,398 tokens“.
    - Die Gruppen haben 262 144 (viermal), 4 und 2 176 Token je Block.
- **Port:**
  - Route `simtp4` (`vllm-runner/src/route.rs`): fp8-KV, ein gemeinsamer Pool mit den 154 Blöcken der Referenz, `max_model_len` 262 144, Budget 4 096 Token, DCP 2.
  - `rank.rs`: Teilen sich Ränge eine GPU, nimmt der Rang den simulierten TP-Kommunikator aus §3.3. Das gibt es nur mit dem Feature `sim-tp` des Test-Builds; ohne das Feature ist es ein Fehler. `vllm-runner` reicht das Feature an `vllm-sys` durch.
  - Aufruf: `rustport-parity --route simtp4 --devices 0,1,0,1`.
- **Kernel:**
  - `golden/triton.sh` baut aus dem Mitschnitt des Referenzlaufs 103 Varianten von 55 Kerneln. Alle 103 sind byte-gleich zum Triton-Cache der Referenz.
  - Die Liste liegt in `kernels-aot/golden/simtp4-parity/triton/specs.jsonl`, Status „aus simuliertem TP4, nicht validiert“.
  - Humming: `humming/collect.py` ergibt auf dem Lauf dieselben 25 Kernel und dasselbe `expected.jsonl` wie das Rezept aus Baustein 7. Der Port nimmt deshalb `target/aot-nvfp4-tp4`.

### 8.2 Was die Goldens der Bausteine 4 bis 6 nicht zeigten

Beide Befunde traten erst im Lauf mit Modellgewichten zutage. Der Port bricht ab, sobald eine Kernel-Variante fehlt, und hat beide so gefunden.

1. **Kernel-Seiten der komprimierten Schlüssel:**
   - Der erste Port-Lauf brach im ersten Schritt ab: `_store_qsa_rows_kernel` hatte keine Variante für Seiten zu 544 Zeilen. Der Server nutzt 272.
   - **Ursache** (`v1/worker/utils.py`):
     - `prepare_kernel_block_sizes` teilt eine gepackte Gruppe (BLNHC, Block außen) nicht. Die Hauptgruppe behält B = 1 088 als Kernel-Block.
     - `AttentionGroup.create_metadata_builders` gibt dem komprimierten Cache mit `select_common_block_size(1088, [QSAIndexerBackend], …)` ebenfalls 1 088 Token, also 272 Zeilen je Seite. Seine Spec spannt aber 2 176 Token (544 Zeilen).
     - `map_kv_cache_to_kernel_blocks` sieht den Cache deshalb in Seiten zu 272 Zeilen. `kernel_block_stride` ist 6 963 200 / (272 · 128 · 2) = 100.
     - `map_to_kernel_block_table` macht aus Block b die Seiten 100 b und 100 b + 1. Die Tabelle des Indexers ist 244 breit (2 × 122).
   - **Belegt** durch die Varianten des Servers:
     - `_build_qsa_metadata_kernel` mit `storage_block_size` 272 und 244 Spalten;
     - `_store_qsa_rows_kernel`, `_qsa_mqa_paged_prefill_kernel` und `_qsa_mqa_paged_uniform_kernel` mit `PAGE_SIZE` 272, der letzte mit `PAGE_TABLE_WIDTH` 244.
   - **Warum die Goldens es nicht zeigten:**
     - Der Golden-Lauf von Baustein 5 rief die Funktionen der Referenz direkt mit der Seitengröße der Spec (544) auf.
     - Der von Baustein 6 rief nur den Planer.
     - Die Teilung in Kernel-Seiten geschieht erst, wenn der Runner seine Attention-Gruppen baut.
     - Die Kernel lesen dieselben Zeilen, nur anders adressiert. Seitengröße und Tabellenbreite sind aber Konstanten der Kernel.
     - Ohne DCP sind beide Größen gleich (TP2: 528 Zeilen), und es wird nichts abgebildet.
   - **Port:**
     - `QsaCacheLayout::compressed_pages` gibt Zeilen je Seite, Seiten je Block und den Schritt, mit der Prüfung von `packed_kernel_blocks_are_mappable`.
     - `QsaCache` sieht den komprimierten Cache in diesen Seiten.
     - `QsaMetadata` baut daraus die Seitentabelle (`compressed_table`) und rechnet damit die komprimierten Slots. Der Indexer liest diese Tabelle.
   - **Test** `kv_dcp.rs::compressed_pages_match_the_simulated_server`: 272 Zeilen, 2 Seiten je Block, Schritt 100 und Breite 244 für alle vier Ränge. Bei TP2 bleiben es 528 Zeilen ohne Abbildung.
2. **`CPTritonContext` und der Warm-up:**
   - Der zweite Port-Lauf rechnete den ersten Prompt und brach im zweiten ab. `CorrectAttnCPOutKernel` hatte keine Variante für einen LSE-Rang-Stride (Token × Köpfe), der durch 16 teilbar ist. Die Referenz hat diese Variante nie kompiliert.
   - **Ursache:**
     - `CPTritonContext` hält je Schicht die Variante des ersten Aufrufs (§4.3).
     - Beim Server liegt der erste Aufruf im Start. `compile_or_warm_up_model` hat ohne Compile-Größen und CUDA-Graphen keinen eigenen Warm-up-Lauf.
     - Der Warm-up des Samplers, `_dummy_run(num_tokens=min(max_num_seqs, max_num_batched_tokens))` mit 1 Token, rechnet aber die Attention.
     - Der Mitschnitt zeigt in der Startphase erst den Decode-Kernel des Indexers, dann `CorrectAttnCPOutKernel`. Im Paritätslauf kompiliert die Referenz keine weitere Variante der Korrektur.
   - **Port:**
     - `dcp::CpTritonContext` bildet den Kontext nach: Er hält die Variante des ersten Aufrufs und startet sie danach mit `TritonCache::launch_variant`.
     - Jede `QsaLayer` hat einen eigenen Kontext.
     - `Runner::new` belegt ihn mit der Variante, die der Warm-up-Aufruf der Referenz wählt (`TextModel::prime_dcp_contexts`). Ein Kernel wird dabei nicht gestartet.
   - **Test** `qsa_dcp.rs`: spielt jetzt auch die letzte Prüfung des Golden-Laufs nach, `decode_t1` mit dem Kontext von `prefill_t2100`. Das Ergebnis ist auf allen vier Rängen bitgleich zur Referenz.

### 8.3 Ergebnis

- **Läufe** über die 32 Prompts des Paritätssatzes bis 2 048 Token (A6), mit `compare.py` ohne Toleranz:

| Vergleich | Token bis zur ersten Abweichung | max\|Δlogp\| | Ergebnis |
|---|---|---|---|
| Referenz simuliert, Durchlauf 1 gegen 2 (`p4-simtp4-ref`) | 8 446 / 8 446 | 0 | PASS |
| Port gegen Referenz, Durchlauf 1 | 8 446 / 8 446 | 0 | PASS |
| Port gegen Referenz, Durchlauf 2 | 8 446 / 8 446 | 0 | PASS |
| Referenz simuliert TP4 gegen TP2-Referenz `p2-ref-a` | 1 787 / 8 446 | 4,37 | verschieden |

  - Port und simulierte Referenz geben in allen 32 Prompts dieselben Token, dieselbe Länge und dieselben Top-20-Logprobs, bit für bit.
  - TP4 rechnet anders als TP2: Summen über vier statt zwei Ränge, die Attention in zwei DCP-Teilen mit LSE-Korrektur. Gegen TP2 sind 3 von 32 Prompts tokengleich (`short-arithmetic`, `short-system`, `medium-07`). In den übrigen weicht das erste Token an Position 0 bis 161 ab. Der TP2-Port ist bis 2 048 Token bitgleich zur TP2-Referenz (Phase 2), der Vergleich mit dem TP2-Lauf des Ports aus Plan §4.4 ergibt also dasselbe.
- **Laufzeit** (keine Durchsatzaussage: zwei Prozesse je GPU, TP-Kollektive über den Host, 260 W):
  - Port 1 319 s für 8 446 Token, etwa 6,4 Token/s;
  - Referenz 2 182 s im Client gemessen, etwa 3,9 Token/s, mit HTTP-Server.
- **Workspace** auf ki-rig: 149 Tests grün, darunter `kv_dcp.rs` mit dem neuen Test und `qsa_dcp.rs` mit der Wiederholung. `clippy -D warnings` mit und ohne Feature `sim-tp` und `fmt --check` sind sauber.
- **Grenzen:**
  - TP- und EP-Gruppe summieren in Referenz und Port über den Host in Rangfolge. NCCL auf vier GPUs summiert in seiner Ringfolge, die Bits können also abweichen. Parität auf 4 × T10 steht aus (Baustein 9).
  - Fester KV von 1 GiB je Rang (154 Blöcke) und `max_model_len` 262 144 statt 1 048 576. Die Prompts bleiben unter 2 048 Token Kontext, das Indexer-Budget wird nicht überschritten.
  - Kernel und Humming-Tabellen gelten für 68 SMs (2080 Ti).
  - Vom Warm-up der Referenz bildet der Port nur nach, was nach dem Start bleibt: die Variante der DCP-Korrektur. Andere Wirkungen des Dummy-Laufs sind nicht nachgebildet; der Lauf zeigt keine.
  - Status der Route `4xT10/…/nvfp4/dflash2-fp8kv-1x1M-text-image`: „gebaut, nicht validiert“.

## 9. Doku und Status je Profil (Baustein 10)

- **[STATUS.md](STATUS.md)** führt den Stand des Ports für alle 12 validierten Profile von Qwen4-35B-A3B der Referenz (Tag `v0.3.5-post8`), nicht nur für die sechs 4×T10-Profile dieser Phase. Die Phasen 2 und 3 standen bisher nur in ihren Befunden.
- **Begriffe:** „Parität gemessen“ (mit Hardware und Einstellung), „gebaut, nicht validiert“ und „noch nicht gebaut“ (mit der Phase, die die Teile bringt). Was allen Profilen fehlt, steht einmal vorn: Server und Scheduler (Phase 5), DFlash2 und die Modi (Phase 6), Launcher (Phase 7).
- **4 × T10:**
  - Alle sechs Profile stehen auf „gebaut, nicht validiert“, wie PLAN-PHASE4 §6 es ohne vier GPUs vorsieht.
  - Für das NVFP4-Profil 1×1M ist der simulierte Lauf aus §8 vermerkt, mit seinen Abweichungen (`max_model_len` 262 144, 1 GiB KV je Rang).
  - Die FP8-Profile sind ohne Checkpoint nur Kernel für Kernel geprüft (Entscheidung 4).
  - Profile mit mehreren Anfragen brauchen zusätzlich Phase 5.
- **Experimentelle Profile** (DCP1, Looped Qwen4) behalten den Status der Referenz; der Port baut sie nicht eigens.
- **Nachgeführt:**
  - die Standtabelle in §1.9;
  - der Verweis in [PHASENPLAN.md](PHASENPLAN.md) unter Phase 4;
  - `rust/README.md`: Verweis auf STATUS.md und die Crate-Tabelle mit allen vier Crates (bisher stand nur `vllm-sys` darin).
- **Profile der Referenz** unter `profiles/` bleiben unverändert. Ihre READMEs beschreiben die Referenz und ihre Messwerte, nicht den Port.

## 10. Abschluss der Phase 4

Der Nutzer hat Phase 4 am 2026-12-21 abgeschlossen, mit dem Status „gebaut, nicht validiert“ (Entscheidung 1).
- Grundlage für den Code ist Commit fc2a3dac58; danach kamen nur Dokumente.
- Der Code-Baum auf ki-rig, an dem die Tests liefen, stimmt Datei für Datei mit diesem Stand überein: 858 Dateien unter `rust/` (alle außer `rust/README.md`, das nur Doku ist), per MD5 verglichen.
- Baustein 9 ist nicht gebaut. Er braucht vier GPUs.

### Kriterien aus PLAN-PHASE4 §6, ohne vier GPUs

| Kriterium | Ergebnis | Beleg |
|---|---|---|
| `cargo clippy -- -D warnings`, `cargo fmt --check`, `cargo test` | grün. 149 Tests über den ganzen Workspace, keiner fehlgeschlagen, auf ki-rig im Referenz-Container. `clippy -D warnings` mit und ohne Feature `sim-tp` sowie `fmt --check` liefen beim Abschluss erneut sauber | `~/rustport/logs/p4-b8-workspace.log`, `~/rustport/logs/p4-close-lint.log` |
| Lader-Schnitte byte-gleich zu den Ladern der Referenz, alle vier Ränge | erfüllt für NVFP4 und INT4 mit den echten Checkpoints. Die FP8-Experten sind auf synthetischen Gewichten geprüft. Ohne Checkpoint ungeprüft bleibt der Weg durch `ModelWeights::load` mit FP8 | §2 |
| Goldens je Kernel bitgleich, sonst eine dokumentierte Schranke | **bitgleich:** DCP-Kollektive (§3); QSA mit DCP2 in allen Stufen und allen vier Rängen (§4); Scores, Slots und Seiten des Indexers (§5); KV-Layout und 35 Slot-Mappings (§6); NVFP4-Experten und Shared Expert in TP4-Form, 13 von 13 Fällen (§7). **Schranken:** Bei Gleichständen ist die Auswahl des Indexers ein gültiges Top-512; die Referenz wählt dort selbst verschiedene Mengen (§5.4). Die FP8-Experten liegen so weit an der Referenz wie die Referenz an sich selbst (Phase 3, Baustein 11) | §3–§7 |
| Smoke-Test mit simuliertem TP4 berichtet | berichtet. Gelaufen ist der ganze Paritätssatz bis 2 048 Token: 32 Prompts, 8 446 Token, in zwei Durchläufen bitgleich zur ebenso simulierten Referenz. Die Referenz reproduziert sich dabei selbst | §8.3 |
| Status „gebaut, nicht validiert“ | erfüllt für alle sechs 4×T10-Profile. [STATUS.md](STATUS.md) nennt je Profil Belege und Lücken | §9 |
| Kein `todo!`, `unimplemented!` oder Stub | erfüllt: keine Treffer in `rust/` | Suche am 2026-12-21 |

Die Kriterien „mit vier GPUs“ (A6 wie in den Phasen 2 und 3) sind nicht erreicht. Sie gehören zu Baustein 9.

### Beim Abschluss offen

1. **Baustein 9, Parität auf 4 × T10.** Er braucht die Hardware. Erst dort prüfbar sind:
   - Mitschnitt, Rezept und Tape einer echten TP4-Referenz;
   - die Humming-Tabellen für die SM-Zahl der T10;
   - die Reihenfolge des fp16-All-Reduce über NCCL auf vier PCIe-GPUs (§1.10, Frage 4);
   - die Blockzahl des KV-Caches und ob der erweiterbare KV-Cache an bleibt (§1.10, Frage 3);
   - die DCP-Gruppen und Backends eines echten TP4-Laufs (§3.4);
   - ob die zwei Ränge eines DCP-Paars bei Gleichständen verschiedene Blöcke wählen (§5.4).
2. **FP8-Checkpoint** (Entscheidung 4). Ungeprüft bleiben der Lader im Ganzen, Datentypen und Formen sowie der Eintrag `architectures` (§1.10, Frage 6).
3. **Nicht gegen die Referenz geprüft:**
   - die Abschnitte von `KVBlockZeroer` mit DCP (§6.4);
   - Wirkungen des Warm-ups über die Variante der DCP-Korrektur hinaus (§8.3).
4. **Aus Phase 3 weiter unentschieden:** `GPU_UTIL=0.95` und das Streuungskriterium unter 2 048 Token für INT4 ([BEFUND-PHASE3](BEFUND-PHASE3.md) §8, Punkte 1 und 2). Entschieden am 2026-12-23: bestätigt ([PLAN-PHASE6](PLAN-PHASE6.md) §9, Frage 6).

### Übertrag in spätere Phasen

- **Phase 5:**
  - mehrere Anfragen je Schritt für die Profile 2×524K, 4×262K, 2×360K und 3×200K, mit `LONG_PREFILL_TOKEN_THRESHOLD`;
  - Präfix-Caching auf der TP4-Route (§1.10, Frage 2);
  - die Blockzahl des KV-Caches aus dem freien Speicher, wie die Referenz sie misst. Bisher wird sie vorgegeben (§6.4).
- **Phase 6:**
  - DFlash2 mit DCP, dazu die Decode-Teilung des Indexers über das DCP-Paar bei Decode-Länge 8 (§1.6);
  - die MTP-Experten in FP8 (§2.5);
  - die Einstellungen, die §1.2 nur dem Modus `fast` zuordnet: Tuning, statischer KV bei DCP2, Indexer-Budget 32 MB, cuBLAS-Indexer und CUDA-Attention der FP8-Profile;
  - CUDA-Graphen.
- **Phase 7:** der Launcher, der die Profile liest.
- Der Branch `rust-port/phase4-tp4` ist nicht gepusht.
