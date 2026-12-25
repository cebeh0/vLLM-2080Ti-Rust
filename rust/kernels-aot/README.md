# kernels-aot

Vorkompilierte Laufzeit-Kernel der Referenzroute für den Rust-Port von
vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
basierend auf Upstream-vLLM (github.com/vllm-project/vllm). Apache-2.0.

Die Referenz erzeugt zur Laufzeit zwei Arten von Kernel:

- **Triton 3.8.0** kompiliert je Kernel und Spezialisierung beim ersten Aufruf.
- **Humming** (humming-kernels 0.1.20) erzeugt beim Start CUDA-Quelltext für
  die MoE-GEMMs und übersetzt ihn mit NVRTC 13.0.

Der Rust-Port hat zur Laufzeit kein Python. Deshalb werden beide Arten hier mit
genau den Compilern des Referenz-Images vorab gebaut und gegen die Cubins der
Referenz Byte für Byte geprüft. Python ist dabei nur Build-Abhängigkeit
(Freigabe aus Phase 0).

## Eingecheckt je Route

`routes/<Profilpfad>/` spiegelt den Pfad des Profils unter `profiles/`:

- `triton/specs.jsonl`: jede Triton-Spezialisierung, die eine erfasste
  Referenzlauf erreicht hat. Dazu gehören Modul, Kernel, Quelldatei und -zeile,
  Cache-Umgebung, die Spezialisierungsdaten von Triton und unter `expected` der
  Cache-Schlüssel und SHA-256 der Referenz-Cubin.
- `triton/rules.json`: Constexpr-Werte, die der Referenzcode aus
  Laufzeitgrößen berechnet, Breiten und Schrittweiten, die mit ihnen gehen, und
  Elementtypen von Zeigern, die er je nach Lage aus verschiedenen Tensoren
  nimmt. Jeder Eintrag nennt die Quellstelle (siehe `triton/enumerate.py`).
- `humming/`: die von Humming erzeugten Quelltexte, Compiler-Aufrufe, Patches
  und erwarteten Cubin-Hashes (siehe dort `README.md`).

Erzeugte Cubins, Laufmitschnitte und Caches werden nicht eingecheckt.

## Bauen

```
kernels-aot/build.sh routes/<Profilpfad> <Ausgabe>
```

Das Skript läuft im Referenz-Image ohne GPU-Gerät. Die NVIDIA-Container-Runtime
stellt nur die Treiberbibliothek bereit, weil `vllm.vllm_flash_attn` beim Import
seine CUDA-Erweiterung lädt:

1. `triton/enumerate.py` ergänzt die erfassten Spezialisierungen um die
   erreichbaren, die kein Lauf getroffen hat:
   - Ganzzahlen und Zeiger, die Triton zur Laufzeit spezialisiert, in allen
     Kombinationen;
   - die Werte und Zeigertypen aus `rules.json`.
2. `triton/build.py` kompiliert jede Spezialisierung so, wie
   `JITFunction.preload()` es täte. Ziel und Cache-Umgebung kommen aus den
   erfassten Daten. Erfasste Varianten müssen Schlüssel und Bytes der Referenz
   treffen.
3. `humming/build.py` spielt Hummings `nvrtc_compile`-Aufruf an denselben
   Pfaden nach. Danach wendet es die Patches in derselben Reihenfolge an und
   prüft den SHA-256.

Die Ausgabe hat das Layout eines Triton-Caches (`<Schlüssel>/<name>.cubin`,
`.json`) und je Humming-Kernel ein Verzeichnis `<hash>/` mit `kernel.cubin`
und `runtime.json`. Dazu kommen `triton/manifest.jsonl` (je Variante die
Spezialisierungsdaten und das Cache-Verzeichnis) und `triton/kernels.jsonl`
(je Kernel die Parameter mit `constexpr`, Annotation, `do_not_specialize`
usw., geschrieben von `triton/params.py`).
- `vllm_sys::triton::TritonCache` wählt daraus beim Start die Variante, die
  Tritons Binder für dieselben Argumente gewählt hätte, und lädt sie. Fehlt
  die Variante, ist das ein Fehler. Einen JIT gibt es nicht.
- `vllm_sys::cubin` lädt die Humming-Kernel. Es wählt die Funktion wie Humming
  über `cubin::kernel_names`.

Zur Prüfung auf dem Zielrechner laden beide Beispiele alles:
`cargo run --example load_triton_cache` und
`cargo run --example load_humming_kernels`.

## Erfassen (neue Route oder neue Referenz)

1. `capture/capture.sh <lauf> <modus>` startet die Route auf ki-rig im
   Referenz-Image. Die Basis ist die Trace-Kopie des Forks aus Phase 0, die
   Produktions-Checkout und -Caches unberührt lässt.
   - `workload.py` deckt die Pfade ab, die Varianten auswählen. In den Modi
     mit DFlash2 kommen zwei Phasen dazu und eine fällt weg:
     - `spec`: Drafts, die ganz, teilweise oder gar nicht angenommen werden,
       auch über ein Blockende hinweg;
     - `end`: eine Anfrage bis ans Ende des Kontexts, wo weniger Drafts
       hineinpassen;
     - `long` entfällt: In keinem Mitschnitt der Phasen 1 bis 5 stammt eine
       Variante nur aus dieser Phase.
   - `sitecustomize.py` schreibt je Serverprozess mit:
     - jede Triton-Spezialisierung (`jit_cache_hook`),
     - jedes vorbereitete Humming-Kernelobjekt,
     - jeden `patch_cubin`-Aufruf,
     - die Dispatch-Tabellen der ersten Humming-Aufrufe (`humming-tape/`).
   - Den Humming-Cache des Containers kopiert das Skript vor dem Stoppen.

   Die Modi wählen verschiedene Kernel (`fast` schaltet die SM75-Abstimmung
   ein). Deshalb wird jeder Modus erfasst.
2. `triton/collect.py` führt die Läufe zur Liste der Spezialisierungen
   zusammen.
3. `triton/build.py --reference <Referenz-Cache> --annotate specs.jsonl`
   trägt die Referenz-Cubins als `expected` ein.
4. `humming/collect.py` prüft je Kernel den Cache-Hash und schreibt das
   Routenverzeichnis `humming/`.
5. `triton/analyze.py` zeigt je Kernel, welche Teile der Spezialisierung
   zwischen Varianten wechseln. Damit lassen sich `rules.json` und die
   Ergänzung prüfen.
6. `humming/moe_tables.py` liest aus Op-Tapes eines Laufs oder aus dem
   `humming-tape` eines Mitschnitts die MoE-Dispatch-Tabellen, die Humming beim Start je MoE-Schicht baut: für die
   w13- und die w2-GEMM je Zeile `lo < m <= hi`, Kernel und SM-Zahl, für
   process_input die Kernel je Zeilenzahl.
   - Die Kernel-IDs im Tape sind CRC-64 über Cache-Pfad und Kernelnamen. Das
     Skript ordnet sie über die gebauten Cubins dem Humming-Hash zu.
   - Es prüft, dass alle Schichten und Schritte dieselben Tabellen nutzen.
   - Es schreibt `humming/moe-tables.json` der Route. `humming/build.py`
     kopiert die Datei in die Ausgabe.
   - Routen mit INT4-Linearschichten (`HummingLinearKernel`) haben dazu je
     Schichtform (N × K je Rang) eine dichte Tabelle. Mit `--dense-out`
     schreibt das Skript sie nach `humming/dense-tables.json`; ohne die
     Option bricht es ab, wenn das Tape solche Aufrufe enthält. Die
     Tabellen haben bis zu 39 Zeilen; der Tape-Hook schreibt die `configs`
     der Humming-Aufrufe deshalb vollständig mit.

   Die Tabellen stammen aus Hummings SM75-Heuristik und, in den
   NVFP4-Routen, vLLMs Stream-K-Abschaltung. Der Port übernimmt sie als
   Routendaten, wie die Cubins selbst; die Heuristik ist nicht portiert. Seit
   Phase 6 sind die Tabellen jeder Route in allen Modi geprüft, die der
   Launcher für sie zulässt: `--add` verlangt für jeden weiteren Modus
   dieselben Tabellen und trägt ihn in `modes` ein.

## Golden-Läufe (ohne Route)

Für Kernelwege ohne Checkpoint auf dem Testrechner führt `golden/` den
Referenzcode in einem Prozess auf synthetischen Daten aus (Phase 3,
Baustein 11: die FP8-Experten).

1. `golden/run.sh <lauf> <skript.py>` startet das Skript im Referenz-Image
   auf GPU 0, mit `RUSTPORT_GOLDEN_GPUS=0,1` auf beiden GPUs. Beide
   Test-Hooks sind geladen: der Mitschnitt (`capture/sitecustomize.py`) und
   das Op-Tape (`parity/tape/sitecustomize.py`). Die Ausgabe
   `~/rustport/golden/<lauf>/` hat das Layout eines Mitschnitts (`env.txt`
   mit `mode=golden`, `trace/triton`, `trace/humming`, `humming/cache`),
   dazu `trace/tape`, unter `triton-cache/` Tritons Cache des Laufs und unter
   `out/` die Golden-Daten des Skripts.
2. `golden/recipe.sh <lauf-dir> golden/<lauf> <ausgabe>` schreibt das
   Humming-Rezept nach `golden/<lauf>/humming/` (eingecheckt wie bei einer
   Route), liest die Dispatch-Tabellen aus den Tapes und baut die Cubins
   ohne GPU nach `<ausgabe>/humming`. Jede Cubin wird gegen die Referenz
   geprüft.
3. `golden/triton.sh <lauf-dir> golden/<lauf> <ausgabe>` macht dasselbe für
   Triton: Es führt die erfassten Spezialisierungen zusammen, baut sie ohne
   GPU nach `<ausgabe>/triton` und vergleicht jede Cubin mit Tritons Cache des
   Laufs. Die Liste mit den erwarteten Cubins kommt nach
   `golden/<lauf>/triton/specs.jsonl` (eingecheckt). Anders als bei einer
   Route ergänzt `rules.json` hier nichts: Der Golden-Test speist dieselben
   Eingaben ein und braucht genau die Varianten des Laufs.

`golden/fp8_moe.py` lässt `Fp8MoEMethod` (Humming-Backend) einen Rang der
FP8-Route (4 × T10, TP4) auf synthetischen Block-FP8-Gewichten rechnen.
Die Golden-Daten (rund 0,4 GB je Lauf) bleiben auf dem Testrechner;
`tests/fp8_experts.rs` im Crate `vllm-model` liest sie über
`RUSTPORT_GOLDEN_FP8` und die Kernel über `RUSTPORT_AOT_FP8`.

`golden/nvfp4_moe.py` baut das Modell der Referenz aus dem NVFP4-Checkpoint
als einen Rang von TP2 oder TP4 (gefälschte Gruppen wie in `tp_weights.py`).
Dann rechnet es die gerouteten NVFP4-Experten (Humming) und den Shared Expert
einer Schicht auf festen Eingaben (Phase 4, Baustein 7). `golden/run.sh`
hängt den Checkpoint mit `RUSTPORT_GOLDEN_MODEL=<dir>` nur lesend ein.
`golden/recipe.sh` macht aus dem TP4-Lauf das Rezept
`golden/nvfp4-experts-tp4/humming` und baut es nach `target/aot-nvfp4-tp4`.
`tests/nvfp4_experts_tp4.rs` im Crate `vllm-model` liest die Kernel über
`RUSTPORT_AOT_NVFP4_TP4` und die Läufe `nvfp4-moe-tp2` und `nvfp4-moe-tp4`
über `RUSTPORT_GOLDEN_DIR`.

`golden/qsa_dcp.py` lässt `Qwen4ExpQSAImpl._forward_qsa_dcp` ein DCP-Paar
von TP4/DCP2 auf beiden GPUs rechnen (Lauf `qsa-dcp`, Phase 4, Baustein 4):
KV-Schreiben mit dem DCP-Slot-Mapping, Lokalisierung, Attention mit LSE,
Korrektur, Reduce-Scatter und Gate, auf synthetischen Daten. Die Triton-
Varianten baut `golden/triton.sh` nach `target/aot-qsa-dcp`;
`tests/qsa_dcp.rs` im Crate `vllm-model` liest sie über
`RUSTPORT_AOT_QSA_DCP` und die Golden-Daten über `RUSTPORT_GOLDEN_DIR`.

`golden/qsa_indexer_dcp.py` rechnet den QSA-Indexer der Referenz mit DCP2
auf GPU 0 (Lauf `qsa-indexer-dcp`, Phase 4, Baustein 5): die Spec des
komprimierten Caches mit DCP 1 und 2, Metadaten und komprimierte Slots,
Speichern der Schlüssel, Scores, `persistent_topk` und Expansion, auf
synthetischen Daten. `golden/triton.sh` baut die Varianten nach
`target/aot-qsa-indexer-dcp`; `tests/qsa_indexer_dcp.rs` liest sie über
`RUSTPORT_AOT_QSA_INDEXER_DCP`.

`parity/run_sim_tp4.sh` (Phase 4, Baustein 8) startet die Paritätsreferenz
als simuliertes TP4 mit DCP2: vier Ränge auf zwei GPUs, die Kollektive der
TP-Gruppe über den Host. Der Lauf schneidet dabei auch die Kernel mit.
`golden/triton.sh` macht aus diesem Lauf `golden/simtp4-parity/triton/specs.jsonl`
und baut die Varianten nach `target/aot-simtp4`. Die Humming-Kernel des Laufs
sind die von `golden/nvfp4-experts-tp4/humming` (`target/aot-nvfp4-tp4`).
`rustport-parity --route simtp4 --devices 0,1,0,1` (Feature `sim-tp`) liest
beides über `RUSTPORT_TRITON_AOT` und `RUSTPORT_HUMMING_AOT`.

`golden/kv_dcp.py` lässt den KV-Planer der Referenz für einzelne Ränge der
fp8-KV-Route laufen (Lauf `kv-dcp`, Phase 4, Baustein 6). Es baut das Modell
mit gefälschten TP- und DCP-Gruppen und Dummy-Gewichten, ein Container je
Rang (`golden/kv_dcp.sh`). Danach rechnet es Blockgröße, Specs, Gruppen,
Tensor-Plan, Breite der Blocktabelle und die Slot-Mappings von
`BlockTables` für beide Ränge eines DCP-Paars. Der Lauf braucht keine
Triton-Varianten. `tests/kv_dcp.rs` im Crate `vllm-runner` liest die Pläne
über `RUSTPORT_GOLDEN_DIR` und braucht keine GPU.
