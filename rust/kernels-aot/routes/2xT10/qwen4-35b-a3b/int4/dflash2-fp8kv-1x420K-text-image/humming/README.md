# Humming-Kernel der Route

Die Dateien `kernels/<hash>/kernel.cu` und `shims/*` hat humming-kernels 0.1.20
(Humming contributors, github.com/vllm-project/humming, Apache-2.0) im
Referenz-Image `vllm-2080ti:0.3.5-post8-vllm0.34.0` beim Start der Route
erzeugt. Sie liegen unverändert vor: NVRTC bekommt sie byte-gleich, und
`<hash>` ist Hummings Hash über Quelltext, Flags und Header-Stand.

Je Kernel:

- `cmdline.json`: der `nvrtc_compile`-Aufruf, den Humming ausgeführt hat.
- `patches.json`: die `patch_cubin`-Modi, in der Reihenfolge der Referenz,
  mit der Zahl geänderter Stellen.
- `runtime.json`: die Humming-Kernelobjekte, die die Cubin laden. Dazu kommen
  Klasse, Felder und die Modi und Phasen der Erfassung.

`expected.jsonl` hält SHA-256 und Größe der Cubins, die die Referenz geladen
hat. `kernels-aot/humming/build.py` baut daraus ohne GPU und prüft gegen
diese Werte.

Alle GEMM-Kernel der Route rechnen mit uint4-Gewichten (Offset-Binär, Code 0
ist −8), FP16-Aktivierungen und FP16-Gruppenskalen über 128 Eingänge, ohne
Nullpunkt und ohne zweite Skala. Dazu kommen:
- `weight_repack_nk` für 4 Bit, wie in der NVFP4-Route;
- der Prüfkernel von `convert_symmetric_integer_weight` (uint4 nach
  float4e0m3, nur prüfend). Keine Schicht wird umgewandelt: Jede enthält den
  Code −8. Der Port bricht ab, wenn eine Schicht ihn nicht enthält.

Die Tabellen hat `kernels-aot/humming/moe_tables.py` aus den Op-Tapes des
Tape-Laufs `p3-tape-int4` gelesen: Modus `parity`, alle Schichten, Prefill
und Decode, vier Prompts (6800 MoE-Aufrufe). Mit `--add` sind sie gegen die
Mitschnitte c16, c21, c26 und c31 der vier Modi mit DFlash2 geprüft (je 2000
Aufrufe, dieselben Tabellen). `build.py` kopiert beide Dateien in die Ausgabe.
- `moe-tables.json`: w13, w2 und process_input der MoE-Schichten. Anders als
  in den NVFP4-Routen bleibt Stream-K in den Tabellen. vLLM schaltet es nur
  ab, wenn die w2-GEMM die Router-Gewichte anwendet, und das erzwingt nur das
  NVFP4-Orakel.
- `dense-tables.json`: die Tabellen von `HummingLinearKernel` je Schichtform,
  pro Rang (N Ausgänge, K Eingänge):

  | N × K | Schichten | Zeilen |
  |---|---|---|
  | 2048 × 2048 | GDN `out_proj`, QSA `o_proj` | 16 |
  | 4608 × 2048 | QSA `qkv_proj` | 31 |
  | 6144 × 2048 | GDN `in_proj_qkvz` | 39 |

  Die Tabellen haben mehr als 16 Zeilen. Der Tape-Hook schreibt deshalb die
  `configs` der Humming-Aufrufe vollständig mit
  (`rust/parity/tape/sitecustomize.py`).
