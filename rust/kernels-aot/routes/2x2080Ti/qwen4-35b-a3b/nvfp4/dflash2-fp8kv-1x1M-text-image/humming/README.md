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

`moe-tables.json` hält die MoE-Dispatch-Tabellen der Referenz (w13, w2,
process_input) mit den Kerneln als Hash. `kernels-aot/humming/moe_tables.py`
hat sie aus den Op-Tapes des Paritätslaufs gelesen: Modus `parity`, alle 40
MoE-Schichten, Prefill und Decode, vier Prompts. Mit `--add` sind sie gegen
die Mitschnitte c17, c22, c27 und c32 der vier Modi mit DFlash2 geprüft (je
1200 Aufrufe, dieselben Tabellen). `build.py` kopiert die Datei in die
Ausgabe.
