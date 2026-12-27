<!-- SPDX-License-Identifier: Apache-2.0 -->

# Rust-Port: Cargo-Workspace

Rust-Port von **vLLM 2080 Ti Definitive Edition** (github.com/weicj/vLLM-2080Ti-Definitive). Er basiert auf upstream vLLM (github.com/vllm-project/vllm), Lizenz Apache-2.0.

Plan und Architektur stehen in [`docs/rust-port/`](../docs/rust-port/), vor allem in `PHASENPLAN.md` und `ARCHITECTURE.md`. Welches Profil der Referenz der Port wie weit abdeckt, steht in [`STATUS.md`](../docs/rust-port/STATUS.md).

## Crates

| Crate | Inhalt |
|---|---|
| `vllm-sys` | C-ABI zu libtorch 2.14.0+cu130 (CMake-Shim `cpp/`) und zu den Kernel-Bibliotheken des Referenz-Images. **Einziges Crate mit `unsafe`**; jeder Block hat einen `SAFETY`-Kommentar. |
| `vllm-loader` | Zugriff auf Checkpoints: safetensors, Namensindex über ein Checkpoint-Verzeichnis, ganze und geschnittene Lesevorgänge (die TP-Schnitte der Lader von vLLM). |
| `vllm-model` | Das Qwen4-Exp-Textmodell der Paritätsrouten und der Vision-Turm auf einem TP-Rang: Konfiguration, Gewichte, Forward, Sampler. |
| `vllm-runner` | Der Model-Runner der Paritätsrouten: KV-Cache, Eingaben je Schritt, Erzeugung mit dem Sampler, die Engine-Schleife, die Paritätswerkzeuge `rustport-parity` und `rustport-engine`. |
| `vllm-core` | Die Scheduler-Seite der Engine: Anfragen, KV-Block-Manager mit Präfix-Caching, Buchführung des Encoder-Caches, Scheduler. Nur CPU. |
| `vllm-text` | Die Textseite des Servers: Tokenizer, Chat-Kodierung von Qwen4, Längenprüfung der Prompts, Detokenizer mit Stopp-Strings, Logprobs und `usage` im Format der API, Parser für Denken und Werkzeugaufrufe. Nur CPU. |
| `vllm-media` | Die Bilder einer Anfrage: Laden aus `data:`-, `http`- und `https`-URLs, Dekoder für PNG, JPEG, WebP, GIF und BMP, Skalierung und Patches wie der Bildprozessor des Checkpoints. Nur CPU. |
| `vllm-server` | Der HTTP-Server auf axum: Prüfung der Anfragen, die OpenAI-Routen mit und ohne Streaming, `/tokenize`, `/metrics`, das Programm `rustport-server`. |

`vllm-sys` lädt vLLM `_C`, `_moe_C` und den Humming-Launcher aus dem Referenz-Image `vllm-2080ti:0.3.5-post8-vllm0.34.0`. Python wird dafür nicht benötigt. Geladen wird eine Bibliothek nur, wenn ihr SHA-256 mit dem Wert in `src/library.rs` übereinstimmt.

## Bauen und Prüfen

Gebaut wird im Referenz-Image. Es liefert libtorch, CUDA 13.0, gcc und ninja. Rust und CMake liegen außerhalb des Images in einem Toolchain-Verzeichnis und werden eingebunden (Standard: `~/rustport/toolchain`).

Einmalig einrichten, ohne sudo:

```bash
T=~/rustport/toolchain; mkdir -p "$T"
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs -o "$T/rustup-init.sh"
RUSTUP_HOME=$T/rustup CARGO_HOME=$T/cargo sh "$T/rustup-init.sh" -y --no-modify-path \
    --profile minimal --default-toolchain stable -c clippy -c rustfmt
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$T:/toolchain" \
    --entrypoint pip vllm-2080ti:0.3.5-post8-vllm0.34.0 \
    install --target /toolchain/py 'cmake>=3.26,<4'
```

Prüfen, mit denselben Gates wie in der Abnahme:

```bash
rust/scripts/cargo-in-reference.sh fmt --check
rust/scripts/cargo-in-reference.sh clippy --all-targets -- -D warnings
rust/scripts/cargo-in-reference.sh test
```

Die Tests brauchen die GPUs des Referenz-Hosts. Eine CPU-Ausweichroute gibt es nicht. Sie belegen die GPUs nur kurz. Solange `llama-swap` die GPUs nutzt, sollten sie trotzdem nicht laufen. Mit `RUSTPORT_GPUS` lässt sich die GPU-Auswahl ändern (Wert für `docker --gpus`), mit `RUSTPORT_JOBS` die Zahl der Compile-Jobs (Standard 8; ki-rig hat 12 Kerne und 64 GB RAM).

## Server starten

`rustport-server` bedient eine Route mit den vorkompilierten Kernels, die `kernels-aot` für sie erzeugt hat. Was er kann und was nicht, steht in [`BEFUND-PHASE5.md`](../docs/rust-port/BEFUND-PHASE5.md) §16 bis §19. Routen sind `fp8kv1x`, `fp8kv2x`, `fp8kv3x`, `fp8kv4x`, `int4align` und `nvfp4kv`.

```bash
export RUSTPORT_NETWORK=host
export RUSTPORT_TRITON_AOT=~/rustport/aot/route-4x262K/triton
export RUSTPORT_HUMMING_AOT=~/rustport/aot/route-4x262K/humming
rust/scripts/cargo-in-reference.sh run --release -p vllm-server --bin rustport-server -- \
    --route fp8kv4x --host 127.0.0.1 --port 8000 --served-model-name qwen4 \
    --gpu-memory-utilization 0.95 --reasoning-parser qwen4 --enable-prompt-tokens-details \
    --limit-mm-per-prompt '{"image":64,"video":0,"audio":0}' \
    --mm-processor-kwargs '{"size":{"shortest_edge":65536,"longest_edge":1048576}}'
```

Auf den Routen für mehrere Anfragen startet er nur, wenn der KV-Cache alle in voller Länge fasst, wie der Launcher der Referenz. Die beiden Bildeinstellungen im Beispiel sind die des Launchers. Ohne sie plant das Speicherprofil mit größeren Bildern, und auf 4×262K reicht der Rest nicht. `--allow-tight-kv` startet trotzdem.

**Mit DFlash2** kommen die Schalter dazu, die der Launcher schreibt. `RUSTPORT_MODEL_DIR_DRAFT` nennt das Draft-Modell, damit es im Container liegt:

```bash
    --speculative-config '{"method":"dflash","num_speculative_tokens":7,"model":"…/Qwen4-35B-A3B-Dflash2",
        "attention_backend":"TRITON_ATTN","kv_cache_dtype":"float16","draft_sample_method":"greedy"}' \
    --per-request-spec-decode-metrics detailed
```

Auf 4×262K passt das auf zwei 2080 Ti nicht in den Speicher.

**`--mode` wählt den Modus des Launchers** (Standard `safe`). Alle außer `safe` brauchen DFlash2:

| `--mode` | CUDA-Graphen | Prefill und All-Reduce |
|---|---|---|
| `safe` | keine | wie in Phase 5 |
| `fast` | volle für Schritte, in denen jede Anfrage ihre Drafts prüft, und für den Draft | Wege von `QWEN4_SM75_TUNING=1`, Sequenzparallelität, All-Reduce über PCIe-IPC |
| `normal` | unterbrochene für Schritte mit wenigen Token, der Draft ohne | wie `safe` |
| `aggressive` | volle wie in `fast`, unterbrochene für die übrigen Schritte mit wenigen Token | wie `safe` |

Was in welchem Modus gegen die Referenz gemessen ist, steht in [`STATUS.md`](../docs/rust-port/STATUS.md).

Nachrichten dürfen Bilder enthalten (PNG, JPEG, WebP, GIF, BMP), als `data:`-URL oder über `http` und `https`. `--limit-mm-per-prompt` begrenzt ihre Zahl, `--mm-processor-kwargs` ihre Größe, `--allowed-media-domains` die Server, von denen er lädt. `--limit-mm-per-prompt '{"image":0,"video":0,"audio":0}'` schaltet sie ab und spart den Speicher des Vision-Turms; `--skip-mm-profiling` lässt nur dessen Probelauf beim Start aus. **Ohne `--allowed-media-domains` lädt er wie die Referenz von jeder Adresse, die eine Anfrage nennt, auch aus dem eigenen Netz.** Zeitlimit, Wiederholungen und Größengrenzen stehen in denselben Variablen wie dort (`VLLM_IMAGE_FETCH_TIMEOUT`, `VLLM_MEDIA_FETCH_MAX_RETRIES`, `VLLM_MEDIA_URL_ALLOW_REDIRECTS`, `VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB`, `VLLM_MAX_MEDIA_REQUEST_DOWNLOAD_SIZE_MB`, `VLLM_MAX_IMAGE_PIXELS`, `VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES`, `VLLM_MEDIA_LOADING_THREAD_COUNT`).

Der Server schaltet die erweiterbaren Segmente des Speicher-Allokators von sich aus ein und meldet das beim Start (`expandable segments on`). Eine eigene Einstellung in `PYTORCH_ALLOC_CONF` oder `PYTORCH_CUDA_ALLOC_CONF` hat Vorrang; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False` schaltet sie ab ([`BEFUND-PHASE5.md`](../docs/rust-port/BEFUND-PHASE5.md) §23.7).

`--help` nennt alle Schalter. SIGTERM oder Strg-C beendet den Server.

## Parität und Benchmarks über HTTP

Die Skripte in `parity/` schicken dieselben Anfragen an die Referenz im Container und an `rustport-server`. Sie laufen auf dem GPU-Host und brauchen beide Karten für sich. `RUSTPORT_ROUTE` wählt die Route.

```bash
cd rust/parity
RUSTPORT_ROUTE=fp8kv4x bash run_http.sh reference ref-4x     # Ausgaben der Referenz aufnehmen
RUSTPORT_ROUTE=fp8kv4x bash run_http.sh port port-4x         # dieselben Anfragen an den Port
bash http_report.sh port-4x ref-4x                           # vergleichen; weitere Referenzläufe zeigen ihre Streuung

export RUSTPORT_ROUTE=fp8kv1x RUSTPORT_REF_MODE=fast RUSTPORT_REF_DRAFT=1   # wie ausgeliefert
bash run_bench.sh port bench-port --lanes
bash run_bench.sh reference bench-ref --lanes
python3 -I bench_report.py ~/rustport/bench/bench-*
```

- `run_http.sh` fährt ohne weitere Angabe vier Schritte: Prompts mit Text, noch einmal aus dem Präfix-Cache, Einzelanfragen und die Startprüfungen des Launchers. `http_report.sh` nennt einen Lauf, dem Schritte fehlen. Liegen von beiden Seiten mehrere Läufe vor, prüft `permutation.py`, ob sie sich oberhalb von 2 048 Token unterscheiden, mit `--answers` dasselbe für die Einzelanfragen. Ein drittes Argument wählt die Schritte; `5678` sind die mit Bildern, `9` ist Sampling mit Seed. `RUSTPORT_DEPTH=short` lässt alle Prompts über 2 048 Token weg.
- `RUSTPORT_REF_DRAFT=1` lässt `run_http.sh` auf beiden Seiten mit DFlash2 laufen. Der Port startet dabei immer mit `--allow-tight-kv`; die Referenz braucht mit mehreren Anfragen `RUSTPORT_ALLOW_TIGHT_KV=1`. Verglichen werden dann auch die angenommenen Drafts jedes Schritts. `RUSTPORT_REF_MODE` setzt den Modus beider Seiten.
- `run_engine.sh` und `run_engine_port.sh` vergleichen die Engine ohne HTTP: Der Port nimmt jede Anfrage an derselben Stelle auf wie die Referenz, und Schedule, Drafts, Token und Logprobs müssen gleich sein. Über 2 048 Token geht das nur mit der aufgezeichneten Blockauswahl (`RUSTPORT_TOPK=1` beim Aufnehmen, `--topk` beim Port).
- `run_bench.sh` fährt den Leistungstest des Launchers, mit `--lanes` auch die Lasten aus Phase 0. Es verlangt 260 W je Karte (`RP_POWER_LIMIT_W`). `RUSTPORT_REF_MODE` setzt den Modus beider Seiten (Standard `safe`), `RUSTPORT_REF_DRAFT=1` lässt DFlash2 an. Auf Routen mit mehreren Anfragen misst `--lanes` auch den Durchsatz mit allen Slots belegt (`bench_parallel.py`). `RUSTPORT_COLD=1` nimmt vorher alle Dateien beider Seiten aus dem Seiten-Cache (`cold_cache.py`) und misst so den kalten Start. Wie viele Drafts das Modell annimmt, hängt vom Text ab: Läufe, die man vergleicht, brauchen dieselbe `RUSTPORT_BENCH_ROUND`.
- `run_texts.sh` misst die Zeit bis zum ersten Token mit echten Texten, einmal gleich nachdem der Checkpoint den Seiten-Cache verlassen hat und einmal danach (`text_ttft.py`). Die Prompts des Leistungstests wiederholen sich und brauchen darum kaum Zeilen der N-Gramm-Tabelle.
- `load_time.sh` misst, wie lange `rustport-server` samt libtorch zum Laden braucht, ohne GPU.
- `cpu_profile.py` misst an einem laufenden Server die CPU-Zeit jedes Threads je Schritt und je Token.

Ergebnisse stehen in [`BEFUND-PHASE5.md`](../docs/rust-port/BEFUND-PHASE5.md) §17, §20 und §21, mit DFlash2 in [`BEFUND-PHASE6.md`](../docs/rust-port/BEFUND-PHASE6.md) §15, §21, §23 und §24.

## Daten der Tests

Die Tests von `vllm-loader` lesen den Checkpoint der Route. `cargo-in-reference.sh` hängt ihn schreibgeschützt ein, Standard ist der Qwen4-35B-A3B-NVFP4-Checkpoint unter `/opt/ki-server/models`, ein anderer über `RUSTPORT_MODEL_DIR`. Die Paritätsergebnisse aus `rust/parity` (Standard `~/rustport/parity`, sonst `RUSTPORT_PARITY_DIR`) werden ebenso schreibgeschützt eingehängt, dazu die Triton-Ausgabe von `kernels-aot` (Standard `rust/target/aot-route/triton`, die Ausgabe von `kernels-aot/build.sh`, sonst `RUSTPORT_TRITON_AOT`), an der `tests/triton_cache.rs` die Variantenauswahl prüft.
