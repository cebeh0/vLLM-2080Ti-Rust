<!-- SPDX-License-Identifier: Apache-2.0 -->

# Rust-Port: Cargo-Workspace

Rust-Port von **vLLM 2080 Ti Definitive Edition** (github.com/weicj/vLLM-2080Ti-Definitive). Er basiert auf upstream vLLM (github.com/vllm-project/vllm), Lizenz Apache-2.0.

Plan und Architektur stehen in [`docs/rust-port/`](../docs/rust-port/), vor allem in `PHASENPLAN.md` und `ARCHITECTURE.md`. Welches Profil der Referenz der Port wie weit abdeckt, steht in [`STATUS.md`](../docs/rust-port/STATUS.md).

## Crates

| Crate | Inhalt |
|---|---|
| `vllm-sys` | C-ABI zu libtorch 2.14.0+cu130 (CMake-Shim `cpp/`) und zu den Kernel-Bibliotheken des Referenz-Images. **Einziges Crate mit `unsafe`**; jeder Block hat einen `SAFETY`-Kommentar. |
| `vllm-loader` | Zugriff auf Checkpoints: safetensors, Namensindex über ein Checkpoint-Verzeichnis, ganze und geschnittene Lesevorgänge (die TP-Schnitte der Lader von vLLM). |
| `vllm-model` | Das Qwen4-Exp-Textmodell der Paritätsrouten auf einem TP-Rang: Konfiguration, Gewichte, Forward, Sampler. |
| `vllm-runner` | Der Model-Runner der Paritätsrouten: KV-Cache, Eingaben je Schritt, Erzeugung mit dem Sampler, die Engine-Schleife, die Paritätswerkzeuge `rustport-parity` und `rustport-engine`. |
| `vllm-core` | Die Scheduler-Seite der Engine: Anfragen, KV-Block-Manager mit Präfix-Caching, Scheduler. Nur CPU. |
| `vllm-text` | Die Textseite des Servers: Tokenizer, Chat-Kodierung von Qwen4, Längenprüfung der Prompts, Detokenizer mit Stopp-Strings, Logprobs und `usage` im Format der API, Parser für Denken und Werkzeugaufrufe. Nur CPU. |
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

`rustport-server` bedient eine Route mit den vorkompilierten Kernels, die `kernels-aot` für sie erzeugt hat. Was er kann und was nicht, steht in [`BEFUND-PHASE5.md`](../docs/rust-port/BEFUND-PHASE5.md) §16 und §17. Routen sind `fp8kv1x`, `fp8kv2x`, `fp8kv3x`, `fp8kv4x`, `int4align` und `nvfp4kv`.

```bash
export RUSTPORT_NETWORK=host
export RUSTPORT_TRITON_AOT=~/rustport/aot/route-4x262K/triton
export RUSTPORT_HUMMING_AOT=~/rustport/aot/route-4x262K/humming
rust/scripts/cargo-in-reference.sh run --release -p vllm-server --bin rustport-server -- \
    --route fp8kv4x --host 127.0.0.1 --port 8000 --served-model-name qwen4 \
    --gpu-memory-utilization 0.95 --reasoning-parser qwen4 --enable-prompt-tokens-details
```

`--help` nennt alle Schalter. SIGTERM oder Strg-C beendet den Server.

## Daten der Tests

Die Tests von `vllm-loader` lesen den Checkpoint der Route. `cargo-in-reference.sh` hängt ihn schreibgeschützt ein, Standard ist der Qwen4-35B-A3B-NVFP4-Checkpoint unter `/opt/ki-server/models`, ein anderer über `RUSTPORT_MODEL_DIR`. Die Paritätsergebnisse aus `rust/parity` (Standard `~/rustport/parity`, sonst `RUSTPORT_PARITY_DIR`) werden ebenso schreibgeschützt eingehängt, dazu die Triton-Ausgabe von `kernels-aot` (Standard `rust/target/aot-route/triton`, die Ausgabe von `kernels-aot/build.sh`, sonst `RUSTPORT_TRITON_AOT`), an der `tests/triton_cache.rs` die Variantenauswahl prüft.
