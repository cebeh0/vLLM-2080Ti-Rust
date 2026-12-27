<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

# Findings phase 7 – launcher, runtime image

As of: 2026-12-27. Building block 1 (recording of the reference) is in §1 to §3, building block 2 (settings) in §4 to §6, building block 3 (runtime image) in §7 to §9, building block 4 (start and operation) in §10 to §12, building block 5 (N-gram table in RAM) in §13, building block 6 (all profiles and modes, parity through launcher and image) in §14 to §16, building block 7 (speed in the new image) in §18, building block 8 (quick start, acceptance) in §17 and §19. §20 compares the whole project with the original assignment. Plan: [PLAN-PHASE7.md](PLAN-PHASE7.md). User documentation with all settings: [LAUNCHER.md](LAUNCHER.md).

## 1. Line references of the plan

Checked against `launcher.sh` of the tag `v0.3.5-post8` (7 220 lines, 252 functions). All ranges cover the functions the plan means: `normalize_config_key` to `parse_launcher_args` (1019–1239), `profile_key_is_allowed` to `validate_profile_keys_for_launcher` (1249–1360), `launch_server` (6165–6384), `requested_ple_placement` (6519–6527) and `main` (7195–7216).

One statement of the plan does not hold: "other syntax" in a profile is not an error in the reference (§3).

## 2. The recording

`rust/kernels-aot/golden/launcher.sh` runs the unmodified launcher of the tag on ki-rig. It checks the SHA-256 of `launcher.sh` and `tools/docker_runtime.sh` first. For every case the functions of the reference parse the options, derive the settings and build the two command lines, of the server and of the container. Nothing is started; `nvidia-smi` is a stand-in with seven sets of cards. A run takes about 100 seconds, and two runs were bytewise equal.

1 404 cases, of which the reference would start 1 147 and refuses 257:

| Group | What varies |
|---|---|
| `mode`, `nodraft`, `cards` | the six profiles in all modes, without a draft model and on other cards |
| `set`, `export` | values of single settings, by option on three profiles and through the environment on one |
| `unset`, `unset-export`, `option` | every setting taken back; every one as an option of its own |
| `profile`, `model`, `draft` | files with mistakes, other models, broken `config.json` |
| `gpus`, `tp`, `tp4`, `both`, `line` | lists of cards, sizes, profiles for four cards, combinations, malformed command lines |

The run is `golden/p7-launcher`. It holds local paths and stays on ki-rig.

## 3. Findings about the reference

These are left as they are. Where the port does something else, §5 says so.

- **An unknown mode starts.** `MODE=turbo` prints "ERROR: MODE must be safe, normal, fast, or aggressive." and goes on; the real `--print-config` ends with exit code 0. The same holds for `PER_REQUEST_SPEC_DECODE_METRICS=full`.
- **The syntax check of profiles never fires.** Its `sed -nE` prints nothing. Lines such as `export GPU_UTIL=0.9` or indented settings are left out without a message.
- **Without a profile** it ends with "KV_CACHE_DTYPE: unbound variable".
- **`fast` loses its tuning in silence** if `GPU_DEVICES` has a blank or a trailing comma (`0, 1`), if the cards have no direct access to each other, or without a draft model.
- **The tuning of the INT4 route depends on the path** of the profile below `2xT10/qwen4-35b-a3b/int4/`. A copy elsewhere is not tuned.
- **`GPU_DEVICES` with a card that does not exist** ends with exit code 1 and no message.
- **Values that go through unchecked:** `SERVICE_SCOPE=wan` counts as `local`, `PORT=http` and `GPU_UTIL=high` fail in the server, `SKIP_MM_PROFILING=true` counts as off, `REASONING_MODE` and `KV_CACHE_MIB` do nothing for this model.
- **`ENABLE_AUTO_TOOL_CHOICE=1` sets `VLLM_ENFORCE_STRICT_TOOL_CALLING=1`, but does not hand it on:** the variable is not exported and does not reach the container. It changes nothing, because vLLM has it on by default. FINDINGS-PHASE5 describes this as if it reached the server.

## 4. The crate `vllm-launcher`

`rustport-launcher` is linked statically and runs on the host. It depends on `serde_json` only. `--print-config` shows the settings and the server's command line; starting follows with building block 4.

- **Table of settings:** `keys.rs` has 126 settings, among them the 72 options of the reference. 47 are used, 15 are handed to the server, 26 have exactly one value, 38 are refused. A test compares the table with the lists in [LAUNCHER.md](LAUNCHER.md).
- **Routes** are found by the values of the profile. A test compares them with the table of `vllm-runner`.
- **Checks before the start:** both directories exist, `config.json` is of this model and has the profile's weight format, the draft is a DFlash2 model, two different cards with compute capability 7.5 and direct access to each other.

## 5. Comparison with the reference

The test translates the reference's command line into the port's, flag by flag. A flag it does not know fails the test. Both have to agree on the server's arguments, the variables handed on, the cards and the lines both summaries have.

| 1 404 cases | |
|---|---|
| same settings | 787 |
| refused by both | 257 |
| started by the reference, no counterpart in the port, refused | 271 |
| started by the reference, refused by the port as stricter | 89 |

- The server's own parser takes all 787 command lines.
- In all refused cases that vary one setting, the message names it.
- **All six profiles have the same settings in every mode** the reference allows.
- **Of the 76 profiles of the tag, 6 are accepted and 70 refused**, each with a reason: another model (56), four cards with context parallelism (3), another top-k (2), sizes or formats without kernels (9). The working tree has six more, for another model.
- On ki-rig, `--print-config` of both launchers with the real `nvidia-smi` agrees in 26 of the 27 lines they share (4×262K, `fast`). The other one is the tool calling, where the port also names the parser.
- I inserted 26 faults, one at a time: the tests found 24. For the other two I added tests, which find them.

## 6. Where the port differs on purpose

**Stricter.** The 89 cases, and what the port says to them:

| Setting | Reason |
|---|---|
| `KV_CACHE_MIB`, `KV_DISK_CPU_BYTES`, `REASONING_MODE` | without effect in the reference |
| unknown names with `--set` or `--unset` | the reference takes any; a typing error would go unnoticed |
| `PORT`, `GPU_UTIL`, `SERVICE_SCOPE`, `API_ALLOWED_ORIGINS`, `SKIP_MM_PROFILING` | values that no server starts with or that mean something else than they say |
| `MODEL_VARIANT` | part of what a route is found by |
| `SPECULATIVE_TOKENS` | the port drafts 7 tokens; the reference corrects other values without a word |
| `CUDA_DEVICE_ORDER` other than `PCI_BUS_ID` | the numbers of the cards would no longer be those of `nvidia-smi` |
| `LANGUAGE_MODEL_ONLY=1`, `MTP_K=3` from the environment | the reference overwrites them without a word |
| `MM_IMAGE_LIMIT` together with `MM_LIMIT_JSON`, image settings with NVFP4 KV | the reference drops one of them |
| another checkpoint or draft model | fails later in the server |

**In addition:**
- An unknown mode, an unknown level of metrics and lines in a profile that are no settings end the launch (§3).
- `GPU_DEVICES="0, 1"` and a copy of the INT4 profile keep the tuning of `fast`.
- `fast`, `normal` and `aggressive` without a draft model are refused; without one the port has `safe` only.
- **Cards without direct access to each other are refused in every mode.** The server has a way through NCCL, but no machine was at hand to run it, so there is no evidence that it works.
- `TP_SIZE=4` and the profiles for four cards are refused (part E of Phase 6).
- `PLE_PLACEMENT=ram` is refused if the table is larger than the RAM that is available; the reference tries it (§13).

## 7. What the server loads

`ldd` does not show what is opened only at run time (risk 1 of the plan). So I started the server in the reference image with the launcher's arguments, sent requests that take different paths (short and longer than 2 048 tokens, greedy, sampled with and without a seed, penalties, a prefix hit, an image, streaming) and read `/proc/PID/maps` of both ranks. Runs: 1×1M in `fast`, `normal` and `safe`, INT4 and NVFP4 KV in `fast`.

- **40 libraries of the reference image, 3.20 GB,** and 7 that the port builds itself. The plan had 32 with 2.9 GB, from `ldd`. The set is the same in all five runs.
- Opened only at run time are ten: the two of vLLM, the Humming launcher, `libcudnn_graph`, `libz`, the InfiniBand libraries (`libibverbs`, `libmlx5`, two of `libnl`) and the loader itself. The port's own kernel libraries come on top.
- From the driver come `libcuda`, `libnvidia-ml` and `libnvidia-ptxjitcompiler`. The NVIDIA runtime puts them into the container.
- `libcudart` is there twice in the reference image, with the same content.
- `libpython` is not among them.

## 8. The image

`rust/image/build.sh` builds the server, packs three archives with `collect.py` (in the reference image, whose Python is used for the build only) and unpacks them into an empty image.

| Layer | Content | Size |
|---|---|---|
| libraries | the 40 files of `libraries.txt`, certificates, `nsswitch.conf`, `ld.so.conf`, `debian_version` | 3.20 GB |
| kernels | six routes, 111 599 files, of which 26 117 differ | 0.64 GB |
| server | the program, its 7 libraries, 279 license texts, `SHA256SUMS`, `KERNELS` | 0.10 GB |

- **Kernels are stored once.** Files with the same content are hard links. That makes 1.88 GB into 0.64 GB, and the server finds them as before.
- **The size is 3.9 GB instead of 36.3 GB.** Docker reports 6.4 GB, because its store on ki-rig keeps the compressed layers beside the unpacked ones.
- **`libraries.txt` names every library with its SHA-256.** The packer takes these and no others, and stops if a file has changed.
- **The same input gives the same archives.** A second build reused all three layers. The first took just under 4 minutes, the second 1.5, most of it copying the archives to Docker.
- **Paths at run time:** `RUSTPORT_LIBRARIES` names the directory of the libraries, `RUSTPORT_KERNELS` that of the kernels, in which the server looks for `ROUTE/triton` and `ROUTE/humming`. Without them everything is as before. The check of the SHA-256 before loading is unchanged.
- **`ldconfig` is not needed in the image** (risk 2 of the plan): the NVIDIA runtime brings its own from the host. The certificates and `nsswitch.conf` are copied.
- The license texts are those of the Rust crates, the Python and Debian packages the files come from, and this repository.

## 9. Checks of the image

**Start from the image on ki-rig**, with the launcher's arguments, as an ordinary user and with the model mounted read-only: 1×1M in `fast` and `normal`, 3×300K, INT4 and NVFP4 KV in `fast`. All start, answer all requests of §7 and end with status 0 on SIGTERM.

- `check.py container`: both processes have loaded only files of the image, with the SHA-256 of the build, and the three of the driver.
- `check.py image`: every file is as noted, there is no Python, and the server is the only program (`libc.so.6` can be started, too; it prints its version).
- The answers on 1×1M up to 2 048 tokens are the same as from the reference image. This is no parity run; that is building block 6.
- An image URL over `https` works (certificate accepted, name found). `example.com` answered with a page, which the server refuses as no image. An unknown name gives an error that says so.
- The tests of `vllm-sys` for the kernel libraries (15, on a card), those of `vllm-server` and `vllm-launcher`, clippy and fmt are green.

**Faults that I put in on purpose were all found:** a wrong SHA-256 in `libraries.txt` (the build stops); a changed kernel list, Python, a shell and a further file in the image; another library in place of one of the port's (the server ends and names it); a changed system library in the running container.

## 10. Start and operation against the reference

Taken over from `launch_server`, `wait_for_ready` and `smoke_test`: the checks before the start, a log file per start, the container in the background, `/health` with a time limit, the same test chat, the same kind of messages, 130 after Ctrl-C.

| | Reference | Port |
|---|---|---|
| Stopping without the menu | not possible | `--stop`, `--status` |
| What belongs to the launcher | files with process and container in `LOG_DIR` | labels on the container; no files |
| A server is running already | asks in the menu; without questions it replaces the one with the same model name | asks in the guided start, else refuses |
| Signs of a failed start | texts in the log such as `RuntimeError`, or the process is gone | the container has ended: the port's server does not go on after an error at startup |
| KV cache against the number of requests | read from the log after the start | the server checks it before it answers |
| Test chat with `VLLM_API_KEY` | sends no key, so its own server refuses it (read from the code, not run) | sends the key |
| Test chat | takes any answer | also compares the model's name, in case another server has the port |
| Memory of the cards | warns of programs with a desktop | says how much is in use, whoever uses it |
| Menu, benchmark after the start, disk KV cache | there | not taken over (decisions 3 and 6 of the plan) |

- **Two dependencies suffice:** `serde_json` and `tokio` (for the signals), both in `Cargo.lock` before. The HTTP requests are a few lines on a TCP connection. The program has 12 MB and needs no library of the host.
- **Links in a model directory** that lead elsewhere, as in the cache of `huggingface_hub`, are followed: the directories they lead to are mounted, too. A test covers this; no such checkpoint was at hand.
- **Ctrl-C reaches the launcher only,** because its `docker` calls have a process group of their own. Otherwise the `docker` call that is running would end, too.

## 11. Checks on ki-rig

With 1×1M in `fast` unless noted, port 8011, after every case no container left and 0 MiB in use on both cards:

| Case | Result |
|---|---|
| start, `--status`, second start, `--stop` | answers after 19 s; shown; refused; stopped in 1.4 s with exit code 0 |
| the cards as `1,0`, `lan`, with an API key | answers; without the key 401; the key is neither in the log nor in a command line |
| 4×262K (KV cache too small) | the server ends with 1; the launcher shows its message (876 596 of 1 048 576 tokens) |
| Ctrl-C and SIGTERM after 5 s | container removed, 130 and 143 |
| `START_TIMEOUT=4` | "no answer after START_TIMEOUT=4 s", 1 |
| container killed from outside while starting | "the server ended with exit code 137", 1 |
| launcher killed with SIGKILL while starting | `--status` shows the server, `--stop` ends it |
| another program holds 3.3 GB of card 0 | a note before the start; the server ends with "CUDA out of memory", 1 |
| wrong directory, port in use, unknown image, `LOG_DIR` that cannot be made, no Docker | refused, 1, no container made |
| guided start in a terminal | 3×300K in `fast`; then replaced by 1×1M in `safe` without drafts; "no" and Ctrl-C change nothing |

Other profiles and modes are in §14, the comparison of the answers in §15.

## 12. Tests without cards

`tests/launch.rs` starts with a `docker` that is a shell script and a server of the test: start, status and stop; the server ends, does not answer, answers nothing or with another model; `docker start` fails; image missing; port in use; an old container; a real SIGINT. Each failed start must leave no container. Together with those for the guided start they take about 2 seconds.

## 13. The N-gram table in RAM (`PLE_PLACEMENT=ram`)

**How the reference does it.** With `cpu_offload` each rank holds half of the table (9.54 GiB) in page-locked host memory. A Triton kernel on the card reads the rows of the step's token ids from there and leaves zeros for the rows of the other rank; an all-reduce of the bytes brings the halves together. The host does not wait. With `ssd` it waits for the ids, reads the rows from the checkpoint and copies them to the card.

**How the port does it.** The same, with the reference's own kernel, built ahead of time like all others:

- The kernel `_lookup_ple_embedding_from_pinned_kernel` has a single variant, the same in all six profiles. The rebuilt cubin is byte-identical to the reference's. The recordings with `ram` contain no other new variant, and what `enumerate.py` adds stays the same.
- `vllm-sys` has a new type for page-locked memory of an exact size (`HostMemory`), as in the reference's `exact_pinned.py`.
- The server takes the reference's `--engram-config`; its start message says where the table lies.

**Where the port differs:**

| | Reference | Port |
|---|---|---|
| When the rows are read | on a stream of its own, while the layer before computes | before the forward, on the stream of the step |
| Memory of the CPU's own NUMA node | chosen | left to the system; ki-rig has one node |
| Server without `--engram-config` | table in RAM | rows from the file. The launcher always names the place |
| `ram` with a table larger than the RAM that is left | tries it | the launcher refuses and names `ssd` |

**`auto`** follows `tools/ple_placement.py`: `ram` if the table leaves at least 32 GiB available. The size comes from the headers of the checkpoint and equals the reference's for both checkpoints. If another server of the launcher is stopped first, the launcher decides once more afterwards.

**Checks:**

- `tests/ngram.rs` (`vllm-model`, both cards): with the real table, the rows from RAM and from the file are the same bytes on both ranks, for 1 to 4 096 tokens, with ids at the ends of the table and of the ranks' halves and from all over it.
- **The answers do not change.** HTTP runs as in Phase 6 with DFlash2, compared with the reference's recordings, which read from the file:

| Run with `ram` | Up to 2 048 tokens | Above |
|---|---|---|
| port, 1×1M, `fast` | 32 texts, 37 with images, 25 with seed: bitwise equal | in the reference's spread |
| port, 4×262K, `fast` | the same, and 32 of the requests with several at a time | in the reference's spread |
| port, 1×1M, `normal` | 32, 37 and 25: bitwise equal | not run |
| reference, 1×1M, `fast` | 32, 37 and 25: bitwise equal | in its own spread |

  The 61 single requests, the 27 with images and the launcher's start-up checks agree in every run that has them.
- 17 faults put in on purpose, one at a time (10 in the launcher, 7 in the kernel call, the reading, the shim and the option): the tests found all of them.
- All tests of the workspace, those on the cards one at a time: 498 of 499 passed. The other one, in `failures.rs`, found the group ended as it should, but not the error message: both ranks had written to stderr at the same time, and their lines were mixed. Since then a rank writes each line in one piece (`log_line` in `vllm-sys`), a new test covers that, and `failures.rs` passes.
- The three placements through `--print-config` on ki-rig. While another server held its table there, `auto` meant `ssd`, as 32 GiB would no longer have been left.

**What it costs** (1×1M in `fast`, through launcher and image):

| | `ssd` | `ram` |
|---|---|---|
| start, checkpoint not in the page cache | 54 s | 100 s |
| start right after another one | 34 s | 51 and 65 s |
| RAM of the container | 2.9 GiB | 22 GiB |
| KV cache of the port | 1 151 542 tokens | 1 147 339 tokens |
| KV cache of the reference | 1 132 630 tokens | 1 124 224 tokens |

- **The disk decides the start time.** It is a SATA SSD with about 545 MB/s, and `ram` reads 43 GiB instead of 24. With the table in RAM, less is left for the page cache than the checkpoint has, so a second start reads part of it again. Loading the table beside the weights would not help. The reference needed 208 s for a start with `ram` (comparison run, page cache as the runs before left it).
- **The KV cache gets a little smaller** on both sides, probably because the card needs page tables for the memory of the host (inferred).
- Speed is not measured here; with `ram` that is part of building block 7.

## 14. All profiles and modes through launcher and image

**Every profile in every mode,** started with the launcher as shipped (`GPU_UTIL` of the profile, `PLE_PLACEMENT=auto`, which meant `ram` each time), test chat, `--stop`. The numbers are the tokens the KV cache holds in requests of full length; bold means refused:

| Profile | needed | `safe` | `fast` | `normal` | `aggressive` |
|---|---:|---:|---:|---:|---:|
| 1×1M | 1 048 576 | 1 159 947 | 1 147 339 | 1 141 035 | 1 134 731 |
| 2×524K | 1 048 576 | 1 067 922 | 1 054 379 | **1 042 772** | **1 036 968** |
| 3×300K | 900 000 | 951 724 | 936 206 | 924 137 | 917 241 |
| 4×262K | 1 048 576 | **920 008** | **874 926** | **886 614** | **878 265** |
| INT4 1×420K | 420 000 | 1 325 044 | 1 313 893 | 1 306 460 | 1 302 743 |
| NVFP4-KV 1×208K | 208 896 | **refused** | 208 896 | **refused** | **refused** |

- **15 of 24 start and answer,** 41 to 88 s after the command, test chat included, with the table in RAM. Each ended with exit code 0 after `--stop`.
- **Six are refused by the server because the KV cache is too small,** after 49 to 83 s, with both numbers in the message. These are the ones Phase 6 had measured ([FINDINGS-PHASE6](FINDINGS-PHASE6.md) §22.4). The table in RAM changes none of them. On 2×524K, 0.6 % (`normal`) and 1.1 % (`aggressive`) are missing.
- **Three are refused by the launcher before the start:** NVFP4-KV runs only in `fast` with drafts, as in the reference.
- **The reference refuses more** on the same cards: 2×524K in all modes and 3×300K in `normal` and `aggressive` ([FINDINGS-PHASE6](FINDINGS-PHASE6.md) §4).
- **After each of the 24** no container was left and both cards had 0 MiB in use.

## 15. Parity through launcher and image

HTTP runs as in Phase 6 with DFlash2 (`run_http.sh launcher`), compared with the reference's recordings of the same profile and mode. The KV cache had the size the server measures, not the 399 or 510 blocks of Phase 6, and the table was in RAM. The recordings read it from the file.

| Profile, mode | Texts up to 2 048 tokens | Images up to 2 048 | Sampling with seed | Single requests, without / with images | Several image chats at once |
|---|---|---|---|---|---|
| 1×1M `fast` | 32/32 | 37/37 | 25/25 | 61/61, 27/27 | – |
| 1×1M `normal` | 32/32 | 37/37 | 25/25 | 61/61, 27/27 | – |
| 1×1M `aggressive` | 32/32 | 37/37 | 25/25 | 61/61, 27/27 | – |
| 1×1M `safe` | 32/32 | 37/37 | 25/25 | 61/61, 27/27 | – |
| 2×524K `fast` | 32/32 | 37/37 | 25/25 | 61/61, 27/27 | 32/32 |
| 3×300K `fast` | 32/32 | 37/37 | 25/25 | 61/61, 27/27 | 32/32 |
| 4×262K `fast` | 32/32 | 37/37 | 25/25 | 61/61, 27/27 | 32/32 |
| NVFP4-KV `fast` | 32/32 | 40/40 | 25/25 | 61/61, 27/27 | – |

Equal means: the same token ids, top logprobs and accepted drafts, bit for bit. The checks of the reference's launcher after the start (`launcher_checks.sh`) pass in the two runs with the full set, 1×1M and INT4 in `fast`. INT4 ran with `GPU_UTIL` 0.95 like its recordings. 4×262K does not start as shipped; it ran with `--allow-tight-kv` added to the launcher's own command line.

**Where the reference scatters** (`spread.py` as in Phase 6: how often is the port farther from the runs of the reference than they are from each other):

| Run, step | Port farthest | expected | p |
|---|---:|---:|---:|
| 1×1M `fast` above 2 048 tokens, prompts | 7 of 18 | 9.0 | 0.88 |
| – prompts from the cache | 8 of 17 | 11.3 | 0.97 |
| – images | 10 of 20 | 13.3 | 0.96 |
| – images from the cache | 13 of 19 | 12.7 | 0.54 |
| 2×524K `fast` above 2 048 tokens, several image chats at once | 4 of 5 | 2.5 | 0.19 |
| 3×300K `fast`, the same | 3 of 5 | 2.5 | 0.50 |
| 4×262K `fast`, the same | 2 of 5 | 2.5 | 0.81 |
| INT4 `fast`, all lengths, prompts | 16 of 50 | 25.0 | > 0.99 |
| – prompts from the cache | 9 of 17 | 8.5 | 0.50 |
| – sampling | 14 of 25 | 12.5 | 0.35 |
| – images | 33 of 57 | 28.5 | 0.15 |
| – images from the cache | 12 of 19 | 9.5 | 0.18 |

- **INT4** repeats itself at no length, in the reference either. Of the single requests, 2 of 61 and 1 of 27 differ from all three recordings; in Phase 6 it was 4 and 1, and a run of the reference set against three others gave 3 and 0 to 2.
- **Several image chats at once** depend on what the image encoder has cached before ([FINDINGS-PHASE6](FINDINGS-PHASE6.md) §21.3, item 5). They therefore ran on servers of their own, like the recordings.
- Not run here: the long prompts on the other profiles and modes, and several requests at once without images. Phase 6 has them with the same engine.

## 16. Replacing a running server

1×1M in `fast` runs with its table in RAM; 58.3 GiB of RAM were available before, 35.9 with the server. Then 3×300K in `fast` is started on the same port:

- **Without a terminal** the launcher refuses with exit code 1 and names `--stop`. Its summary shows `auto (ssd)`, because beside the running server 32 GiB would not be left.
- **In the guided start** it shows the running server and asks. After "y" it stops the old one (exit code 0), decides again and says "PLE placement now: auto (ram)". The new server holds the table in RAM and answers after 62 s.
- `--stop` then leaves no container and 0 MiB on both cards.

## 17. From the checkout to the first chat

The quick start of [`rust/README.md`](../../rust/README.md#quick-start) ran on ki-rig in a fresh copy of the repository, step by step as written. The toolchain, the crates and the reference image were there already.

| Step | Time | Result |
|---|---:|---|
| `image/kernels.sh` | 26 min 36 s | six routes with 55 787 cubins, all byte-identical to those in use; a second call changes nothing |
| `image/build.sh` | 5 min 45 s | `check.py image`: 111 938 files as noted, no Python, one program |
| the launcher | 7 s | |
| start of 1×1M in `fast` | 68 s | test chat answered |
| chat with `curl`, `--stop` | 4 s for the stop | answered; no container left, 0 MiB on both cards |

- **New: `image/kernels.sh`.** Until now the kernels of the six routes had to be built one by one and linked. A test in `vllm-launcher` keeps its list, that of `image/build.sh` and the launcher's routes the same.
- **The server built there differs from the one in use** in 516 bytes: in the numbers that LLVM appends to the names of some symbols. All sections have the same size.

**All tests for the acceptance:** `fmt --check` and `clippy -D warnings` are clean. In one run of the whole workspace, those on the cards one at a time, 499 of 500 tests passed. The other one, `answers_of_a_server` in `vllm-media`, failed in one of its 568 cases because of the test itself: if a packed answer reaches the loader in two pieces, the image comes through without a further request, as in the reference, but the test wanted three. With the pieces forced, the old test fails and the corrected one passes; since then it has passed in six further runs. The new test of the list of kernels came after this run and passes, too.

## 18. Speed in the new image

**Result:** Launcher and image cost no speed. With the N-gram table in RAM on both sides, the port started this way reaches all host targets of [PHASE-PLAN.md](PHASE-PLAN.md) against the reference. The decode at 32 768 tokens is close to its limit: 0.991 of the reference, 0.99 is the target.

**Setup.** 1×1M in `fast` with DFlash2, `PLE_PLACEMENT=ram` on every side, 2 × RTX 2080 Ti at 260 W (approved on 2026-12-27), no other load. Six rounds, one run per side and round with the same prompts, the order changing. The sides are the reference, the port from the build tree (in the reference image, as in Phase 6) and the port as a user starts it, with `rustport-launcher` and the image `rustport:0.1.0` of §17. Both port sides are built from the same source. `run_bench.sh` has the new side `launcher` for this. Under load 249 to 253 W, 1 860 to 1 890 MHz, at most 72 °C.

**Fixed before the first run:** medians of the six rounds; launcher and image at most 1 % below the build tree and at most 1 % below the reference; the other targets as in Phase 6.

The launcher's benchmark in tokens/s:

| | Prefill 4 096 | Decode 128 | Prefill 32 768 | Decode 512 |
|---|---:|---:|---:|---:|
| Port, launcher and image | 6 257 | 419.9 | 5 685 | 411.9 |
| Port from the build tree | 6 246 | 419.9 | 5 676 | 409.6 |
| Reference | 6 157 | 422.2 | 5 644 | 415.6 |
| Launcher and image / build tree | 1.002 | 1.000 | 1.002 | 1.006 |
| Launcher and image / reference | 1.016 | 0.995 | 1.007 | 0.991 |

| | Launcher and image | Build tree | Reference | Launcher / reference | Target |
|---|---:|---:|---:|---:|---:|
| First token, 4 096 tokens (ms) | 610 | 610 | 615 | 0.993 | ≤ 1.0 |
| First token, image 448 × 224 (ms) | 83 | 83 | 121 | 0.685 | ≤ 0.8 |
| Server CPU per token, 128/2 048 (ms) | 0.5 | 0.5 | 6.9 | 0.067 | ≤ 0.5 |
| Start until `/health` (s) | 63 | 63 | 162 | 0.390 | ≤ 0.8 |
| KV cache (tokens) | 1 147 339 | 1 147 339 | 1 124 224 | 1.021 | ≥ 1.0 |
| VRAM, peak per card (MiB) | 20 851 | 20 851 | 21 377 | 0.975 | ≤ 1.0 |
| RAM of the processes (MiB) | 23 222 | 23 227 | 27 035 | 0.859 | ≤ 1.0 |

**The port from the build tree is at 0.985 in the decode at 32 768 tokens**, below the target of 0.99. It runs the same server as the image, so I looked for the reason:

- **One step more or less.** In round 5 the build tree needed 1 263 ms for the 512 tokens, the image 1 243 ms with the same prompt. The difference is one step of 19 ms, or 1.5 %. Above 2 048 tokens `persistent_topk` does not always select the same blocks, so the number of accepted drafts varies, in the reference too ([FINDINGS-PHASE6](FINDINGS-PHASE6.md) §24.3). This one round moves the median.
- **Without this effect the port is 0.8 % slower here.** The client's 32 768/512 requests report the number of steps. With the usual 66 of them the port takes 1 245.7 ms on both sides (35 requests) and the reference 1 235.8 ms (15 requests). In Phase 6, with the table in the file, the medians were 0.4 % apart.
- So the target is reached, but with little room: a single step in one of six rounds is enough to miss it. Computed afterwards, all twelve runs of the port together give 0.991.

**The reference's start is measured too slow.** In rounds 2, 5 and 6 ki-rig swapped (`sar`: 620 to 960 pages in and 1 250 to 1 710 out per second in these ten-minute intervals, almost none in the other ones of the benchmark), and the reference's first shard took 14 to 15 s; in rounds 1, 3 and 4 it was 1 to 6 s. It then needed 188 to 220 s for the start, and part of its memory lay in the swap file. In rounds 1, 3 and 4 the medians are 116 s for the reference and 61 s for the port with the launcher (0.52), and 28 823 and 23 231 MiB of RAM (0.81). The targets are reached in these rounds as well. The throughput shows no trace of it: the reference's decode at 32 768 tokens was as fast in the rounds with swapping as in round 4.

**Real texts** (`run_texts.sh` as in [FINDINGS-PHASE6](FINDINGS-PHASE6.md) §24.6, port from the build tree, table in RAM on both sides). First token in ms, median of three rounds, port / reference. "First time" is the first request with the text after the checkpoint has left the page cache:

| Text | Tokens | first time | repeated |
|---|---:|---:|---:|
| `README.md` | 4 959 | 885 / 1 305 | 817 / 830 |
| `README.zh-CN.md` | 6 650 | 1 114 / 1 293 | 1 104 / 1 118 |
| `PHASENPLAN.md` (German) | 3 917 | 613 / 786 | 613 / 623 |
| `CHANGELOG.md` | 4 201 | 676 / 712 | 678 / 688 |
| `LICENSE` | 2 333 | 355 / 444 | 354 / 383 |
| `launcher.sh` | 3 985 | 627 / 656 | 627 / 638 |
| `profile_request.py` | 2 863 | 460 / 483 | 444 / 456 |
| `gdn.rs` | 3 665 | 573 / 599 | 574 / 586 |

- The port is faster for every text, by 4 to 32 % the first time and by 1 to 8 % afterwards.
- ki-rig swapped here as well, in the interval that has the reference's first two rounds. Its three rounds agree within 2 %, but its values for the first time may be too high. The repeated requests are the safer comparison.
- With the table in RAM a new text no longer waits for the disk. In Phase 6, with the table in the file, the port's first request with these texts took 732 to 1 684 ms. That was another day, so the comparison is only a rough one.

**Not measured:** the other five profiles and the other modes through launcher and image. Their parity runs (§15) use the same server and the same kernels as in Phase 6.

## 19. Acceptance

The user accepted Phase 7 on 2026-12-27, knowing the values of §18 and the comparison with the original assignment in §20.

The criteria from [PLAN-PHASE7](PLAN-PHASE7.md) §5 against the evidence:

| Criterion | Result | Evidence |
|---|---|---|
| `cargo clippy -- -D warnings`, `cargo fmt --check`, `cargo test` | met: clean; 499 of 500 tests in one run, the last one after the correction of the test itself | §17 |
| No `todo!`, `unimplemented!` or stub | met: no hits in `rust/crates` | search on 2026-12-27 |
| Every derived setting of the six profiles in all modes is the same, or listed with its reason | met | §5, §6 |
| Every key is used, accepted as without effect, or refused | met | §4, §5, [LAUNCHER.md](LAUNCHER.md) |
| No Python in launcher and container | met: one static program; the image holds the server and no Python | §9, §17 |
| One command starts, one stops; no container left, memory of the cards free | met in the 15 combinations of profile and mode that start, and in the quick start; nothing is left after the nine refused ones either | §14, §17 |
| Parity through launcher and image: up to 2 048 tokens bitwise equal, INT4 within the spread | met on 1×1M in all four modes and on the other five profiles in `fast` | §15 |
| `profiles/` and `launcher.sh` unchanged | met: no difference to the fork point v0.3.6; `tools/` and `docker/` are unchanged, too | `git diff` on 2026-12-27 |
| Launcher and image cost no speed; with `ram` the host targets against the reference | met; the decode at 32 768 tokens narrowly, 0.991 | §18 |

**What remains open:**

- **TP4 with DCP2** (part E of Phase 6), only at the user's request. Nothing is validated on 2 × T10 and 4 × T10.
- **4×262K does not start as shipped** on 2 × 2080 Ti, 2×524K only in `safe` and `fast`: the KV cache does not hold all requests at full length. The launcher or the server says so.
- **Agreed for afterwards:** a status page, see [PHASE-PLAN.md](PHASE-PLAN.md).
- The branches of the port are not pushed.

## 20. The original assignment against the state

§19 checks the criteria of Phase 7. This section checks the assignment of 2026-12-19 itself, with the decisions the user has taken since.

| Goal of the assignment | State | Reason and evidence |
|---|---|---|
| Own runtime in Rust, no Python at run time | **met** | §9, §17. Building the kernels still needs Python in the reference image (deviation A5 of [PHASE-PLAN.md](PHASE-PLAN.md)) |
| Same results as the reference on the validated routes | **met on 6 of 12 Qwen4 profiles**, two of them on 2080 Ti instead of T10 | up to 2 048 tokens bitwise, above that and for INT4 within the reference's own spread (deviation A6), [STATUS.md](STATUS.md) |
| At least 300 % of the reference's throughput | **not met, replaced on 2026-12-19** | with the same kernels at most 1.09 times is possible in decode, measured ([INVENTORY.md](INVENTORY.md)). New goal: level with the reference, since 2026-12-23 at most 1 % below, plus the host targets |
| – level with the reference | **met**, in `fast` the decode is 0.1 to 0.9 % below, the prefill 0.6 % below to 1.6 % above | [FINDINGS-PHASE6](FINDINGS-PHASE6.md) §24.3, §18. In `normal` the decode is 1.32 to 1.37 times as fast, in `safe` 3.35 to 3.42 times |
| – host targets | **met**, except for the first token after an image outside `fast`: 0.81 to 0.82 instead of 0.8, accepted on 2026-12-27 | [FINDINGS-PHASE6](FINDINGS-PHASE6.md) §24.7 |
| HTTP server: chat, completions, streaming, models, health | **met** | [FINDINGS-PHASE5](FINDINGS-PHASE5.md) |
| Scheduler, continuous batching, tokenizer, chat templates, sampling, stop criteria | **met** | [FINDINGS-PHASE5](FINDINGS-PHASE5.md), [FINDINGS-PHASE3](FINDINGS-PHASE3.md) |
| The models documented in the README | **12 of 65 profiles** of the tag in scope, 6 validated | the user chose Qwen4-35B-A3B first; the others were neither started nor dropped by a decision |
| Weights FP8, NVFP4, INT4 | **NVFP4 and INT4 met; FP8 built, not validated** | the FP8 profiles need four cards, the checkpoint was not downloaded |
| KV cache with FP8 and INT8 (TurboQuant) | **FP8 met, TurboQuant not built** | no Qwen4 profile uses it; five profiles of Qwen3.8-27B do. In addition the port has NVFP4 KV |
| Tensor parallelism over 2 and 4 cards | **2 met; 4 built, not validated and not startable** | simulated on two cards only; server and launcher have no route for four cards (part E of Phase 6) |
| Speculative decoding MTP/DFlash2 where the reference uses it | **DFlash2 met, MTP not built** | all Qwen4 profiles use DFlash2; MTP belongs to 13 profiles of Qwen3.8-27B |
| Launcher with four modes and the six variables | **met**, `TP_SIZE` only with 2 | [LAUNCHER.md](LAUNCHER.md) |
| Migration of `build.sh` and `launcher.sh` | **replaced** by programs of the port; both files are unchanged | decisions 1 and 2 of [PLAN-PHASE7](PLAN-PHASE7.md) §8 |
| Kernels stay CUDA/C++, Triton kernels not replaced silently | **met**: built ahead of time from the reference's own sources | [ARCHITECTURE.md](ARCHITECTURE.md), `rust/kernels-aot` |
| `unsafe` only in the FFI layer, with SAFETY comments | **met**: none outside `vllm-sys`; clippy denies blocks without a comment | search on 2026-12-27 |
| Phase 2 on a single card | **replaced** by two cards: the model does not fit on one | deviation A1 |

**So the project as decided since 2026-12-19 is complete for Qwen4 on two cards. The assignment as first written is not:** missing are the other model families with MTP and TurboQuant, a validated run on four cards, FP8 weights with a real checkpoint and any run on a T10.
