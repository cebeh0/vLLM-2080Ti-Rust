#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# From a machine with two connected RTX 2080 Ti of 22 GB to the running server:
#
#   curl -fsSL https://raw.githubusercontent.com/cebeh0/vLLM-2080Ti-Rust/main/rust/setup.sh | bash
#   curl -fsSL https://raw.githubusercontent.com/cebeh0/vLLM-2080Ti-Rust/main/rust/setup.sh | bash -s -- --check
#
# or rust/setup.sh in a checkout. It does the steps of the quick start in
# rust/README.md: checks the machine, asks for the model, fetches what is
# missing, builds the kernels, the runtime image and the launcher, and starts
# the server. What is there already is left alone, so a run that was stopped
# goes on where it was. It uses no sudo; for what the system lacks it names the
# command. Everything it downloads has a fixed version and a checksum.
#
# The runtime image it builds holds NVIDIA's CUDA libraries: it is for this
# machine, do not publish it.
set -euo pipefail

usage() {
    cat <<'EOF'
usage: setup.sh [OPTION...]

  --check            only checks the machine, changes nothing
  --model NAME       qwen4 (Qwen4-35B-A3B) or muse (Muse Glimmer 1.5 30B); asks without it
  --route NAME       the profile: fp8kv1x (default), fp8kv2x, fp8kv3x, nvfp4kv1x or nvfp4kv2x for
                     qwen4, muse for muse
  --model-dir DIR    the checkpoint; without it the setup asks, or downloads it
  --draft-dir DIR    the DFlash2 draft model, likewise
  --home DIR         where everything goes (default: ~/rustport)
  --yes              asks nothing: takes the defaults and downloads what is missing
  --no-start         builds everything, but does not start the server
EOF
}

# What it fetches. The image is named by its digest, so it is always the same.
REPOSITORY=${RUSTPORT_REPOSITORY:-https://github.com/cebeh0/vLLM-2080Ti-Rust.git}
BRANCH=${RUSTPORT_BRANCH:-main}
PUBLISHED=ghcr.io/weicj/vllm-2080ti-definitive
# The names the build scripts expect, or those of their variables.
REFERENCE=${RUSTPORT_IMAGE:-vllm-2080ti:0.3.5-post8-vllm0.34.0}
REFERENCE_DIGEST=sha256:17cfa8b05e53894943d7bec549c628661cf3faf3ba374a946149c88035568dbc
ORDERED=${RUSTPORT_IMAGE_MUSE:-vllm-2080ti-ordered:0.3.8-vllm0.34.0}
REFERENCE_MUSE=${ORDERED/-ordered:/:}
REFERENCE_MUSE_DIGEST=sha256:331df5d2a17b4950e986e4ecec307f5fff34961ec3447b1fb599ed2437b123eb
RUST=1.100.1
RUSTUP=1.29.4
RUSTUP_SHA256=dd881cd289f588cae10e098b675fe77e2dc66cba7246a2ef2381f33a0f363c13
CMAKE='cmake==3.31.10 --hash=sha256:2f766bb46367e5e0559fa33184653754bce044583a06014dcaebf8e6dff8a1f1'
# CUDA 13.0 needs it.
DRIVER=580

say() { printf '%s\n' "$*"; }
die() {
    printf '\n%s\n' "$*" >&2
    exit 1
}

# ask QUESTION DEFAULT: the answer. Under `curl | bash` standard input is this
# script, so it reads from the terminal.
ask() {
    local answer=
    if (( ! yes )); then
        printf '%s%s: ' "$1" "${2:+ [$2]}" >/dev/tty
        IFS= read -r answer </dev/tty || die "No answer."
    fi
    printf '%s' "${answer:-$2}"
}

# step TITLE COMMAND...: the command's output goes to the log.
step() {
    local title=$1 start=$SECONDS
    shift
    printf '%-58s' "$title"
    printf '\n=== %s\n' "$title" >>"$log"
    if "$@" >>"$log" 2>&1 </dev/null; then
        printf ' done, %d:%02d min\n' $(((SECONDS - start) / 60)) $(((SECONDS - start) % 60))
    else
        printf ' FAILED\n\n' >&2
        tail -n 25 "$log" >&2
        die "The whole log is $log. Another run goes on from here."
    fi
}

# free_gb PATH: free space where PATH is or will be.
free_gb() {
    local at=$1
    while [[ ! -e $at ]]; do at=$(dirname "$at"); done
    df -PB1G "$at" | awk 'NR == 2 { print $4 }'
}
device_of() {
    local at=$1
    while [[ ! -e $at ]]; do at=$(dirname "$at"); done
    df -PB1G "$at" | awk 'NR == 2 { print $1 }'
}
has_image() { docker image inspect "$1" >/dev/null 2>&1; }

problems=()
# problem WHAT HOW: something the user has to mend.
problem() { problems+=("$1"$'\n'"    $2"); }

check_machine() {
    local tool
    [[ $(uname -sm) == "Linux x86_64" ]] || problem "This is $(uname -sm)." "The port runs on Linux on x86_64 only."
    for tool in curl git tar sha256sum awk; do
        command -v "$tool" >/dev/null || problem "$tool is missing." "sudo apt install $tool, or your distribution's command"
    done
    check_cards
    check_docker
}

check_cards() {
    if ! command -v nvidia-smi >/dev/null; then
        problem "nvidia-smi is missing, so there is no NVIDIA driver." "Install driver $DRIVER or later; on Ubuntu: sudo ubuntu-drivers install"
        return
    fi
    local list index name memory version driver=
    if ! list=$(nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader,nounits 2>&1); then
        problem "nvidia-smi fails: $(head -n 1 <<<"$list")" "The driver does not reach the cards. After an update of the driver a reboot helps."
        return
    fi
    cards=()
    while IFS=, read -r index name memory version; do
        [[ $name == *"2080 Ti"* ]] || continue
        (( memory > 21000 )) || { small=1; continue; }
        cards+=("${index// /}")
        driver=${version// /}
    done <<<"$list"
    if (( ${#cards[@]} < 2 )); then
        problem "Two RTX 2080 Ti with 22 GB each are needed, here are ${#cards[@]}." "The port runs on nothing else${small:+; a 2080 Ti with 11 GB is too small}."
        return
    fi
    cards=("${cards[@]:0:2}")
    say "  cards ${cards[0]} and ${cards[1]}, driver $driver"
    (( ${driver%%.*} >= DRIVER )) || problem "The driver $driver is too old." "CUDA 13.0 needs $DRIVER or later; on Ubuntu: sudo ubuntu-drivers install"
    local way peer
    for way in r w; do
        # The row of the first card, the column of the second one.
        peer=$(nvidia-smi topo -p2p $way 2>/dev/null | awk -v row="GPU${cards[0]}" -v column=$((cards[1] + 2)) '$1 == row && /[[:space:]]X([[:space:]]|$)/ { print $column }') || true
        [[ $peer == OK ]] && continue
        problem "The cards cannot reach each other's memory (nvidia-smi topo -p2p $way: ${peer:-no answer})." "The port has only been run with an NVLink bridge between them."
        break
    done
}

check_docker() {
    if ! command -v docker >/dev/null; then
        problem "Docker is missing." "https://docs.docker.com/engine/install/"
        return
    fi
    local said
    if ! said=$(docker info --format '{{json .Runtimes}}' 2>&1); then
        if [[ $said == *"permission denied"* ]]; then
            problem "You may not use Docker." "sudo usermod -aG docker $(id -un), then log in again"
        else
            problem "Docker does not answer: $(tail -n 1 <<<"$said")" "sudo systemctl start docker"
        fi
        return
    fi
    say "  Docker $(docker version --format '{{.Server.Version}}')"
    [[ $said == *'"nvidia"'* ]] || problem "Docker has no NVIDIA runtime." \
        "Install nvidia-container-toolkit (https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html), then: sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker"
}

report() {
    (( ${#problems[@]} )) || return 0
    say
    say "What has to be mended first:"
    printf '  - %s\n' "${problems[@]}"
    exit 1
}

# find_checkout: the repository this script lies in, or the one it fetches.
find_checkout() {
    local script=${BASH_SOURCE[0]:-}
    if [[ -f $script && -f $(dirname "$script")/image/kernels.sh ]]; then
        repository=$(cd "$(dirname "$script")/.." && pwd)
    else
        repository=$home/vLLM-2080Ti-Rust
    fi
}
fetch_checkout() {
    rm -rf "$repository.part" &&
        git clone --quiet --depth 1 --branch "$BRANCH" "$REPOSITORY" "$repository.part" &&
        mv "$repository.part" "$repository"
}

choose_model() {
    if [[ -n $route && -z $model ]]; then
        [[ $route == muse ]] && model=muse || model=qwen4
    fi
    if [[ -z $model ]]; then
        if (( ! yes )); then
            say
            say "The models:"
            say "  1) Qwen4-35B-A3B          text and images, up to 1M tokens; checkpoint 48 GB"
            say "  2) Muse Glimmer 1.5 30B   text and images, up to 1M tokens; checkpoint 17 GB"
        fi
        case $(ask "Number" 1) in
            1) model=qwen4 ;;
            2) model=muse ;;
            *) die "1 or 2." ;;
        esac
    fi
    case $model in
        qwen4) route=${route:-fp8kv1x} list=qwen4 draft_list=qwen4-draft name="Qwen4-35B-A3B" ;;
        muse) route=${route:-muse} list=muse draft_list=muse-draft name="Muse Glimmer 1.5 30B" ;;
        *) die "--model $model: qwen4 or muse." ;;
    esac
    # As in vllm-launcher/src/routes.rs. Those that do not start on these cards
    # or need another checkpoint are for rust/image/kernels.sh.
    case $model:$route in
        qwen4:fp8kv1x) profile=qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-1x1M-text-image ;;
        qwen4:fp8kv2x) profile=qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-2x524K-text-image ;;
        qwen4:fp8kv3x) profile=qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-3x300K-text-image ;;
        qwen4:nvfp4kv1x) profile=qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-nvfp4kv-1x1M-text-image ;;
        qwen4:nvfp4kv2x) profile=qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-nvfp4kv-2x524K-text-image ;;
        muse:muse) profile=muse15-30b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-1x1M-text-image ;;
        *) die "--route $route does not go with $name (setup.sh --help)." ;;
    esac
}

# The lists rust/models/NAME.txt: "# URL", then "HASH SIZE FILE" per file. HASH
# is sha256:... or, for the small files, git:... as the repository names them.
list_url() { sed -n 's/^# \(https:.*\)$/\1/p' "$repository/rust/models/$1.txt"; }
list_gb() { awk '!/^#/ { all += $2 } END { gb = int(all / 1e9 + 0.5); print gb ? gb : 1 }' "$repository/rust/models/$1.txt"; }

# choose_directory OPTION LIST WHAT: sets chosen, and downloads+=(LIST) if it has to be fetched.
choose_directory() {
    local given=$1 list=$2 what=$3 url answer
    url=$(list_url "$list")
    chosen=$home/models/$(sed 's#^https://[^/]*/[^/]*/\([^/]*\)/.*#\1#' <<<"$url")
    if [[ -z $given ]]; then
        if [[ -e $chosen/.complete ]]; then
            say "  $what: $chosen"
            return
        fi
        say
        say "$what: a directory you have, or Enter to download"
        say "  ${url%/resolve/*} ($(list_gb "$list") GB)"
        answer=$(ask "Directory" "")
        if [[ -z $answer ]]; then
            downloads+=("$list")
            return
        fi
        given=${answer/#\~/$HOME}
        if ! goes_with "$list" "$given"; then
            choose_directory "" "$list" "$what"
            return
        fi
    fi
    goes_with "$list" "$given" || exit 1
    chosen=$(cd "$given" && pwd)
}

# goes_with LIST DIRECTORY: whether that model lies there. The launcher looks
# more closely, but only after everything is built.
goes_with() {
    local config wanted
    if [[ ! -f $2/config.json ]]; then
        say "  $2: no config.json, so no model." >&2
        return 1
    fi
    config=$(tr -d ' \n\r\t' <"$2/config.json")
    case $1 in
        qwen4) wanted='"model_type":"qwen4_moe" "quant_method":"modelopt"' ;;
        qwen4-draft) wanted='"DFlash2DraftModel" "hidden_size":2048' ;;
        muse) wanted='"model_type":"muse_glimmer" "quant_method":"modelopt"' ;;
        muse-draft) wanted='"DFlash2DraftModel" "hidden_size":6656' ;;
    esac
    for wanted in $wanted; do
        [[ $config == *"$wanted"* ]] || {
            say "  $2: not the model that is needed, its config.json has no $wanted." >&2
            return 1
        }
    done
}

# is_whole FILE HASH SIZE
is_whole() {
    [[ -f $1 && $(stat -c %s "$1") == "$3" ]] || return 1
    case $2 in
        sha256:*) [[ $(sha256sum "$1" | cut -d ' ' -f 1) == "${2#*:}" ]] ;;
        git:*) [[ $({ printf 'blob %s\0' "$3" && cat "$1"; } | sha1sum | cut -d ' ' -f 1) == "${2#*:}" ]] ;;
        *) return 1 ;;
    esac
}

# download LIST DIRECTORY: whole files stay, a part of one is continued.
download() {
    local url hash size file
    local -a progress
    url=$(list_url "$1")
    mkdir -p "$2"
    while read -r hash size file; do
        [[ $hash != "#" ]] || continue
        if [[ -e $2/$file ]]; then
            ! is_whole "$2/$file" "$hash" "$size" || continue
            rm "$2/$file"
        fi
        mkdir -p "$(dirname "$2/$file")"
        progress=(-sS)
        if (( size >= 1000000 )); then
            say "  $file, $((size / 1000000)) MB"
            progress=(--progress-bar)
        fi
        # A part that is as long as the file has all of it, or is damaged.
        if [[ ! -f $2/$file.part || $(stat -c %s "$2/$file.part") -lt $size ]]; then
            curl -fL "${progress[@]}" --retry 8 --retry-delay 5 --retry-all-errors -C - \
                -o "$2/$file.part" "$url/$file" </dev/null || die "$url/$file: not loaded. Another run goes on from here."
        fi
        if ! is_whole "$2/$file.part" "$hash" "$size"; then
            rm "$2/$file.part"
            die "$file: the checksum is wrong, so the file was removed. Another run loads it again."
        fi
        mv "$2/$file.part" "$2/$file"
    done <"$repository/rust/models/$1.txt"
    touch "$2/.complete"
}

# get_image NAME DIGEST
get_image() {
    has_image "$1" && return
    say "The original's image $PUBLISHED@$2"
    docker pull "$PUBLISHED@$2" </dev/null || die "docker pull failed. Another run goes on from here."
    docker tag "$PUBLISHED@$2" "$1"
}

get_rust() {
    local tools=$home/toolchain
    mkdir -p "$tools" &&
        curl -fsSL --retry 5 -o "$tools/rustup-init" \
            "https://static.rust-lang.org/rustup/archive/$RUSTUP/x86_64-unknown-linux-gnu/rustup-init" &&
        echo "$RUSTUP_SHA256  $tools/rustup-init" | sha256sum -c - &&
        chmod +x "$tools/rustup-init" &&
        RUSTUP_HOME=$tools/rustup CARGO_HOME=$tools/cargo "$tools/rustup-init" -y --no-modify-path \
            --profile minimal --default-toolchain "$RUST" &&
        rm "$tools/rustup-init"
}
get_cmake() {
    echo "$CMAKE" >"$home/toolchain/cmake.txt" &&
        docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$home/toolchain:/toolchain" \
            --entrypoint pip "$REFERENCE" install --no-cache-dir --no-deps --only-binary :all: \
            --require-hashes --target /toolchain/py -r /toolchain/cmake.txt
}

# Kernels stay until an update of the repository brings another recipe for them.
# Those without a note of theirs were not built here and are left alone.
get_kernels() {
    local recipe built=$home/kernels/$route
    recipe=$(git rev-parse --verify --quiet "HEAD:rust/kernels-aot/routes/$profile") || recipe=unknown
    if [[ -f $built.recipe && $(<"$built.recipe") != "$recipe" ]]; then
        rm -r "$built" "$built.recipe"
    fi
    if [[ -e $built ]]; then return; fi
    step "The kernels of $route, about 5 minutes" rust/image/kernels.sh "$home/kernels" "$route"
    echo "$recipe" >"$built.recipe"
}

# The runtime image is up to date if it was built from this checkout with this route.
has_runtime() {
    local labels
    labels=$(docker image inspect --format '{{index .Config.Labels "rustport.revision"}} {{index .Config.Labels "rustport.routes"}} ' "$runtime" 2>/dev/null) || return 1
    [[ $labels == "$revision "* && $labels == *" $route "* && $revision != *-dirty && $revision != unknown ]]
}

main() {
    local yes=0 check=0 start=1 model='' route='' model_dir='' draft_dir='' home=$HOME/rustport
    local small='' list draft_list name profile repository chosen log runtime revision
    local -a cards=() downloads=()
    while (( $# )); do
        case $1 in
            --check) check=1 ;;
            --yes) yes=1 ;;
            --no-start) start=0 ;;
            --model | --route | --model-dir | --draft-dir | --home)
                (( $# > 1 )) || die "$1 needs a value."
                case $1 in
                    --model) model=$2 ;;
                    --route) route=$2 ;;
                    --model-dir) model_dir=$2 ;;
                    --draft-dir) draft_dir=$2 ;;
                    --home) home=$2 ;;
                esac
                shift
                ;;
            --help | -h) usage; return ;;
            *) usage >&2; return 64 ;;
        esac
        shift
    done
    [[ $home == /* ]] || home=$PWD/$home

    say "vLLM 2080 Ti Rust: setup"
    say
    say "The machine:"
    check_machine
    report
    if (( check )); then
        say
        say "Everything the setup needs is there. Free: $(free_gb "$home") GB in $home."
        return
    fi
    if (( ! yes )) && ! { : >/dev/tty; } 2>/dev/null; then
        die "There is no terminal to ask on. --yes takes the defaults, --help names the options."
    fi

    mkdir -p "$home/log"
    log=$home/log/setup-$(date +%Y%m%d-%H%M%S).log
    : >"$log"
    find_checkout
    if [[ ! -e $repository ]]; then
        say
        step "Fetching the port into $repository" fetch_checkout
    fi

    choose_model
    choose_directory "$model_dir" "$list" "The checkpoint of $name"
    model_dir=$chosen
    choose_directory "$draft_dir" "$draft_list" "Its DFlash2 draft model"
    draft_dir=$chosen

    plan
    build
    (( start )) || { say; say "Not started, as asked. The command:"; say "  $(start_command)"; return; }
    launch
}

# What is about to happen, and whether there is room for it.
plan() {
    local list
    # In GB, as measured; Docker's part and the rest may lie on two disks.
    local in_docker=0 in_home=0 fetched=0 building=0
    if ! has_image "$REFERENCE"; then in_docker=37 fetched=10; fi
    if [[ $model == muse ]] && ! has_image "$ORDERED" && ! has_image "$REFERENCE_MUSE"; then in_docker=$((in_docker + 1)); fi
    runtime=rustport:$(sed -n 's/^version = "\(.*\)"$/\1/p' "$repository/rust/Cargo.toml" | head -n 1)
    revision=$(git -C "$repository" describe --always --abbrev=40 --exclude '*' --dirty 2>/dev/null || echo unknown)
    has_image "$runtime" || in_docker=$((in_docker + 8))
    if [[ ! -e $home/kernels/$route ]] || ! has_runtime; then building=1; fi
    [[ -x $home/toolchain/cargo/bin/cargo ]] || { in_home=$((in_home + 1)) fetched=$((fetched + 1)); }
    [[ -d $repository/rust/target/release ]] || in_home=$((in_home + 2))
    for list in "${downloads[@]}"; do
        in_home=$((in_home + $(list_gb "$list")))
        fetched=$((fetched + $(list_gb "$list")))
    done

    say
    say "The plan:"
    say "  model     $name, $model_dir"
    say "  profile   $profile"
    if (( fetched )); then say "  download  about $fetched GB"; else say "  download  nothing large"; fi
    if (( in_docker + in_home )); then say "  disk      about $in_docker GB for Docker, $in_home GB in $home"; fi
    if (( building )); then say "  time      about 15 minutes of building"; else say "  time      nothing to build"; fi
    local docker_root
    docker_root=$(docker info --format '{{.DockerRootDir}}')
    if [[ $(device_of "$docker_root") == "$(device_of "$home")" ]]; then
        in_home=$((in_home + in_docker)) in_docker=0
    fi
    (( $(free_gb "$home") > in_home )) || die "$home has $(free_gb "$home") GB free, needed are $in_home GB."
    (( in_docker == 0 || $(free_gb "$docker_root") > in_docker )) || die "$docker_root has $(free_gb "$docker_root") GB free, needed are $in_docker GB."
    [[ $(ask "Go on?" y) == [yY]* ]] || die "Stopped. Nothing was downloaded or built but the port's repository."
    say
}

build() {
    local tools=$home/toolchain list cores memory
    for list in "${downloads[@]}"; do
        say "Downloading, with checksums:"
        if [[ $list == "$draft_list" ]]; then download "$list" "$draft_dir"; else download "$list" "$model_dir"; fi
    done
    get_image "$REFERENCE" "$REFERENCE_DIGEST"
    if [[ $model == muse ]] && ! has_image "$ORDERED"; then
        get_image "$REFERENCE_MUSE" "$REFERENCE_MUSE_DIGEST"
        step "The image that builds the kernels of Muse" "$repository/rust/parity/ordered/build.sh" "$REFERENCE_MUSE"
    fi
    [[ -x $tools/cargo/bin/cargo ]] || step "Rust $RUST, only in $home" get_rust
    [[ -x $tools/py/cmake/data/bin/cmake ]] || step "CMake, likewise" get_cmake

    # A compiler for the cards takes up to 3 GB.
    cores=$(nproc)
    memory=$(awk '/^MemAvailable/ { print int($2 / 3000000) }' /proc/meminfo)
    export RUSTPORT_JOBS=$((memory < 1 ? 1 : memory < cores ? memory : cores))
    export RUSTPORT_TOOLCHAIN=$tools RUSTPORT_GPUS=none RUSTPORT_IMAGE=$REFERENCE RUSTPORT_IMAGE_MUSE=$ORDERED
    cd "$repository"
    step "The packages of the port" rust/scripts/cargo-in-reference.sh fetch --locked
    get_kernels
    has_runtime || step "The server and its image, about 10 minutes" rust/image/build.sh "$home/kernels"
    step "The launcher" rust/scripts/cargo-in-reference.sh rustc -p vllm-launcher --release --locked \
        --bin rustport-launcher -- -C target-feature=+crt-static
}

start_command() {
    local word
    for word in "$repository/rust/target/release/rustport-launcher" --model-dir "$model_dir" \
        --speculative-model "$draft_dir" --profile "$profile" --gpu-devices "${cards[0]},${cards[1]}" \
        --served-name "$model" --enable-auto-tool-choice; do
        # %q would quote the comma, too.
        if [[ $word =~ ^[a-zA-Z0-9_./,-]+$ ]]; then printf '%s ' "$word"; else printf '%q ' "$word"; fi
    done
}

launch() {
    local -a command
    eval "command=($(start_command))"
    say
    say "Starting the server; the first start reads the checkpoint from the disk."
    unset RUSTPORT_GPUS RUSTPORT_JOBS
    "${command[@]}" --non-interactive </dev/null || die "The server did not start. The command was:
  $(start_command)"
    cat <<EOF

The server answers on this machine at http://127.0.0.1:8000/v1, the status page is
http://127.0.0.1:8000/dashboard. A first question:

  curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \\
      -d '{"model":"$model","messages":[{"role":"user","content":"What is the capital of France?"}]}'

To stop it, and to start it again:

  $(printf %q "$repository/rust/target/release/rustport-launcher") --stop
  $(start_command)
EOF
}

# The last line: a script that was cut off while loading does nothing.
main "$@"
