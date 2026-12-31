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
# goes on where it was. What the system itself lacks, from git to the driver, it
# installs on Ubuntu, with sudo, but only after it has shown the commands and got
# a yes. Everything else it downloads has a fixed version and a checksum.
#
# The runtime image it builds holds NVIDIA's CUDA libraries: it is for this
# machine, do not publish it.
set -euo pipefail

usage() {
    cat <<'EOF'
usage: setup.sh [OPTION...]

  --check            only checks the machine, changes nothing
  --install          installs what the system lacks (driver, Docker, NVIDIA runtime, git) without
                     asking first; needs sudo, and works on Ubuntu only
  --model NAME       qwen4 (Qwen4-35B-A3B) or muse (Muse Glimmer 1.5 30B); asks without it
  --route NAME       the profile: fp8kv1x (default), fp8kv2x, fp8kv3x, nvfp4kv1x or nvfp4kv2x for
                     qwen4; muse (NVFP4 weights, default) or museint4 (INT4 weights) for muse
  --model-dir DIR    the checkpoint; without it the setup asks, or downloads it
  --draft-dir DIR    the DFlash2 draft model, likewise
  --home DIR         where everything goes (default: ~/rustport)
  --yes              asks nothing: takes the defaults and downloads what is missing, but installs
                     nothing into the system without --install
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
TOOLKIT=https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html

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
has_terminal() { { : >/dev/tty; } 2>/dev/null; }
open_log() {
    [[ -z $log ]] || return 0
    mkdir -p "$home/log"
    log=$home/log/setup-$(date +%Y%m%d-%H%M%S).log
    : >"$log"
}

# The machine as it is. rust/scripts/test_setup.py puts others in its place.
has() { command -v "$1" >/dev/null; }
# ubuntu: the name of this Ubuntu in the package sources. Empty on other systems,
# and under WSL, where the driver belongs to Windows.
ubuntu() { (. /etc/os-release && [[ $ID == ubuntu && $(uname -r) != *icrosoft* ]] && printf '%s' "$VERSION_CODENAME") 2>/dev/null || true; }
# cards_on_bus: how many 2080 Ti there are, also without a driver.
cards_on_bus() {
    local device count=0
    for device in /sys/bus/pci/devices/*; do
        if [[ $(cat "$device/vendor" "$device/device" 2>/dev/null) == 0x10de$'\n'0x1e0[47] ]]; then count=$((count + 1)); fi
    done
    printf '%s' "$count"
}
in_docker_group() { [[ " $(id -nG "$(id -un)") " == *" docker "* ]]; }
has_runtime_set_up() { has nvidia-ctk && grep -qs '"nvidia"' /etc/docker/daemon.json; }
docker_is_snap() { [[ $(readlink -f "$(command -v docker)") == */snap ]]; }
# knows PACKAGE: whether a source of packages has it already. "show" would also
# find names that other packages only mention.
knows() { [[ $(LC_ALL=C apt-cache policy "$1" 2>/dev/null) == *"Candidate: "[0-9]* ]]; }

# What the check finds: problems are for the user to mend. What is lacking the
# setup can install; wanted has a word for each, which plan_installation reads.
problems=() lacking=() wanted=' '
# problem WHAT HOW
problem() { problems+=("$1"$'\n'"    $2"); }
# lack WORD WHAT HOW: it is a problem where the setup cannot install it.
lack() {
    if [[ -n $codename ]]; then
        lacking+=("$2")
        wanted+="$1 "
    else
        problem "$2" "$3"
    fi
}
wants() { [[ $wanted == *" $1 "* ]]; }

check_machine() {
    local tool package
    problems=() lacking=() wanted=' ' regroup=0
    codename=$(ubuntu)
    [[ $(uname -sm) == "Linux x86_64" ]] || problem "This is $(uname -sm)." "The port runs on Linux on x86_64 only."
    for tool in curl git tar sha256sum:coreutils awk:mawk; do
        package=${tool#*:} tool=${tool%:*}
        has "$tool" || lack "package:$package" "$tool is missing." "sudo apt install $package, or your distribution's command"
    done
    check_cards
    check_docker
}

check_cards() {
    if ! has nvidia-smi; then
        local found
        found=$(cards_on_bus)
        if (( found < 2 )); then
            problem "Two RTX 2080 Ti with 22 GB each are needed, here are $found." "The port runs on nothing else."
        else
            lack driver "There is no NVIDIA driver." "Install driver $DRIVER or later."
        fi
        return
    fi
    local list index name memory version driver=
    if ! list=$(nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader,nounits 2>&1); then
        problem "nvidia-smi fails: $(head -n 1 <<<"$list")" "The driver does not reach the cards. After it was installed or updated it needs a reboot: sudo reboot"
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
    (( ${driver%%.*} >= DRIVER )) || lack driver "The driver $driver is too old, CUDA 13.0 needs $DRIVER or later." "Update the driver."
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
    local said
    if ! has docker; then
        lack docker "Docker is missing." "https://docs.docker.com/engine/install/"
    elif said=$(docker info --format '{{json .Runtimes}}' 2>&1); then
        say "  Docker $(docker version --format '{{.Server.Version}}')"
        [[ $said != *'"nvidia"'* ]] || return 0
    else
        if [[ $said != *"permission denied"* ]]; then
            lack service "Docker does not answer: $(tail -n 1 <<<"$said")" "sudo systemctl start docker"
        elif ! in_docker_group; then
            lack group "You may not use Docker." "sudo usermod -aG docker $(id -un), then log in again"
        elif has sg && [[ -z ${RUSTPORT_REGROUPED:-} ]]; then
            regroup=1
        else
            problem "You are in the group docker, but this session is not yet." "Log in again."
        fi
        # Without an answer only the files tell.
        ! has_runtime_set_up || return 0
    fi
    if has docker && docker_is_snap; then
        problem "Docker has no NVIDIA runtime, and this Docker is a snap, which the setup does not change." \
            "Use Docker's own packages instead: https://docs.docker.com/engine/install/ubuntu/"
        return
    fi
    lack runtime "Docker has no NVIDIA runtime." \
        "Install nvidia-container-toolkit ($TOOLKIT), then: sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker"
}

report() {
    (( ${#problems[@]} )) || return 0
    say
    say "What has to be mended first:"
    printf '  - %s\n' "${problems[@]}"
    if (( ${#lacking[@]} )); then
        say
        say "What the setup can install after that:"
        printf '  - %s\n' "${lacking[@]}"
    fi
    exit 1
}

# plan_installation: titles and commands, as text. The user sees just what is
# run. The sources are those that Docker and NVIDIA give for Ubuntu.
job() { titles+=("$1") commands+=("$2"); }
plan_installation() {
    local word packages='' sudo='sudo ' install
    (( EUID )) || sudo=
    # A new Ubuntu updates itself first and holds the lock meanwhile. It fails
    # rather than remove a package.
    install="${sudo}env DEBIAN_FRONTEND=noninteractive apt-get install -y --no-remove -o DPkg::Lock::Timeout=600"
    titles=() commands=()

    for word in $wanted; do
        [[ $word != package:* ]] || packages+=" ${word#*:}"
    done
    if wants driver && ! has ubuntu-drivers; then packages+=" ubuntu-drivers-common"; fi
    if wants runtime && ! has gpg; then packages+=" gnupg"; fi
    if [[ -n $packages ]] || wants driver; then job "The lists of packages" "${sudo}apt-get update"; fi
    [[ -z $packages ]] || job "Packages of Ubuntu" "$install$packages"

    if wants docker; then
        knows docker-ce || job "The source of Docker's packages" "${sudo}install -m 0755 -d /etc/apt/keyrings
${sudo}curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
${sudo}chmod a+r /etc/apt/keyrings/docker.asc
printf '%s\n' 'Types: deb' 'URIs: https://download.docker.com/linux/ubuntu' 'Suites: $codename' 'Components: stable' 'Architectures: amd64' 'Signed-By: /etc/apt/keyrings/docker.asc' | ${sudo}tee /etc/apt/sources.list.d/docker.sources"
        job "Docker" "${sudo}apt-get update
$install docker-ce docker-ce-cli containerd.io docker-buildx-plugin"
    fi
    if wants docker || wants service; then
        job "The service of Docker" "${sudo}systemctl enable --now docker"
    fi
    if wants runtime; then
        if ! has nvidia-ctk; then
            knows nvidia-container-toolkit || job "The source of NVIDIA's runtime" "curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | ${sudo}gpg --batch --yes --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
echo 'deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://nvidia.github.io/libnvidia-container/stable/deb/\$(ARCH) /' | ${sudo}tee /etc/apt/sources.list.d/nvidia-container-toolkit.list"
            job "NVIDIA's runtime" "${sudo}apt-get update
$install nvidia-container-toolkit"
        fi
        job "Docker with NVIDIA's runtime" "${sudo}nvidia-ctk runtime configure --runtime=docker
${sudo}systemctl restart docker"
    fi
    if (( EUID )) && ! in_docker_group && { wants docker || wants group; }; then
        job "Docker without sudo" "${sudo}usermod -aG docker $(printf %q "$(id -un)")"
    fi
    if wants driver; then
        # ubuntu-drivers does not say when it fails.
        job "The NVIDIA driver" "${sudo}env DEBIAN_FRONTEND=noninteractive ubuntu-drivers install
command -v nvidia-smi"
    fi
}

# Shows what is missing and how it can be installed, and does it on a yes.
install_lacking() {
    local i
    local -a titles commands
    plan_installation
    say
    say "What is missing:"
    printf '  - %s\n' "${lacking[@]}"
    say
    say "The setup can install it. These are the commands:"
    for i in "${!titles[@]}"; do
        say
        printf '# %s\n%s\n' "${titles[i]}" "${commands[i]}" | sed 's/^/  /'
    done
    say
    if [[ "${commands[*]}" == *"usermod "* ]]; then say "Members of the group docker can do everything on this machine that root can."; fi
    if wants runtime && ! wants docker; then say "Docker restarts, which stops the containers that run now."; fi
    if wants driver; then say "The driver needs a reboot afterwards."; fi
    if (( check )); then exit 1; fi
    if (( ! install )); then
        if (( yes )) || ! has_terminal; then die "Nothing was changed. With --install the setup runs them."; fi
        [[ $(ask "Run them now? y or n" n) == [yY]* ]] || die "Nothing was changed. Run them yourself, or the setup again."
    fi

    open_log
    if (( EUID )); then sudo true || die "sudo did not work, nothing was changed."; fi
    say
    for i in "${!titles[@]}"; do
        step "${titles[i]}" bash -euo pipefail -c "${commands[i]}"
    done
    if wants driver; then
        die "Installed. The driver works after a reboot:

  sudo reboot

Then run the same line again, it goes on from here."
    fi
    say
    say "The machine now:"
    check_machine
    report
    (( ${#lacking[@]} == 0 )) || die "Still: ${lacking[*]} The log is $log."
}

# go_on_in_group ARGUMENT...: who was put into the group docker belongs to it from
# the next login on. Until then sg runs the setup in it; for that it has to be a
# file.
go_on_in_group() {
    local word line=
    open_log
    get_checkout
    for word in "$repository/rust/setup.sh" "$@"; do line+="'${word//\'/\'\\\'\'}' "; done
    say
    say "This session is not in the group docker yet. The setup goes on in it:"
    say
    RUSTPORT_REGROUPED=1 exec sg docker -c "$line"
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

# get_checkout: fetches the port, or takes what is there as it is. If a version
# was asked for, that has to be it.
get_checkout() {
    find_checkout
    if [[ ! -e $repository ]]; then
        say
        step "Fetching the port into $repository" fetch_checkout
    elif [[ $BRANCH != main ]] && ! is_at "$BRANCH"; then
        die "The port is in $repository already, but not as $BRANCH. Change it there, for a version with
  git fetch --depth 1 origin tag $BRANCH && git checkout $BRANCH
and start the setup again, or take another directory with --home."
    fi
}

# is_at NAME: whether the checkout is at this tag or on this branch.
is_at() {
    local head
    head=$(git -C "$repository" rev-parse -q --verify HEAD) || return 1
    [[ $(git -C "$repository" symbolic-ref -q --short HEAD) == "$1" ||
        $(git -C "$repository" rev-parse -q --verify "refs/tags/$1^{commit}") == "$head" ]]
}

fetch_checkout() {
    rm -rf "$repository.part" &&
        git clone --quiet --depth 1 --branch "$BRANCH" "$REPOSITORY" "$repository.part" &&
        mv "$repository.part" "$repository"
}

choose_model() {
    if [[ -n $route && -z $model ]]; then
        [[ $route == muse* ]] && model=muse || model=qwen4
    fi
    if [[ -z $model ]]; then
        if (( ! yes )); then
            say
            say "The models:"
            say "  1) Qwen4-35B-A3B          text and images, up to 1M tokens; checkpoint 48 GB"
            say "  2) Muse Glimmer 1.5 30B   text and images, up to 1M tokens; checkpoint 17 GB"
            say "  3) the same with INT4     reads long prompts faster; checkpoint 16 GB"
        fi
        case $(ask "Number" 1) in
            1) model=qwen4 ;;
            2) model=muse ;;
            3) model=muse route=museint4 ;;
            *) die "1, 2 or 3." ;;
        esac
    fi
    case $model in
        qwen4) route=${route:-fp8kv1x} list=qwen4 draft_list=qwen4-draft name="Qwen4-35B-A3B" ;;
        muse) route=${route:-muse} list=muse draft_list=muse-draft name="Muse Glimmer 1.5 30B" ;;
        *) die "--model $model: qwen4 or muse." ;;
    esac
    if [[ $route == museint4 ]]; then
        list=museint4 draft_list=museint4-draft name="Muse Glimmer 1.5 30B with INT4 weights"
    fi
    # As in vllm-launcher/src/routes.rs. Those that do not start on these cards
    # or need another checkpoint are for rust/image/kernels.sh.
    case $model:$route in
        qwen4:fp8kv1x) profile=qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-1x1M-text-image ;;
        qwen4:fp8kv2x) profile=qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-2x524K-text-image ;;
        qwen4:fp8kv3x) profile=qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-3x300K-text-image ;;
        qwen4:nvfp4kv1x) profile=qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-nvfp4kv-1x1M-text-image ;;
        qwen4:nvfp4kv2x) profile=qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-nvfp4kv-2x524K-text-image ;;
        muse:muse) profile=muse15-30b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-1x1M-text-image ;;
        muse:museint4) profile=muse15-30b/int4_w4a8/2x22G/tp2/dflash2-fp8kv-1x1M-text-image ;;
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
        muse-draft) wanted='"DFlash2DraftModel" "hidden_size":6656 "quant_method":"modelopt"' ;;
        museint4) wanted='"model_type":"muse_glimmer" "quant_method":"fractional_q4"' ;;
        museint4-draft) wanted='"DFlash2DraftModel" "hidden_size":6656 "quant_method":"fractional_q4"' ;;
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
    local yes=0 check=0 install=0 start=1 model='' route='' model_dir='' draft_dir='' home=$HOME/rustport
    local small='' list draft_list name profile repository chosen log='' runtime revision
    local codename='' regroup=0
    local -a cards=() downloads=() arguments=("$@")
    while (( $# )); do
        case $1 in
            --check) check=1 ;;
            --install) install=1 ;;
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
    (( ${#lacking[@]} == 0 )) || install_lacking
    if (( check )); then
        say
        say "Everything the setup needs is there. Free: $(free_gb "$home") GB in $home."
        return
    fi
    if (( ! yes )) && ! has_terminal; then
        die "There is no terminal to ask on. --yes takes the defaults, --help names the options."
    fi
    (( ! regroup )) || go_on_in_group "${arguments[@]}"

    open_log
    get_checkout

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

# The image that builds the kernels of Muse. Those of the INT4 weights add up in
# integers, so no order of the sums has to be fixed.
muse_image() { if [[ $route == museint4 ]]; then echo "$REFERENCE_MUSE"; else echo "$ORDERED"; fi; }

# What is about to happen, and whether there is room for it.
plan() {
    local list
    # In GB, as measured; Docker's part and the rest may lie on two disks.
    local in_docker=0 in_home=0 fetched=0 building=0
    if ! has_image "$REFERENCE"; then in_docker=37 fetched=10; fi
    if [[ $model == muse ]] && ! has_image "$(muse_image)" && ! has_image "$REFERENCE_MUSE"; then in_docker=$((in_docker + 1)); fi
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
    if [[ $model == muse ]] && ! has_image "$(muse_image)"; then
        get_image "$REFERENCE_MUSE" "$REFERENCE_MUSE_DIGEST"
        [[ $route == museint4 ]] || step "The image that builds the kernels of Muse" "$repository/rust/parity/ordered/build.sh" "$REFERENCE_MUSE"
    fi
    [[ -x $tools/cargo/bin/cargo ]] || step "Rust $RUST, only in $home" get_rust
    [[ -x $tools/py/cmake/data/bin/cmake ]] || step "CMake, likewise" get_cmake

    # A compiler for the cards takes up to 3 GB.
    cores=$(nproc)
    memory=$(awk '/^MemAvailable/ { print int($2 / 3000000) }' /proc/meminfo)
    export RUSTPORT_JOBS=$((memory < 1 ? 1 : memory < cores ? memory : cores))
    export RUSTPORT_TOOLCHAIN=$tools RUSTPORT_GPUS=none RUSTPORT_IMAGE=$REFERENCE RUSTPORT_IMAGE_MUSE=$(muse_image)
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
    if [[ -n ${RUSTPORT_REGROUPED:-} ]]; then
        say
        say "Log in again before you use these two: this session is not in the group docker yet."
    fi
}

# The last line: a script that was cut off while loading does nothing.
main "$@"
