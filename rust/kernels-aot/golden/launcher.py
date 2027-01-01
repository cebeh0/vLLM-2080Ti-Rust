# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Goldens of the launcher (Phase 7, building block 1).

Runs launcher_probe.sh once per case: the reference's launcher.sh with the
case's options and environment, up to the point where it would create the
container. Every case starts from an empty environment.

  OUT/cases.jsonl    per case: options, environment, cards, and either what
                     the launcher ends with (exit status, stderr) or the
                     summary it prints, its settings, the server's arguments
                     and the options of `docker create`
  OUT/profiles/      the profiles of the reference, and some made up here
  OUT/models/        model directories that hold only a config.json
  OUT/cards.json     per set of cards: the cards, their link and peer access
  OUT/engram.json    size of the N-gram table per checkpoint and the memory
                     that was available, for PLE_PLACEMENT=auto

nvidia-smi is a stand-in that shows the cards the case names, so the goldens
do not depend on the machine and hold no real UUIDs.

Test-time only; the Rust runtime does not use Python.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent

NV = "2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-{}-text-image.env"
P1X = NV.format("1x1M")
P2X = NV.format("2x524K")
P3X = NV.format("3x300K")
P4X = NV.format("4x262K")
PKV = "2xT10/qwen4-35b-a3b/nvfp4/dflash2-nvfp4kv-1x208K-text-image.env"
PINT4 = "2xT10/qwen4-35b-a3b/int4/dflash2-fp8kv-1x420K-text-image.env"
PROFILES = {"1x": P1X, "2x": P2X, "3x": P3X, "4x": P4X, "kv": PKV, "int4": PINT4}

# <name>|<compute capability> per card; link; peer access.
TI = "NVIDIA GeForce RTX 2080 Ti|7.5"
CARDS = {
    "2ti": ([TI, TI], "NV2", "OK"),
    "2ti-nop2p": ([TI, TI], "PHB", "NS"),
    "4ti": ([TI] * 4, "PHB", "OK"),
    "1ti": ([TI], "NV2", "OK"),
    "3090+2ti": (["NVIDIA GeForce RTX 3090|8.6", TI, TI], "PHB", "OK"),
    "2t10": (["Tesla T10|7.5"] * 2, "PHB", "OK"),
    "none": ([], "NV2", "OK"),
}

NVIDIA_SMI = r"""#!/usr/bin/env bash
# Stand-in for nvidia-smi: RP_CARDS (name|capability;...), RP_LINK, RP_P2P.
IFS=';' read -r -a cards <<<"${RP_CARDS:-}"
((${#cards[@]})) || { echo "No devices were found" >&2; exit 6; }
query="" ids="" matrix=""
while (($#)); do
  case $1 in
    --query-gpu=*) query=${1#*=} ;;
    --id=*) ids=${1#*=} ;;
    --id) ids=$2; shift ;;
    --format=*) ;;
    topo) ;;
    -m) matrix=$RP_LINK ;;
    -p2p) matrix=$RP_P2P; shift ;;
    *) echo "stand-in: unexpected $1" >&2; exit 2 ;;
  esac
  shift
done
if [[ -n $matrix ]]; then
  for a in "${!cards[@]}"; do printf '\tGPU%s' "$a"; done; echo
  for a in "${!cards[@]}"; do
    printf 'GPU%s' "$a"
    for b in "${!cards[@]}"; do
      if ((a == b)); then printf '\tX'; else printf '\t%s' "$matrix"; fi
    done
    echo
  done
  exit 0
fi
[[ -n $ids ]] || ids=$(IFS=,; echo "${!cards[*]}")
IFS=', ' read -r -a wanted <<<"$ids"
for i in "${wanted[@]}"; do
  [[ $i =~ ^[0-9]+$ && $i -lt ${#cards[@]} ]] || { echo "No devices were found"; exit 6; }
  line=""
  IFS=, read -r -a fields <<<"$query"
  for field in "${fields[@]}"; do
    case $field in
      index) value=$i ;;
      uuid) value=GPU-00000000-0000-0000-0000-00000000000$i ;;
      name) value=${cards[i]%|*} ;;
      compute_cap) value=${cards[i]#*|} ;;
      *) echo "stand-in: unexpected field $field" >&2; exit 2 ;;
    esac
    line+=${line:+, }$value
  done
  echo "$line"
done
"""

MADE_PROFILES = {
    "copy.env": None,  # P1X under another name
    "layout.env": "# a comment\n\n   \nMODEL_FAMILY=qwen4_moe\nMODEL_VARIANT='nvfp4'\n"
    'QUANTIZATION="modelopt_mixed"\nKV_CACHE_DTYPE= fp8 \nMAX_MODEL_LEN=1048576\t\n'
    "GPU_UTIL=0.95\nMAX_BATCHED_TOKENS=4096\nMAX_NUM_SEQS=1\nMESSAGE_TYPE=text+image\n"
    "MM_PROCESSOR_KWARGS='{\"size\":{\"shortest_edge\":65536,\"longest_edge\":1048576}}'\n"
    "SPECULATIVE_METHOD=dflash\nSPECULATIVE_TOKENS=7",
    "duplicate.env": "MODEL_FAMILY=qwen4_moe\nGPU_UTIL=0.9\nGPU_UTIL=0.95\n",
    "forbidden.env": "MODEL_FAMILY=qwen4_moe\nPORT=9000\nGPU_DEVICES=0,1\n",
    "syntax.env": "MODEL_FAMILY=qwen4_moe\nexport GPU_UTIL=0.9\n",
    "indented.env": "MODEL_FAMILY=qwen4_moe\n  GPU_UTIL=0.9\n",
    "with-mode.env": None,  # P1X with MODE=normal
    "short.env": "MODEL_FAMILY=qwen4_moe\n",
    "empty.env": "",
}

MADE_MODELS = {
    "qwen35moe": {"model_type": "qwen3_5_moe", "architectures": ["Qwen3_5MoeForCausalLM"]},
    "qwen4-fp8": {
        "model_type": "qwen4_moe",
        "text_config": {"model_type": "qwen4_moe_text"},
        "quantization_config": {"quant_method": "fp8"},
    },
    "qwen4-plain": {"model_type": "qwen4_moe"},
    "Qwen4-by-name": None,  # no config.json
    "broken-json": "{",
    "draft-mtp": {"architectures": ["SomethingElse"]},
}


# One setting at a time, with these values.
VALUES = {
    "SERVED_NAME": ["qwen4", "with space", ""],
    "PORT": ["8001", "0", "http", "70000", ""],
    "SERVICE_SCOPE": ["local", "lan", "wan", ""],
    "API_ALLOWED_ORIGINS": ["[]", '["https://example.org"]', "nonsense", ""],
    "GPU_UTIL": ["0.9", "1.5", "high", ""],
    "MAX_MODEL_LEN": ["131072", "2000000", ""],
    "MAX_NUM_SEQS": ["1", "2", ""],
    "MAX_BATCHED_TOKENS": ["2048", ""],
    "LONG_PREFILL_TOKEN_THRESHOLD": ["0", "1024", ""],
    "KV_CACHE_DTYPE": ["fp8", "nvfp4", "fp16", "int8", ""],
    "KV_CACHE_MIB": ["4096", ""],
    "VLLM_KV_CACHE_LAYOUT": ["BLNHC", "LBNHC", ""],
    "DECODE_CONTEXT_PARALLEL_SIZE": ["1", "2", ""],
    "ENABLE_YARN": ["0", "1"],
    "MODEL_FAMILY": ["qwen4_moe", "qwen35", "qwen", ""],
    "MODEL_VARIANT": ["nvfp4", "w4a16", ""],
    "QUANTIZATION": ["modelopt_mixed", "fp8", ""],
    "MESSAGE_TYPE": ["text+image", "text-only", "video", ""],
    "MM_IMAGE_LIMIT": ["1", "8", "0", "many", ""],
    "MM_LIMIT_JSON": ['{"image":2,"video":0,"audio":0}', '{"image":1,"video":0,"audio":0}', ""],
    "MM_PROCESSOR_KWARGS": ['{"size":{"shortest_edge":65536,"longest_edge":262144}}', ""],
    "LANGUAGE_MODEL_ONLY": ["0", "1"],
    "SKIP_MM_PROFILING": ["0", "1", "true"],
    "DEFAULT_CHAT_TEMPLATE_KWARGS": ['{"enable_thinking":false}', ""],
    "REASONING_PARSER": ["qwen4", "qwen3", "off", "none", "disabled", ""],
    "REASONING_MODE": ["on"],
    "REASONING_BUDGET": ["100", ""],
    "ENABLE_AUTO_TOOL_CHOICE": ["1", "0", "true", "no", ""],
    "TOOL_CALL_PARSER": ["qwen4", "hermes", ""],
    "TOOL_PARSER_PLUGIN": ["/plugin.py"],
    "VLLM_ENFORCE_STRICT_TOOL_CALLING": ["0", "1", ""],
    "ENABLE_PREFIX_CACHING": ["1", "0", "off", ""],
    "DISABLE_PREFIX_CACHING": ["1", "0", ""],
    "MAMBA_CACHE_MODE": ["align", "none", "all", ""],
    "ENABLE_PROMPT_TOKENS_DETAILS": ["1", "0", "yes", ""],
    "PER_REQUEST_SPEC_DECODE_METRICS": ["none", "summary", "detailed", "full", ""],
    "ENFORCE_EAGER": ["0", "1", ""],
    "DISABLE_LOG_STATS": ["0", "1", ""],
    "NO_ASYNC_SCHEDULING": ["0", "1"],
    "DISABLE_HYBRID_KV_CACHE_MANAGER": ["0", "1"],
    "CUSTOM_ALL_REDUCE_MODE": ["auto", "off", "fast", ""],
    "DISABLE_CUSTOM_ALL_REDUCE": ["0", "1"],
    "SPECULATIVE_METHOD": ["dflash", "dflash2", "DFlash2", "mtp", "none", "eagle"],
    "SPECULATIVE_TOKENS": ["7", "3", "0", "x", ""],
    "SPECULATIVE_DRAFT_SAMPLE_METHOD": ["greedy", "Greedy", "probabilistic", "other", ""],
    "SPECULATIVE_ATTENTION_BACKEND": ["TRITON_ATTN", "FLASHINFER"],
    "SPECULATIVE_KV_CACHE_DTYPE": ["float16", "fp8"],
    "SPECULATIVE_DRAFT_TP_SIZE": ["2", "1"],
    "SPECULATIVE_MAX_MODEL_LEN": ["8192"],
    "SPECULATIVE_USE_LOCAL_ARGMAX_REDUCTION": ["0", "1"],
    "SPECULATIVE_DISABLE_PADDED_DRAFTER_BATCH": ["0", "1"],
    "MTP_K": ["0", "3"],
    "PLE_PLACEMENT": ["auto", "ssd", "ram", "disk", ""],
    "PP_SIZE": ["1", "2", ""],
    "CHAT_TEMPLATE_FILE": ["/template.jinja", ""],
    "CHAT_TEMPLATE_PRESET": ["qwen-froggeric-v22.5.jinja"],
    "GENERATION_CONFIG": ["auto", "vllm"],
    "ADDITIONAL_CONFIG_JSON": ['{"gdn_prefill_backend":"flashqla_legacy"}', "{}"],
    "ATTENTION_BACKEND": ["FLASHINFER"],
    "COMPILATION_CONFIG_JSON": ['{"mode":0}'],
    "HF_OVERRIDES_JSON": ["{}"],
    "KV_DISK_CACHE_DIR": ["/cache"],
    "QWEN4_LOOP": ["0", "1"],
    "QWEN4_MOE_TOP_K": ["8"],
    "START_TIMEOUT": ["60", ""],
    "CUDA_DEVICE_ORDER": ["FASTEST_FIRST"],
    "CUDA_VISIBLE_DEVICES": ["1,0"],
    "NCCL_P2P_DISABLE": ["0", "1"],
    "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC": ["0", "1"],
    "VLLM_QWEN4_SM75_GDN_WARPS": ["1", "4"],
    "VLLM_SM75_PREFER_HUMMING": ["0", "1"],
    "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB": ["64"],
    "VLLM_IMAGE_FETCH_TIMEOUT": ["9"],
    "VLLM_API_KEY": ["secret"],
    "VLLM_LOGGING_LEVEL": ["DEBUG"],
    "PYTORCH_ALLOC_CONF": ["expandable_segments:True"],
    "PYTORCH_CUDA_ALLOC_CONF": ["expandable_segments:False"],
}

# Muse Glimmer, with a profile of the port's own, below the reference's.
MUSE_VALUES = {
    **{key: options for key, options in VALUES.items() if "QWEN4" not in key},
    "SERVED_NAME": ["muse", "with space", ""],
    "VLLM_KV_CACHE_LAYOUT": ["BLHNC", "BLNHC", ""],
    "MODEL_FAMILY": ["muse_glimmer", "qwen4_moe", ""],
    "REASONING_PARSER": ["muse_glimmer", "qwen4", "off", ""],
    "TOOL_CALL_PARSER": ["muse_glimmer", "qwen4", ""],
    "MAX_BATCHED_TOKENS": ["4096", ""],
}


# The profiles with NVFP4 KV for 2 x 22 GB, which came with v0.3.8.
NVFP4_KV = "qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-nvfp4kv-{}-text-image.env"
NVFP4_KV_PROFILES = {"1x": NVFP4_KV.format("1x1M"), "2x": NVFP4_KV.format("2x524K")}

# All of Qwen4 for 2 x 22 GB, for the launcher of v0.3.10.
FP8_KV = "qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-{}-text-image.env"
V0310_PROFILES = {
    **{name[:2]: FP8_KV.format(name) for name in ("1x1M", "2x524K", "3x300K", "4x262K")},
    "kv1x": NVFP4_KV_PROFILES["1x"], "kv2x": NVFP4_KV_PROFILES["2x"]}

# What v0.3.9 has in the place of the modes, and what v0.3.10 adds.
POLICY = {
    "GRAPH_POLICY": ["auto", "default", "eager", "piecewise", "full_decode_only", "none", ""],
    "QWEN4_SM75_TUNING": ["auto", "0", "1", "on", ""],
    "QWEN4_HC_SP": ["auto", "0", "1", "on", ""],
}
NEW_VALUES = {
    **POLICY,
    "SAFETY_DIAGNOSTICS": ["0", "1", ""],
    "LIVE_METRICS": ["0", "1", ""],
    "QWEN4_SM75_DEFAULT_KV_SCALES": ["0", "1", "on", ""],
    "QWEN4_QSA_INDEXER_DECODE_WMMA": ["0", "1", ""],
}


def v0310_cases(model, int4, draft, known, scales):
    """What v0.3.10 brought: launches with its fields, and `known`, a directory
    with the checkpoint under a name its list of scales has."""
    result = []

    def start(short, *extra, model_dir=model, draft_dir=draft):
        args = ["--non-interactive", "--model-dir", model_dir, "--profile", V0310_PROFILES[short]]
        if draft_dir:
            args += ["--speculative-model", draft_dir]
        return [*args, "--gpu-devices", "0,1", "--tp-size", "2", *extra]

    def add(name, args, env=None, cards="2ti"):
        result.append({"name": name, "args": args, "env": env or {}, "cards": cards})

    # The modes' fields in all combinations, without a mode and over one.
    for graph in POLICY["GRAPH_POLICY"][:5]:
        for tuning in POLICY["QWEN4_SM75_TUNING"][:3]:
            for hc_sp in POLICY["QWEN4_HC_SP"][:3]:
                fields = ["--set", f"GRAPH_POLICY={graph}", "--set", f"QWEN4_SM75_TUNING={tuning}",
                          "--set", f"QWEN4_HC_SP={hc_sp}"]
                add(f"policy/{graph}/{tuning}/{hc_sp}", start("1x", *fields))
    for mode in ("safe", "normal", "fast", "aggressive"):
        for key, options in POLICY.items():
            for value in options[:-1]:
                add(f"policy-mode/{mode}/{key}/{value}",
                    start("1x", "--mode", mode, "--set", f"{key}={value}"))

    # The scales: the checkpoint's own, given ones, none.
    off = ["--set", "QWEN4_SM75_DEFAULT_KV_SCALES=0"]
    file = ["--set", f"VLLM_SM75_KV_SCALE_FILE={scales}"]
    for short in V0310_PROFILES:
        add(f"scales/{short}/known", start(short, model_dir=known))
        add(f"scales/{short}/off", start(short, *off, model_dir=known))
        add(f"scales/{short}/given", start(short, *file))
    for mode in ("safe", "normal", "aggressive"):
        add(f"scales/mode/{mode}/known", start("1x", "--mode", mode, model_dir=known))
        add(f"scales/mode/{mode}/given", start("1x", "--mode", mode, *file))
    add("scales/both", start("1x", *file, model_dir=known))
    add("scales/given-off", start("1x", *file, *off))
    add("scales/relative", start("1x", "--set", "VLLM_SM75_KV_SCALE_FILE=scales.json"))
    add("scales/missing", start("1x", "--set", "VLLM_SM75_KV_SCALE_FILE=/none.json"))
    layers = ["--set", "VLLM_SM75_KV_SCALE_EXPECT_LAYERS=10"]
    add("scales/layers", start("1x", *file, *layers))
    add("scales/layers-alone", start("1x", *layers))
    add("scales/layers-known", start("1x", *layers, model_dir=known))
    add("scales/int4", start("1x", model_dir=int4))
    return result


def nvfp4kv_cases(model, int4, draft, profiles=NVFP4_KV_PROFILES, values=VALUES):
    """The launches of the two profiles with NVFP4 KV for 2 x 22 GB, or others."""
    result = []

    def start(profile, *extra, model_dir=model, draft_dir=draft):
        args = ["--non-interactive", "--model-dir", model_dir, "--profile", profile]
        if draft_dir:
            args += ["--speculative-model", draft_dir]
        return [*args, "--gpu-devices", "0,1", "--tp-size", "2", *extra]

    def add(name, args, env=None, cards="2ti"):
        result.append({"name": name, "args": args, "env": env or {}, "cards": cards})

    for short, profile in profiles.items():
        add(f"mode/{short}/default", start(profile))
        for mode in ("safe", "normal", "fast", "aggressive", "stable", "speed", "turbo"):
            add(f"mode/{short}/{mode}", start(profile, "--mode", mode))
        off = ["--set", "SPECULATIVE_METHOD=", "--set", "SPECULATIVE_TOKENS="]
        add(f"nodraft/{short}/safe", start(profile, "--mode", "safe", *off, draft_dir=None))
        add(f"nodraft/{short}/fast", start(profile, *off, draft_dir=None))
        add(f"nodraft/{short}/missing", start(profile, draft_dir=None))
        add(f"env/{short}", [], {
            "MODEL_DIR": model, "PROFILE": profile, "SPECULATIVE_MODEL": draft, "MODE": "fast",
            "GPU_DEVICES": "0,1", "TP_SIZE": "2", "NON_INTERACTIVE": "1"})
        for cards in ("2ti-nop2p", "2t10", "3090+2ti"):
            add(f"cards/{short}/{cards}", start(profile), cards=cards)
        # One with FP8 KV and one with NVFP4 KV show what a setting does.
        if values is not VALUES and short not in ("1x", "kv2x"):
            continue
        for key, options in values.items():
            for index, value in enumerate(options):
                shown = value if value and len(value) < 30 and "/" not in value else (
                    f"value{index}" if value else "empty")
                add(f"set/{short}/{key}/{shown}", start(profile, "--set", f"{key}={value}"))
                if short == "1x":
                    add(f"export/{key}/{shown}", start(profile), {key: value})
    one, two = list(profiles.values())[:2]
    for key in values:
        add(f"unset/{key}", start(one, "--unset", key))
    add("both/prefix", start(one, "--enable-prefix-caching", "--mamba-cache-mode", "align"))
    add("both/no-prefix", start(one, "--disable-prefix-caching", "--enable-prefix-caching"))
    add("both/2x-as-1x", start(two, "--max-num-seqs", "1", "--max-model-len", "1048576"))
    add("both/tools", start(one, "--enable-auto-tool-choice", "1", "--tool-call-parser", "qwen4"))
    add("model/int4", start(one, model_dir=int4))
    return result


def muse_cases(profile, model, other, draft, others, values=MUSE_VALUES):
    """The launches of Muse Glimmer; `other` is a checkpoint of Qwen4, `others`
    are checkpoint and draft model in the format of the other profile."""
    result = []

    def start(*extra, model_dir=model, draft_dir=draft):
        args = ["--non-interactive", "--model-dir", model_dir, "--profile", profile]
        if draft_dir:
            args += ["--speculative-model", draft_dir]
        return [*args, "--gpu-devices", "0,1", "--tp-size", "2", *extra]

    def add(name, args, env=None, cards="2ti"):
        result.append({"name": name, "args": args, "env": env or {}, "cards": cards})

    add("mode/default", start())
    for mode in ("safe", "normal", "fast", "aggressive", "stable", "speed", "turbo"):
        add(f"mode/{mode}", start("--mode", mode))
    off = ["--set", "SPECULATIVE_METHOD=", "--set", "SPECULATIVE_TOKENS="]
    add("nodraft/safe", start("--mode", "safe", *off, draft_dir=None))
    add("nodraft/fast", start(*off, draft_dir=None))
    add("nodraft/missing", start(draft_dir=None))
    add("env", [], {
        "MODEL_DIR": model, "PROFILE": profile, "SPECULATIVE_MODEL": draft, "MODE": "fast",
        "GPU_DEVICES": "0,1", "TP_SIZE": "2", "NON_INTERACTIVE": "1"})
    for cards in ("2ti-nop2p", "2t10", "3090+2ti"):
        add(f"cards/{cards}", start(), cards=cards)
    for key, options in values.items():
        for index, value in enumerate(options):
            shown = value if value and len(value) < 30 and "/" not in value else (
                f"value{index}" if value else "empty")
            add(f"set/1x/{key}/{shown}", start("--set", f"{key}={value}"))
            add(f"export/{key}/{shown}", start(), {key: value})
        add(f"unset/{key}", start("--unset", key))
    add("both/tools", start("--enable-auto-tool-choice", "1",
        "--tool-call-parser", "muse_glimmer"))
    add("both/tools-default", start("--enable-auto-tool-choice", "1"))
    add("both/kwargs", start("--default-chat-template-kwargs", '{"reasoning_effort":"low"}'))
    add("model/qwen4", start(model_dir=other))
    if others:
        add("model/other-format", start(model_dir=others[0]))
        add("draft/other-format", start(draft_dir=others[1]))
    return result


def cases(model, int4, draft, out):
    def start(profile, *extra, model_dir=None, draft_dir=draft):
        checkpoint = model_dir or (int4 if profile == PINT4 else model)
        args = ["--non-interactive", "--model-dir", checkpoint, "--profile", profile]
        if draft_dir:
            args += ["--speculative-model", draft_dir]
        return [*args, "--gpu-devices", "0,1", "--tp-size", "2", *extra]

    result = []

    def add(name, args, env=None, cards="2ti"):
        result.append({"name": name, "args": args, "env": env or {}, "cards": cards})

    made = f"{out}/made"
    models = f"{out}/models"

    # Every profile in every mode, with the reference's placements of the table.
    for short, profile in PROFILES.items():
        add(f"mode/{short}/default", start(profile))
        for mode in ("safe", "normal", "fast", "aggressive", "stable", "speed", "turbo"):
            add(f"mode/{short}/{mode}", start(profile, "--mode", mode))
        add(f"nodraft/{short}/safe", start(profile, "--mode", "safe",
            "--set", "SPECULATIVE_METHOD=", "--set", "SPECULATIVE_TOKENS=", draft_dir=None))
        add(f"nodraft/{short}/none", start(profile, "--mode", "safe",
            "--set", "SPECULATIVE_METHOD=none", "--set", "SPECULATIVE_TOKENS=0"))
        add(f"nodraft/{short}/fast", start(profile, "--set", "SPECULATIVE_METHOD=",
            "--set", "SPECULATIVE_TOKENS=", draft_dir=None))
        add(f"nodraft/{short}/missing", start(profile, draft_dir=None))
        # The variables of the task, without any option.
        add(f"env/{short}", [], {
            "MODEL_DIR": int4 if profile == PINT4 else model, "PROFILE": profile,
            "SPECULATIVE_MODEL": draft, "MODE": "fast", "GPU_DEVICES": "0,1", "TP_SIZE": "2",
            "NON_INTERACTIVE": "1"})
        for cards in ("2ti-nop2p", "2t10", "3090+2ti"):
            add(f"cards/{short}/{cards}", start(profile), cards=cards)

    # One setting at a time, as an option, with --set, from the environment
    # and unset, on a profile with one request, one with four and NVFP4 KV.
    for key, options in VALUES.items():
        for index, value in enumerate(options):
            shown = value if value and len(value) < 30 and "/" not in value else (
                f"value{index}" if value else "empty")
            for short in ("1x", "4x", "kv"):
                profile = PROFILES[short]
                add(f"set/{short}/{key}/{shown}", start(profile, "--set", f"{key}={value}"))
            add(f"export/{key}/{shown}", start(P1X), {key: value})
        add(f"unset/{key}", start(P1X, "--unset", key))
        # An exported value under a --unset.
        add(f"unset-export/{key}", start(P1X, "--unset", key), {key: options[0]})
        flag = "--" + key.lower().replace("_", "-")
        add(f"option/{key}", start(P4X, flag, options[0]))
        add(f"option/{key}/inline", start(P4X, f"{flag}={options[0]}"))
        add(f"option/{key}/bare", start(P4X, flag))

    # Settings that act together.
    add("both/util", start(P1X, "--gpu-util", "0.91"), {"GPU_UTIL": "0.92"})
    add("both/mode-env", start(P1X), {"MODE": "aggressive"})
    add("both/mode-option", start(P1X, "--mode", "normal"), {"MODE": "aggressive"})
    add("both/twice", start(P1X, "--mode", "normal", "--mode", "safe"))
    add("both/set-unset", start(P1X, "--set", "GPU_UTIL=0.9", "--unset", "GPU_UTIL"))
    add("both/unset-set", start(P1X, "--unset", "GPU_UTIL", "--set", "GPU_UTIL=0.9"))
    add("both/tools", start(P1X, "--enable-auto-tool-choice", "1", "--tool-call-parser", "qwen4"))
    add("both/tools-lenient", start(P1X, "--enable-auto-tool-choice",
        "--vllm-enforce-strict-tool-calling", "0"))
    add("both/tools-other", start(P1X, "--enable-auto-tool-choice", "--tool-call-parser", "hermes"))
    add("both/no-prefix", start(P1X, "--disable-prefix-caching", "--enable-prefix-caching"))
    add("both/kv-prefix", start(PKV, "--enable-prefix-caching", "--mamba-cache-mode", "align"))
    add("both/images-text-only", start(P1X, "--message-type", "text-only", "--mm-image-limit", "3"))
    add("both/images-limit-json", start(P1X, "--mm-image-limit", "3",
        "--mm-limit-json", '{"image":5,"video":0,"audio":0}'))
    add("both/spec-config", start(P1X, "--unset", "SPECULATIVE_METHOD", "--unset",
        "SPECULATIVE_TOKENS", "--set", "SPECULATIVE_CONFIG=" + json.dumps(
            {"method": "dflash", "num_speculative_tokens": 7, "model": draft}), draft_dir=None))
    add("both/spec-config-mixed", start(P1X, "--set", "SPECULATIVE_CONFIG=" + json.dumps(
        {"method": "dflash", "num_speculative_tokens": 7, "model": draft}), draft_dir=None))
    add("both/4x-as-2x", start(P4X, "--max-num-seqs", "2", "--max-model-len", "524288"))
    add("both/two-all-reduce", start(P1X, "--custom-all-reduce-mode", "auto", "--set",
        "DISABLE_CUSTOM_ALL_REDUCE=1"))

    # Profiles: names, places and files.
    add("profile/without-suffix", start(P1X.removesuffix(".env")))
    add("profile/old-name-2x", start(NV.format("2x500K")))
    add("profile/old-name-4x", start(NV.format("4x250K")))
    add("profile/old-name-int4", start(PINT4.replace("420K", "426K"), model_dir=int4))
    add("profile/missing", start("2x2080Ti/none.env"))
    add("profile/none", ["--non-interactive", "--model-dir", model, "--gpu-devices", "0,1"])
    for name in MADE_PROFILES:
        add(f"profile/file/{name}", start(P1X, "--profile-file", f"{made}/{name}"))
    add("profile/dir", start("copy.env", "--profile-dir", made))
    add("profile/file-missing", start(P1X, "--profile-file", f"{made}/none.env"))
    add("profile/with-mode-option", start(P1X, "--profile-file", f"{made}/with-mode.env",
        "--mode", "safe"))

    # Checkpoints and drafts.
    add("model/none", ["--non-interactive", "--profile", P1X])
    add("model/missing", start(P1X, model_dir="/none"))
    add("model/int4-on-nvfp4", start(P1X, model_dir=int4))
    add("model/nvfp4-on-int4", start(PINT4, model_dir=model))
    add("model/trailing-slash", start(P1X, model_dir=model + "/"))
    for name in MADE_MODELS:
        add(f"model/{name}", start(P1X, model_dir=f"{models}/{name}"))
        add(f"draft/{name}", start(P1X, draft_dir=f"{models}/{name}"))
        add(f"draft-kv/{name}", start(PKV, draft_dir=f"{models}/{name}"))
    add("draft/missing", start(P1X, draft_dir="/none"))
    add("draft/repository", start(P1X, draft_dir="someone/Qwen4-35B-A3B-DFlash2"))

    # Cards.
    for text in ("1,0", "0, 1", "0", "0,1,2", "0,0", "a,b", "2,3", "", "0,1,"):
        add(f"gpus/{text or 'empty'}", start(P1X, "--gpu-devices", text))
        add(f"gpus-only/{text or 'empty'}", ["--non-interactive", "--model-dir", model,
            "--profile", P1X, "--speculative-model", draft, "--gpu-devices", text])
    for text in ("1", "2", "4", "0", "two", ""):
        add(f"tp/{text or 'empty'}", start(P1X, "--tp-size", text))
    base = ["--non-interactive", "--model-dir", model, "--profile", P1X,
            "--speculative-model", draft]
    for cards in CARDS:
        add(f"cards/unnamed/{cards}", base, cards=cards)
    add("cards/visible", base, {"CUDA_VISIBLE_DEVICES": "1,0"}, "2t10")
    add("cards/4ti-pair", start(P1X, "--gpu-devices", "2,3"), cards="4ti")
    tp4 = "4xT10/qwen4-35b-a3b/{}-text-image.env"
    for name in ("fp8/dflash2-fp8kv-1x850K", "nvfp4/dflash2-fp8kv-1x1M", "nvfp4/dflash2-fp8kv-4x262K"):
        add(f"tp4/{name}", ["--non-interactive", "--model-dir", model, "--profile",
            tp4.format(name), "--speculative-model", draft, "--gpu-devices", "0,1,2,3",
            "--tp-size", "4"], cards="4ti")

    # The command line itself.
    add("line/unknown", ["--no-such-option", "1"])
    add("line/unknown-inline", ["--no-such-option=1"])
    add("line/positional", ["start"])
    add("line/no-value", ["--model-dir"])
    add("line/set-nothing", ["--set"])
    add("line/set-no-value", ["--set", "PORT"])
    add("line/set-lower", start(P1X, "--set", "gpu-util=0.9"))
    add("line/set-inline", start(P1X, "--set=GPU_UTIL=0.9"))
    add("line/set-equals", start(P1X, "--set", "SERVED_NAME=a=b"))
    add("line/set-bad-key", ["--set", "9X=1"])
    add("line/set-unknown", start(P1X, "--set", "NO_SUCH_KEY=1"))
    add("line/unset-nothing", ["--unset"])
    add("line/unset-inline", start(P1X, "--unset=GPU_UTIL"))
    add("line/value-like-option", start(P1X, "--served-name", "--mode"))
    add("line/print-config", start(P1X, "--print-config"))
    return result


def null_separated(path):
    return path.read_bytes().decode().split("\0")[:-1] if path.exists() else None


def run(case, args, tools, scratch):
    prefix = Path(tempfile.mkdtemp(dir=scratch)) / "p"
    names, link, p2p = CARDS[case["cards"]]
    env = {"PATH": f"{tools}:/usr/local/bin:/usr/bin:/bin", "HOME": "/tmp", "LC_ALL": "C.UTF-8",
           "RP_CARDS": ";".join(names), "RP_LINK": link, "RP_P2P": p2p, **case["env"]}
    done = subprocess.run(
        ["bash", str(HERE / "launcher_probe.sh"), str(args.reference), str(prefix), *case["args"]],
        env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL, start_new_session=True)

    def clean(text):
        return text.replace(str(prefix), "@TMP@").replace(str(args.reference), "@REFERENCE@")

    record = {**case, "exit": done.returncode, "stderr": clean(done.stderr)}
    if done.returncode == 0:
        flat = null_separated(prefix.with_suffix(".vars"))
        record["summary"] = clean(done.stdout)
        record["settings"] = {k: clean(v) for k, v in sorted(zip(flat[::2], flat[1::2]))}
        record["server"] = [clean(a) for a in null_separated(prefix.with_suffix(".args"))]
        record["docker"] = [clean(a) for a in null_separated(prefix.with_suffix(".docker"))]
    return record


def make_inputs(reference, out):
    """The profiles and model directories made up here."""
    first = (reference / "profiles" / P1X).read_text()
    (out / "made").mkdir(exist_ok=True)
    for name, text in MADE_PROFILES.items():
        if text is None:
            text = first + ("MODE=normal\n" if name == "with-mode.env" else "")
        (out / "made" / name).write_text(text)
    for name, config in MADE_MODELS.items():
        (out / "models" / name).mkdir(parents=True, exist_ok=True)
        if config is not None:
            text = config if isinstance(config, str) else json.dumps(config)
            (out / "models" / name / "config.json").write_text(text)


def write_engram(args, out):
    """What PLE_PLACEMENT=auto decides by."""
    sys.path.insert(0, str(args.reference / "tools"))
    sys.dont_write_bytecode = True
    import ple_placement
    engram = {"available": ple_placement.available_ram_bytes(),
              "headroom": ple_placement.HEADROOM_BYTES}
    engram["tables"] = {str(m): ple_placement.engram_bytes(m) for m in (args.model, args.int4)}
    (out / "engram.json").write_text(json.dumps(engram, indent=1) + "\n")


def main():
    parser = argparse.ArgumentParser()
    for name in ("--reference", "--out", "--model", "--int4", "--draft"):
        parser.add_argument(name, type=Path, required=True)
    parser.add_argument("--only", default="")
    parser.add_argument("--muse",
                        help="a profile of Muse Glimmer in rust/profiles: its launches instead; "
                        "--int4 is then a checkpoint of Qwen4")
    parser.add_argument("--other-format", nargs=2, metavar=("MODEL", "DRAFT"),
                        help="with --muse: the models of its other profile")
    parser.add_argument("--nvfp4kv", action="store_true",
                        help="the launches of the profiles with NVFP4 KV for 2 x 22 GB instead")
    parser.add_argument("--v0310", nargs=2, metavar=("KNOWN", "SCALES"),
                        help="the launches for v0.3.10: of all profiles of Qwen4 for 2 x 22 GB, "
                        "with a directory its scales are for and a file with scales; or of --muse")
    args = parser.parse_args()
    out = args.out

    shutil.copytree(args.reference / "profiles", out / "profiles", dirs_exist_ok=True)
    if args.muse:
        own = Path(__file__).resolve().parents[2] / "profiles" / args.muse
        for profiles in (out / "profiles", args.reference / "profiles"):
            (profiles / args.muse).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(own, profiles / args.muse)
    elif not args.nvfp4kv and not args.v0310:
        make_inputs(args.reference, out)

    (out / "cards.json").write_text(json.dumps(CARDS, indent=1) + "\n")
    if args.muse:
        values = {**MUSE_VALUES, **NEW_VALUES} if args.v0310 else MUSE_VALUES
        todo = muse_cases(args.muse, str(args.model), str(args.int4), str(args.draft),
                          args.other_format, values)
    elif args.v0310:
        write_engram(args, out)
        models = str(args.model), str(args.int4), str(args.draft)
        todo = nvfp4kv_cases(*models, V0310_PROFILES, {**VALUES, **NEW_VALUES})
        todo += v0310_cases(*models, *args.v0310)
    else:
        write_engram(args, out)
        todo = nvfp4kv_cases(str(args.model), str(args.int4), str(args.draft))
        todo = todo if args.nvfp4kv else cases(str(args.model), str(args.int4), str(args.draft), str(out))
    names = [case["name"] for case in todo]
    double = {name for name in names if names.count(name) > 1}
    if double:
        raise SystemExit(f"names given twice: {sorted(double)}")
    todo = [case for case in todo if case["name"].startswith(args.only)]
    with tempfile.TemporaryDirectory() as scratch:
        tools = Path(scratch) / "bin"
        tools.mkdir()
        (tools / "nvidia-smi").write_text(NVIDIA_SMI)
        (tools / "nvidia-smi").chmod(0o755)
        with ThreadPoolExecutor(os.cpu_count()) as pool:
            records = list(pool.map(lambda case: run(case, args, tools, scratch), todo))
    target = out / ("some.jsonl" if args.only else "cases.jsonl")
    with target.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    started = sum(record["exit"] == 0 for record in records)
    print(f"{len(records)} cases, {started} would start, {len(records) - started} refused: {target}")


if __name__ == "__main__":
    main()
