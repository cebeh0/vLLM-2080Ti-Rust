# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Loaded as `sitecustomize` in every Python process of a reference run with
# probes (run_repeat.sh, Phase 6): imports each rp_*.py that was copied next to
# this file, in the order of their names.
import importlib
import os

if os.environ.get("RUSTPORT_TRACE_DIR"):
    for _name in sorted(os.listdir(os.path.dirname(os.path.abspath(__file__)))):
        if _name.startswith("rp_") and _name.endswith(".py"):
            importlib.import_module(_name[:-3])
