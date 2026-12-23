# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Loaded as `sitecustomize` in every Python process of the reference of an
# engine parity run (run_engine.sh, Phase 5, building block 6): the schedule
# tape, the repetition of recorded arrivals and the tape of the QSA block
# selections, copied next to this file from parity/probes/; with speculative
# decoding (Phase 6) also the tape of its steps.
import importlib.util
import os

if os.environ.get("RUSTPORT_TRACE_DIR"):
    import rp_arrivals  # noqa: F401
    import rp_schedule  # noqa: F401
    import rp_topk  # noqa: F401
    if importlib.util.find_spec("rp_spec"):
        import rp_spec  # noqa: F401
