# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Detokenizer and output goldens of Muse Glimmer 1.5 (Phase 8, building block
2): output.py with the tokenizer of the Muse checkpoint, for which the
reference takes its fast detokenizer.

Test-time only; the Rust runtime does not use Python.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import output  # noqa: E402
from muse_text import byte_tokens, load_tokenizer  # noqa: E402

EOT, END_OF_TEXT = 200008, 200001


class Tokens(output.Tokens):
    def __init__(self, tok, rng):
        self.tok, self.rng = tok, rng
        self.single = byte_tokens(tok)
        self.added = sorted(tok.added_tokens_decoder)
        self.skipped = tok.all_special_ids
        self.specials = [tok.added_tokens_decoder[i].content for i in self.skipped]


if __name__ == "__main__":
    output.TOP = 202048
    output.STOP_TOKENS = (EOT, END_OF_TEXT)
    output.DETOKENIZER = "FastIncrementalDetokenizer"
    output.Tokens = Tokens
    output.load_tokenizer = load_tokenizer
    output.main()
