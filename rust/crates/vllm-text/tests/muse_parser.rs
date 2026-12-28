// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Replays the goldens of Muse's answer parser (`GOLDEN_SCRIPT=muse_parser.py
//! kernels-aot/golden/text.sh`, run `p8-parser`): what the reference makes of
//! the same answers, whole and streamed, and which requests it lets through.
//!
//! Needs `RUSTPORT_GOLDEN_DIR` and `RUSTPORT_MODEL_DIR_MUSE`
//! (`scripts/cargo-in-reference.sh` sets both).

mod common;

use common::answers::{check_full, check_stream, choice, python, Goldens};
use common::{assert_error, lines, muse_tokenizer};
use serde_json::{json, Value as Json};
use vllm_text::ChatFormat;

const GOLDENS: Goldens = Goldens {
    run: "p8-parser",
    format: ChatFormat::Muse,
    tokenizer: muse_tokenizer,
};

#[test]
fn whole_answers() {
    let seen = GOLDENS.replay("full.jsonl", 12_000, &[check_full]);
    assert!(seen["tool_calls"] > 1900 && seen["reasoning"] > 3000);
}

#[test]
fn streamed_answers() {
    let seen = GOLDENS.replay("stream.jsonl", 7000, &[check_stream]);
    assert!(seen["tool call"] > 1000 && seen["reasoning"] > 15_000);
}

/// Text that arrives any number of characters behind its tokens.
#[test]
fn text_behind_its_tokens() {
    let seen = GOLDENS.replay("lag.jsonl", 7000, &[check_stream]);
    assert!(seen["tool call"] > 1000 && seen["reasoning"] > 10_000);
}

/// Which requests need a tool parser, and what the parser changes in the
/// others. None gets a grammar.
#[test]
fn requests() {
    let (mut refused, mut accepted) = (0, 0);
    for strict in [true, false] {
        for case in lines(
            GOLDENS.run,
            &format!("request-{}.jsonl", u8::from(strict)),
            1176,
        ) {
            // Refused by the validation or the chat template.
            if case.get("invalid").is_some() || case.get("error").is_some() {
                continue;
            }
            let parsers = GOLDENS.parsers(&case["config"], strict);
            let tools = python(&case["tools"]);
            let parallel = case["parallel_tool_calls"].as_bool();
            let mode = parsers.check_tools(tools.as_ref(), &choice(&case["tool_choice"]), parallel);
            if let Some(message) = case.get("refused") {
                // The chat template's refusals are in `tests/muse.rs`.
                if message.as_str().unwrap().contains("--tool-call-parser") {
                    let want = json!({"message": message, "parameter": case["param"]});
                    assert_error(&mode.unwrap_err(), &want, &case);
                    refused += 1;
                }
                continue;
            }
            let mode = mode.unwrap_or_else(|e| panic!("{e}: {case}"));
            assert_eq!(case["grammar"], false, "{case}");

            // Unset is the same as true.
            let flag = |v: &Json| v.as_bool().unwrap_or(true);
            let (mut skip, mut spaces) = (flag(&case["before"][0]), flag(&case["before"][1]));
            let requested = case["spaces_given"].as_bool().unwrap();
            parsers.adjust_output(mode, &mut skip, &mut spaces, requested);
            let after = (flag(&case["after"][0]), flag(&case["after"][1]));
            assert_eq!((skip, spaces), after, "{case}");
            accepted += 1;
        }
    }
    println!("{refused} refused, {accepted} accepted");
    assert!(refused > 100 && accepted > 1500);
}
