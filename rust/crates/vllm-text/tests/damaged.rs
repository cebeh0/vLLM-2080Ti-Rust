// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! JSON, text and answers that nobody has recorded (see `common/damage.rs`).

mod common;
#[path = "common/damage.rs"]
mod damage;

use std::sync::{Arc, LazyLock};

use common::{golden, ids, muse_tokenizer, tokenizer};
use damage::Random;
use serde_json::Value as Json;
use vllm_core::{FinishReason, StopReason};
use vllm_text::parser::{ChatParsers, ParserConfig, ParserRequest, ToolMode};
use vllm_text::pyjson::{self, Dict, Value};
use vllm_text::{ChatFormat, ChatOptions, EngineOutput, OutputParams, OutputProcessor, Tokenizer};

/// What the readers of text look for.
const PIECES: [&str; 62] = [
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<function=",
    "</function>",
    "<parameter=",
    "</parameter>",
    "<function=a.b-c>",
    "<parameter=a>",
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<tool_response>",
    "</tool_response>",
    "<|begin_of_text|>",
    "<|channel|>",
    "<|message|>",
    "<|call|>",
    "<|end|>",
    "<|return|>",
    "<|start|>",
    "<|constrain|>",
    "<|eot|>",
    "<|eom|>",
    "<|header_start|>",
    "<|header_end|>",
    "<|python_start|>",
    "<|python_end|>",
    "analysis",
    "commentary",
    "final",
    "assistant",
    "to=functions.a",
    "json",
    "{\"name\": \"a\", \"arguments\": {",
    "\"arguments\"",
    "\"name\"",
    "{",
    "}",
    "[",
    "]",
    "\"",
    "\\",
    "\\u",
    "\\ud83d",
    "\\ude00",
    ":",
    ",",
    "null",
    "true",
    "False",
    "-0",
    "1e999",
    "NaN",
    "-Infinity",
    "0.1",
    "\n",
    "\n\n",
    " ",
    "<",
    ">",
];

const FORMATS: [ChatFormat; 2] = [ChatFormat::Qwen4, ChatFormat::Muse];

fn tokenizer_of(format: ChatFormat) -> &'static Arc<Tokenizer> {
    match format {
        ChatFormat::Qwen4 => tokenizer(),
        ChatFormat::Muse => muse_tokenizer(),
    }
}

/// The answers of the parsers' goldens, with their tools.
static ANSWERS: LazyLock<[Vec<Json>; 2]> = LazyLock::new(|| {
    ["p5-parser", "p8-parser"].map(|run| {
        let text = golden(run, "full.jsonl");
        text.lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    })
});

/// The bodies of requests.
static BODIES: LazyLock<Vec<String>> = LazyLock::new(|| {
    let text = golden("p5-http", "check-chat.jsonl");
    let cases = text.lines().step_by(7);
    let cases = cases.map(|line| serde_json::from_str::<Json>(line).unwrap());
    cases
        .map(|case| case["body"].as_str().unwrap().to_owned())
        .collect()
});

/// What is JSON for others is JSON here, and what was read is written so that
/// it can be read again.
#[test]
fn json() {
    damage::run(
        "json",
        20_000,
        |random| {
            let body = random.pick(&BODIES).clone();
            match serde_json::from_str::<Json>(&body) {
                Ok(mut value) if random.percent(50) => {
                    damage::json(random, &mut value, &[]);
                    value.to_string()
                }
                _ => damage::text(random, &body, &PIECES),
            }
        },
        |text| {
            let strict = serde_json::from_str::<Json>(text);
            let value = match pyjson::loads(text) {
                Ok(value) => value,
                Err(error) if strict.is_ok() => return Err(format!("refused: {error}")),
                Err(_) => return Ok("refused"),
            };
            let (written, _) = (value.dumps(), value.repr());
            let again =
                pyjson::loads(&written).map_err(|e| format!("writes what it refuses: {e}"))?;
            if again.dumps() != written {
                return Err("another value the second time".into());
            }
            Ok("accepted")
        },
    );
}

/// The tokens of a text are that text.
#[test]
fn tokens() {
    damage::run(
        "tokens",
        4000,
        |random| {
            let format = *random.pick(&FORMATS);
            let case = random.pick(&ANSWERS[format as usize]);
            let text = damage::text(random, case["text"].as_str().unwrap(), &PIECES);
            (format, text, random.percent(50))
        },
        |(format, text, special)| {
            let tokenizer = tokenizer_of(*format);
            let ids = tokenizer.encode(text, *special).map_err(|e| e.message)?;
            let again = tokenizer
                .decode(&ids)
                .map_err(|id| format!("unknown id {id}"))?;
            if again == *text {
                Ok("same")
            } else {
                Err("another text".into())
            }
        },
    );
}

#[derive(Debug)]
struct Answer {
    format: ChatFormat,
    config: ParserConfig,
    mode: ToolMode,
    tools: String,
    include_reasoning: bool,
    parallel: Option<bool>,
    thinking: bool,
    prompt: Vec<u32>,
    steps: Vec<Vec<u32>>,
    finish: FinishReason,
    params: OutputParams,
}

/// Ids as a model gives them: mostly a text with calls, now and then any.
fn answer(random: &mut Random) -> Answer {
    let format = *random.pick(&FORMATS);
    let tokenizer = tokenizer_of(format);
    let case = random.pick(&ANSWERS[format as usize]);
    let text = damage::text(random, case["text"].as_str().unwrap(), &PIECES);
    let mut tokens = tokenizer.encode(&text, true).unwrap();
    for _ in 0..random.size(6) {
        let at = random.below(tokens.len() + 1);
        let id = match random.below(3) {
            0 => *random.pick(tokenizer.all_special_ids()),
            _ => random.below(tokenizer.vocab_size()) as u32,
        };
        tokens.insert(at, id);
    }
    let mut steps = Vec::new();
    let most = *random.pick(&[1, 2, 9, 1000]);
    while !tokens.is_empty() {
        let rest = tokens.split_off((1 + random.below(most)).min(tokens.len()));
        steps.push(std::mem::replace(&mut tokens, rest));
    }
    let modes = match format {
        ChatFormat::Qwen4 => &[ToolMode::Null, ToolMode::None, ToolMode::Auto][..],
        ChatFormat::Muse => &[
            ToolMode::None,
            ToolMode::Auto,
            ToolMode::Required,
            ToolMode::Function,
        ],
    };
    let mode = *random.pick(modes);
    let chars: Vec<char> = text.chars().collect();
    let mut stop = Vec::new();
    for _ in 0..random.below(3) * random.below(2) {
        let at = random.below(chars.len() + 1);
        let end = (at + 1 + random.size(12)).min(chars.len());
        if at < end {
            stop.push(chars[at..end].iter().collect());
        }
    }
    Answer {
        format,
        config: ParserConfig {
            format,
            reasoning: random.percent(70),
            tools: random.percent(70),
            strict_tools: true,
        },
        mode,
        tools: case["tools"].as_str().unwrap_or("null").to_owned(),
        include_reasoning: random.percent(80),
        parallel: *random.pick(&[None, Some(true), Some(false)]),
        thinking: random.percent(80),
        prompt: ids(&case["prompt"]),
        steps,
        finish: *random.pick(&[
            FinishReason::Stop,
            FinishReason::Length,
            FinishReason::Abort,
        ]),
        params: OutputParams {
            stream: true,
            stream_interval: *random.pick(&[1, 1, 3, 50]),
            stop,
            include_stop_str_in_output: random.percent(30),
            min_tokens: *random.pick(&[0, 0, 0, 5]),
            skip_special_tokens: random.percent(50),
            spaces_between_special_tokens: random.percent(50),
            ..OutputParams::default()
        },
    }
}

/// The text of an answer, and its pieces with their tokens.
type Pieces = Vec<(String, Vec<u32>, Option<FinishReason>)>;

fn detokenized(answer: &Answer, stream: bool) -> Result<Pieces, String> {
    let mut processor = OutputProcessor::new(tokenizer_of(answer.format).clone());
    let params = OutputParams {
        stream,
        ..answer.params.clone()
    };
    processor.add_request("r", &answer.prompt, &params);
    let mut pieces = Vec::new();
    for (number, step) in (1..).zip(&answer.steps) {
        let last = number == answer.steps.len();
        let finish = last.then_some(answer.finish);
        let output = EngineOutput {
            request_id: "r".into(),
            new_token_ids: step.clone(),
            finish_reason: finish,
            stop_reason: finish
                .filter(|finish| *finish == FinishReason::Stop && number % 2 == 0)
                .map(|_| StopReason::Token(*step.last().unwrap())),
            logprobs: Vec::new(),
            prompt_logprobs: None,
            prefill_stats: None,
            draft_metrics: None,
        };
        for (_, output) in processor.process(vec![output]).outputs {
            for piece in output.outputs {
                pieces.push((piece.text, piece.token_ids, piece.finish_reason));
            }
        }
        if !processor.has_unfinished_requests() {
            break;
        }
    }
    match pieces.last() {
        Some((_, _, Some(_))) if !processor.has_unfinished_requests() => Ok(pieces),
        _ => Err("the answer does not end".into()),
    }
}

/// An answer in pieces has the same text as the whole one, and no stop string
/// in it.
#[test]
fn texts_of_answers() {
    damage::run("texts of answers", 4000, answer, |answer| {
        if answer.steps.is_empty() {
            return Ok("empty");
        }
        let (pieces, whole) = (detokenized(answer, true)?, detokenized(answer, false)?);
        let text: String = pieces.iter().map(|(text, ..)| text.as_str()).collect();
        let tokens: Vec<u32> = pieces.iter().flat_map(|(_, ids, _)| ids.clone()).collect();
        let [(all, ids, finish)] = &whole[..] else {
            return Err(format!("{} whole answers", whole.len()));
        };
        if (&text, &tokens, pieces.last().unwrap().2) != (all, ids, *finish) {
            return Err("the pieces are another answer".into());
        }
        let params = &answer.params;
        if params.min_tokens == 0 && !params.include_stop_str_in_output {
            if let Some(stop) = params.stop.iter().find(|stop| text.contains(*stop)) {
                return Err(format!("has the stop string {stop:?}"));
            }
        }
        Ok(if params.stop.is_empty() {
            "no stop string"
        } else {
            "stop strings"
        })
    });
}

/// The parsers take every answer apart, whole and in pieces, and lose nothing
/// that is not part of a call.
#[test]
fn parsed_answers() {
    damage::run("parsed answers", 4000, answer, |answer| {
        if answer.steps.is_empty() {
            return Ok("empty");
        }
        let parsers = ChatParsers::new(tokenizer_of(answer.format).clone(), answer.config);
        let mut kwargs = Dict::new();
        kwargs.insert("enable_thinking", answer.thinking.into());
        let options = ChatOptions {
            tools: Some(pyjson::loads(&answer.tools).unwrap()).filter(|t| *t != Value::None),
            chat_template_kwargs: kwargs,
            ..ChatOptions::default()
        };
        let request = ParserRequest::new(
            answer.mode,
            &options,
            answer.include_reasoning,
            answer.parallel,
        );
        let whole = detokenized(answer, false)?;
        let (text, ids, finish) = &whole[0];
        let parsed = parsers.parse(&request, &answer.prompt, text, ids, *finish);
        let mut stream = parsers.stream(&request, &answer.prompt);
        let (mut content, mut reasoning) = (String::new(), String::new());
        for (text, ids, finish) in detokenized(answer, true)? {
            let Ok(step) = stream.step(&text, &ids, finish) else {
                return Ok("error in the stream");
            };
            let _ = stream.reasoning_tokens();
            if let Some(delta) = step.delta {
                serde_json::to_string(&delta).map_err(|e| e.to_string())?;
                content.extend(delta.content.flatten());
                reasoning.extend(delta.reasoning.flatten());
            }
        }
        let Ok(parsed) = parsed else {
            return Ok("error");
        };
        let message = parsed.message;
        serde_json::to_string(&message.with_role("assistant")).map_err(|e| e.to_string())?;
        for call in &message.tool_calls {
            let arguments = &call.arguments;
            if pyjson::loads(arguments).is_err() {
                return Ok("calls with arguments that are no JSON");
            }
        }
        if !answer.config.reasoning && !answer.config.tools {
            let same = message.content.as_deref().unwrap_or_default() == text && content == *text;
            return if same {
                Ok("as it is")
            } else {
                Err("changed without a parser".into())
            };
        }
        Ok(if message.tool_calls.is_empty() {
            "no calls"
        } else {
            "calls"
        })
    });
}
