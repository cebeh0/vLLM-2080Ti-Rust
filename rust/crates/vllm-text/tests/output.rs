// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Replays the goldens of `kernels-aot/golden/output.sh` (run `p5-output`):
//! what the reference's output processor makes of the same engine outputs,
//! and the response formats of its routes. The same for Muse, for which the
//! reference has another detokenizer (`GOLDEN_SCRIPT=muse_output.py
//! kernels-aot/golden/text.sh`, run `p8-output`).
//!
//! Needs `RUSTPORT_GOLDEN_DIR`, `RUSTPORT_MODEL_DIR` and
//! `RUSTPORT_MODEL_DIR_MUSE` (`scripts/cargo-in-reference.sh` sets them).

mod common;

use std::collections::HashMap;
use std::sync::Arc;

use common::{assert_error, golden, ids, in_parallel, lines, muse_tokenizer, tokenizer};
use serde_json::{json, Value as Json};
use vllm_core::{DraftMetrics, FinishReason, PrefillStats, StopReason};
use vllm_text::logprobs::{Position, PromptLogprobRows};
use vllm_text::response::{
    chat_finish_reason, ChatCompletionLogProbs, CompletionLogProbs, CompletionTokenUsageInfo,
    LogprobStyle, PromptLogprobs, PromptTokenUsageInfo, UsageInfo,
};
use vllm_text::{bad_words, EngineOutput, OutputParams, OutputProcessor, RequestOutput, Tokenizer};

/// The recordings of one model.
struct Goldens {
    run: &'static str,
    tokenizer: fn() -> &'static Arc<Tokenizer>,
}

const QWEN4: Goldens = Goldens {
    run: "p5-output",
    tokenizer,
};
const MUSE: Goldens = Goldens {
    run: "p8-output",
    tokenizer: muse_tokenizer,
};

fn size(v: &Json) -> usize {
    v.as_u64().unwrap_or_else(|| panic!("not a size: {v}")) as usize
}

fn flag(v: &Json) -> bool {
    v.as_bool().unwrap_or_else(|| panic!("not a flag: {v}"))
}

fn strings(v: &Json) -> Vec<String> {
    let list = v.as_array().unwrap();
    list.iter()
        .map(|s| s.as_str().unwrap().to_owned())
        .collect()
}

fn finish_reason(v: &Json) -> Option<FinishReason> {
    let name = v.as_str()?;
    let reason = [
        FinishReason::Stop,
        FinishReason::Length,
        FinishReason::Abort,
        FinishReason::Error,
        FinishReason::Repetition,
    ]
    .into_iter()
    .find(|r| r.as_str() == name);
    Some(reason.unwrap_or_else(|| panic!("finish reason {name}")))
}

fn params(request: &Json) -> OutputParams {
    OutputParams {
        n: size(&request["n"]),
        stream: flag(&request["stream"]),
        stream_interval: request["interval"].as_u64().unwrap_or(1) as usize,
        stop: strings(&request["stop"]),
        include_stop_str_in_output: flag(&request["include"]),
        min_tokens: size(&request["min_tokens"]),
        skip_special_tokens: flag(&request["skip"]),
        spaces_between_special_tokens: flag(&request["spaces"]),
        logprobs: !request["logprobs"].is_null(),
        prompt_logprobs: request["prompt_logprobs"].as_i64(),
    }
}

fn engine_output(o: &Json) -> EngineOutput {
    let rows = o.get("logprobs").and_then(Json::as_array);
    let prompt = o.get("prompt_logprobs");
    EngineOutput {
        request_id: o["id"].as_str().unwrap().to_owned(),
        new_token_ids: ids(&o["tokens"]),
        finish_reason: finish_reason(&o["finish"]),
        stop_reason: match &o["stop"] {
            Json::Null => None,
            Json::String(s) if s == "repetition_detected" => Some(StopReason::RepetitionDetected),
            id => Some(StopReason::Token(size(id) as u32)),
        },
        logprobs: rows.map_or_else(Vec::new, |rows| {
            let entry = |e: &Json| (size(&e[0]) as u32, float(&e[1]));
            rows.iter()
                .map(|row| row.as_array().unwrap().iter().map(entry).collect())
                .collect()
        }),
        prompt_logprobs: prompt.map(|p| PromptLogprobRows {
            width: size(&p["width"]),
            token_ids: ids(&p["ids"]),
            logprobs: ids(&p["logprobs"])
                .into_iter()
                .map(f32::from_bits)
                .collect(),
            ranks: ids(&p["ranks"]).into_iter().map(i64::from).collect(),
        }),
        prefill_stats: o.get("prefill").map(|p| PrefillStats {
            num_prompt_tokens: 0,
            num_cached_tokens: size(&p[0]),
            num_cache_creation_tokens: size(&p[1]),
        }),
        draft_metrics: None,
    }
}

/// Python writes `-Infinity`, which [`lines`] turns into a string.
fn float(v: &Json) -> f64 {
    match v.as_str() {
        Some(text) => text.parse().unwrap(),
        None => v.as_f64().unwrap(),
    }
}

fn number(v: f64) -> Json {
    if v.is_finite() {
        json!(v)
    } else {
        json!("-inf")
    }
}

fn position_json(position: &Position) -> Json {
    let entries = position.iter().map(|e| {
        let logprob = number(e.logprob);
        match e.rank {
            Some(rank) => json!([e.token_id, logprob, rank, e.text]),
            None => json!([e.token_id, logprob, e.text]),
        }
    });
    entries.collect()
}

fn output_json(output: &RequestOutput) -> Json {
    let pieces: Vec<Json> = output
        .outputs
        .iter()
        .map(|c| {
            let mut piece = json!({
                "index": c.index, "text": c.text, "tokens": c.token_ids,
                "finish": c.finish_reason.map(FinishReason::as_str), "stop": c.stop_reason,
            });
            if let Some(positions) = &c.logprobs {
                piece["logprobs"] = positions.iter().map(position_json).collect();
            }
            piece
        })
        .collect();
    let mut made = json!({
        "finished": output.finished, "cached": output.num_cached_tokens,
        "created": output.num_cache_creation_tokens, "outputs": pieces,
    });
    if let Some(prompt) = &output.prompt_logprobs {
        made["prompt_logprobs"] = prompt
            .iter()
            .map(|p| p.as_ref().map(position_json))
            .collect();
    }
    made
}

/// The formats of the routes for one output that was read.
fn check_formats(
    tok: &Tokenizer,
    want: &Json,
    output: &RequestOutput,
    request: &Json,
    context: &str,
) {
    let num = request["logprobs"].as_i64();
    for choice in want["choices"].as_array().unwrap() {
        let index = size(&choice["index"]);
        let piece = output.outputs.iter().find(|c| c.index == index).unwrap();
        let positions = piece.logprobs.as_ref().unwrap();
        let (all, as_id) = (flag(&choice["all"]), flag(&choice["as_id"]));
        let completion = LogprobStyle::completion(num, all, as_id);
        let made = CompletionLogProbs::new(
            tok,
            &piece.token_ids,
            positions.iter().map(Some),
            size(&choice["offset"]),
            completion,
        );
        let text = |v: &Json| v.as_str().unwrap().to_owned();
        assert_eq!(
            serde_json::to_string(&made).unwrap(),
            text(&choice["completion"]),
            "{context}: completion"
        );
        let style = LogprobStyle::chat(choice["top"].as_i64(), all, as_id);
        let made = ChatCompletionLogProbs::new(positions, style);
        assert_eq!(
            serde_json::to_string(&made).unwrap(),
            text(&choice["chat"]),
            "{context}: chat"
        );
        if let Some(echo) = choice.get("echo") {
            let prompt = output.prompt_logprobs.as_ref().unwrap();
            let tokens = [&ids(&request["prompt"])[..], &piece.token_ids].concat();
            let all = prompt.iter().map(Option::as_ref);
            let made = CompletionLogProbs::new(
                tok,
                &tokens,
                all.chain(positions.iter().map(Some)),
                0,
                completion,
            );
            assert_eq!(
                serde_json::to_string(&made).unwrap(),
                text(echo),
                "{context}: echo"
            );
        }
    }
    if let Some(prompt) = want.get("prompt") {
        let made = PromptLogprobs(output.prompt_logprobs.as_ref().unwrap());
        assert_eq!(
            format!(
                "{{\"prompt_logprobs\":{}}}",
                serde_json::to_string(&made).unwrap()
            ),
            prompt.as_str().unwrap(),
            "{context}: prompt"
        );
    }
}

/// The reference aborts a request's children in no defined order (a set),
/// and takes the prefix-cache counts of one of them. With several children
/// aborted, sorts them and takes the counts out; `counts` are the children's.
fn without_order_of_aborts(output: &mut Json, counts: &[(Json, Json)], context: &str) {
    let pieces = output["outputs"].as_array_mut().unwrap();
    if pieces.iter().filter(|c| c["finish"] == "abort").count() < 2 {
        return;
    }
    pieces.sort_by_key(|c| size(&c["index"]));
    let own = (output["cached"].take(), output["created"].take());
    // A child without output has none yet.
    let none = own == (json!(0), json!(0));
    assert!(none || counts.contains(&own), "{context}: {own:?}");
}

fn replay(tok: &Arc<Tokenizer>, file: &str, case_index: usize, case: &Json) {
    let mut processor = OutputProcessor::new(tok.clone());
    let requests: HashMap<&str, &Json> = case["requests"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| (r["id"].as_str().unwrap(), r))
        .collect();
    let mut queues: HashMap<String, RequestOutput> = HashMap::new();
    // Each request's prefix-cache counts, one pair per child.
    let mut counts: HashMap<String, Vec<(Json, Json)>> = HashMap::new();
    let deliver = |queues: &mut HashMap<String, RequestOutput>, id: String, output| match queues
        .get_mut(&id)
    {
        Some(waiting) => waiting.merge(output),
        None => {
            queues.insert(id, output);
        }
    };
    for (id, request) in &requests {
        processor.add_request(id, &ids(&request["prompt"]), &params(request));
    }
    for (at, event) in case["events"].as_array().unwrap().iter().enumerate() {
        let context = format!("{file} case {case_index} event {at}");
        match event["ev"].as_str().unwrap() {
            "step" => {
                let outputs = event["outputs"].as_array().unwrap();
                for output in outputs {
                    if let Some(prefill) = output.get("prefill") {
                        let id = output["id"].as_str().unwrap();
                        let id = id.split_once('_').map_or(id, |(_, id)| id);
                        let pair = (prefill[0].clone(), prefill[1].clone());
                        counts.entry(id.to_owned()).or_default().push(pair);
                    }
                }
                let done = processor.process(outputs.iter().map(engine_output).collect());
                assert_eq!(json!(done.to_abort), event["to_abort"], "{context}");
                for (id, output) in done.outputs {
                    deliver(&mut queues, id, output);
                }
            }
            "abort" => {
                let mut aborted = Vec::new();
                for id in strings(&event["ids"]) {
                    let (ids, last) = processor.abort(&id);
                    aborted.extend(ids);
                    if let Some(last) = last {
                        deliver(&mut queues, id, last);
                    }
                }
                aborted.sort();
                assert_eq!(json!(aborted), event["aborted"], "{context}");
            }
            _ => {
                let id = event["req"].as_str().unwrap();
                let output = queues.remove(id);
                let mut got = output.as_ref().map_or(Json::Null, output_json);
                let mut want = event["out"].clone();
                if !got.is_null() && !want.is_null() {
                    let counts = counts.get(id).map_or(&[][..], Vec::as_slice);
                    without_order_of_aborts(&mut got, counts, &context);
                    without_order_of_aborts(&mut want, counts, &context);
                }
                assert!(
                    got == want,
                    "{context}\n  port:      {got}\n  reference: {want}\n  request: {}",
                    requests[id]
                );
                if let (Some(output), Some(formats)) = (&output, event.get("formats")) {
                    check_formats(tok, formats, output, requests[id], &context);
                }
            }
        }
    }
    assert!(!processor.has_unfinished_requests());
}

fn replay_all(goldens: &Goldens, file: &str, count: usize) {
    let cases = lines(goldens.run, file, count);
    let cases: Vec<(usize, Json)> = cases.into_iter().enumerate().collect();
    in_parallel(&cases, |part| {
        for (i, case) in part {
            replay((goldens.tokenizer)(), file, *i, case);
        }
    });
}

/// The text each token adds, over any token ids and prompts.
fn check_detokenizer(goldens: &Goldens) {
    let cases = lines(goldens.run, "text.jsonl", 6500);
    in_parallel(&cases, |part| {
        for case in part {
            let params = OutputParams {
                stream: true,
                skip_special_tokens: flag(&case["skip"]),
                spaces_between_special_tokens: flag(&case["spaces"]),
                ..OutputParams::default()
            };
            let mut processor = OutputProcessor::new((goldens.tokenizer)().clone());
            processor.add_request("r", &ids(&case["prompt"]), &params);
            let deltas: Vec<String> = ids(&case["ids"])
                .into_iter()
                .map(|token| {
                    let done = processor.process(vec![EngineOutput {
                        request_id: "r".to_owned(),
                        new_token_ids: vec![token],
                        finish_reason: None,
                        stop_reason: None,
                        logprobs: Vec::new(),
                        prompt_logprobs: None,
                        prefill_stats: None,
                        draft_metrics: None,
                    }]);
                    let (_, output) = done.outputs.into_iter().next().unwrap();
                    output.outputs.into_iter().next().unwrap().text
                })
                .collect();
            assert_eq!(json!(deltas), case["deltas"], "{case}");
        }
    });
}

#[test]
fn detokenizer() {
    check_detokenizer(&QWEN4);
}

#[test]
fn detokenizer_of_muse() {
    check_detokenizer(&MUSE);
}

#[test]
fn stop_strings_steps_and_readers() {
    replay_all(&QWEN4, "stop.jsonl", 4000);
}

#[test]
fn stop_strings_steps_and_readers_of_muse() {
    replay_all(&MUSE, "stop.jsonl", 4000);
}

#[test]
fn logprobs_and_their_formats() {
    replay_all(&QWEN4, "logprobs.jsonl", 1500);
}

#[test]
fn logprobs_and_their_formats_of_muse() {
    replay_all(&MUSE, "logprobs.jsonl", 1500);
}

fn check_bad_words(goldens: &Goldens) {
    for case in lines(goldens.run, "words.jsonl", 3021) {
        let mut words: Vec<String> = Vec::new();
        for word in strings(&case["words"]) {
            // `SamplingParams` drops repeated words.
            if !words.contains(&word) {
                words.push(word);
            }
        }
        match bad_words::token_ids((goldens.tokenizer)(), &words) {
            Ok(made) => {
                let none = json!(null);
                let want = case.get("ids").unwrap_or(&none);
                let want = if want.is_null() { &json!([]) } else { want };
                assert_eq!(json!(made), *want, "{words:?} {case}");
            }
            Err(e) => {
                let want = &case["error"];
                assert_error(&e, want, &case);
                assert_eq!(e.to_string(), want["text"].as_str().unwrap());
            }
        }
    }
}

#[test]
fn bad_words_become_tokens() {
    check_bad_words(&QWEN4);
}

#[test]
fn bad_words_become_tokens_of_muse() {
    check_bad_words(&MUSE);
}

#[test]
fn usage_finish_reasons_and_stop_checks() {
    let want: Json = serde_json::from_str(&golden(QWEN4.run, "format.json")).unwrap();
    let usage = want["usage"].as_array().unwrap();
    assert_eq!(usage.len(), 96);
    for case in usage {
        let mut made = UsageInfo::new(2500, 40);
        if flag(&case[0]) {
            let modalities = case[3].as_object().into_iter().flatten();
            made.prompt_tokens_details = Some(PromptTokenUsageInfo {
                cached_tokens: Some(size(&case[1])),
                created_cache_tokens: Some(size(&case[2])),
                multimodal_tokens: modalities.map(|(m, n)| (m.clone(), size(n))).collect(),
            });
        }
        made.completion_tokens_details = case[4].as_u64().map(|n| CompletionTokenUsageInfo {
            reasoning_tokens: n as usize,
        });
        assert_eq!(serde_json::to_string(&made).unwrap(), case[5], "{case}");
    }
    let finish = want["finish"].as_array().unwrap();
    assert_eq!(finish.len(), 20);
    for case in finish {
        let made = chat_finish_reason(finish_reason(&case[0]), flag(&case[2]), flag(&case[1]));
        assert_eq!(made, case[3], "{case}");
    }
    for case in want["stop"].as_array().unwrap() {
        let stop = match &case[0] {
            Json::Null => Vec::new(),
            Json::String(s) => vec![s.clone()],
            list => strings(list),
        };
        let params = OutputParams {
            stop,
            ..OutputParams::default()
        };
        match params.verify() {
            Ok(()) => assert_eq!(json!(params.stop), case[1]),
            Err(e) => assert_error(&e, &case[2], case),
        }
    }
}

/// A request the engine refuses takes its other answers' states with it one
/// by one; its reader's id comes back each time.
#[test]
fn refused_requests_leave_nothing() {
    let mut processor = OutputProcessor::new(tokenizer().clone());
    let params = OutputParams {
        n: 2,
        ..OutputParams::default()
    };
    let ids = processor.add_request("r", &[1, 2], &params);
    assert_eq!(ids, ["0_r", "1_r"]);
    assert_eq!(processor.reject("0_r").as_deref(), Some("r"));
    assert_eq!(processor.reject("0_r"), None);
    assert_eq!(processor.reject("1_r").as_deref(), Some("r"));
    assert!(!processor.has_unfinished_requests());
    assert_eq!(processor.abort("r"), (Vec::new(), None));
}

/// A request's drafts come with its last piece, also when that is put
/// together with earlier ones (`RequestOutput.add`), unless a stop string
/// ended it: then the engine's own end is still to come.
#[test]
fn drafts_come_with_the_last_piece() {
    let drafts = DraftMetrics {
        histogram: vec![0, 0, 1, 0, 0, 0, 0, 0],
        num_draft_tokens: 7,
        per_step_accepted: vec![2],
        per_step_drafted: vec![7],
    };
    let output = |tokens: &[u32], last: bool| EngineOutput {
        request_id: "r".to_owned(),
        new_token_ids: tokens.to_vec(),
        finish_reason: last.then_some(FinishReason::Length),
        stop_reason: None,
        logprobs: Vec::new(),
        prompt_logprobs: None,
        prefill_stats: None,
        draft_metrics: last.then(|| drafts.clone()),
    };
    let text = tokenizer().encode("one two three", false).unwrap();
    let (first, rest) = text.split_at(1);
    for stop in [None, Some("two")] {
        let mut processor = OutputProcessor::new(tokenizer().clone());
        let params = OutputParams {
            stream: true,
            stop: stop.into_iter().map(str::to_owned).collect(),
            ..OutputParams::default()
        };
        processor.add_request("r", &[1, 2], &params);
        let mut pieces = processor.process(vec![output(first, false)]).outputs;
        assert_eq!(pieces[0].1.outputs[0].draft_metrics, None);
        pieces.extend(
            processor
                .process(vec![output(rest, stop.is_none())])
                .outputs,
        );
        let mut pieces = pieces.into_iter().map(|(_, piece)| piece);
        let mut whole = pieces.next().unwrap();
        pieces.for_each(|piece| whole.merge(piece));
        assert!(whole.finished);
        let want = stop.is_none().then_some(&drafts);
        assert_eq!(whole.outputs[0].draft_metrics.as_ref(), want);
    }
}
