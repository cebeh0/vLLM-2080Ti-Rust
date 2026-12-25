// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Whole exchanges against the reference's server: 10000 requests to the
//! completions, chat and tokenize routes, with the engine's part played from
//! the recording (`kernels-aot/golden/http_server.py`, parts `serve-*`).
//! Compared are what the engine gets, each piece of the answer together with
//! the step it came with, and which requests are aborted when.

mod common;

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::{Arc, LazyLock, Mutex};

use common::{config_of, in_parallel, lines, route, start, Exchange};
use fancy_regex::Regex;
use serde_json::{json, Value as Json};
use vllm_core::{DraftMetrics, FinishReason, PrefillStats, StopReason};
use vllm_model::sampler::SamplingParams;
use vllm_runner::engine::{
    EngineCommand, EngineEvent, EngineInbox, EngineRequest, EngineStats, RequestOutput,
};
use vllm_runner::request::RouteSampling;
use vllm_runner::runner::PromptLogprobs;
use vllm_server::Service;

static COUNTER: LazyLock<Regex> = LazyLock::new(|| {
    let names = "prompt_tokens|generation_tokens|request_success|spec_decode_\\w+";
    let reason = r#"(?:.*(?:finished_reason|position)="(\w+)")?"#;
    Regex::new(&format!(
        r"(?m)^(vllm:(?:{names})_total)\{{{reason}.*\}} (.*)$"
    ))
    .unwrap()
});

fn ints(v: &Json) -> Vec<i64> {
    let list = v.as_array().unwrap();
    list.iter().map(|v| v.as_i64().unwrap()).collect()
}

fn size(v: &Json) -> usize {
    usize::try_from(v.as_u64().unwrap()).unwrap()
}

fn output(o: &Json, id: String) -> RequestOutput {
    let logprob = |v: &Json| match v.as_str() {
        Some(text) => text.parse().unwrap(),
        None => v.as_f64().unwrap(),
    };
    let entry = |e: &Json| (e[0].as_i64().unwrap(), logprob(&e[1]));
    let rows = o.get("logprobs").and_then(Json::as_array);
    RequestOutput {
        request_id: id,
        new_token_ids: ints(&o["tokens"]),
        finish_reason: match o["finish"].as_str() {
            None => None,
            Some("stop") => Some(FinishReason::Stop),
            Some("length") => Some(FinishReason::Length),
            Some("abort") => Some(FinishReason::Abort),
            Some("error") => Some(FinishReason::Error),
            Some("repetition") => Some(FinishReason::Repetition),
            Some(other) => panic!("{other}"),
        },
        stop_reason: match &o["stop"] {
            Json::Null => None,
            Json::String(_) => Some(StopReason::RepetitionDetected),
            id => Some(StopReason::Token(id.as_u64().unwrap().try_into().unwrap())),
        },
        prefill_stats: o.get("prefill").map(|p| PrefillStats {
            num_prompt_tokens: size(&p[0]),
            num_cached_tokens: size(&p[1]),
            num_cache_creation_tokens: size(&p[2]),
        }),
        logprobs: rows.map_or_else(Vec::new, |rows| {
            rows.iter()
                .map(|row| row.as_array().unwrap().iter().map(entry).collect())
                .collect()
        }),
        prompt_logprobs: o.get("prompt_logprobs").map(|p| PromptLogprobs {
            width: size(&p["width"]),
            token_ids: ints(&p["ids"]),
            logprobs: ints(&p["logprobs"])
                .into_iter()
                .map(|bits| f32::from_bits(u32::try_from(bits).unwrap()))
                .collect(),
            ranks: ints(&p["ranks"]),
        }),
        records: Vec::new(),
        draft_metrics: o.get("drafts").map(|d| {
            let counts = |name: &str| d[name].as_array().unwrap().iter().map(size).collect();
            DraftMetrics {
                histogram: counts("histogram"),
                num_draft_tokens: size(&d["num_draft_tokens"]),
                per_step_accepted: counts("per_step_accepted"),
                per_step_drafted: counts("per_step_drafted"),
            }
        }),
    }
}

/// Equal up to the kind of a number.
fn same(a: &Json, b: &Json) -> bool {
    match (a, b) {
        (Json::Number(a), Json::Number(b)) => a == b || a.as_f64() == b.as_f64(),
        (Json::Array(a), Json::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same(a, b))
        }
        _ => a == b,
    }
}

/// The first field that differs from the reference's `SamplingParams`.
fn params_differ(params: &SamplingParams, want: &Json) -> Option<String> {
    let mut got = params.to_json().unwrap();
    let stops = got["stop_token_ids"].as_array_mut().unwrap();
    stops.sort_by_key(|id| id.as_i64());
    want.as_object().unwrap().iter().find_map(|(name, want)| {
        let got = &got[name];
        let empty = |v: &Json| v.is_null() || v.as_array().is_some_and(Vec::is_empty);
        let optional = ["logit_bias", "bad_words", "bad_words_token_ids"];
        if same(got, want) || (optional.contains(&&**name) && empty(got) && empty(want)) {
            return None;
        }
        Some(format!("{name}: got {got} want {want}"))
    })
}

struct Server {
    service: Arc<Service>,
    inbox: EngineInbox,
    /// What the scheduler counted so far.
    stats: RefCell<EngineStats>,
}

impl Server {
    fn new(config: &str, first: &Json, route: &RouteSampling) -> Self {
        let (service, inbox) = start(config_of(config, first), route);
        let mut stats = EngineStats::default();
        if config == "drafts" {
            stats.totals.drafts.num_accepted_tokens_per_pos = vec![0; 7];
        }
        // As the engine does when it has started.
        let event = EngineEvent::Stats(stats.clone());
        service.frontend().handle(event);
        let stats = RefCell::new(stats);
        Self {
            service,
            inbox,
            stats,
        }
    }

    /// The drafts of a step: how many each request had, and how many of them
    /// it accepted.
    fn count_drafts(&self, verified: &[Json]) {
        let mut stats = self.stats.borrow_mut();
        let drafts = &mut stats.totals.drafts;
        for request in verified {
            let accepted = size(&request[1]);
            drafts.num_drafts += 1;
            drafts.num_draft_tokens += size(&request[0]);
            drafts.num_accepted_tokens += accepted;
            for count in &mut drafts.num_accepted_tokens_per_pos[..accepted] {
                *count += 1;
            }
        }
        let event = EngineEvent::Stats(stats.clone());
        self.service.frontend().handle(event);
    }

    fn metrics_page(&self) -> String {
        let page = json!({"path": "/metrics", "body": "", "sent_headers": []});
        Exchange::new(&self.service, "GET", &page).text()
    }

    /// The requests and aborts that reached the engine since the last call.
    fn commands(&self) -> (Vec<EngineRequest>, Vec<String>) {
        let (mut added, mut aborted) = (Vec::new(), Vec::new());
        while let Some(command) = self.inbox.try_command() {
            match command {
                EngineCommand::Add(request) => added.push(*request),
                EngineCommand::Abort(ids) => aborted.extend(ids),
            }
        }
        (added, aborted)
    }

    /// The counters of `/metrics` that the outputs of the engine move.
    fn counters(&self) -> BTreeMap<(String, String), i64> {
        let page = self.metrics_page();
        COUNTER
            .captures_iter(&page)
            .map(|found| {
                let found = found.unwrap();
                let part = |at| found.get(at).map_or("", |part| part.as_str()).to_owned();
                ((part(1), part(2)), part(3).parse::<f64>().unwrap() as i64)
            })
            .collect()
    }

    /// Plays an exchange, and looks at what `/metrics` counts of it.
    fn check(&self, case: &Json) -> Result<(), String> {
        let before = self.counters();
        self.play(case)?;
        if !self.service.frontend().is_idle() {
            return Err("something is left of the request".into());
        }
        let counted: Vec<Json> = self
            .counters()
            .into_iter()
            .filter(|(key, value)| *value != before[key])
            .map(|(key, value)| json!([key.0, key.1, value - before[&key]]))
            .collect();
        if json!(counted) == case["counted"] {
            Ok(())
        } else {
            Err(format!(
                "counted {}\nwant    {}",
                json!(counted),
                case["counted"]
            ))
        }
    }

    fn play(&self, case: &Json) -> Result<(), String> {
        let mut exchange = Exchange::new(&self.service, "POST", case);

        let (added, _) = self.commands();
        let want = case["engine"].as_array().unwrap();
        if added.len() != want.len() {
            return Err(format!(
                "{} requests for the engine, want {}\n{}",
                added.len(),
                want.len(),
                exchange.differs(case).unwrap_or_default()
            ));
        }
        for (got, want) in added.iter().zip(want) {
            if got.prompt_token_ids != ints(&want["prompt"]) {
                return Err(format!(
                    "prompt: got {:?}\nwant {}",
                    got.prompt_token_ids, want["prompt"]
                ));
            }
            if got.cache_salt.as_deref() != want["salt"].as_str() {
                return Err(format!(
                    "salt: got {:?} want {}",
                    got.cache_salt, want["salt"]
                ));
            }
            if let Some(field) = params_differ(&got.params, &want["params"]) {
                return Err(field);
            }
        }

        let place = |id: &String| {
            let own = added.iter().position(|request| request.id == *id);
            own.unwrap_or_else(|| panic!("abort of {id}, which the engine never got")) as i64
        };
        let steps = case["steps"].as_array().unwrap();
        for (number, step) in (1..).zip(steps) {
            let outputs = step["outputs"].as_array().unwrap();
            let outputs = outputs
                .iter()
                .map(|o| output(o, added[size(&o["place"])].id.clone()))
                .collect();
            self.service
                .frontend()
                .handle(EngineEvent::Outputs(outputs));
            if let Some(verified) = step["verified"].as_array() {
                self.count_drafts(verified);
            }
            exchange.poll(number);
            let left = case["left"].as_u64() == Some(number);
            if left {
                exchange.leave();
            }
            let mut aborted: Vec<i64> = self.commands().1.iter().map(place).collect();
            aborted.sort_unstable();
            let want = ints(if left {
                &case["aborted"]
            } else {
                &step["aborted"]
            });
            // After an error in a stream the reference lets go of the other
            // requests only when Python collects its generator.
            let failed = number == steps.len() as u64 && exchange.failed_in_stream();
            let missing = want.iter().any(|place| !aborted.contains(place));
            if aborted != want && (missing || !failed) {
                return Err(format!("step {number} aborts {aborted:?}, want {want:?}"));
            }
            if left {
                return Ok(());
            }
        }
        exchange.differs(case).map_or(Ok(()), Err)
    }
}

fn check_file(config: &str) {
    let cases = lines(&format!("serve-{config}.jsonl"), 2501);
    let (first, cases) = cases.split_first().unwrap();
    let route = route();
    let numbered: Vec<_> = (2..).zip(cases).collect();
    let failures = Mutex::new(Vec::new());
    in_parallel(&numbered, |part| {
        let server = Server::new(config, first, &route);
        for (line, case) in part {
            if let Err(difference) = server.check(case) {
                let text = format!("line {line} {}: {difference}", case["path"]);
                failures.lock().unwrap().push((*line, text));
            }
        }
    });
    let mut failures = failures.into_inner().unwrap();
    failures.sort();
    for (_, text) in failures.iter().take(12) {
        eprintln!("{text}\n");
    }
    assert!(failures.is_empty(), "{} exchanges differ", failures.len());
}

/// The answers of a server with a draft model: the counts of a request, those
/// of `/metrics`, and the parameters that do not go with drafts.
#[test]
fn answers_with_drafts() {
    check_file("drafts");
}

/// What `/metrics` says about drafts is what the reference's page says, and
/// without a draft model it says nothing.
#[test]
fn metrics_page_with_drafts() {
    let first = &lines("serve-drafts.jsonl", 2501)[0];
    let created = Regex::new(r"(_created\{.*\}) .*").unwrap();
    for (config, want) in [("drafts", first["page"].clone()), ("launcher", json!([]))] {
        let page = Server::new(config, first, &route()).metrics_page();
        let page = created.replace_all(&page, "$1 0");
        let got: Vec<&str> = page
            .lines()
            .filter(|line| line.contains("vllm:spec_decode_"))
            .collect();
        assert_eq!(json!(got), want);
    }
}

#[test]
fn answers_with_a_reasoning_parser() {
    check_file("launcher");
}

#[test]
fn answers_with_a_tool_parser() {
    check_file("tools");
}

#[test]
fn answers_without_a_parser() {
    check_file("plain");
}
