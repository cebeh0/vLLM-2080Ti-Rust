// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! `GET /metrics`: the gauges and counters of `v1/metrics/loggers.py` that
//! describe the scheduler and the tokens, in Prometheus' text format. The
//! launcher reads `vllm:kv_cache_usage_perc`. Histograms, and what the
//! reference says about its Python process, are not here.

use std::fmt::Write;
use std::sync::{Mutex, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

use vllm_core::FinishReason;
use vllm_runner::engine::EngineStats;
use vllm_text::output::Processed;

const FINISH_REASONS: [FinishReason; 5] = [
    FinishReason::Stop,
    FinishReason::Length,
    FinishReason::Abort,
    FinishReason::Error,
    FinishReason::Repetition,
];

#[derive(Debug)]
pub(crate) struct Metrics {
    /// Escaped for a label.
    model_name: String,
    /// Seconds since the epoch.
    created: f64,
    values: Mutex<Values>,
}

#[derive(Debug, Clone, Default)]
struct Values {
    engine: EngineStats,
    prompt_tokens: usize,
    generation_tokens: usize,
    /// `generation_tokens` when `engine` came: the two belong to the same
    /// step.
    engine_generation_tokens: usize,
    /// Per finish reason.
    finished: [usize; FINISH_REASONS.len()],
}

impl Metrics {
    pub fn new(model_name: &str) -> Self {
        Self {
            model_name: model_name
                .replace('\\', r"\\")
                .replace('\n', r"\n")
                .replace('"', "\\\""),
            created: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0.0, |time| time.as_secs_f64()),
            values: Mutex::default(),
        }
    }

    fn update(&self, change: impl FnOnce(&mut Values)) {
        change(&mut self.values.lock().unwrap_or_else(PoisonError::into_inner));
    }

    pub fn set_engine(&self, stats: EngineStats) {
        self.update(|values| {
            values.engine = stats;
            values.engine_generation_tokens = values.generation_tokens;
        });
    }

    /// Counts what a step of the engine brought. A request that its client
    /// gave up is not among those that ended.
    pub fn count(&self, step: &Processed) {
        self.update(|values| {
            values.prompt_tokens += step.prompt_tokens;
            values.generation_tokens += step.generation_tokens;
            for (reason, count) in FINISH_REASONS.iter().zip(&mut values.finished) {
                *count += step.finished.iter().filter(|own| *own == reason).count();
            }
        });
    }

    /// The engine's numbers and the tokens generated up to then.
    pub fn engine(&self) -> (EngineStats, usize) {
        let values = self.values.lock().unwrap_or_else(PoisonError::into_inner);
        (values.engine.clone(), values.engine_generation_tokens)
    }

    /// The page as Prometheus reads it.
    pub fn render(&self) -> String {
        let values = self
            .values
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        let Self {
            model_name,
            created,
            ..
        } = self;
        // Prometheus' client sorts the labels.
        let labels = format!("engine=\"0\",model_name=\"{model_name}\"");
        let engine = values.engine;
        let mut page = String::new();
        // Writing to a string cannot fail.
        for (name, help, value) in [
            (
                "num_requests_running",
                "Number of requests in model execution batches.",
                engine.running as f64,
            ),
            (
                "num_requests_waiting",
                "Number of requests waiting to be processed.",
                engine.waiting as f64,
            ),
            (
                "kv_cache_usage_perc",
                "KV-cache usage. 1 means 100 percent usage.",
                engine.kv_cache_usage,
            ),
        ] {
            let _ = write!(
                page,
                "# HELP vllm:{name} {help}\n# TYPE vllm:{name} gauge\n\
                 vllm:{name}{{{labels}}} {value:?}\n"
            );
        }
        let mut counter = |name: &str, help: &str, values: &[(String, usize)]| {
            let _ = write!(
                page,
                "# HELP vllm:{name}_total {help}\n# TYPE vllm:{name}_total counter\n"
            );
            for (labels, value) in values {
                let value = *value as f64;
                let _ = writeln!(page, "vllm:{name}_total{{{labels}}} {value:?}");
            }
            let _ = write!(
                page,
                "# HELP vllm:{name}_created {help}\n# TYPE vllm:{name}_created gauge\n"
            );
            for (labels, _) in values {
                let _ = writeln!(page, "vllm:{name}_created{{{labels}}} {created:?}");
            }
        };
        for (name, help, value) in [
            (
                "prefix_cache_queries",
                "Prefix cache queries, in terms of number of queried tokens.",
                engine.totals.prefix_cache_queries,
            ),
            (
                "prefix_cache_hits",
                "Prefix cache hits, in terms of number of cached tokens.",
                engine.totals.prefix_cache_hits,
            ),
            (
                "num_preemptions",
                "Cumulative number of preemption from the engine.",
                engine.totals.preemptions,
            ),
            (
                "prompt_tokens",
                "Number of prefill tokens processed.",
                values.prompt_tokens,
            ),
            (
                "generation_tokens",
                "Number of generation tokens processed.",
                values.generation_tokens,
            ),
        ] {
            counter(name, help, &[(labels.clone(), value)]);
        }
        let finished: Vec<_> = FINISH_REASONS
            .iter()
            .zip(values.finished)
            .map(|(reason, count)| {
                let reason = reason.as_str();
                let labels = format!(
                    "engine=\"0\",finished_reason=\"{reason}\",model_name=\"{model_name}\""
                );
                (labels, count)
            })
            .collect();
        counter(
            "request_success",
            "Count of successfully processed requests.",
            &finished,
        );
        // Only an engine that decodes with drafts has places for them.
        let drafts = &engine.totals.drafts;
        if drafts.num_accepted_tokens_per_pos.is_empty() {
            return page;
        }
        for (name, help, value) in [
            (
                "spec_decode_num_drafts",
                "Number of spec decoding drafts.",
                drafts.num_drafts,
            ),
            (
                "spec_decode_num_draft_tokens",
                "Number of draft tokens.",
                drafts.num_draft_tokens,
            ),
            (
                "spec_decode_num_accepted_tokens",
                "Number of accepted tokens.",
                drafts.num_accepted_tokens,
            ),
        ] {
            counter(name, help, &[(labels.clone(), value)]);
        }
        let per_place: Vec<_> = (drafts.num_accepted_tokens_per_pos.iter().enumerate())
            .map(|(place, count)| (format!("{labels},position=\"{place}\""), *count))
            .collect();
        counter(
            "spec_decode_num_accepted_tokens_per_pos",
            "Accepted tokens per draft position.",
            &per_place,
        );
        page
    }
}
