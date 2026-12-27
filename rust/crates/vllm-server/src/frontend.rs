// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Between the routes and the engine (`v1/engine/async_llm.py`): gives the
//! engine its requests, turns what it returns into the outputs of each
//! request, and wakes the reader of a response.
//!
//! The reference has a queue per prompt and merges them; here a response has
//! one queue with a place per prompt. As there, outputs of a prompt that
//! arrive before the reader took the last one are merged with it.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use tokio::sync::Notify;
use vllm_media::processor::PromptImage;
use vllm_runner::engine::{EngineClient, EngineEvent, EngineRequest};
use vllm_sys::dist::log_line;
use vllm_text::parser::random_id;
use vllm_text::{OutputProcessor, RequestOutput, Tokenizer};

use crate::error::Failure;
use crate::metrics::Metrics;
use crate::sampling::Sampling;

/// `EngineDeadError` as the client reads it.
const ENGINE_DEAD: &str = "The server had an error while processing your request.";

/// Every reader and writer leaves the data whole, so a panic in one of them
/// is no reason to stop the others.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// One prompt for the engine.
#[derive(Debug)]
pub(crate) struct Job {
    pub id: String,
    pub prompt: Vec<i64>,
    pub images: Vec<PromptImage>,
    /// With the parameters after `process_inputs`.
    pub sampling: Sampling,
    pub cache_salt: Option<String>,
}

#[derive(Debug)]
pub struct Frontend {
    engine: EngineClient,
    max_model_len: usize,
    state: Mutex<State>,
    dead: AtomicBool,
    pub(crate) metrics: Metrics,
}

#[derive(Debug)]
struct State {
    processor: OutputProcessor,
    /// By request id.
    readers: HashMap<String, Reader>,
}

/// Where the outputs of a request go.
#[derive(Debug)]
struct Reader {
    queue: Arc<Queue>,
    place: usize,
}

/// The outputs of one response's prompts.
#[derive(Debug)]
struct Queue {
    slots: Mutex<Slots>,
    ready: Notify,
}

#[derive(Debug)]
struct Slots {
    waiting: Vec<Option<RequestOutput>>,
    /// The places with an output, the longest waiting first.
    order: VecDeque<usize>,
    failure: Option<Failure>,
    /// Prompts whose last output has not been taken.
    open: usize,
}

impl Queue {
    fn put(&self, place: usize, output: RequestOutput) {
        let mut slots = lock(&self.slots);
        match &mut slots.waiting[place] {
            Some(own) => own.merge(output),
            empty => {
                *empty = Some(output);
                slots.order.push_back(place);
            }
        }
        self.ready.notify_one();
    }

    fn fail(&self, failure: Failure) {
        lock(&self.slots).failure.get_or_insert(failure);
        self.ready.notify_one();
    }
}

impl Frontend {
    pub fn new(
        tokenizer: Arc<Tokenizer>,
        engine: EngineClient,
        max_model_len: usize,
        model_name: &str,
    ) -> Arc<Self> {
        Arc::new(Self {
            engine,
            max_model_len,
            state: Mutex::new(State {
                processor: OutputProcessor::new(tokenizer),
                readers: HashMap::new(),
            }),
            dead: AtomicBool::new(false),
            metrics: Metrics::new(model_name),
        })
    }

    /// Whether the engine can still answer (`check_health`).
    pub fn is_alive(&self) -> bool {
        !self.dead.load(Ordering::Acquire)
    }

    /// Whether nothing is left of any request.
    pub fn is_idle(&self) -> bool {
        let state = lock(&self.state);
        state.readers.is_empty() && !state.processor.has_unfinished_requests()
    }

    pub(crate) fn check_alive(&self) -> Result<(), Failure> {
        if self.is_alive() {
            Ok(())
        } else {
            Err(Failure::Internal(ENGINE_DEAD.into()))
        }
    }

    /// Takes an event of the engine: call it for each one, in order.
    pub fn handle(&self, event: EngineEvent) {
        match event {
            EngineEvent::Stats(stats) => self.metrics.set_engine(stats),
            EngineEvent::Outputs(outputs) => {
                let outputs: Result<Vec<_>, _> = outputs
                    .into_iter()
                    .map(|output| output.into_engine_output())
                    .collect();
                match outputs {
                    Ok(outputs) => self.deliver(outputs),
                    Err(error) => {
                        // A token id below 0: nothing can be trusted anymore.
                        log_line(format_args!(
                            "the engine returned an unusable output: {error}"
                        ));
                        self.engine_stopped();
                    }
                }
            }
            EngineEvent::Rejected { request_id, error } => {
                // The checks of the routes let nothing through that the
                // engine refuses, so this is an error of the server.
                log_line(format_args!(
                    "the engine refused request {request_id}: {error}"
                ));
                let mut state = lock(&self.state);
                let owner = state.processor.reject(&request_id);
                let reader = owner.and_then(|id| state.readers.remove(&id));
                if let Some(reader) = reader {
                    reader
                        .queue
                        .fail(Failure::Internal("Internal server error".into()));
                }
            }
        }
    }

    fn deliver(&self, outputs: Vec<vllm_text::EngineOutput>) {
        let mut state = lock(&self.state);
        let processed = state.processor.process(outputs);
        self.metrics.count(&processed);
        for (request_id, output) in processed.outputs {
            let finished = output.finished;
            if let Some(reader) = state.readers.get(&request_id) {
                reader.queue.put(reader.place, output);
            }
            if finished {
                state.readers.remove(&request_id);
            }
        }
        if !processed.to_abort.is_empty() {
            self.engine.abort(processed.to_abort);
        }
    }

    /// The engine ended: every open request fails, and so do all to come.
    pub fn engine_stopped(&self) {
        self.dead.store(true, Ordering::Release);
        for (_, reader) in lock(&self.state).readers.drain() {
            reader.queue.fail(Failure::Internal(ENGINE_DEAD.into()));
        }
    }

    /// Gives the engine the prompts of a response.
    pub(crate) fn submit(self: &Arc<Self>, jobs: Vec<Job>) -> Result<Outputs, Failure> {
        let queue = Arc::new(Queue {
            slots: Mutex::new(Slots {
                waiting: jobs.iter().map(|_| None).collect(),
                order: VecDeque::new(),
                failure: None,
                open: jobs.len(),
            }),
            ready: Notify::new(),
        });
        let mut outputs = Outputs {
            frontend: self.clone(),
            queue: queue.clone(),
            running: Vec::with_capacity(jobs.len()),
        };
        for (place, job) in jobs.into_iter().enumerate() {
            // `assign_request_id`: clients may use an id twice.
            let id = format!("{}-{}", job.id, &random_id()[..8]);
            // If one of them fails, dropping `outputs` ends the ones before.
            for request in self.register(id.clone(), place, &queue, job)? {
                if !self.engine.add(request) {
                    self.engine_stopped();
                    return Err(Failure::Internal(ENGINE_DEAD.into()));
                }
            }
            outputs.running.push(Some(id));
        }
        // The engine may have stopped before the readers were known.
        self.check_alive()?;
        Ok(outputs)
    }

    /// The engine requests of a prompt, after its reader is known.
    fn register(
        &self,
        id: String,
        place: usize,
        queue: &Arc<Queue>,
        job: Job,
    ) -> Result<Vec<EngineRequest>, Failure> {
        let Sampling { params, output } = job.sampling;
        let prompt: Vec<u32> = job
            .prompt
            .iter()
            .map(|&id| u32::try_from(id).expect("checked against the vocabulary"))
            .collect();
        let mut state = lock(&self.state);
        let engine_ids = state.processor.add_request(&id, &prompt, &output);
        let mut requests = Vec::with_capacity(engine_ids.len());
        for (index, engine_id) in (0..).zip(engine_ids) {
            let mut params = params.clone();
            // `ParentRequest`: each answer has its own random numbers.
            params.seed = params.seed.map(|seed| seed.saturating_add(index));
            let request = EngineRequest::new(
                engine_id,
                job.prompt.clone(),
                params,
                self.max_model_len,
                job.cache_salt.clone(),
            );
            match request {
                Ok(mut request) => {
                    request.images.clone_from(&job.images);
                    requests.push(request);
                }
                Err(error) => {
                    state.processor.abort(&id);
                    return Err(Failure::Internal(error.to_string()));
                }
            }
        }
        let queue = queue.clone();
        state.readers.insert(id, Reader { queue, place });
        Ok(requests)
    }

    fn abort(&self, ids: impl Iterator<Item = String>) {
        let mut engine_ids = Vec::new();
        let mut state = lock(&self.state);
        for id in ids {
            state.readers.remove(&id);
            engine_ids.extend(state.processor.abort(&id).0);
        }
        if !engine_ids.is_empty() {
            self.engine.abort(engine_ids);
        }
    }
}

/// The outputs of a response's prompts. Dropped before their end, it aborts
/// the requests: so does a client that leaves.
#[derive(Debug)]
pub(crate) struct Outputs {
    frontend: Arc<Frontend>,
    queue: Arc<Queue>,
    /// Per prompt its request, until its last output.
    running: Vec<Option<String>>,
}

impl Outputs {
    /// The next output and the prompt it belongs to; `None` after the last.
    pub async fn next(&mut self) -> Result<Option<(usize, RequestOutput)>, Failure> {
        loop {
            {
                let mut slots = lock(&self.queue.slots);
                if let Some(place) = slots.order.pop_front() {
                    let output = slots.waiting[place].take().expect("an output waits");
                    if output.finished {
                        slots.open -= 1;
                        self.running[place] = None;
                    }
                    return Ok(Some((place, output)));
                }
                if let Some(failure) = slots.failure.take() {
                    return Err(failure);
                }
                if slots.open == 0 {
                    return Ok(None);
                }
            }
            self.queue.ready.notified().await;
        }
    }
}

impl Drop for Outputs {
    fn drop(&mut self) {
        let open = self.running.iter_mut().filter_map(Option::take);
        self.frontend.abort(open);
    }
}
