// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The whole server over sockets (`run`): the scheduler and the engine loop
//! of route fp8kv4x with a stand-in for the runner, which gives each request
//! the tokens [`answer`] names. What the server answers is checked against
//! the reference elsewhere (`serve.rs`, `misc.rs`); here it is how its
//! threads work together, and how it ends.

mod common;

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use common::{config_of, env, lines, route};
use serde_json::{json, Value as Json};
use tokio::sync::oneshot;
use vllm_core::Scheduler;
use vllm_model::{ModelConfig, TpRank};
use vllm_runner::engine::{
    engine_channels, kv_cache_config, scheduler_config, EngineCore, StepExecutor,
};
use vllm_runner::kv_cache::KvLayout;
use vllm_runner::route::{PrefillPace, FP8_KV_4X};
use vllm_runner::runner::{SampledRow, StepPlan};
use vllm_server::{run, DashboardConfig, Frontend, Service};
use vllm_sys::{Error, Result};

const NAME: &str = "m";

/// The `n`-th token of the answer to a prompt of `len` tokens.
fn answer(len: usize, n: usize) -> i64 {
    (1000 + 7 * len + n) as i64
}

#[derive(Debug)]
struct Running {
    prompt_len: usize,
    prefill_len: i64,
    computed: i64,
    produced: usize,
}

/// The runner: a step takes `pace`, and fails once `broken` is set.
#[derive(Debug)]
struct StandIn {
    pace: Duration,
    broken: Arc<AtomicBool>,
    running: HashMap<String, Running>,
}

impl StepExecutor for StandIn {
    fn execute(&mut self, plan: &StepPlan) -> Result<Vec<SampledRow>> {
        thread::sleep(self.pace);
        if self.broken.load(Ordering::Relaxed) {
            return Err(Error::new("the GPU is gone"));
        }
        for id in plan.finished.iter().chain(&plan.preempted) {
            self.running.remove(id);
        }
        for new in &plan.new {
            let request = Running {
                prompt_len: new.prompt_len as usize,
                prefill_len: new.prefill_token_ids.len() as i64,
                computed: new.num_computed_tokens,
                produced: new.prefill_token_ids.len() - new.prompt_len as usize,
            };
            self.running.insert(new.id.clone(), request);
        }
        for cached in &plan.cached {
            let request = self.running.get_mut(&cached.id).expect("runs");
            request.computed = cached.num_computed_tokens;
        }
        let mut rows = Vec::new();
        for (id, n) in &plan.num_scheduled_tokens {
            let request = self.running.get_mut(id).expect("runs");
            let token = (request.computed + n >= request.prefill_len).then(|| {
                request.produced += 1;
                answer(request.prompt_len, request.produced - 1)
            });
            rows.push(SampledRow {
                id: id.clone(),
                tokens: token.into_iter().collect(),
                own_tokens: vec![token.unwrap_or(0)],
                ..SampledRow::default()
            });
        }
        Ok(rows)
    }
}

struct Server {
    address: SocketAddr,
    stop: Option<oneshot::Sender<()>>,
    broken: Arc<AtomicBool>,
    /// What `run` returns.
    thread: JoinHandle<Result<()>>,
}

impl Server {
    fn start(pace: Duration) -> Self {
        let socket = run::bind("127.0.0.1", 0).unwrap();
        let address = socket.local_addr().unwrap();
        // Bound, but it does not listen yet.
        assert!(TcpStream::connect(address).is_err());
        let broken = Arc::new(AtomicBool::new(false));
        let (stop, stopped) = oneshot::channel::<()>();
        let own = broken.clone();
        let thread = thread::spawn(move || {
            let config = ModelConfig::from_checkpoint(&env("RUSTPORT_MODEL_DIR")).unwrap();
            let layout = KvLayout::new(
                &config,
                TpRank::new(0, 2).unwrap(),
                &FP8_KV_4X.kv_settings(),
            )
            .unwrap();
            let (kv, manager) = kv_cache_config(&layout, FP8_KV_4X.kv_plan).unwrap();
            let settings = scheduler_config(&FP8_KV_4X, PrefillPace::OFF, None, None).unwrap();
            let scheduler = Scheduler::new(settings, kv, &manager).unwrap();
            let runner = StandIn {
                pace,
                broken: own,
                running: HashMap::new(),
            };
            let mut engine = EngineCore::new(scheduler, runner, manager.max_model_len);
            let mut config = config_of("launcher", &lines("serve-launcher.jsonl", 2501)[0]);
            config.served_model_names = vec![NAME.into()];
            config.dashboard = Some(DashboardConfig {
                route: "fp8kv4x".into(),
                mode: "fast".into(),
                cards: vec![0, 1],
            });
            let route = route();
            let (client, inbox, events) = engine_channels();
            let tokenizer = route.tokenizer().clone();
            let frontend = Frontend::new(tokenizer, client, manager.max_model_len, NAME);
            let service = Service::new(config, route, frontend);
            let stop = async {
                let _ = stopped.await;
            };
            run::run(&mut engine, inbox, events, service, socket, stop)
        });
        let server = Self {
            address,
            stop: Some(stop),
            broken,
            thread,
        };
        let start = Instant::now();
        while TcpStream::connect(address).is_err() {
            assert!(start.elapsed() < Duration::from_secs(60), "does not listen");
            thread::sleep(Duration::from_millis(5));
        }
        server
    }

    /// Sends a request whose connection the server closes after the answer.
    fn send(&self, method: &str, path: &str, body: &str) -> TcpStream {
        let mut stream = TcpStream::connect(self.address).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(30)))
            .unwrap();
        write!(
            stream,
            "{method} {path} HTTP/1.1\r\nhost: x\r\nconnection: close\r\n\
             content-type: application/json\r\ncontent-length: {}\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        stream
    }

    fn get(&self, path: &str) -> (u16, String) {
        read(self.send("GET", path, ""))
    }

    /// `POST /v1/completions` for a prompt of `len` tokens.
    fn complete(&self, len: usize, max_tokens: usize, stream: bool) -> TcpStream {
        let body = json!({
            "model": NAME, "prompt": vec![11; len], "max_tokens": max_tokens,
            "ignore_eos": true, "stream": stream, "return_token_ids": true,
        });
        self.send("POST", "/v1/completions", &body.to_string())
    }

    /// The value of a gauge or counter without a label but the usual two.
    fn metric(&self, name: &str) -> f64 {
        let (status, page) = self.get("/metrics");
        assert_eq!(status, 200);
        let line = page.lines().find(|line| {
            line.strip_prefix(name)
                .is_some_and(|rest| rest.starts_with('{'))
        });
        let line = line.unwrap_or_else(|| panic!("no {name} in\n{page}"));
        line.rsplit(' ').next().unwrap().parse().unwrap()
    }

    fn wait_for(&self, what: &str, name: &str, value: f64) {
        let start = Instant::now();
        while self.metric(name) != value {
            assert!(start.elapsed() < Duration::from_secs(20), "{what}");
            thread::sleep(Duration::from_millis(5));
        }
    }

    /// Tells the server to stop and waits for its end.
    fn stop(mut self) -> Result<()> {
        self.stop.take().unwrap().send(()).unwrap();
        self.end()
    }

    fn end(self) -> Result<()> {
        let start = Instant::now();
        let end = self.thread.join().unwrap();
        // Nothing waited for a deadline.
        assert!(start.elapsed() < Duration::from_secs(4), "slow end");
        assert!(TcpStream::connect(self.address).is_err(), "still listens");
        end
    }
}

/// Status and body of an answer, chunks put together.
fn read(mut stream: TcpStream) -> (u16, String) {
    let mut bytes = Vec::new();
    stream.read_to_end(&mut bytes).unwrap();
    let text = String::from_utf8(bytes).unwrap();
    let (head, mut rest) = text.split_once("\r\n\r\n").expect("a head");
    let status = head.split(' ').nth(1).unwrap().parse().unwrap();
    if !head.to_lowercase().contains("transfer-encoding: chunked") {
        return (status, rest.to_owned());
    }
    let mut body = String::new();
    loop {
        let (size, after) = rest.split_once("\r\n").expect("a chunk's size");
        let size = usize::from_str_radix(size, 16).unwrap();
        if size == 0 {
            return (status, body);
        }
        body.push_str(&after[..size]);
        rest = &after[size + 2..];
    }
}

/// The JSON of each event of a stream that ends with `[DONE]`.
fn events(body: &str) -> Vec<Json> {
    let mut data: Vec<&str> = body
        .split_terminator("\n\n")
        .map(|event| event.strip_prefix("data: ").unwrap())
        .collect();
    assert_eq!(data.pop(), Some("[DONE]"));
    data.iter()
        .map(|event| serde_json::from_str(event).unwrap())
        .collect()
}

fn ids(choice: &Json) -> Vec<i64> {
    let ids = choice["token_ids"].as_array().into_iter().flatten();
    ids.map(|id| id.as_i64().unwrap()).collect()
}

/// Reads until the first event of a stream has arrived.
fn first_event(stream: &mut TcpStream) {
    let mut seen = Vec::new();
    let mut buffer = [0; 1024];
    while !seen.windows(6).any(|w| w == b"data: ") {
        let n = stream.read(&mut buffer).unwrap();
        assert!(n > 0, "ended: {:?}", String::from_utf8_lossy(&seen));
        seen.extend(&buffer[..n]);
    }
}

#[test]
fn answers_many_clients_at_once() {
    let server = Server::start(Duration::ZERO);
    assert_eq!(server.get("/health").0, 200);
    let want = |len, count| (0..count).map(|n| answer(len, n)).collect::<Vec<_>>();
    thread::scope(|scope| {
        for client in 0..12 {
            let server = &server;
            scope.spawn(move || {
                for turn in 0..8 {
                    let (len, count) = (1 + 700 * turn + client, 1 + 5 * turn + client);
                    let stream = (client + turn) % 2 == 0;
                    let (status, body) = read(server.complete(len, count, stream));
                    assert_eq!(status, 200, "{body}");
                    let got: Vec<i64> = if stream {
                        let events = events(&body);
                        let last = &events.last().unwrap()["choices"][0];
                        assert_eq!(last["finish_reason"], "length");
                        let ids = events.iter().map(|event| ids(&event["choices"][0]));
                        ids.flatten().collect()
                    } else {
                        let answer: Json = serde_json::from_str(&body).unwrap();
                        assert_eq!(answer["usage"]["prompt_tokens"], len);
                        assert_eq!(answer["choices"][0]["finish_reason"], "length");
                        ids(&answer["choices"][0])
                    };
                    assert_eq!(got, want(len, count), "{len} {count} {stream}");
                }
            });
        }
    });
    server.wait_for("idle", "vllm:num_requests_running", 0.0);
    assert_eq!(server.metric("vllm:kv_cache_usage_perc"), 0.0);
    let tokens: usize = (0..12)
        .flat_map(|client| (0..8).map(move |turn| 1 + 5 * turn + client))
        .sum();
    let counted = server.metric("vllm:generation_tokens_total");
    assert_eq!(counted, tokens as f64);
    server.stop().unwrap();
}

/// The status page's numbers over a whole run of the engine.
#[test]
fn the_status_page_counts_the_work() {
    let pace = Duration::from_millis(5);
    let server = Server::start(pace);
    let now = || {
        let (status, data) = server.get("/dashboard/data");
        assert_eq!(status, 200, "{data}");
        let data: Json = serde_json::from_str(&data).unwrap();
        data["engine"].clone()
    };
    // At rest: a step that was planned already still follows the last token.
    // Idle time is not work, else this would never come.
    let engine = || {
        server.wait_for("idle", "vllm:num_requests_running", 0.0);
        let start = Instant::now();
        loop {
            let before = now();
            thread::sleep(20 * pace);
            if now() == before {
                return before;
            }
            assert!(start.elapsed() < Duration::from_secs(20), "{before}");
        }
    };
    let count = |engine: &Json, name: &str| engine[name].as_u64().unwrap();
    let seconds = |engine: &Json, name: &str| engine[name].as_f64().unwrap();
    let before = engine();
    assert_eq!(count(&before, "prefill_tokens"), 0);
    assert_eq!(seconds(&before, "busy_seconds"), 0.0);

    let (len, tokens) = (5000, 40);
    assert_eq!(read(server.complete(len, tokens, false)).0, 200);
    let first = engine();
    assert_eq!(count(&first, "prefill_tokens"), len as u64);
    assert_eq!(count(&first, "generation_tokens"), tokens as u64);
    // The first token comes with the end of the prompt.
    let steps = pace.as_secs_f64() * (tokens - 1) as f64;
    let prefill = seconds(&first, "prefill_seconds");
    assert!(prefill >= pace.as_secs_f64(), "{first}");
    assert!(
        seconds(&first, "busy_seconds") >= prefill + steps,
        "{first}"
    );

    // What the cache has is not computed again.
    assert_eq!(read(server.complete(len, 1, false)).0, 200);
    let second = engine();
    let hits = count(&second, "prefix_cache_hits");
    assert!(hits > 0 && hits < len as u64, "{second}");
    assert_eq!(count(&second, "prefill_tokens"), 2 * len as u64 - hits);
    assert_eq!(count(&second, "prefix_cache_queries"), 2 * len as u64);
    server.stop().unwrap();
}

#[test]
fn a_client_that_leaves_frees_its_blocks() {
    let server = Server::start(Duration::from_millis(5));
    let mut stream = server.complete(5000, 100_000, true);
    first_event(&mut stream);
    assert!(server.metric("vllm:kv_cache_usage_perc") > 0.0);
    // A client that waits for a whole answer can leave as well.
    let whole = server.complete(300, 100_000, false);
    server.wait_for("both run", "vllm:num_requests_running", 2.0);
    drop(stream);
    server.wait_for("one is left", "vllm:num_requests_running", 1.0);
    drop(whole);
    server.wait_for("none is left", "vllm:num_requests_running", 0.0);
    assert_eq!(server.metric("vllm:kv_cache_usage_perc"), 0.0);
    server.stop().unwrap();
}

/// A client that never sends the rest of its request does not keep the
/// server from ending.
#[test]
fn a_client_that_hangs_gets_a_deadline() {
    let mut server = Server::start(Duration::ZERO);
    let mut half = TcpStream::connect(server.address).unwrap();
    let head = "POST /v1/completions HTTP/1.1\r\nhost: x\r\ncontent-length: 100\r\n\r\n{";
    half.write_all(head.as_bytes()).unwrap();
    // The server has read the head once it answers a later request.
    assert_eq!(server.get("/health").0, 200);
    let start = Instant::now();
    server.stop.take().unwrap().send(()).unwrap();
    server.thread.join().unwrap().unwrap();
    let took = start.elapsed().as_secs_f64();
    assert!((4.0..9.0).contains(&took), "{took}");
    drop(half);
}

/// The open answers end with the reference's error, whatever ends them.
fn check_open_answers(stream: TcpStream, whole: TcpStream) {
    let (status, body) = read(stream);
    assert_eq!(status, 200);
    let events = events(&body);
    let error = &events.last().unwrap()["error"];
    assert_eq!(error["code"], 500, "{body}");
    let (status, body) = read(whole);
    assert_eq!(status, 500, "{body}");
}

#[test]
fn stopping_ends_the_open_answers() {
    let server = Server::start(Duration::from_millis(5));
    let mut stream = server.complete(40, 100_000, true);
    let whole = server.complete(41, 100_000, false);
    server.wait_for("both run", "vllm:num_requests_running", 2.0);
    // A connection without a request does not hold the server up.
    let idle = TcpStream::connect(server.address).unwrap();
    let mut head = [0; 12];
    stream.read_exact(&mut head).unwrap();
    assert_eq!(&head, b"HTTP/1.1 200");
    server.stop().unwrap();
    drop(idle);
    let mut rest = String::new();
    stream.read_to_string(&mut rest).unwrap();
    assert!(rest.contains("\"code\": 500"), "{rest}");
    assert!(rest.contains("data: [DONE]"), "{rest}");
    assert_eq!(read(whole).0, 500);
}

#[test]
fn an_engine_that_fails_ends_the_server() {
    let server = Server::start(Duration::from_millis(5));
    let stream = server.complete(40, 100_000, true);
    let whole = server.complete(41, 100_000, false);
    server.wait_for("both run", "vllm:num_requests_running", 2.0);
    server.broken.store(true, Ordering::Relaxed);
    let result = server.end();
    assert_eq!(result.unwrap_err().to_string(), "the GPU is gone");
    check_open_answers(stream, whole);
}

#[test]
fn a_port_in_use_shows_at_once() {
    let server = Server::start(Duration::ZERO);
    let error = run::bind("127.0.0.1", server.address.port()).unwrap_err();
    assert_eq!(error.kind(), std::io::ErrorKind::AddrInUse);
    assert!(run::bind("no such host", 0).is_err());
    let every = run::bind("", 0).unwrap().local_addr().unwrap();
    assert!(every.ip().is_unspecified() && every.is_ipv4());
    server.stop().unwrap();
}
