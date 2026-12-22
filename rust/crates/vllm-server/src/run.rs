// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The server around a running engine. The reference has a process for each
//! side; here the threads of rank 0's process are:
//! - the calling thread, with the CUDA context, runs the engine loop;
//! - one takes the engine's events and turns them into outputs;
//! - one runs the HTTP server with a few workers.
//!
//! The server ends in two ways. When it is told to stop, the open requests
//! fail as if the engine had died, as in the reference with its
//! `--shutdown-timeout` of 0; the answers end, the engine aborts what is
//! left and its loop returns. When the engine fails, the open requests fail
//! too and the HTTP server follows (the reference's `watchdog_loop`).

use std::future::Future;
use std::io;
use std::net::{SocketAddr, ToSocketAddrs};
use std::sync::mpsc::Receiver;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use tokio::net::TcpSocket;
use tokio::runtime::Builder;
use tokio::sync::oneshot;
use vllm_runner::engine::{run_engine, EngineCore, EngineEvent, EngineInbox, StepExecutor};
use vllm_sys::{Error, Result};

use crate::{serve, Service};

/// Uvicorn's `backlog`.
const BACKLOG: u32 = 2048;

/// The threads that answer requests. The reference has one, with a pool for
/// the tokenizer.
const HTTP_WORKERS: usize = 4;

/// How long the last answers may take to reach their clients.
const LAST_ANSWERS: Duration = Duration::from_secs(5);

/// Takes the address before the model is loaded, as the reference does: a
/// port in use shows at once, and clients are refused until [`run`].
pub fn bind(host: &str, port: u16) -> io::Result<TcpSocket> {
    let host = if host.is_empty() { "0.0.0.0" } else { host };
    let addresses: Vec<SocketAddr> = (host, port).to_socket_addrs()?.collect();
    // A name with both kinds means the first kind, as in the reference.
    let address = addresses.iter().find(|a| a.is_ipv4()).or(addresses.first());
    let address = *address.ok_or_else(|| io::Error::other(format!("no address for {host:?}")))?;
    let socket = if address.is_ipv4() {
        TcpSocket::new_v4()?
    } else {
        TcpSocket::new_v6()?
    };
    socket.set_reuseaddr(true)?;
    socket.bind(address)?;
    Ok(socket)
}

/// Serves the engine's answers until `stop` or until the engine fails.
/// `inbox` and `events` are the ends of the channel whose client the
/// frontend of `service` has.
pub fn run<E: StepExecutor>(
    engine: &mut EngineCore<E>,
    inbox: EngineInbox,
    events: Receiver<EngineEvent>,
    service: Arc<Service>,
    socket: TcpSocket,
    stop: impl Future<Output = ()> + Send + 'static,
) -> Result<()> {
    // The engine ends once nobody can send it requests, so the thread of its
    // events must not keep the frontend.
    let frontend = Arc::downgrade(service.frontend());
    let (engine_ended, ended) = oneshot::channel::<()>();
    thread::scope(|scope| {
        let outputs = thread::Builder::new().name("outputs".into());
        let outputs = outputs.spawn_scoped(scope, move || {
            for event in events {
                let Some(frontend) = frontend.upgrade() else {
                    return;
                };
                frontend.handle(event);
            }
            drop(engine_ended);
        });
        let http = thread::Builder::new().name("http".into());
        let http = http.spawn_scoped(scope, move || {
            serve_until(service, socket, async {
                tokio::select! {
                    () = stop => println!("stopping"),
                    _ = ended => {}
                }
            })
        });
        let result = run_engine(engine, &inbox);
        drop(inbox);
        let outputs = outputs.map(|thread| thread.join());
        let http = http.map(|thread| thread.join());
        // What came first is the cause of the rest.
        result?;
        match (outputs, http) {
            (Ok(Ok(())), Ok(Ok(served))) => {
                served.map_err(|e| Error::new(format!("HTTP server: {e}")))
            }
            (Err(e), _) | (_, Err(e)) => Err(Error::new(format!("starting a thread: {e}"))),
            _ => Err(Error::new("a thread of the server panicked")),
        }
    })
}

/// The HTTP server until `end`, and then until its last answers are out.
fn serve_until(
    service: Arc<Service>,
    socket: TcpSocket,
    end: impl Future<Output = ()> + Send + 'static,
) -> io::Result<()> {
    let runtime = Builder::new_multi_thread()
        .worker_threads(HTTP_WORKERS)
        .thread_name("http-worker")
        .enable_all()
        .build()?;
    let served = runtime.block_on(async move {
        let listener = socket.listen(BACKLOG)?;
        println!("listening on http://{}", listener.local_addr()?);
        let frontend = service.frontend().clone();
        let (ending, last_answers) = oneshot::channel::<()>();
        let end = async move {
            end.await;
            frontend.engine_stopped();
            drop(ending);
        };
        tokio::select! {
            served = serve(listener, service, end) => served,
            () = async {
                let _ = last_answers.await;
                tokio::time::sleep(LAST_ANSWERS).await;
            } => Ok(()),
        }
    });
    // Connections that did not end hold the frontend and with it the engine.
    runtime.shutdown_timeout(LAST_ANSWERS);
    served
}
