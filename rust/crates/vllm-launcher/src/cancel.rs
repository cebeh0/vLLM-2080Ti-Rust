// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Ctrl-C while the server starts: the launcher then takes the container
//! away again.

use std::io;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{mpsc, Arc};

use tokio::signal::unix::{signal, Signal, SignalKind};

const SIGINT: i32 = 2;
const SIGTERM: i32 = 15;

/// Whether the launch is to end.
#[derive(Debug, Clone, Default)]
pub struct Cancel(Arc<AtomicI32>);

impl Cancel {
    /// Set by the first SIGINT or SIGTERM from now on. Neither ends the
    /// program any more.
    pub fn on_signals() -> Result<Self, String> {
        let cancel = Self::default();
        let found = cancel.clone();
        let (ready, is_ready) = mpsc::channel();
        std::thread::spawn(move || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build();
            let runtime = match runtime {
                Ok(runtime) => runtime,
                Err(e) => return drop(ready.send(Err(e))),
            };
            runtime.block_on(async {
                let listen = || -> io::Result<[Signal; 2]> {
                    let interrupt = signal(SignalKind::interrupt())?;
                    Ok([interrupt, signal(SignalKind::terminate())?])
                };
                let [mut interrupt, mut terminate] = match listen() {
                    Ok(signals) => signals,
                    Err(e) => return drop(ready.send(Err(e))),
                };
                let _ = ready.send(Ok(()));
                loop {
                    let number = tokio::select! {
                        _ = interrupt.recv() => SIGINT,
                        _ = terminate.recv() => SIGTERM,
                    };
                    found.set(number);
                }
            });
        });
        match is_ready.recv() {
            Ok(Ok(())) => Ok(cancel),
            Ok(Err(e)) => Err(format!("signals: {e}")),
            Err(_) => Err("signals: the thread for them ended".into()),
        }
    }

    /// The first signal counts.
    fn set(&self, signal: i32) {
        let order = Ordering::SeqCst;
        let _ = self.0.compare_exchange(0, signal, order, order);
    }

    /// The number of the signal that came.
    pub fn signal(&self) -> Option<i32> {
        Some(self.0.load(Ordering::SeqCst)).filter(|signal| *signal != 0)
    }
}
