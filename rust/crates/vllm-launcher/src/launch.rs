// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Starting the server and waiting for it (`launch_server`,
//! `wait_for_ready`), and what the menu does in the reference: showing the
//! servers and stopping one.

use std::fs::{File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::net::{Ipv4Addr, TcpListener};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use crate::cancel::Cancel;
use crate::container::{create_args, name, user};
use crate::docker::{Docker, Service};
use crate::http::Client;
use crate::settings::Settings;
use crate::summary::quoted;
use crate::table;

/// How a launch ended without a server.
#[derive(Debug, PartialEq, Eq)]
pub enum End {
    Failed(String),
    /// By this signal.
    Cancelled(i32),
}

impl From<String> for End {
    fn from(problem: String) -> Self {
        Self::Failed(problem)
    }
}

/// What one of the usual programs says, in one line; `None` if it does not
/// work.
fn says(program: &str, args: &[&str]) -> Option<String> {
    let mut command = Command::new(program);
    let done = command.args(args).stdin(Stdio::null()).output().ok()?;
    let said = String::from_utf8_lossy(&done.stdout).trim().to_owned();
    (done.status.success() && !said.is_empty()).then_some(said)
}

/// `LOG_DIR/rustport-<name>-<time>.log`.
pub fn log_file(settings: &Settings) -> Result<PathBuf, String> {
    let plain = |c: char| c.is_ascii_alphanumeric() || "_.-".contains(c);
    let name = settings.served_name.chars();
    let name: String = name.map(|c| if plain(c) { c } else { '_' }).collect();
    let time = says("date", &["+%Y%m%d-%H%M%S"]).ok_or("date: no answer")?;
    let name = match name.trim_end_matches('_') {
        "" => "model",
        name => name,
    };
    Ok(settings.log_dir.join(format!("rustport-{name}-{time}.log")))
}

/// Of the launcher's servers those that run on the same port or on one of
/// the same cards.
pub fn in_the_way<'a>(services: &'a [Service], settings: &Settings) -> Vec<&'a Service> {
    let cards: Vec<String> = settings.cards.iter().map(|c| c.index.to_string()).collect();
    let is_in_the_way = |service: &&Service| {
        let mut taken = service.label("cards").split(',');
        let same_card = taken.any(|index| cards.iter().any(|card| card == index));
        service.is_running() && (same_card || service.port() == Some(settings.port))
    };
    services.iter().filter(is_in_the_way).collect()
}

fn check_port(settings: &Settings) -> Result<(), String> {
    let address = if settings.lan {
        Ipv4Addr::UNSPECIFIED
    } else {
        Ipv4Addr::LOCALHOST
    };
    let port = settings.port;
    let free = TcpListener::bind((address, port));
    free.map(drop)
        .map_err(|e| format!("PORT={port}: {e}; another program may use it"))
}

/// The command line that makes the container.
pub fn command_line(settings: &Settings, image: &str, log: &Path) -> Result<Vec<String>, String> {
    let args = create_args(settings, image, &user()?, log)?;
    let words = ["docker", "create"].map(str::to_owned);
    Ok(words.into_iter().chain(args).collect())
}

/// Starts the server and returns when it has answered.
pub fn start(
    docker: &Docker,
    settings: &Settings,
    image: &str,
    cancel: &Cancel,
) -> Result<(), End> {
    docker.check_image(image)?;
    check_port(settings)?;
    if settings.table_in_ram {
        table::check(settings.table_bytes, table::available_ram())?;
    }
    // One that ended by itself, or with the machine, has the name still.
    let left = docker.services()?;
    let own = name(settings.port);
    for service in left.iter().filter(|s| s.name == own && !s.is_running()) {
        docker.remove(&service.id)?;
        let code = service.exit_code;
        println!("Removed the container {own}, which had ended with exit code {code}.");
    }

    let log = log_file(settings)?;
    let command = command_line(settings, image, &log)?;
    let failed = |e: std::io::Error| format!("{}: {e}", log.display());
    std::fs::create_dir_all(&settings.log_dir).map_err(failed)?;
    let file = OpenOptions::new().append(true).create_new(true).open(&log);
    let mut file = file.map_err(failed)?;
    let head = format!("{}\nCommand:\n{}\n\n", settings.summary(), quoted(&command));
    file.write_all(head.as_bytes()).map_err(failed)?;

    println!("\nStarting the server.");
    println!("  Container: {own}");
    println!("  Log:       {}", log.display());
    if let Some(signal) = cancel.signal() {
        return Err(End::Cancelled(signal));
    }
    let id = docker.create(&command[2..], &settings.environment)?;
    let launch = Launch {
        docker,
        settings,
        cancel,
        id: &id,
        log: &log,
        head: head.len() as u64,
    };
    let answer = docker
        .start(&id)
        .and_then(|()| docker.follow(&id, file))
        .map_err(End::Failed)
        .and_then(|()| launch.wait())
        .and_then(|()| launch.smoke_test());
    match answer {
        Ok(answer) => {
            println!("\nSTART OK");
            println!("Smoke response: {answer}");
            println!("Log: {}", log.display());
            println!("Local API: http://127.0.0.1:{}/v1", settings.port);
            if settings.dashboard {
                println!("Status page: http://127.0.0.1:{}/dashboard", settings.port);
            }
            if settings.lan {
                let addresses = says("hostname", &["-I"]).unwrap_or_default();
                let first = addresses.split_whitespace().next();
                let first = first.unwrap_or("<address of this machine>");
                println!("LAN API:   http://{first}:{}/v1", settings.port);
            }
            println!("rustport-launcher --stop ends the server.");
            Ok(())
        }
        Err(end) => {
            match &end {
                End::Failed(why) => println!("\nSTART FAILED: {why}"),
                End::Cancelled(_) => println!("\nCancelled. Stopping the server."),
            }
            let code = finish(docker, &id, &log);
            if matches!(end, End::Failed(_)) {
                println!("Last lines of {}:", log.display());
                println!("{}", launch.last_lines(settings.log_tail_lines));
            }
            match code {
                Ok(_) => println!("The container {own} is removed."),
                Err(e) => println!("The container {own} is still there: {e}"),
            }
            Err(end)
        }
    }
}

struct Launch<'a> {
    docker: &'a Docker,
    settings: &'a Settings,
    cancel: &'a Cancel,
    id: &'a str,
    log: &'a Path,
    /// Bytes of the log before the server's own.
    head: u64,
}

impl Launch<'_> {
    /// Of what the server has said.
    fn last_lines(&self, count: usize) -> String {
        last_lines(self.log, self.head, count)
    }

    fn client(&self) -> Client {
        let key = self.settings.environment.iter();
        let mut key = key.filter(|(name, _)| *name == "VLLM_API_KEY");
        let key = key.next().map(|(_, key)| key.clone());
        Client {
            port: self.settings.port,
            api_key: key.filter(|key| !key.is_empty()),
        }
    }

    /// An error once the launch is cancelled or the server has ended.
    fn goes_on(&self) -> Result<(), End> {
        if let Some(signal) = self.cancel.signal() {
            return Err(End::Cancelled(signal));
        }
        let service = self.docker.service(self.id)?;
        if service.is_running() {
            return Ok(());
        }
        let code = service.exit_code;
        Err(format!("the server ended with exit code {code}").into())
    }

    /// `wait_for_ready`.
    fn wait(&self) -> Result<(), End> {
        let begin = Instant::now();
        let limit = Duration::from_secs(self.settings.start_timeout);
        let client = self.client();
        let every = Duration::from_secs(15);
        let mut next = every;
        println!("Waiting until it answers; Ctrl-C ends it.");
        loop {
            self.goes_on()?;
            if client.is_ready() {
                let took = begin.elapsed().as_secs();
                println!("Health check: OK (after {took} s)");
                return Ok(());
            }
            let waited = begin.elapsed();
            if waited >= limit {
                let limit = limit.as_secs();
                return Err(format!("no answer after START_TIMEOUT={limit} s").into());
            }
            if waited >= next {
                next += every;
                let last = self.last_lines(1);
                println!("  {} s: {last}", waited.as_secs());
            }
            std::thread::sleep(Duration::from_millis(500));
        }
    }

    /// `smoke_test`; `SKIP_STARTUP_SMOKE=1` leaves it out.
    fn smoke_test(&self) -> Result<String, End> {
        if !self.settings.smoke_test {
            return Ok("skipped".into());
        }
        let (send, answer) = mpsc::channel();
        let (client, model) = (self.client(), self.settings.served_name.clone());
        std::thread::spawn(move || send.send(client.smoke_test(&model)));
        loop {
            match answer.recv_timeout(Duration::from_millis(500)) {
                Ok(answer) => {
                    self.goes_on()?;
                    return answer.map_err(|e| format!("smoke test: {e}").into());
                }
                Err(mpsc::RecvTimeoutError::Timeout) => self.goes_on()?,
                Err(e) => return Err(format!("smoke test: {e}").into()),
            }
        }
    }
}

/// Stops the server and removes its container. Returns its exit code: 137
/// if it did not end by itself in time.
fn finish(docker: &Docker, id: &str, log: &Path) -> Result<i64, String> {
    // Whether this works does not matter: removing ends it as well.
    let _ = docker.stop(id);
    let code = docker.service(id)?.exit_code;
    // The process that writes the log needs a moment for the last lines, and
    // with the container they are gone.
    let last = docker.last_line(id).unwrap_or_default();
    for _ in 0..20 {
        if last_lines(log, 0, 1).ends_with(&last) {
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    docker.remove(id)?;
    Ok(code)
}

/// The last lines of a file after its first `skip` bytes, without reading
/// more than its last MiB.
fn last_lines(file: &Path, skip: u64, count: usize) -> String {
    let read = || -> std::io::Result<Vec<u8>> {
        let mut file = File::open(file)?;
        let size = file.metadata()?.len();
        file.seek(SeekFrom::Start(size.saturating_sub(1 << 20).max(skip)))?;
        let mut text = Vec::new();
        std::io::Read::read_to_end(&mut file, &mut text)?;
        Ok(text)
    };
    let text = read().unwrap_or_default();
    let text = String::from_utf8_lossy(&text);
    let lines: Vec<&str> = text.trim_end().lines().collect();
    lines[lines.len().saturating_sub(count)..].join("\n")
}

/// Stops the launcher's server on `port`, or the only one.
pub fn stop(docker: &Docker, port: Option<u16>) -> Result<(), String> {
    let mut services = docker.services()?;
    services.retain(|service| port.is_none() || service.port() == port);
    if services.is_empty() {
        println!("Nothing to stop: no container of the launcher is there.");
        return Ok(());
    }
    if services.iter().filter(|s| s.is_running()).count() > 1 {
        let names = services.iter().map(|s| format!("\n{}", line(s)));
        let names = names.collect::<String>();
        return Err(format!(
            "several servers run, choose one with --port:{names}"
        ));
    }
    for service in services {
        end(docker, &service)?;
    }
    Ok(())
}

pub fn end(docker: &Docker, service: &Service) -> Result<(), String> {
    let was_running = service.is_running();
    let code = finish(docker, &service.id, Path::new(service.label("log")))?;
    let name = &service.name;
    match (was_running, code) {
        (true, 137) => println!("Stopped {name}: it had to be killed."),
        (true, code) => println!("Stopped {name}: the server ended with exit code {code}."),
        (false, code) => println!("Removed {name}, which had ended with exit code {code}."),
    }
    Ok(())
}

/// One server in one line.
pub fn line(service: &Service) -> String {
    format!(
        "{}: {}, port {}, cards {}, {} ({}, {})",
        service.name,
        service.status,
        service.label("port"),
        service.label("cards"),
        service.label("served-name"),
        service.label("mode"),
        service.label("profile"),
    )
}

/// Shows the launcher's servers. True if there is one and all of them
/// answer.
pub fn status(docker: &Docker, port: Option<u16>) -> Result<bool, String> {
    let mut services = docker.services()?;
    services.retain(|service| port.is_none() || service.port() == port);
    if services.is_empty() {
        println!("No server of the launcher is there.");
        return Ok(false);
    }
    let mut all_answer = true;
    for service in &services {
        let answers = service.is_running()
            && service.port().is_some_and(|port| {
                let api_key = None;
                Client { port, api_key }.is_ready()
            });
        all_answer &= answers;
        let state = match (service.is_running(), answers) {
            (true, true) => "it answers".to_owned(),
            (true, false) => "it does not answer (yet)".to_owned(),
            (false, _) => format!("exit code {}", service.exit_code),
        };
        println!("{}", line(service));
        println!("  State:   {state}");
        let started = service.started_at.get(..19).unwrap_or("never");
        println!("  Started: {} UTC", started.replace('T', " "));
        println!("  Log:     {}", service.label("log"));
    }
    Ok(all_answer)
}

#[cfg(test)]
mod tests {
    use super::last_lines;

    #[test]
    fn the_end_of_a_log() {
        let file = std::env::temp_dir().join(format!("rustport-tail-{}", std::process::id()));
        std::fs::write(&file, "a\nb\n\nc\n\n").unwrap();
        let of = |skip, count| last_lines(&file, skip, count);
        let found = [of(0, 0), of(0, 1), of(0, 3), of(0, 9), of(2, 9), of(99, 9)];
        std::fs::remove_file(&file).unwrap();
        assert_eq!(found, ["", "c", "b\n\nc", "a\nb\n\nc", "b\n\nc", ""]);
        assert_eq!(of(0, 1), "");
    }
}
