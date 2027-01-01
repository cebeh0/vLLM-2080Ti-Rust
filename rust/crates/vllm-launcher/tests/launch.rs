// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Launches with a `docker` that only pretends (a shell script with its
//! state in files) and a server of this test, so without cards and image.

use std::fs;
use std::io::{Read, Write};
use std::net::{Ipv4Addr, TcpListener};
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU16, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use vllm_launcher::cancel::Cancel;
use vllm_launcher::docker::Docker;
use vllm_launcher::launch::{self, End};
use vllm_launcher::{Cards, Options, Settings};

/// `$TOP` has `status`, `exit` and `said` of the only container. `start`
/// makes `running` out of its status, unless `$TOP/on-start` says otherwise.
const DOCKER: &str = r#"#!/bin/sh
TOP=$(dirname "$0")
ID=0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef
printf '%s\n' "$*" >> "$TOP/calls"
case "$1" in
image) [ "$5" = rustport:test ] || { echo "Error: No such image: $5" >&2; exit 1; } ;;
ps) [ ! -e "$TOP/status" ] || echo $ID ;;
create)
  [ ! -e "$TOP/status" ] || { echo "the name is taken" >&2; exit 1; }
  echo created > "$TOP/status"; echo 0 > "$TOP/exit"; echo "$VLLM_API_KEY" > "$TOP/key"
  for word; do case "$word" in rustport.log=*) echo "${word#*=}" > "$TOP/log" ;; esac; done
  echo "a warning"; echo $ID ;;
start) if [ -e "$TOP/on-start" ]; then . "$TOP/on-start"; else echo running > "$TOP/status"; fi ;;
logs)
  [ "$(cat "$TOP/status")" = created ] && exit 0
  case "$2" in --tail) tail -n "$3" "$TOP/said" ;; *) cat "$TOP/said" ;; esac ;;
container)
  printf '[{"Id":"%s","Name":"/rustport-%s","State":{"Status":"%s","ExitCode":%s,"StartedAt":"2026-12-27T10:44:37.1Z"},' \
    $ID "$(cat "$TOP/port")" "$(cat "$TOP/status")" "$(cat "$TOP/exit")"
  printf '"Config":{"Labels":{"rustport.launcher":"1","rustport.port":"%s","rustport.cards":"0,1","rustport.log":"%s","other":"x"}}}]\n' \
    "$(cat "$TOP/port")" "$(cat "$TOP/log" 2>/dev/null)" ;;
stop) [ "$(cat "$TOP/status")" != running ] || echo exited > "$TOP/status" ;;
rm) rm "$TOP/status" ;;
*) echo "unexpected: $*" >&2; exit 1 ;;
esac
"#;

/// A port of this test only: below those the system hands out, which another
/// test's connections could get in the meantime.
fn free_port() -> u16 {
    static NEXT: AtomicU16 = AtomicU16::new(21_000);
    let mut ports = std::iter::repeat_with(|| NEXT.fetch_add(1, Ordering::Relaxed));
    let is_free = |port: &u16| TcpListener::bind((Ipv4Addr::LOCALHOST, *port)).is_ok();
    ports.find(is_free).unwrap()
}

struct Machine {
    top: PathBuf,
    docker: Docker,
    settings: Settings,
}

impl Machine {
    fn new(name: &str, options: &[&str]) -> Self {
        let top = std::env::temp_dir().join(format!("rustport-{name}-{}", std::process::id()));
        let write = |file: &str, text: &str| {
            let file = top.join(file);
            fs::create_dir_all(file.parent().unwrap()).unwrap();
            fs::write(file, text).unwrap();
        };
        let port = free_port().to_string();
        // Another process writes the program. If this one did, a program that
        // another test starts at that moment would inherit the open file, and
        // the system refuses to run a file that is open for writing.
        write("docker.sh", DOCKER);
        let installed = Command::new("install")
            .args(["-m", "755"])
            .args([top.join("docker.sh"), top.join("docker")])
            .status();
        assert!(installed.unwrap().success());
        write("port", &port);
        write("said", "loading\nexpandable segments on\n");
        let config = r#"{"model_type": "qwen4_moe",
            "quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION"}}"#;
        write("model/config.json", config);
        let draft = r#"{"architectures": ["DFlash2DraftModel"]}"#;
        write("draft/config.json", draft);

        let list = "0, GPU-a, 7.5, RTX 2080 Ti\n1, GPU-b, 7.5, RTX 2080 Ti\n";
        let peers = " GPU0 X OK\n GPU1 OK X\n";
        let cards = Cards::parse(list, &[peers.into(), peers.into()]).unwrap();
        let path = |name: &str| top.join(name).to_string_lossy().into_owned();
        let profile = "qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-1x1M-text-image";
        let given = [
            ("--model-dir", path("model")),
            ("--speculative-model", path("draft")),
            ("--profile", profile.into()),
            ("--log-dir", path("logs")),
            ("--port", port),
            ("--start-timeout", "20".into()),
        ];
        let given = given
            .into_iter()
            .flat_map(|(flag, value)| [flag.into(), value]);
        let given = given.chain(options.iter().map(|&word| word.to_owned()));
        let key = ("VLLM_API_KEY".to_owned(), "sesame".to_owned());
        let options = Options::parse(given, [key]).unwrap();
        let home = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let settings = Settings::derive(&options, &home, &cards, None).unwrap();
        let program = top.join("docker");
        Self {
            top,
            docker: Docker { program },
            settings,
        }
    }

    fn on_start(&self, script: &str) {
        fs::write(self.top.join("on-start"), script).unwrap();
    }

    fn start(&self) -> Result<(), End> {
        self.start_with(&Cancel::default())
    }

    fn start_with(&self, cancel: &Cancel) -> Result<(), End> {
        launch::start(&self.docker, &self.settings, "rustport:test", cancel)
    }

    /// Answers like the server, with `text` as the chat's answer. Returns
    /// what it was asked.
    fn serve(&self, model: &str, text: &str) -> Arc<Mutex<Vec<String>>> {
        let asked = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&asked);
        let port = self.settings.port;
        let models = format!(r#"{{"data":[{{"id":"{model}"}}]}}"#);
        let chat = format!(r#"{{"choices":[{{"message":{{"content":"{text}"}}}}]}}"#);
        let status = self.top.join("status");
        std::thread::spawn(move || {
            // Like the real one it takes the port when the container runs.
            let runs = || fs::read_to_string(&status).is_ok_and(|text| text.trim() == "running");
            while !runs() {
                std::thread::sleep(Duration::from_millis(20));
            }
            let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, port)).unwrap();
            for stream in listener.incoming() {
                let mut stream = stream.unwrap();
                let mut request = String::new();
                let mut buffer = [0; 4096];
                while !request.contains("\r\n\r\n")
                    || (request.starts_with("POST") && !request.ends_with('}'))
                {
                    let read = stream.read(&mut buffer).unwrap();
                    request.push_str(&String::from_utf8_lossy(&buffer[..read]));
                }
                let body = match request.split(' ').nth(1).unwrap() {
                    "/health" => "",
                    "/v1/models" => &models,
                    _ => &chat,
                };
                let length = body.len();
                let answer = format!("HTTP/1.1 200 OK\r\ncontent-length: {length}\r\n\r\n{body}");
                stream.write_all(answer.as_bytes()).unwrap();
                seen.lock().unwrap().push(request);
            }
        });
        asked
    }

    fn log(&self) -> String {
        let mut files = fs::read_dir(self.top.join("logs")).unwrap();
        fs::read_to_string(files.next().unwrap().unwrap().path()).unwrap()
    }

    fn has_container(&self) -> bool {
        !self.docker.services().unwrap().is_empty()
    }
}

impl Drop for Machine {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.top);
    }
}

fn failed(problem: &str) -> Result<(), End> {
    Err(End::Failed(problem.into()))
}

#[test]
fn starts_shows_and_stops() {
    let machine = Machine::new("starts", &[]);
    let asked = machine.serve("model", "OK");
    machine.start().unwrap();
    let chat = asked.lock().unwrap().pop().unwrap();
    assert!(chat.contains("Authorization: Bearer sesame"), "{chat}");
    assert!(chat.contains("Reply with OK."), "{chat}");

    // The key reaches the container, but neither docker's command line nor
    // the log.
    let read = |file: &str| fs::read_to_string(machine.top.join(file)).unwrap();
    assert_eq!(read("key").trim(), "sesame");
    assert!(read("calls").contains("--env VLLM_API_KEY "));
    assert!(!read("calls").contains("sesame"));
    let log = machine.log();
    assert!(!log.contains("sesame"), "{log}");
    assert!(log.ends_with("expandable segments on\n"), "{log}");

    let services = machine.docker.services().unwrap();
    assert_eq!(launch::in_the_way(&services, &machine.settings).len(), 1);
    let port = machine.settings.port;
    assert_eq!(launch::status(&machine.docker, None), Ok(true));
    assert_eq!(launch::status(&machine.docker, Some(1)), Ok(false));
    launch::stop(&machine.docker, Some(1)).unwrap();
    assert!(machine.has_container());
    launch::stop(&machine.docker, Some(port)).unwrap();
    assert!(!machine.has_container());
    assert_eq!(launch::status(&machine.docker, None), Ok(false));
    // Nothing left to stop is no error.
    launch::stop(&machine.docker, None).unwrap();
}

#[test]
fn a_failed_start_leaves_no_container() {
    let ends = Machine::new("ends", &[]);
    ends.on_start("echo exited > \"$TOP/status\"; echo 3 > \"$TOP/exit\"");
    let problem = failed("the server ended with exit code 3");
    assert_eq!(ends.start(), problem);
    assert!(!ends.has_container());

    let refused = Machine::new("refused", &[]);
    refused.on_start("echo 'could not select device' >&2; exit 1");
    assert_eq!(refused.start(), failed("could not select device"));
    assert!(!refused.has_container());

    let silent = Machine::new("silent", &["--start-timeout", "1"]);
    let problem = failed("no answer after START_TIMEOUT=1 s");
    assert_eq!(silent.start(), problem);
    assert!(!silent.has_container());

    let empty = Machine::new("empty", &[]);
    empty.serve("model", " ");
    let problem = failed("smoke test: empty smoke response");
    assert_eq!(empty.start(), problem);
    assert!(!empty.has_container());

    let foreign = Machine::new("foreign", &[]);
    foreign.serve("another", "OK");
    let problem = failed("smoke test: another server answers, with the model another");
    assert_eq!(foreign.start(), problem);
    assert!(!foreign.has_container());
}

#[test]
fn the_test_chat_can_be_left_out() {
    let machine = Machine::new("skip", &["--set", "SKIP_STARTUP_SMOKE=1"]);
    let asked = machine.serve("another", " ");
    machine.start().unwrap();
    let asked = asked.lock().unwrap();
    assert!(asked.iter().all(|request| request.contains("/health")));
    launch::stop(&machine.docker, None).unwrap();
}

#[test]
fn nothing_is_made_if_the_start_cannot_work() {
    let machine = Machine::new("checks", &[]);
    let Machine {
        docker, settings, ..
    } = &machine;
    let cancel = Cancel::default();
    let no_image = launch::start(docker, settings, "rustport:none", &cancel);
    let problem = "the image rustport:none is not there: rust/image/build.sh builds it";
    assert_eq!(no_image, failed(problem));

    // More than any machine has.
    let mut large = settings.clone();
    (large.table_in_ram, large.table_bytes) = (true, Some(1 << 60));
    let Err(End::Failed(problem)) = launch::start(docker, &large, "rustport:test", &cancel) else {
        panic!("the table does not fit");
    };
    assert!(problem.contains("PLE_PLACEMENT=ssd"), "{problem}");

    // Last: a program another test starts at the same time can hold the port a
    // little longer than this one.
    let _taken = TcpListener::bind((Ipv4Addr::LOCALHOST, settings.port)).unwrap();
    let Err(End::Failed(problem)) = machine.start() else {
        panic!("the port is taken");
    };
    assert!(problem.contains("another program may use it"), "{problem}");
    assert!(!machine.has_container());
    assert!(!machine.top.join("logs").exists());
}

#[test]
fn an_ended_container_makes_room() {
    let machine = Machine::new("ended", &[]);
    for (file, text) in [("status", "exited"), ("exit", "137")] {
        fs::write(machine.top.join(file), text).unwrap();
    }
    let services = machine.docker.services().unwrap();
    assert_eq!(services[0].exit_code, 137);
    assert!(launch::in_the_way(&services, &machine.settings).is_empty());
    assert_eq!(launch::status(&machine.docker, None), Ok(false));
    machine.serve("model", "OK");
    machine.start().unwrap();
    launch::stop(&machine.docker, None).unwrap();
}

/// Sends itself a real SIGINT.
#[test]
fn ctrl_c_takes_the_container_away() {
    static SIGNALS: AtomicU32 = AtomicU32::new(0);
    let machine = Machine::new("cancel", &[]);
    let cancel = Cancel::on_signals().unwrap();
    assert_eq!(cancel.signal(), None);
    let status = machine.top.join("status");
    std::thread::spawn(move || {
        while !status.exists() {
            std::thread::sleep(Duration::from_millis(20));
        }
        let pid = std::process::id().to_string();
        let kill = Command::new("kill")
            .args(["-INT", &pid])
            .status();
        SIGNALS.fetch_add(u32::from(kill.unwrap().success()), Ordering::SeqCst);
    });
    let begin = Instant::now();
    assert_eq!(machine.start_with(&cancel), Err(End::Cancelled(2)));
    assert_eq!(SIGNALS.load(Ordering::SeqCst), 1);
    assert!(begin.elapsed() < Duration::from_secs(10));
    assert!(!machine.has_container());
}
