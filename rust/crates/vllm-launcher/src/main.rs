// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! `rustport-launcher`: see [`vllm_launcher`].

use std::io::{stdin, stdout, IsTerminal, StdinLock, Stdout};
use std::path::PathBuf;
use std::process::ExitCode;

use vllm_launcher::cancel::Cancel;
use vllm_launcher::container::IMAGE;
use vllm_launcher::docker::Docker;
use vllm_launcher::guided::Dialog;
use vllm_launcher::launch::{self, End};
use vllm_launcher::options::{Action, USAGE};
use vllm_launcher::settings::profile_dirs;
use vllm_launcher::summary::quoted;
use vllm_launcher::{table, Cards, Options, Settings};

/// The directory with `profiles/`: the program's or the next above it.
fn home() -> Result<PathBuf, String> {
    let program = std::env::current_exe().map_err(|e| format!("this program: {e}"))?;
    let mut above = program.ancestors().skip(1);
    let home = above.find(|dir| dir.join("profiles").is_dir());
    home.map(PathBuf::from).ok_or_else(|| {
        format!(
            "no profiles/ next to {} or above it: set PROFILE_DIR and LOG_DIR",
            program.display()
        )
    })
}

/// What went wrong, line by line, or the signal that ended the launch.
enum Stopped {
    Problems(Vec<String>),
    Signal(i32),
}

impl From<String> for Stopped {
    fn from(problem: String) -> Self {
        Self::Problems(vec![problem])
    }
}

fn start(mut options: Options) -> Result<(), Stopped> {
    let is_given = |name: &str| options.value(name).is_some();
    let home = match home() {
        // Neither is taken from it then.
        Err(_) if is_given("PROFILE_DIR") && is_given("LOG_DIR") => PathBuf::new(),
        home => home?,
    };
    let asks = !options.is_on("NON_INTERACTIVE") && stdin().is_terminal();
    let mut dialog: Option<Dialog<StdinLock, Stdout>> = asks.then(|| Dialog {
        input: stdin().lock(),
        output: stdout(),
    });
    if let Some(dialog) = &mut dialog {
        let profiles = profile_dirs(&options, &home);
        dialog.settings(&mut options, &profiles)?;
        println!();
    }
    let cards = Cards::of_this_machine()?;
    let mut settings = Settings::derive(&options, &home, &cards, table::available_ram())
        .map_err(Stopped::Problems)?;
    print!("{}", settings.summary());
    let image = options.image.as_deref().unwrap_or(IMAGE);
    println!("  {:<21} {image}", "Runtime image:");
    if options.is_on("PRINT_CONFIG") || options.is_on("DRY_RUN") {
        let log = launch::log_file(&settings)?;
        let command = launch::command_line(&settings, image, &log)?;
        println!("\nCommand: {}", quoted(&command));
        return Ok(());
    }

    let docker = Docker::default();
    let services = docker.services()?;
    let in_the_way = launch::in_the_way(&services, &settings);
    if !in_the_way.is_empty() {
        println!("\nThe launcher's server on this port or these cards:");
        for service in &in_the_way {
            println!("  {}", launch::line(service));
        }
        let stop = match &mut dialog {
            Some(dialog) => dialog.yes("Stop it and start the new one?", false)?,
            None => false,
        };
        if !stop {
            let why = "a server is running already; rustport-launcher --stop ends it";
            return Err(why.to_owned().into());
        }
        for service in in_the_way {
            launch::end(&docker, service)?;
        }
        // The other server may have held its table in RAM.
        let before = settings.placement().to_owned();
        settings = settings.place_table(table::available_ram());
        let placement = settings.placement();
        if placement != before {
            println!("PLE placement now: {placement}");
        }
    } else if let Some(dialog) = &mut dialog {
        if !dialog.yes("\nStart the server?", true)? {
            return Ok(());
        }
    }
    for (index, mib) in Cards::in_use(&settings.cards) {
        println!(
            "\nNote: other programs hold {mib} MiB of card {index}. The KV cache gets smaller by \
             that, or the start fails."
        );
    }
    let cancel = Cancel::on_signals()?;
    launch::start(&docker, &settings, image, &cancel).map_err(|end| match end {
        End::Failed(problem) => problem.into(),
        End::Cancelled(signal) => Stopped::Signal(signal),
    })
}

/// `--port`, or `PORT` of the environment.
fn port(options: &Options) -> Result<Option<u16>, String> {
    let port = options.value("PORT").map(|port| {
        let number = port.parse().ok().filter(|port| *port > 0);
        number.ok_or_else(|| format!("PORT={port}: not a port"))
    });
    port.transpose()
}

fn run() -> Result<ExitCode, Stopped> {
    let options = Options::parse(std::env::args().skip(1), std::env::vars())?;
    let docker = Docker::default();
    match options.action {
        Action::Help => println!("{USAGE}"),
        Action::Start => start(options)?,
        Action::Stop => launch::stop(&docker, port(&options)?)?,
        Action::Status => {
            if !launch::status(&docker, port(&options)?)? {
                return Ok(ExitCode::FAILURE);
            }
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(Stopped::Signal(signal)) => ExitCode::from(u8::try_from(128 + signal).unwrap_or(1)),
        Err(Stopped::Problems(problems)) => {
            for problem in problems {
                eprintln!("ERROR: {problem}");
            }
            ExitCode::FAILURE
        }
    }
}
