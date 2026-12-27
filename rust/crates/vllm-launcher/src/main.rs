// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! `rustport-launcher`: see [`vllm_launcher`].

use std::path::PathBuf;
use std::process::ExitCode;

use vllm_launcher::options::USAGE;
use vllm_launcher::summary::quoted;
use vllm_launcher::{Cards, Options, Settings};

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

fn launch(options: &Options) -> Result<(), Vec<String>> {
    let one = |problem: String| vec![problem];
    let home = match home() {
        // Neither is taken from it then.
        Err(_)
            if ["PROFILE_DIR", "LOG_DIR"]
                .map(|k| options.value(k))
                .iter()
                .all(Option::is_some) =>
        {
            PathBuf::new()
        }
        home => home.map_err(one)?,
    };
    let cards = Cards::of_this_machine().map_err(one)?;
    let settings = Settings::derive(options, &home, &cards)?;
    print!("{}", settings.summary());
    if !["PRINT_CONFIG", "DRY_RUN"]
        .iter()
        .any(|key| options.is_on(key))
    {
        return Err(one(
            "this version shows the settings only: give --print-config".into(),
        ));
    }
    println!(
        "\nServer: rustport-server {}",
        quoted(&settings.server_args())
    );
    Ok(())
}

fn main() -> ExitCode {
    let options = Options::parse(std::env::args().skip(1), std::env::vars());
    let done = match &options {
        Ok(options) if options.help => {
            println!("{USAGE}");
            Ok(())
        }
        Ok(options) => launch(options),
        Err(problem) => Err(vec![problem.clone()]),
    };
    match done {
        Ok(()) => ExitCode::SUCCESS,
        Err(problems) => {
            for problem in problems {
                eprintln!("ERROR: {problem}");
            }
            ExitCode::FAILURE
        }
    }
}
