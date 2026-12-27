// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The command line and the environment (`parse_launcher_args`,
//! `register_env_config_overrides`).

use std::collections::BTreeMap;

use crate::keys::{self, KEYS};

pub const USAGE: &str = "usage: rustport-launcher [OPTION...]

Starts the server on a profile of profiles/. Settings have the names of launcher.sh; each is an
option (--gpu-util 0.9), a variable of the environment (GPU_UTIL=0.9) or in the profile. An
option goes before the environment, the environment before the profile.

  --model-dir DIR          the checkpoint
  --speculative-model DIR  the DFlash2 draft model
  --profile NAME           a file below profiles/, --profile-file FILE for any other
  --mode MODE              fast (default), normal, aggressive or safe
  --gpu-devices 0,1        the cards as nvidia-smi counts them
  --tp-size 2
  --port 8000              --service-scope lan answers other machines, too
  --set KEY=VALUE          any setting; --unset KEY takes one back, also the profile's
  --print-config           shows the settings and the server's command line, starts nothing
  --non-interactive        asks nothing

docs/rust-port/LAUNCHER.md has the list of all settings.";

/// A setting from the command line or the environment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Given {
    Value(String),
    /// A variable that is set and empty. It counts like `--unset`, but the
    /// server gets to see it.
    EmptyVariable,
    /// `--unset`: neither the profile's value counts nor the environment's.
    TakenBack,
}

#[derive(Debug, Clone, Default)]
pub struct Options {
    pub given: BTreeMap<&'static str, Given>,
    pub help: bool,
    /// `VLLM_...` variables of the environment the port does not know. The
    /// reference hands all of them to the server.
    pub unknown_variables: Vec<String>,
}

impl Options {
    pub fn parse(
        args: impl IntoIterator<Item = String>,
        environment: impl IntoIterator<Item = (String, String)>,
    ) -> Result<Self, String> {
        let mut options = Self::default();
        let mut args = args.into_iter().peekable();
        while let Some(arg) = args.next() {
            // Any setting on the command line makes the launch
            // non-interactive.
            if !matches!(arg.as_str(), "-h" | "--help") {
                options.give("NON_INTERACTIVE", "1".into());
            }
            let (flag, inline) = match arg.split_once('=') {
                Some((flag, value)) if flag.starts_with("--") => (flag, Some(value.to_owned())),
                _ => (arg.as_str(), None),
            };
            match (flag, inline) {
                ("-h" | "--help", None) => options.help = true,
                ("--non-interactive", None) => {}
                ("--print-config", None) => options.give("PRINT_CONFIG", "1".into()),
                ("--set", inline) => {
                    let given = inline.or_else(|| args.next());
                    let given = given.as_deref().and_then(|text| text.split_once('='));
                    let (name, value) = given.ok_or("--set expects KEY=VALUE.")?;
                    options.give(setting(name)?, value.to_owned());
                }
                ("--unset", inline) => {
                    let name = inline.or_else(|| args.next());
                    let name = setting(&name.ok_or("--unset expects KEY.")?)?;
                    options.given.insert(name, Given::TakenBack);
                }
                (flag, inline) if flag.starts_with("--") => {
                    let key =
                        keys::of_flag(flag).ok_or_else(|| format!("Unknown option: {flag}"))?;
                    let bare = args.peek().map_or(true, |next| next.starts_with("--"));
                    let value = match inline {
                        Some(value) => value,
                        None if key.switch && bare => "1".into(),
                        None => args
                            .next()
                            .ok_or_else(|| format!("Option {flag} expects a value."))?,
                    };
                    options.give(key.name, value);
                }
                (other, _) => return Err(format!("Unknown positional argument: {other}")),
            }
        }
        for (name, value) in environment {
            match keys::find(&name) {
                Some(key) => {
                    let given = if value.is_empty() {
                        Given::EmptyVariable
                    } else {
                        Given::Value(value)
                    };
                    options.given.entry(key.name).or_insert(given);
                }
                None if name.starts_with("VLLM_") => options.unknown_variables.push(name),
                None => {}
            }
        }
        options.unknown_variables.sort();
        Ok(options)
    }

    fn give(&mut self, name: &'static str, value: String) {
        self.given.insert(name, Given::Value(value));
    }

    /// The value from the command line or the environment.
    pub fn value(&self, name: &str) -> Option<&str> {
        match self.given.get(name)? {
            Given::Value(value) => Some(value),
            Given::EmptyVariable | Given::TakenBack => None,
        }
    }

    pub fn is_on(&self, name: &str) -> bool {
        self.value(name).and_then(on_or_off) == Some(true)
    }
}

/// `normalize_bool`, which takes anything else for off; here it is neither.
pub fn on_or_off(text: &str) -> Option<bool> {
    match text.to_ascii_lowercase().as_str() {
        "1" | "yes" | "y" | "true" | "on" => Some(true),
        "0" | "no" | "n" | "false" | "off" | "" => Some(false),
        _ => None,
    }
}

/// `normalize_config_key`: `gpu-util` and `--gpu-util` are `GPU_UTIL`. The
/// reference takes any name; one the port does not know is refused.
fn setting(text: &str) -> Result<&'static str, String> {
    let name = text.strip_prefix("--").unwrap_or(text);
    let name = name.replace('-', "_").to_ascii_uppercase();
    let mut letters = name.chars();
    let first = letters.next();
    if !first.is_some_and(|c| c.is_ascii_uppercase() || c == '_')
        || !letters.all(|c| c.is_ascii_alphanumeric() || c == '_')
    {
        return Err(format!("Invalid config key: {text}"));
    }
    let key = KEYS.iter().find(|key| key.name == name);
    key.map(|key| key.name)
        .ok_or_else(|| format!("{name}: the launcher has no such setting"))
}
