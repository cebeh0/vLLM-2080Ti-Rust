// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The questions of a launch without options: checkpoint, draft model,
//! profile and mode. The rest has its defaults or comes from the
//! environment.

use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};

use crate::checkpoint::{against_draft, Checkpoint};
use crate::options::{Given, Options};
use crate::profile;
use crate::routes::{self, Route};
use crate::settings::MODES;

/// Whoever answers.
#[derive(Debug)]
pub struct Dialog<R, W> {
    pub input: R,
    pub output: W,
}

impl<R: BufRead, W: Write> Dialog<R, W> {
    fn say(&mut self, text: &str) -> Result<(), String> {
        let said = writeln!(self.output, "{text}");
        said.map_err(|e| format!("terminal: {e}"))
    }

    /// One line; without an answer the `default`.
    fn ask(&mut self, question: &str, default: &str) -> Result<String, String> {
        let failed = |e: std::io::Error| format!("terminal: {e}");
        let shown = match default {
            "" => String::new(),
            default => format!(" [{default}]"),
        };
        write!(self.output, "{question}{shown}: ").map_err(failed)?;
        self.output.flush().map_err(failed)?;
        let mut line = String::new();
        if self.input.read_line(&mut line).map_err(failed)? == 0 {
            return Err("no answer".into());
        }
        Ok(match line.trim() {
            "" => default.to_owned(),
            line => line.to_owned(),
        })
    }

    pub fn yes(&mut self, question: &str, default: bool) -> Result<bool, String> {
        loop {
            let answer = self.ask(question, if default { "Y/n" } else { "y/N" })?;
            match answer.to_lowercase().as_str() {
                "y/n" => return Ok(default),
                "y" | "yes" => return Ok(true),
                "n" | "no" => return Ok(false),
                _ => self.say("  y or n")?,
            }
        }
    }

    /// The number of one of the choices, which are there.
    fn choose(&mut self, what: &str, choices: &[String], default: usize) -> Result<usize, String> {
        self.say(&format!("{what}:"))?;
        for (at, choice) in choices.iter().enumerate() {
            self.say(&format!("  {}) {choice}", at + 1))?;
        }
        loop {
            let answer = self.ask("Number", &(default + 1).to_string())?;
            match answer.parse::<usize>() {
                Ok(number) if (1..=choices.len()).contains(&number) => return Ok(number - 1),
                _ => self.say(&format!("  a number from 1 to {}", choices.len()))?,
            }
        }
    }

    /// A directory `read` takes; what it says against one is shown.
    fn directory<T>(
        &mut self,
        question: &str,
        default: &str,
        read: impl Fn(&Path) -> Result<T, String>,
    ) -> Result<(String, T), String> {
        loop {
            let answer = self.ask(question, default)?;
            let dir = match (answer.strip_prefix("~/"), std::env::var_os("HOME")) {
                (Some(below), Some(home)) => PathBuf::from(home).join(below),
                _ => PathBuf::from(&answer),
            };
            match read(&dir) {
                _ if answer.is_empty() => self.say("  a directory is needed")?,
                Ok(read) => return Ok((dir.to_string_lossy().into_owned(), read)),
                Err(why) => self.say(&format!("  {why}"))?,
            }
        }
    }

    /// Asks for the four and puts the answers into `options`. Offered are
    /// the port's profiles that fit the checkpoint, and their modes.
    pub fn settings(&mut self, options: &mut Options, profiles: &[PathBuf]) -> Result<(), String> {
        let given = |options: &Options, name: &str| options.value(name).unwrap_or("").to_owned();
        let checkpoint = |dir: &Path| {
            let found = Checkpoint::read(dir)?;
            let fits = |r: &Route| r.quantization == found.quantization;
            match found.family {
                Some(family) if routes::of(Some(family)).any(fits) => Ok((family, found)),
                _ => Err(format!(
                    "{}: not a checkpoint of Qwen4-35B-A3B or of \
                     Muse Glimmer 1.5 30B in NVFP4 or INT4",
                    dir.display()
                )),
            }
        };
        let default = given(options, "MODEL_DIR");
        let question = "Directory of the checkpoint";
        let (model_dir, (family, found)) = self.directory(question, &default, checkpoint)?;

        // Nothing but `safe` runs without it.
        let none = |dir: &Path| dir == Path::new("-");
        let draft = |dir: &Path| match none(dir) {
            true => Ok(false),
            false => match against_draft(dir, Some(&found))? {
                Some(why) => Err(format!("{}: {why}", dir.display())),
                None => Ok(true),
            },
        };
        let default = given(options, "SPECULATIVE_MODEL");
        let question = "Directory of the DFlash2 draft model (- for none, then only safe)";
        let (draft_dir, drafts) = self.directory(question, &default, draft)?;

        let is_offered = |route: &&Route| {
            route.quantization == found.quantization
                && (drafts || !route.has_nvfp4_kv())
                && profile::resolve(profiles, route.profile).is_ok()
        };
        let routes: Vec<&Route> = routes::of(Some(family)).filter(is_offered).collect();
        if routes.is_empty() {
            return Err(format!(
                "no profile for this checkpoint below {}",
                profile::shown(profiles)
            ));
        }
        let choices: Vec<String> = routes.iter().map(|r| described(r, drafts)).collect();
        let named = given(options, "PROFILE");
        let named = profile::today(&named);
        let is_named = |route: &&Route| route.profile.strip_suffix(".env") == Some(named);
        let default = routes.iter().position(is_named).unwrap_or(0);
        let route = routes[self.choose("Profile", &choices, default)?];

        let is_offered = |mode: &&str| match (drafts, route.has_nvfp4_kv()) {
            (false, _) => *mode == "safe",
            (true, true) => *mode == "fast",
            (true, false) => true,
        };
        let modes: Vec<&str> = MODES.into_iter().filter(is_offered).collect();
        let wanted = given(options, "MODE");
        let wanted = if wanted.is_empty() { "fast" } else { &wanted };
        let default = modes.iter().position(|mode| *mode == wanted).unwrap_or(0);
        let choices: Vec<String> = modes.iter().map(|mode| (*mode).to_owned()).collect();
        let mode = modes[self.choose("Mode", &choices, default)?];

        let mut give = |name: &'static str, value: String| {
            options.given.insert(name, Given::Value(value));
        };
        give("MODEL_DIR", model_dir);
        if drafts {
            give("SPECULATIVE_MODEL", draft_dir);
        } else {
            give("SPECULATIVE_METHOD", "none".into());
            options.given.insert("SPECULATIVE_MODEL", Given::TakenBack);
        }
        let mut give = |name: &'static str, value: &str| {
            options.given.insert(name, Given::Value(value.to_owned()));
        };
        give("PROFILE", route.profile);
        give("MODE", mode);
        options.given.insert("PROFILE_FILE", Given::TakenBack);
        Ok(())
    }
}

fn described(route: &Route, drafts: bool) -> String {
    let requests = match route.max_num_seqs {
        1 => "1 request".to_owned(),
        several => format!("{several} requests at once"),
    };
    let name = route.profile.strip_suffix(".env").unwrap_or(route.profile);
    let note = match route.limits {
        limits if drafts && !limits.is_empty() => format!("\n     {limits}"),
        _ => String::new(),
    };
    format!(
        "{name}\n     {requests} of up to {} tokens{note}",
        route.max_model_len
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::routes::ROUTES;
    use std::fs;

    struct Dirs(PathBuf);

    impl Dirs {
        fn new(name: &str) -> Self {
            let top = std::env::temp_dir().join(format!("rustport-{name}-{}", std::process::id()));
            let write = |file: &str, text: &str| {
                let file = top.join(file);
                fs::create_dir_all(file.parent().unwrap()).unwrap();
                fs::write(file, text).unwrap();
            };
            let nvfp4 = r#"{"model_type": "qwen4_moe",
                "text_config": {"hidden_size": 2048, "vocab_size": 248320},
                "quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION"}}"#;
            write("nvfp4/config.json", nvfp4);
            let muse = nvfp4.replace("qwen4_moe", "muse_glimmer");
            let muse = muse.replace("2048", "6656");
            write("muse/config.json", &muse);
            let int4 = r#""quant_method": "fractional_q4""#;
            let as_int4 = |config: &str| config.replace(r#""quant_method": "modelopt""#, int4);
            write("muse-int4/config.json", &as_int4(&muse));
            write("other/config.json", r#"{"model_type": "llama"}"#);
            let draft = r#"{"architectures": ["DFlash2DraftModel"],
                "hidden_size": 2048, "vocab_size": 248320}"#;
            write("draft/config.json", draft);
            let draft = draft.replace("2048", "6656");
            write("muse-draft/config.json", &draft);
            let quantized = r#""quantization_config": {"quant_method": "modelopt"}}"#;
            let draft = draft.replace('}', &format!(", {quantized}"));
            write("muse-draft-nvfp4/config.json", &draft);
            write("muse-draft-int4/config.json", &as_int4(&draft));
            for route in ROUTES {
                write(&format!("profiles/{}", route.profile), "");
            }
            Self(top)
        }

        /// The settings after these answers, or the problem, and the screen.
        fn ask(&self, options: &mut Options, answers: &str) -> (Result<(), String>, String) {
            let answers = answers.replace("TOP", &self.0.to_string_lossy());
            let mut dialog = Dialog {
                input: answers.as_bytes(),
                output: Vec::new(),
            };
            let done = dialog.settings(options, &[self.0.join("profiles")]);
            (done, String::from_utf8(dialog.output).unwrap())
        }
    }

    impl Drop for Dirs {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn answers_become_settings() {
        let dirs = Dirs::new("guided");
        let mut options = Options::default();
        // Wrong ones are asked for again.
        let answers = "\nTOP/none\nTOP/other\nTOP/nvfp4\nTOP/nvfp4\nTOP/draft\n0\n3\n\n";
        let (done, screen) = dirs.ask(&mut options, answers);
        done.unwrap();
        let value = |name| options.value(name).unwrap_or("");
        assert!(value("MODEL_DIR").ends_with("/nvfp4"));
        assert!(value("SPECULATIVE_MODEL").ends_with("/draft"));
        assert_eq!(value("PROFILE"), ROUTES[2].profile);
        assert_eq!(value("MODE"), "fast");
        assert!(screen.contains("a directory is needed"), "{screen}");
        assert!(screen.contains("other: not a checkpoint"), "{screen}");
        assert!(screen.contains("nvfp4: not a DFlash2"), "{screen}");
        // INT4 needs another checkpoint.
        assert!(
            screen.contains("7) qwen4-35b-a3b/nvfp4_w4a16/2x16G"),
            "{screen}"
        );
        assert!(!screen.contains("int4"), "{screen}");
        assert!(!screen.contains("8) "), "{screen}");
        assert!(screen.contains("not on 2 x 2080 Ti"), "{screen}");
    }

    #[test]
    fn each_model_has_its_profiles() {
        let dirs = Dirs::new("guided-muse");
        let mut options = Options::default();
        // Each has a draft model of its own, too.
        let answers = "TOP/muse\nTOP/draft\nTOP/muse-draft\n1\n\n";
        let (done, screen) = dirs.ask(&mut options, answers);
        done.unwrap();
        let profile = options.value("PROFILE").unwrap();
        assert!(profile.starts_with("muse15-30b/nvfp4"), "{profile}");
        let refused = "/draft: the draft model of another checkpoint: hidden size 2048";
        assert!(screen.contains(refused), "{screen}");
        assert!(!screen.contains("qwen4"), "{screen}");
        assert!(!screen.contains("int4_w4a8"), "{screen}");
    }

    #[test]
    fn int4_weights_have_their_profile_and_draft_model() {
        let dirs = Dirs::new("guided-muse-int4");
        let mut options = Options::default();
        let answers = "TOP/muse-int4\nTOP/muse-draft-nvfp4\nTOP/muse-draft-int4\n1\n\n";
        let (done, screen) = dirs.ask(&mut options, answers);
        done.unwrap();
        let profile = options.value("PROFILE").unwrap();
        assert!(profile.starts_with("muse15-30b/int4_w4a8/"), "{profile}");
        let refused = "nvfp4: the draft model has modelopt weights, MODEL_DIR has fractional_q4";
        assert!(screen.contains(refused), "{screen}");
        assert!(!screen.contains("nvfp4_w4a16"), "{screen}");
        // Nor the other way round.
        let answers = "TOP/muse\nTOP/muse-draft-int4\nTOP/muse-draft-nvfp4\n1\n\n";
        let (done, screen) = dirs.ask(&mut Options::default(), answers);
        done.unwrap();
        let refused = "int4: the draft model has fractional_q4 weights, MODEL_DIR has modelopt";
        assert!(screen.contains(refused), "{screen}");
    }

    #[test]
    fn without_drafts_only_safe() {
        let dirs = Dirs::new("guided-safe");
        let mut options = Options::default();
        let model = dirs.0.join("nvfp4").to_string_lossy().into_owned();
        for (name, value) in [("MODEL_DIR", model.as_str()), ("MODE", "normal")] {
            options.given.insert(name, Given::Value(value.into()));
        }
        let (done, screen) = dirs.ask(&mut options, "\n-\n2\n1\n");
        done.unwrap();
        assert_eq!(options.value("MODEL_DIR"), Some(model.as_str()));
        assert_eq!(options.value("SPECULATIVE_METHOD"), Some("none"));
        assert_eq!(options.value("MODE"), Some("safe"));
        assert_eq!(options.value("PROFILE"), Some(ROUTES[1].profile));
        assert!(!screen.contains("nvfp4kv"), "{screen}");
        // Found with drafts, so not said here.
        assert!(!screen.contains("2 x 2080 Ti"), "{screen}");
        // The end of the input is no answer.
        let (done, _) = dirs.ask(&mut options, "\n-\n");
        assert_eq!(done, Err("no answer".into()));
    }

    #[test]
    fn yes_or_no() {
        let ask = |answers: &str, default| {
            let mut dialog = Dialog {
                input: answers.as_bytes(),
                output: Vec::new(),
            };
            dialog.yes("Start?", default)
        };
        assert_eq!(ask("\n", true), Ok(true));
        assert_eq!(ask("\n", false), Ok(false));
        assert_eq!(ask("maybe\nYes\n", false), Ok(true));
        assert_eq!(ask("n\n", true), Ok(false));
        assert!(ask("", true).is_err());
    }
}
