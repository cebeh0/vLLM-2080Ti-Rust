// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! From the given settings and the profile to those of the server
//! (`prepare_runtime_defaults`, `apply_mode`, `build_args` and what they
//! call).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use serde_json::{json, Value};

use crate::cards::{Card, Cards};
use crate::checkpoint::{self, Checkpoint, Family};
use crate::keys::{self, Rule, KEYS};
use crate::options::{on_or_off, Given, Options};
use crate::profile;
use crate::routes::{self, Release, Route, ROUTES};
use crate::scales;
use crate::table;

/// `MODE`, with the names the server has for it.
pub const MODES: [&str; 4] = ["safe", "normal", "fast", "aggressive"];

/// What v0.3.9 has in the place of a mode, besides `SAFETY_DIAGNOSTICS`.
const MODE_FIELDS: [&str; 3] = ["GRAPH_POLICY", "QWEN4_SM75_TUNING", "QWEN4_HC_SP"];

/// The names of `rustport-server --new-kernels`
/// (`NewKernels` in `vllm-model/src/kernels.rs`).
pub const NEW_KERNELS: [&str; 6] = [
    "draft-attention",
    "expert-block",
    "hyper-connection",
    "gated-delta-net",
    "sparse-attention",
    "decoder-layer",
];

/// Tokens the draft model proposes.
const DRAFTS: &str = "7";

/// `docker_runtime.sh` of the reference admits SM75 only.
const COMPUTE_CAPABILITY: &str = "7.5";

/// The server's variable for the file with scales.
const KV_SCALES: &str = "VLLM_SM75_KV_SCALE_FILE";

/// Images are scaled to this with NVFP4 KV, so that the memory suffices.
const NVFP4_KV_IMAGES: &str = r#"{"size":{"shortest_edge":50176,"longest_edge":50176}}"#;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Draft {
    pub model_dir: PathBuf,
    /// `--per-request-spec-decode-metrics`; empty: none.
    pub metrics: String,
}

/// Everything a launch needs to know. Texts are as they were given.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Settings {
    pub route: &'static Route,
    /// The profile as it was named; empty: none.
    pub profile: String,
    pub mode: &'static str,
    pub model_dir: PathBuf,
    pub served_name: String,
    pub draft: Option<Draft>,
    /// The two cards, in the order of the ranks.
    pub cards: Vec<Card>,
    /// Whether other machines are answered (`SERVICE_SCOPE=lan`).
    pub lan: bool,
    pub port: u16,
    /// JSON; empty: the server's default.
    pub allowed_origins: String,
    pub gpu_util: String,
    /// Empty: the server's default, no threshold.
    pub long_prefill_token_threshold: String,
    /// Empty: the server's default, prompts in every step.
    pub prefill_schedule_interval: String,
    pub prompt_tokens_details: bool,
    pub disable_log_stats: bool,
    /// `DASHBOARD`: the server's status page.
    pub dashboard: bool,
    /// `NEW_KERNELS`: the port's own GPU kernels in the place of the
    /// original's; empty: the server's default, all of them.
    pub new_kernels: String,
    /// `FP16_SUMS`: the matrix products of Muse Glimmer add up in FP16.
    pub fp16_sums: bool,
    pub reasoning_parser: bool,
    pub tool_parser: bool,
    pub auto_tool_choice: bool,
    /// JSON; empty: none.
    pub chat_template_kwargs: String,
    /// JSON; empty: the server's default.
    pub media_limits: String,
    /// JSON; empty: the checkpoint's.
    pub processor_kwargs: String,
    pub skip_mm_profiling: bool,
    /// `PLE_PLACEMENT` as it was given.
    pub ple_placement: String,
    /// The bytes of the checkpoint's N-gram table, if they are known.
    pub table_bytes: Option<u64>,
    /// Whether the table goes into RAM ([`Settings::place_table`]).
    pub table_in_ram: bool,
    /// The file with scales for the FP8 KV cache, given or the reference's for
    /// this checkpoint; the environment names it, too.
    pub kv_scales: Option<PathBuf>,
    /// Variables for the server's environment.
    pub environment: Vec<(&'static str, String)>,
    pub start_timeout: u64,
    pub log_dir: PathBuf,
    /// Lines of the log to show after a failure.
    pub log_tail_lines: usize,
    /// Whether the start ends with a chat.
    pub smoke_test: bool,
    /// What the user should know and is no error.
    pub notes: Vec<String>,
}

/// The given settings over the profile's.
struct Values<'a> {
    options: &'a Options,
    profile: BTreeMap<&'static str, String>,
    problems: Vec<String>,
}

impl Values<'_> {
    /// The value in force; an empty one counts as a value only if an option
    /// gave it.
    fn get(&self, name: &str) -> Option<&str> {
        match self.options.given.get(name) {
            Some(Given::Value(value)) => Some(value),
            Some(Given::EmptyVariable | Given::TakenBack) => None,
            None => self.profile.get(name).map(String::as_str),
        }
    }

    /// The value in force, `None` if it is empty.
    fn text(&self, name: &str) -> Option<&str> {
        self.get(name).filter(|value| !value.is_empty())
    }

    /// Whether an option or the environment gave a value (also an empty one).
    fn is_given(&self, name: &str) -> bool {
        self.options.value(name).is_some()
    }

    fn problem(&mut self, name: &str, why: &str) {
        let value = self.get(name).unwrap_or_default();
        self.problems.push(format!("{name}={value}: {why}"));
    }

    /// A switch the reference reads with `normalize_bool`.
    fn on(&mut self, name: &str, default: bool) -> bool {
        match self.text(name).map(on_or_off) {
            None => default,
            Some(Some(on)) => on,
            Some(None) => {
                self.problem(name, "neither 1 nor 0");
                default
            }
        }
    }

    /// A switch the reference compares with 1: it takes `true` for off.
    fn on_exactly(&mut self, name: &str, default: bool) -> bool {
        match self.get(name) {
            None => default,
            Some("1") => true,
            Some("0" | "") => false,
            Some(_) => {
                self.problem(name, "neither 1 nor 0");
                default
            }
        }
    }

    /// The number in force; not one that `fits`: a problem.
    fn number<T: FromStr + Copy>(
        &mut self,
        name: &str,
        default: T,
        wanted: &str,
        fits: impl Fn(T) -> bool,
    ) -> T {
        match self.text(name).map(str::parse) {
            None => default,
            Some(Ok(number)) if fits(number) => number,
            Some(_) => {
                self.problem(name, wanted);
                default
            }
        }
    }

    /// The directory in force, from the root: the container has it there.
    fn directory(&self, name: &str) -> Option<PathBuf> {
        let dir = Path::new(self.text(name)?);
        Some(std::path::absolute(dir).unwrap_or_else(|_| dir.to_owned()))
    }

    /// The draft model's directory. A relative name that is no directory here
    /// may be one beside the checkpoint's: `resolve_relative_speculative_model`
    /// of v0.3.8, whose profiles name the draft model.
    fn draft_directory(&self) -> Option<PathBuf> {
        let name = Path::new(self.text("SPECULATIVE_MODEL")?);
        if name.is_relative() && !name.is_dir() {
            let checkpoint = self.directory("MODEL_DIR");
            let beside = checkpoint.and_then(|dir| Some(dir.parent()?.join(name)));
            if let Some(dir) = beside.filter(|dir| dir.is_dir()) {
                return Some(dir);
            }
        }
        self.directory("SPECULATIVE_MODEL")
    }

    /// The text in force; not one that `fits`: a problem.
    fn checked(&mut self, name: &str, wanted: &str, fits: impl Fn(&str) -> bool) -> String {
        let value = self.text(name).unwrap_or_default().to_owned();
        if !value.is_empty() && !fits(&value) {
            self.problem(name, wanted);
        }
        value
    }
}

fn is_json_object(text: &str) -> bool {
    matches!(serde_json::from_str(text), Ok(Value::Object(_)))
}

fn is_count(text: &str) -> bool {
    text.parse::<u64>().is_ok_and(|n| n > 0) && !text.starts_with(['0', '+'])
}

/// The directory with `profiles/`: the program's or the next above it. In the
/// repository that is not `rust/`, which has the port's own profiles only, but
/// the one above, which has all of them.
pub fn home(program: &Path) -> Option<&Path> {
    let has_profiles = |dir: &&Path| dir.join("profiles").is_dir();
    let home = program.ancestors().skip(1).find(has_profiles)?;
    let repository = home.parent().filter(|_| home.ends_with("rust"));
    Some(repository.filter(has_profiles).unwrap_or(home))
}

/// The directories with the profiles: the reference's and the port's own.
pub fn profile_dirs(options: &Options, home: &Path) -> Vec<PathBuf> {
    let given = options.value("PROFILE_DIR").filter(|dir| !dir.is_empty());
    let own = || vec![home.join("profiles"), home.join("rust/profiles")];
    given.map_or_else(own, |dir| vec![PathBuf::from(dir)])
}

impl Settings {
    /// Derives the settings, or says everything that is wrong with them.
    /// `home` is the directory with `profiles/`, `available_ram` what other
    /// programs leave of the machine's RAM.
    pub fn derive(
        options: &Options,
        home: &Path,
        cards: &Cards,
        available_ram: Option<u64>,
    ) -> Result<Self, Vec<String>> {
        let one = |problem: String| vec![problem];
        let given = |name: &str| options.value(name).filter(|value| !value.is_empty());

        let profile_dirs = profile_dirs(options, home);
        let (name, file) = match (given("PROFILE_FILE"), given("PROFILE")) {
            (Some(file), _) => {
                let path = PathBuf::from(file);
                if !path.is_file() {
                    return Err(one(format!("Profile not found: {file}")));
                }
                (file.to_owned(), Some(path))
            }
            (None, Some(name)) => {
                let file = profile::resolve(&profile_dirs, name).map_err(one)?;
                (name.to_owned(), Some(file))
            }
            (None, None) => (String::new(), None),
        };
        let profile = match file {
            Some(file) => profile::read(&file).map_err(one)?,
            None => BTreeMap::new(),
        };
        let mut values = Values {
            options,
            profile,
            problems: Vec::new(),
        };

        // Another model: nothing else the profile says matters then.
        let named = values.text("MODEL_FAMILY").map(|name| {
            let is_it = |family: &Family| family.name() == name;
            Family::ALL.into_iter().find(is_it)
        });
        if named == Some(None) {
            let why = format!("the port runs {} only", Family::all());
            values.problem("MODEL_FAMILY", &why);
            return Err(values.problems);
        }
        let named = named.flatten();
        let model_dir = values.directory("MODEL_DIR");
        let checkpoint = (model_dir.as_deref()).and_then(|dir| values.checkpoint(dir, named));
        let family = named.or(checkpoint.as_ref().and_then(|c| c.family));
        if model_dir.is_none() {
            let missing = "MODEL_DIR is required: the directory of the checkpoint";
            values.problems.push(missing.into());
        }
        // Nothing chosen yet: that says more than all the values missing.
        let mut of_route = ROUTES[0].values().into_iter();
        if name.is_empty() && of_route.all(|(name, _)| values.text(name).is_none()) {
            let known: String = routes::of(family)
                .map(|route| format!("\n  {}", route.profile))
                .collect();
            values
                .problems
                .push(format!("PROFILE is required, one of{known}"));
            return Err(values.problems);
        }
        let cards = values.cards(cards);
        let route = values.route(checkpoint.as_ref(), family);
        values.rules(family);

        let mode = values.mode(family);
        let draft = values.draft(checkpoint.as_ref());
        values.mode_fits(mode, draft.is_some(), route);
        values.prefix_caching(route);
        let nvfp4_kv = route.is_some_and(Route::has_nvfp4_kv);
        let (media_limits, processor_kwargs, skip_mm_profiling) = values.images(nvfp4_kv);
        let (reasoning_parser, tool_parser, auto_tool_choice) = values.parsers(family);
        let ple_placement = values.checked("PLE_PLACEMENT", "auto, ssd or ram", |value| {
            matches!(value, "auto" | "ssd" | "ram")
        });
        if family == Some(Family::Muse) && matches!(ple_placement.as_str(), "ssd" | "ram") {
            values.problem("PLE_PLACEMENT", "this model has no N-gram table");
        }

        let port = values.number("PORT", 8000, "not a port", |port| port > 0);
        let scope = values.checked("SERVICE_SCOPE", "local or lan", |value| {
            matches!(value, "local" | "lan")
        });
        let mut allowed_origins = values.checked(
            "API_ALLOWED_ORIGINS",
            "not a JSON array of texts",
            |value| serde_json::from_str::<Vec<String>>(value).is_ok(),
        );
        // `effective_api_allowed_origins` of v0.3.8; v0.3.5-post8 leaves it to
        // the server.
        let is_v0_3_8 = route.is_some_and(|route| route.release == Release::V0_3_8);
        if allowed_origins.is_empty() && is_v0_3_8 {
            allowed_origins = if scope == "lan" { r#"["*"]"# } else { "[]" }.into();
        }
        let gpu_util = values.checked("GPU_UTIL", "more than 0 and at most 1", |value| {
            value
                .parse()
                .is_ok_and(|share: f64| share > 0.0 && share <= 1.0)
        });
        let threshold = values.checked("LONG_PREFILL_TOKEN_THRESHOLD", "not a number", |value| {
            value.parse::<u32>().is_ok()
        });
        let interval = values.checked("PREFILL_SCHEDULE_INTERVAL", "not a positive number", |v| {
            v.parse::<u32>().is_ok() && is_count(v)
        });
        let several = route.is_some_and(|route| route.max_num_seqs > 1);
        let by_default = !values.is_given("LONG_PREFILL_TOKEN_THRESHOLD");
        let chat_template_kwargs = values.checked(
            "DEFAULT_CHAT_TEMPLATE_KWARGS",
            "not a JSON object",
            is_json_object,
        );
        let start_timeout =
            values.number("START_TIMEOUT", 900, "not a number of seconds", |s: u64| {
                s > 0
            });
        let prompt_tokens_details = values.on("ENABLE_PROMPT_TOKENS_DETAILS", true);
        let disable_log_stats = values.without_statistics(mode);
        let dashboard = values.on("DASHBOARD", true);
        let new_kernels = values.checked(
            "NEW_KERNELS",
            "none, all or names of rustport-server's --new-kernels",
            |list| {
                matches!(list, "none" | "all") || list.split(',').all(|n| NEW_KERNELS.contains(&n))
            },
        );
        let fp16_sums = values.on("FP16_SUMS", false);
        if fp16_sums && family == Some(Family::Qwen4) {
            values.problem("FP16_SUMS", "only Muse Glimmer has kernels for it");
        } else if fp16_sums && route.is_some_and(Route::has_fractional_int4) {
            values.problem("FP16_SUMS", "INT4 weights are added up in integers");
        }
        let log_dir = values.directory("LOG_DIR");
        // `show_logs`; after a failure the reference always shows 120.
        let log_tail_lines = values.number(
            "LOG_TAIL_LINES",
            120,
            "not a number of lines",
            |_: usize| true,
        );
        let smoke_test = !values.on_exactly("SKIP_STARTUP_SMOKE", false);

        let mut notes = Vec::new();
        if draft.is_none() && values.text("SPECULATIVE_MODEL").is_some() {
            notes.push("SPECULATIVE_MODEL is not used: SPECULATIVE_METHOD is off".into());
        }
        for name in &options.unknown_variables {
            notes.push(format!("{name} has no effect: the port does not read it"));
        }

        let served_name = values.text("SERVED_NAME").map(str::to_owned);
        let served_name = served_name.or_else(|| {
            let name = model_dir.as_deref()?.file_name()?;
            Some(name.to_string_lossy().into_owned())
        });
        if values.is_safe_anyway() {
            let fields = MODE_FIELDS
                .iter()
                .filter(|name| values.text(name).is_some());
            notes.extend(fields.map(|name| format!("{name} is not used in the mode safe")));
        }
        let mut environment = values.environment();
        if mode == "safe" {
            environment.retain(|(name, _)| {
                let keep = !keys::dropped_by_safe(name);
                if !keep {
                    notes.push(format!("{name} is not used in the mode safe"));
                }
                keep
            });
        }
        let kv_scales = match mode {
            // The reference's `safe` has another KV cache, without scales.
            "safe" => None,
            _ => values.kv_scales(&mut environment, home, model_dir.as_deref(), route),
        };
        let or = |text: String, default: &str| match text.as_str() {
            "" => default.to_owned(),
            _ => text,
        };
        let settings = match (route, model_dir) {
            (Some(route), Some(model_dir)) if values.problems.is_empty() => Self {
                route,
                profile: name,
                mode,
                served_name: served_name.unwrap_or_default(),
                lan: scope == "lan",
                port,
                allowed_origins,
                // `default_gpu_util`.
                gpu_util: or(gpu_util, "0.90"),
                // `apply_speculative_runtime_defaults` of v0.3.5-post8, the
                // `DEFAULT_...` of v0.3.8.
                long_prefill_token_threshold: match threshold.as_str() {
                    "" if is_v0_3_8 => "128".into(),
                    "" if draft.is_some() && several && by_default => "2560".into(),
                    _ => threshold,
                },
                prefill_schedule_interval: match interval.as_str() {
                    "" if is_v0_3_8 => "4".into(),
                    _ => interval,
                },
                prompt_tokens_details,
                disable_log_stats,
                dashboard,
                new_kernels,
                fp16_sums,
                reasoning_parser,
                tool_parser,
                auto_tool_choice,
                chat_template_kwargs,
                media_limits,
                processor_kwargs,
                skip_mm_profiling,
                ple_placement: or(ple_placement, "auto"),
                table_bytes: table::bytes(&model_dir),
                table_in_ram: false,
                kv_scales,
                environment,
                start_timeout,
                log_dir: log_dir.unwrap_or_else(|| home.join("run-logs")),
                log_tail_lines,
                smoke_test,
                notes,
                model_dir,
                draft,
                cards,
            },
            _ => return Err(values.problems),
        };
        Ok(settings.place_table(available_ram))
    }

    /// Decides where the N-gram table goes: where `PLE_PLACEMENT` says, with
    /// `auto` into RAM if enough of it is free.
    #[must_use]
    pub fn place_table(mut self, available_ram: Option<u64>) -> Self {
        self.table_in_ram = match self.ple_placement.as_str() {
            "auto" => table::fits_well(self.table_bytes, available_ram),
            placement => placement == "ram",
        };
        self
    }

    /// `PLE_PLACEMENT` with what `auto` means.
    pub fn placement(&self) -> &str {
        match (self.ple_placement.as_str(), self.table_in_ram) {
            ("auto", true) => "auto (ram)",
            ("auto", false) => "auto (ssd)",
            (given, _) => given,
        }
    }

    /// The arguments of `rustport-server` without the directories of the
    /// kernels, which the container knows.
    pub fn server_args(&self) -> Vec<String> {
        let mut args: Vec<String> = Vec::new();
        let mut give = |flag: &str, value: &str| {
            if value.starts_with("--") {
                args.push(format!("{flag}={value}"));
            } else if !value.is_empty() {
                args.extend([flag.to_owned(), value.to_owned()]);
            }
        };
        give("--route", self.route.name);
        give("--mode", self.mode);
        give("--host", if self.lan { "0.0.0.0" } else { "127.0.0.1" });
        give("--port", &self.port.to_string());
        give("--model", &self.model_dir.to_string_lossy());
        give("--served-model-name", &self.served_name);
        give("--gpu-memory-utilization", &self.gpu_util);
        let engram = match (self.route.family, self.table_in_ram) {
            (Family::Qwen4, true) => r#"{"cpu_offload":true,"disk_offload":false}"#,
            (Family::Qwen4, false) => r#"{"disk_offload":true}"#,
            (Family::Muse, _) => "",
        };
        give("--engram-config", engram);
        give("--allowed-origins", &self.allowed_origins);
        give(
            "--long-prefill-token-threshold",
            &self.long_prefill_token_threshold,
        );
        give(
            "--prefill-schedule-interval",
            &self.prefill_schedule_interval,
        );
        let parser = self.route.family.parser();
        if self.reasoning_parser {
            give("--reasoning-parser", parser);
        }
        give("--default-chat-template-kwargs", &self.chat_template_kwargs);
        if self.tool_parser {
            give("--tool-call-parser", parser);
        }
        give("--new-kernels", &self.new_kernels);
        give("--limit-mm-per-prompt", &self.media_limits);
        give("--mm-processor-kwargs", &self.processor_kwargs);
        if let Some(draft) = &self.draft {
            give("--per-request-spec-decode-metrics", &draft.metrics);
            give("--speculative-config", &draft.config());
        }
        let switches = [
            (self.auto_tool_choice, "--enable-auto-tool-choice"),
            (self.prompt_tokens_details, "--enable-prompt-tokens-details"),
            (self.skip_mm_profiling, "--skip-mm-profiling"),
            (self.disable_log_stats, "--disable-log-stats"),
            (!self.dashboard, "--disable-dashboard"),
            (self.fp16_sums, "--fp16-sums"),
        ];
        args.extend(
            switches
                .into_iter()
                .filter(|(on, _)| *on)
                .map(|(_, flag)| flag.to_owned()),
        );
        args
    }
}

impl Draft {
    /// `build_generated_speculative_config`.
    pub fn config(&self) -> String {
        json!({
            "method": "dflash",
            "num_speculative_tokens": 7,
            "model": self.model_dir.to_string_lossy(),
            "attention_backend": "TRITON_ATTN",
            "kv_cache_dtype": "float16",
            "draft_sample_method": "greedy",
        })
        .to_string()
    }
}

impl Values<'_> {
    /// The checkpoint's kind, if it is one of the port's models and the one
    /// that is `named`.
    fn checkpoint(&mut self, dir: &Path, named: Option<Family>) -> Option<Checkpoint> {
        if !dir.is_dir() {
            self.problem("MODEL_DIR", "no such directory");
            return None;
        }
        match Checkpoint::read(dir) {
            Ok(checkpoint) => {
                let model = &checkpoint.model;
                let why = match (checkpoint.family, named) {
                    (None, _) => format!(
                        "a checkpoint of {model}; the port runs {} only",
                        Family::all()
                    ),
                    (Some(own), Some(named)) if own != named => {
                        format!("a checkpoint of {model}, MODEL_FAMILY is {}", named.name())
                    }
                    _ => return Some(checkpoint),
                };
                self.problem("MODEL_DIR", &why);
                None
            }
            Err(why) => {
                self.problem("MODEL_DIR", &why);
                None
            }
        }
    }

    /// `GPU_DEVICES` and `TP_SIZE`.
    fn cards(&mut self, machine: &Cards) -> Vec<Card> {
        // `detect_default_gpu_devices`: the first two 2080 Ti.
        let named = |card: &&Card| {
            let name = card.name.to_lowercase().replace(' ', "");
            name.contains("2080ti")
        };
        let found: Vec<String> = machine
            .cards
            .iter()
            .filter(named)
            .take(2)
            .map(|card| card.index.to_string())
            .collect();
        let devices = match self.text("GPU_DEVICES") {
            Some(devices) => devices.to_owned(),
            None if found.len() == 2 => found.join(","),
            None => self.text("CUDA_VISIBLE_DEVICES").unwrap_or("0,1").into(),
        };
        let parts = devices.split(',').map(str::trim);
        let parts: Vec<&str> = parts.filter(|part| !part.is_empty()).collect();
        let fail = |values: &mut Self, why: String| {
            values
                .problems
                .push(format!("GPU_DEVICES={devices}: {why}"));
            Vec::new()
        };

        let size = self.text("TP_SIZE").map(str::to_owned);
        if size.as_ref().is_some_and(|size| size != "2") {
            self.problem("TP_SIZE", "the port runs on two cards (2)");
            return Vec::new();
        }
        if parts.len() != 2 {
            let count = parts.len();
            return fail(self, format!("the port runs on two cards, not on {count}"));
        }
        let mut cards: Vec<Card> = Vec::new();
        for part in parts {
            let card = part.parse().ok().and_then(|index| machine.get(index));
            let Some(card) = card else {
                return fail(self, format!("nvidia-smi shows no card {part}"));
            };
            if card.compute_capability != COMPUTE_CAPABILITY {
                let has = &card.compute_capability;
                let why = format!(
                    "{} has compute capability {has}; the kernels are built for {COMPUTE_CAPABILITY}",
                    card.name
                );
                return fail(self, why);
            }
            if cards.contains(card) {
                return fail(self, format!("card {part} is there twice"));
            }
            cards.push(card.clone());
        }
        // Without it the reference goes through shared memory.
        if !machine.connected(cards[0].index, cards[1].index) {
            let why = "nvidia-smi topo -p2p shows no direct access between the cards, and the port has not been run without";
            return fail(self, why.into());
        }
        cards
    }

    /// The route with the values in force. The format of the weights is the
    /// checkpoint's, whatever the profile says of it, unless an option or the
    /// environment gives it: `resolve_model_metadata` of v0.3.10, whose
    /// profiles do not name it.
    fn route(
        &mut self,
        checkpoint: Option<&Checkpoint>,
        family: Option<Family>,
    ) -> Option<&'static Route> {
        let of_checkpoint = checkpoint
            .map(|c| c.quantization.clone())
            .unwrap_or_default();
        let weights = |name: &str, own: Option<&str>| {
            let given = self.options.value(name).filter(|value| !value.is_empty());
            let value = given.or(own).or_else(|| self.text(name));
            value.unwrap_or_default().to_owned()
        };
        let quantization = weights("QUANTIZATION", checkpoint.map(|c| c.quantization.as_str()));
        let variant = weights("MODEL_VARIANT", checkpoint.map(Checkpoint::variant));
        let value = |name: &str| match name {
            "QUANTIZATION" => quantization.clone(),
            "MODEL_VARIANT" => variant.clone(),
            "MAX_BATCHED_TOKENS" => self.text(name).unwrap_or("2048").to_owned(),
            "MAX_NUM_SEQS" => self.text(name).unwrap_or("1").to_owned(),
            _ => self.text(name).unwrap_or_default().to_owned(),
        };
        let is_of_weights = |name: &str| matches!(name, "QUANTIZATION" | "MODEL_VARIANT");
        // Nobody says what the weights are if there is no checkpoint, which
        // is a problem of its own.
        let fits = |route: &&Route| {
            let mut values = route.values().into_iter();
            values.all(|(name, wanted)| {
                let value = value(name);
                value == wanted || checkpoint.is_none() && value.is_empty() && is_of_weights(name)
            })
        };
        let Some(route) = routes::of(family).find(fits) else {
            let is_given = ["QUANTIZATION", "MODEL_VARIANT"].map(|name| self.is_given(name));
            let but_for_weights = |route: &&Route| {
                let mut values = route.values().into_iter();
                values.all(|(name, wanted)| is_of_weights(name) || value(name) == wanted)
            };
            let other = routes::of(family).find(but_for_weights);
            if let (Some(other), Some(_), [false, false]) = (other, checkpoint, is_given) {
                self.other_weights(&of_checkpoint, other);
                return None;
            }
            let values = ROUTES[0]
                .values()
                .map(|(name, _)| match value(name).as_str() {
                    "" => format!("{name} is not given"),
                    value => format!("{name}={value}"),
                });
            let known: String = routes::of(family)
                .map(|route| {
                    let values = route.values().map(|(_, value)| value).join(" ");
                    format!("\n  {values}  {}", route.profile)
                })
                .collect();
            self.problems.push(format!(
                "{}: the port has no kernels for this; it has them for (in this order){}",
                values.join(", "),
                known
            ));
            return None;
        };
        if checkpoint.is_some() && of_checkpoint != route.quantization {
            self.other_weights(&of_checkpoint, route);
        }
        Some(route)
    }

    fn other_weights(&mut self, of_checkpoint: &str, route: &Route) {
        let has = match of_checkpoint {
            "" => "another format",
            format => format,
        };
        let why = format!(
            "its weights are {has}, the profile's {}",
            route.quantization
        );
        self.problem("MODEL_DIR", &why);
    }

    /// The file with scales for the FP8 KV cache, and its name for the server:
    /// the one in `environment` or, unless it is switched off, the reference's
    /// for the checkpoint (`docker_runtime_configure_qwen4_kv_calibration`).
    fn kv_scales(
        &mut self,
        environment: &mut Vec<(&'static str, String)>,
        home: &Path,
        model_dir: Option<&Path>,
        route: Option<&Route>,
    ) -> Option<PathBuf> {
        let by_default = self.checked("QWEN4_SM75_DEFAULT_KV_SCALES", "neither 1 nor 0", |on| {
            matches!(on, "0" | "1")
        });
        let route = route?;
        let given = |wanted: &str| {
            let mut all = environment.iter();
            let (_, value) = all.find(|(name, value)| *name == wanted && !value.is_empty())?;
            Some(value.clone())
        };
        if let Some(file) = given(KV_SCALES) {
            let file = PathBuf::from(file);
            let why = if !route.takes_kv_scales() {
                "only Qwen4 with an FP8 KV cache has scales"
            } else if !file.is_absolute() {
                "not a path from the root"
            } else if !file.is_file() {
                "no such file"
            } else {
                return Some(file);
            };
            self.problem(KV_SCALES, why);
            return None;
        }
        if given("VLLM_SM75_KV_SCALE_EXPECT_LAYERS").is_some() {
            let why = format!("there is no {KV_SCALES}");
            self.problem("VLLM_SM75_KV_SCALE_EXPECT_LAYERS", &why);
        }
        let file = (by_default != "0" && route.has_kv_scales())
            .then(|| scales::of_checkpoint(home, model_dir?))??;
        environment.retain(|(name, _)| *name != KV_SCALES);
        environment.push((KV_SCALES, file.to_string_lossy().into_owned()));
        Some(file)
    }

    /// The settings with one value or none.
    fn rules(&mut self, family: Option<Family>) {
        for key in KEYS {
            let Some(value) = self.text(key.name) else {
                continue;
            };
            let layout = family.filter(|_| key.name == "VLLM_KV_CACHE_LAYOUT");
            let rule = match (key.rule, layout) {
                (Rule::Only(_, why), Some(family)) => Rule::Only(family.kv_page_layout(), why),
                (rule, _) => rule,
            };
            match rule {
                Rule::Only(only, why) if value != only => {
                    self.problem(key.name, &format!("{why} ({only})"));
                }
                Rule::Refused(why) => self.problem(key.name, why),
                _ => {}
            }
        }
    }

    /// `MODE`, or what the fields make of it that v0.3.9 has in its place
    /// (`runtime_policy_apply_legacy_mode`): the mode stands for a value of
    /// each, and one that is given wins. The port has the combinations of its
    /// modes only.
    fn mode(&mut self, family: Option<Family>) -> &'static str {
        let mode = self.named_mode();
        if MODE_FIELDS.iter().all(|name| self.text(name).is_none()) || self.is_safe_anyway() {
            return mode;
        }
        let before = self.problems.len();
        let known = "auto, default, eager, piecewise or full_decode_only";
        let graphs = self.checked("GRAPH_POLICY", known, |policy| {
            matches!(
                policy,
                "auto" | "default" | "eager" | "piecewise" | "full_decode_only"
            )
        });
        let kernels = ["QWEN4_SM75_TUNING", "QWEN4_HC_SP"]
            .map(|name| self.checked(name, "auto, 0 or 1", |on| matches!(on, "auto" | "0" | "1")));
        let is_muse = family == Some(Family::Muse);
        for name in ["QWEN4_SM75_TUNING", "QWEN4_HC_SP"] {
            if is_muse && self.text(name) == Some("1") {
                self.problem(name, "only Qwen4 has this");
            }
        }
        if self.problems.len() > before {
            return mode;
        }

        let (its_graphs, its_kernels) = match mode {
            "safe" => ("eager", "0"),
            "normal" => ("default", "0"),
            _ => ("auto", "auto"),
        };
        let or = |text: String, default: &str| match text.as_str() {
            "" => default.to_owned(),
            _ => text,
        };
        let graphs = or(graphs, its_graphs);
        let [tuning, hc_sp] = kernels.map(|on| or(on, its_kernels));
        // The original's command line for Muse is the same for all but two.
        match (graphs.as_str(), is_muse, tuning != "0", hc_sp != "0") {
            ("eager", true, ..) | ("eager", _, false, false) => "safe",
            ("default", true, ..) | ("default" | "piecewise", false, false, false) => "normal",
            ("auto" | "full_decode_only", true, ..)
            | ("auto" | "full_decode_only", false, true, true) => "fast",
            ("piecewise", true, ..) => {
                self.problem("GRAPH_POLICY", "the port has no such graphs for this model");
                mode
            }
            _ => {
                self.problems.push(format!(
                    "GRAPH_POLICY={graphs} QWEN4_SM75_TUNING={tuning} QWEN4_HC_SP={hc_sp}: the \
                     port has auto or full_decode_only with both on (MODE=fast), default or \
                     piecewise with both 0 (MODE=normal) and eager with both 0 (MODE=safe)"
                ));
                mode
            }
        }
    }

    /// The mode `safe` stands for `SAFETY_DIAGNOSTICS=1`, too, and that one
    /// overrides [`MODE_FIELDS`] (`apply_runtime_policy_safe`).
    fn is_safe_anyway(&self) -> bool {
        matches!(self.text("MODE"), Some("safe" | "stable"))
            && self.text("SAFETY_DIAGNOSTICS").is_none()
    }

    /// `DISABLE_LOG_STATS`, or `LIVE_METRICS`, which v0.3.9 has in its place.
    fn without_statistics(&mut self, mode: &str) -> bool {
        let without = self.on_exactly("DISABLE_LOG_STATS", mode != "safe");
        let live = self.on("LIVE_METRICS", !without);
        if live == without && self.text("DISABLE_LOG_STATS").is_some() {
            self.problem("LIVE_METRICS", "DISABLE_LOG_STATS says the opposite");
        }
        !live
    }

    /// `normalize_mode`. The reference says that another value is wrong and
    /// goes on with it.
    fn named_mode(&mut self) -> &'static str {
        let mode = match self.text("MODE") {
            None => "fast",
            Some("stable") => "safe",
            Some("speed") => "normal",
            Some(mode) => mode,
        };
        match MODES.into_iter().find(|known| *known == mode) {
            Some(mode) => mode,
            None => {
                self.problem("MODE", "safe, normal, fast or aggressive");
                "fast"
            }
        }
    }

    /// `SPECULATIVE_...`, without a draft model `None`.
    fn draft(&mut self, target: Option<&Checkpoint>) -> Option<Draft> {
        let method = self.text("SPECULATIVE_METHOD").unwrap_or_default();
        match method.to_lowercase().as_str() {
            "" | "none" | "off" | "disabled" => return None,
            "dflash" | "dflash2" => {}
            _ => {
                self.problem("SPECULATIVE_METHOD", "dflash or none");
                return None;
            }
        }
        self.checked("SPECULATIVE_TOKENS", "the port drafts 7 tokens", |tokens| {
            tokens == DRAFTS
        });
        self.checked(
            "SPECULATIVE_DRAFT_SAMPLE_METHOD",
            "the port drafts greedily (greedy)",
            |method| method.eq_ignore_ascii_case("greedy"),
        );
        let metrics = match self.get("PER_REQUEST_SPEC_DECODE_METRICS") {
            None => "detailed".to_owned(),
            Some(_) => self.checked(
                "PER_REQUEST_SPEC_DECODE_METRICS",
                "none, summary or detailed",
                |level| matches!(level, "none" | "summary" | "detailed"),
            ),
        };
        let Some(dir) = self.draft_directory() else {
            let missing = "SPECULATIVE_MODEL is required: the directory of the DFlash2 draft model";
            self.problems.push(missing.into());
            return None;
        };
        let why = match (dir.is_dir(), checkpoint::against_draft(&dir, target)) {
            (false, _) => Some("no such directory; the port downloads nothing".to_owned()),
            (true, Err(why)) => Some(why),
            (true, Ok(why)) => why,
        };
        if let Some(why) = why {
            self.problem("SPECULATIVE_MODEL", &why);
        }
        Some(Draft {
            model_dir: dir,
            metrics: if metrics == "none" {
                String::new()
            } else {
                metrics
            },
        })
    }

    /// What a mode needs, and `ENFORCE_EAGER`, which follows from it.
    fn mode_fits(&mut self, mode: &str, drafts: bool, route: Option<&Route>) {
        if mode != "safe" && !drafts && self.problems.is_empty() {
            self.problems.push(format!(
                "MODE={mode} needs drafts (SPECULATIVE_METHOD=dflash); without them the port runs in safe"
            ));
        }
        if route.is_some_and(Route::has_nvfp4_kv) && (mode != "fast" || !drafts) {
            self.problems.push(format!(
                "KV_CACHE_DTYPE=nvfp4: the port has it with MODE=fast and drafts only (MODE={mode})"
            ));
        }
        let eager = mode == "safe";
        if self.on_exactly("ENFORCE_EAGER", eager) != eager {
            self.problem("ENFORCE_EAGER", &format!("MODE={mode} decides this"));
        }
    }

    /// `apply_prefix_cache_defaults`: the route has it on or off.
    fn prefix_caching(&mut self, route: Option<&Route>) {
        let Some(route) = route else {
            return;
        };
        let caches = route.prefix_caching;
        if self.on("DISABLE_PREFIX_CACHING", !caches) == caches {
            self.problem("DISABLE_PREFIX_CACHING", "the profile decides this");
        }
        // Given as empty it leaves the choice to vLLM, which is on.
        let left_open = self.get("ENABLE_PREFIX_CACHING") == Some("");
        let on = self.on("ENABLE_PREFIX_CACHING", caches) || left_open;
        if on != caches {
            self.problem("ENABLE_PREFIX_CACHING", "the profile decides this");
        }
        let has_states = route.family == Family::Qwen4 && caches;
        let only = if has_states { "align" } else { "" };
        let mode = self.get("MAMBA_CACHE_MODE");
        if mode.is_some_and(|mode| mode != only) {
            let why = match route.family {
                Family::Qwen4 => "prefix caching decides this",
                Family::Muse => "this model has no Mamba states",
            };
            self.problem("MAMBA_CACHE_MODE", why);
        }
    }

    /// `normalize_message_type_defaults`: the limits per prompt, the scaling
    /// and whether the memory profile leaves the vision tower out.
    fn images(&mut self, nvfp4_kv: bool) -> (String, String, bool) {
        if self.get("MESSAGE_TYPE") != Some("text+image") {
            // Without a value it is text-only.
            self.problem("MESSAGE_TYPE", "the routes take text+image");
        }
        let count = self.checked("MM_IMAGE_LIMIT", "not a positive number", is_count);
        let given = self.is_given("MM_LIMIT_JSON");
        let limits = self.checked("MM_LIMIT_JSON", "not a JSON object", is_json_object);
        if given && !count.is_empty() {
            self.problem("MM_IMAGE_LIMIT", "MM_LIMIT_JSON is given, too");
        }
        let limits = match (given, count.as_str()) {
            (true, _) => limits,
            (false, "") => format!(
                r#"{{"image":{},"video":0,"audio":0}}"#,
                if nvfp4_kv { 4 } else { 64 }
            ),
            (false, count) => format!(r#"{{"image":{count},"video":0,"audio":0}}"#),
        };
        let mut kwargs = self.checked("MM_PROCESSOR_KWARGS", "not a JSON object", is_json_object);
        let skip = self.on_exactly("SKIP_MM_PROFILING", nvfp4_kv);
        if nvfp4_kv {
            // The reference sets both, whatever was given; its profiles for
            // 2 x 22 GB have larger images.
            let given = self.is_given("MM_PROCESSOR_KWARGS");
            if given && !kwargs.is_empty() && kwargs != NVFP4_KV_IMAGES {
                self.problem("MM_PROCESSOR_KWARGS", "fixed with KV_CACHE_DTYPE=nvfp4");
            }
            if !skip {
                self.problem("SKIP_MM_PROFILING", "fixed with KV_CACHE_DTYPE=nvfp4");
            }
            kwargs = NVFP4_KV_IMAGES.into();
        }
        (limits, kwargs, skip)
    }

    /// `REASONING_PARSER`, `TOOL_CALL_PARSER`, `ENABLE_AUTO_TOOL_CHOICE`.
    fn parsers(&mut self, family: Option<Family>) -> (bool, bool, bool) {
        let own = family.unwrap_or(Family::Qwen4).parser();
        let reasoning = match self.get("REASONING_PARSER") {
            None => true,
            Some(parser) if parser == own => true,
            Some("" | "off" | "none" | "disabled" | "disable") => false,
            Some(_) => {
                self.problem("REASONING_PARSER", &format!("{own} or off"));
                false
            }
        };
        let auto = self.on("ENABLE_AUTO_TOOL_CHOICE", false);
        let tools = match self.get("TOOL_CALL_PARSER") {
            None => auto,
            Some(parser) if parser == own => true,
            Some("") if !auto => false,
            Some(_) => {
                self.problem("TOOL_CALL_PARSER", own);
                false
            }
        };
        (reasoning, tools, auto)
    }

    fn environment(&self) -> Vec<(&'static str, String)> {
        let passed = KEYS.iter().filter(|key| key.rule == Rule::Passed);
        let value = |name: &str| match self.options.given.get(name) {
            Some(Given::EmptyVariable) => Some(""),
            _ => self.get(name),
        };
        passed
            .filter_map(|key| Some((key.name, value(key.name)?.to_owned())))
            .collect()
    }
}
