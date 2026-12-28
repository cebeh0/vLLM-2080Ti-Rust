// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! What the OpenAI routes share (`entrypoints/serve/engine/serving.py`,
//! `entrypoints/generate/base/serving.py`): the server's settings, the
//! checks every request passes, and how an answer is streamed.

use std::collections::VecDeque;
use std::fmt;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use futures_util::stream::{self, BoxStream, StreamExt};
use vllm_runner::request::RouteSampling;
use vllm_text::params::TruncationSide;
use vllm_text::parser::{random_id, ChatParsers, ParserConfig};
use vllm_text::pyjson::{Dict, Value};
use vllm_text::{ChatFormat, ChatRenderer, ClientError, RequestOutput, Tokenizer};

use crate::body::ValidRequest;
use crate::dashboard::{Dashboard, DashboardConfig};
use crate::error::{ApiError, Failure};
use crate::frontend::{Frontend, Outputs};
use crate::media::{Media, MediaConfig};

/// What the server was started with. The names are those of the reference's
/// `vllm serve`.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// `--served-model-name`: a request may use any of them, the answers
    /// carry the first.
    pub served_model_names: Vec<String>,
    /// `--model`, the `root` of `/v1/models`.
    pub model: String,
    /// How the model's chats are written.
    pub chat_format: ChatFormat,
    /// `system_fingerprint` of the answers.
    pub system_fingerprint: String,
    /// `--reasoning-parser`, `--tool-call-parser` and
    /// `--enable-auto-tool-choice`.
    pub parsers: ParserConfig,
    pub default_chat_template_kwargs: Dict,
    pub enable_prompt_tokens_details: bool,
    /// The engine decodes with drafts, which some sampling parameters do not
    /// go with.
    pub speculative_decoding: bool,
    /// Without `--disable-log-stats`: `/metrics` has the engine's numbers.
    pub log_stats: bool,
    pub allowed_origins: Vec<String>,
    /// `--api-key`; without one everybody may ask.
    pub api_keys: Vec<String>,
    pub media: MediaConfig,
    /// Without `--disable-dashboard`: the status page at `/dashboard`.
    pub dashboard: Option<DashboardConfig>,
}

/// The server behind its routes.
#[derive(Debug)]
pub struct Service {
    pub(crate) config: ServerConfig,
    pub(crate) route: RouteSampling,
    pub(crate) parsers: ChatParsers,
    pub(crate) renderer: ChatRenderer,
    pub(crate) media: Media,
    pub(crate) frontend: Arc<Frontend>,
    pub(crate) dashboard: Option<Dashboard>,
}

impl Service {
    pub fn new(config: ServerConfig, route: RouteSampling, frontend: Arc<Frontend>) -> Arc<Self> {
        let tokenizer = route.tokenizer().clone();
        Arc::new(Self {
            parsers: ChatParsers::new(tokenizer.clone(), config.parsers),
            renderer: ChatRenderer::new(tokenizer, config.media.limits, config.chat_format),
            media: Media::new(&config.media),
            dashboard: config.dashboard.clone().map(Dashboard::new),
            config,
            route,
            frontend,
        })
    }

    pub fn frontend(&self) -> &Arc<Frontend> {
        &self.frontend
    }

    pub(crate) fn tokenizer(&self) -> &Tokenizer {
        self.route.tokenizer()
    }

    /// The name of the model in the answers.
    pub(crate) fn model_name(&self) -> &str {
        self.config.served_model_names.first().map_or("", |s| s)
    }

    /// `_check_model`.
    pub(crate) fn check_model(&self, request: &ValidRequest) -> Result<(), ApiError> {
        let names = &self.config.served_model_names;
        match request.text("model") {
            Some(model) if !model.is_empty() && !names.iter().any(|name| name == model) => {
                Err(ApiError::not_found(
                    &format!(
                        "The model `{model}` does not exist. Valid aliases: {}.",
                        names.join(", ")
                    ),
                    "model",
                ))
            }
            _ => Ok(()),
        }
    }

    /// The context length, for the tokenizer's checks.
    pub(crate) fn max_model_len(&self) -> usize {
        usize::try_from(self.route.max_model_len()).unwrap_or(0)
    }
}

/// `_base_request_id`: from the header, else from the body, else made up.
pub(crate) fn base_request_id(header: Option<&str>, request: &ValidRequest) -> String {
    header
        .or_else(|| request.text("request_id"))
        .map_or_else(random_id, str::to_owned)
}

/// `int(time.time())`.
pub(crate) fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |time| time.as_secs())
}

/// `validate_request_mm_kwargs` of a server that does not trust them.
pub(crate) fn refuse_mm_kwargs(request: &ValidRequest) -> Result<(), ClientError> {
    for (name, use_) in [
        ("mm_processor_kwargs", "preprocessing"),
        ("media_io_kwargs", "media loading"),
    ] {
        if request.attribute(name).is_some_and(Value::truthy) {
            return Err(ClientError::of(
                name,
                format!(
                    "Per-request {name} are disabled by default because they can change \
                     multimodal {use_} resource usage. Start the server with \
                     --trust-request-mm-kwargs only when clients are trusted."
                ),
            ));
        }
    }
    Ok(())
}

pub(crate) fn truncation_side(request: &ValidRequest) -> Option<TruncationSide> {
    match request.text("truncation_side")? {
        "left" => Some(TruncationSide::Left),
        _ => Some(TruncationSide::Right),
    }
}

/// `should_include_usage`: at the end of the stream, and with every chunk.
#[derive(Debug, Clone, Copy)]
pub(crate) struct UsageOptions {
    pub include: bool,
    pub continuous: bool,
}

impl UsageOptions {
    pub fn new(request: &ValidRequest) -> Self {
        let options = request.dict("stream_options");
        let on =
            |name: &str| options.and_then(|options| options.get(name)) == Some(&Value::Bool(true));
        let include = on("include_usage");
        Self {
            include,
            continuous: include && on("continuous_usage_stats"),
        }
    }
}

/// The body of an answer.
pub(crate) enum Reply {
    Json(String),
    /// Server-sent events, each piece a whole one.
    Events(BoxStream<'static, String>),
}

impl fmt::Debug for Reply {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Json(body) => f.debug_tuple("Json").field(body).finish(),
            Self::Events(_) => f.write_str("Events"),
        }
    }
}

pub(crate) fn event(data: &str) -> String {
    format!("data: {data}\n\n")
}

/// Makes the events of a streamed answer.
pub(crate) trait Events: Send + 'static {
    /// The next output of a prompt.
    fn output(
        &mut self,
        prompt: usize,
        output: RequestOutput,
        events: &mut VecDeque<String>,
    ) -> Result<(), Failure>;

    /// Behind the last output.
    fn end(&mut self, events: &mut VecDeque<String>) -> Result<(), Failure>;

    /// An error as the route writes it into a stream.
    fn error(&self, error: &ApiError) -> String;
}

/// Streams an answer. An error, also one from before the first output,
/// becomes an event, and `[DONE]` always comes last.
pub(crate) fn stream(outputs: Result<Outputs, Failure>, events: impl Events) -> Reply {
    struct State<E> {
        /// `None` once `[DONE]` is ready.
        outputs: Option<Outputs>,
        events: E,
        ready: VecDeque<String>,
    }

    impl<E: Events> State<E> {
        fn close(&mut self, failure: Option<Failure>) {
            // Aborts what still runs.
            self.outputs = None;
            if let Some(failure) = failure {
                let error = self.events.error(&failure.into());
                self.ready.push_back(event(&error));
            }
            self.ready.push_back(event("[DONE]"));
        }
    }

    let mut state = State {
        outputs: None,
        events,
        ready: VecDeque::new(),
    };
    match outputs {
        Ok(outputs) => state.outputs = Some(outputs),
        Err(failure) => state.close(Some(failure)),
    }
    let events = stream::unfold(state, |mut state| async move {
        loop {
            if let Some(event) = state.ready.pop_front() {
                return Some((event, state));
            }
            match state.outputs.as_mut()?.next().await {
                Ok(Some((prompt, output))) => {
                    let made = state.events.output(prompt, output, &mut state.ready);
                    if let Err(failure) = made {
                        state.close(Some(failure));
                    }
                }
                Ok(None) => {
                    let made = state.events.end(&mut state.ready);
                    state.close(made.err());
                }
                Err(failure) => state.close(Some(failure)),
            }
        }
    });
    Reply::Events(events.boxed())
}
