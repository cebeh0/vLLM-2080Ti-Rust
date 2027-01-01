// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! A request's sampling parameters in the two steps of the reference:
//! `to_sampling_params`, whose errors the client gets as the response, and
//! `InputProcessor.process_inputs`, whose errors arrive in the stream when
//! there is one.

use vllm_media::processor::PromptImage;
use vllm_model::sampler::{params::RepetitionDetection, RequestedSampling, SamplingParams};
use vllm_runner::request::RouteSampling;
use vllm_text::pyjson::{Dict, Value};
use vllm_text::{bad_words, ClientError, OutputParams, Tokenizer};

use crate::body::{to_int, ValidRequest};
use crate::error::Failure;
use crate::service::Service;

/// `envs.VLLM_MAX_N_SEQUENCES` (not set on the route).
const MAX_N_SEQUENCES: i64 = 16384;

/// What the two APIs name differently, or treat differently.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Asked {
    /// Tokens to generate, after `get_max_tokens`.
    pub max_tokens: i64,
    pub logprobs: Option<i64>,
    pub prompt_logprobs: Option<i64>,
    pub skip_special_tokens: bool,
    pub spaces_between_special_tokens: bool,
}

/// One prompt's parameters: for the engine and for its output.
#[derive(Debug, Clone)]
pub(crate) struct Sampling {
    pub params: SamplingParams,
    pub output: OutputParams,
}

impl Sampling {
    /// `to_sampling_params`: `SamplingParams.from_optional` and
    /// `__post_init__`, with its checks in the reference's order.
    pub fn new(
        request: &ValidRequest,
        asked: Asked,
        route: &RouteSampling,
    ) -> Result<Self, ClientError> {
        refuse_grammars(request)?;
        let logit_bias = logit_bias(request)?;
        let n = request.int("n").unwrap_or(1);
        verify_num_sequences(n)?;
        verify_extra_args(request)?;
        let requested = RequestedSampling {
            repetition_penalty: request.float("repetition_penalty"),
            presence_penalty: request.float("presence_penalty"),
            frequency_penalty: request.float("frequency_penalty"),
            temperature: request.float("temperature"),
            top_p: request.float("top_p"),
            top_k: request.int("top_k"),
            min_p: request.float("min_p"),
        };
        let logprob_token_ids = request
            .ints("logprob_token_ids")
            .filter(|ids| !ids.is_empty());
        let min_tokens = request.int("min_tokens").unwrap_or(0);
        let mut params = route.defaults().params(&requested);
        params.seed = request.int("seed");
        params.stop_token_ids = request.ints("stop_token_ids").unwrap_or_default();
        params.ignore_eos = request.flag("ignore_eos");
        params.max_tokens = Some(asked.max_tokens);
        params.min_tokens = min_tokens;
        params.logprobs = asked.logprobs;
        params.prompt_logprobs = asked.prompt_logprobs;
        params.logprob_token_ids = logprob_token_ids;
        params.logit_bias = logit_bias;
        params.allowed_token_ids = request.ints("allowed_token_ids");
        params.bad_words = request.texts("bad_words").unwrap_or_default();
        params.thinking_token_budget = request.int("thinking_token_budget");
        params.repetition_detection = repetition_detection(request)?;
        let params = params.finalize()?;

        let stream_interval = request.int("stream_interval").unwrap_or(1);
        let size = |value: i64| usize::try_from(value).unwrap_or(usize::MAX);
        let output = OutputParams {
            n: size(n),
            stream: request.flag("stream"),
            stream_interval: size(stream_interval),
            stop: request.texts("stop").unwrap_or_default(),
            include_stop_str_in_output: request.flag("include_stop_str_in_output"),
            min_tokens: size(min_tokens),
            skip_special_tokens: asked.skip_special_tokens,
            spaces_between_special_tokens: asked.spaces_between_special_tokens,
            logprobs: params.num_logprobs().is_some(),
            prompt_logprobs: params.prompt_logprobs,
        };
        output.verify()?;
        bad_words::verify(&params.bad_words)?;
        if params.is_greedy() && n > 1 {
            return Err(ClientError::new(format!(
                "n must be 1 when using greedy sampling, got {n}."
            )));
        }
        Ok(Self { params, output })
    }
}

fn verify_num_sequences(n: i64) -> Result<(), ClientError> {
    if n < 1 {
        return Err(ClientError::new(format!("n must be at least 1, got {n}.")));
    }
    if n > MAX_N_SEQUENCES {
        return Err(ClientError::new(format!(
            "n must be at most {MAX_N_SEQUENCES}, got {n}. To increase this limit, set the \
             VLLM_MAX_N_SEQUENCES environment variable."
        )));
    }
    Ok(())
}

/// The keys as token ids, the biases clamped to 100 in both directions. An
/// id that comes twice keeps its first place and its last value.
fn logit_bias(request: &ValidRequest) -> Result<Vec<(i64, f64)>, ClientError> {
    let mut biases: Vec<(i64, f64)> = Vec::new();
    let mut invalid = Vec::new();
    for (key, value) in request.dict("logit_bias").into_iter().flat_map(Dict::iter) {
        let Some(token) = python_int(key) else {
            invalid.push(Value::from(key));
            continue;
        };
        let bias = match value {
            Value::Float(bias) => *bias,
            other => to_int(other).unwrap_or(0) as f64,
        };
        // `min(100.0, max(-100.0, bias))`, which takes -100 for NaN.
        #[allow(clippy::manual_clamp)]
        let bias = bias.max(-100.0).min(100.0);
        match biases.iter_mut().find(|(id, _)| *id == token) {
            Some((_, own)) => *own = bias,
            None => biases.push((token, bias)),
        }
    }
    if invalid.is_empty() {
        return Ok(biases);
    }
    let invalid = Value::List(invalid).repr();
    Err(ClientError::of(
        "logit_bias",
        format!(
            "logit_bias contains key(s) that cannot be converted to integer token IDs: {invalid}"
        ),
    )
    .with_value(invalid))
}

/// `int(text)` for decimal digits of ASCII; beyond 64 bits the nearest
/// number.
fn python_int(text: &str) -> Option<i64> {
    let text = crate::error::trim(text);
    let (negative, digits) = match text.strip_prefix(['+', '-']) {
        Some(rest) => (text.starts_with('-'), rest),
        None => (false, text),
    };
    let grouped = digits
        .split('_')
        .all(|group| !group.is_empty() && group.bytes().all(|b| b.is_ascii_digit()));
    if !grouped {
        return None;
    }
    let mut value: i64 = 0;
    for digit in digits.bytes().filter(u8::is_ascii_digit) {
        let digit = i64::from(digit - b'0');
        value = value.saturating_mul(10);
        value = if negative {
            value.saturating_sub(digit)
        } else {
            value.saturating_add(digit)
        };
    }
    Some(value)
}

/// `_verify_extra_args`: the engine's transport knows 64-bit integers only.
fn verify_extra_args(request: &ValidRequest) -> Result<(), ClientError> {
    fn fits(value: &Value) -> bool {
        match value {
            Value::Int(digits) => digits.parse::<i64>().is_ok() || digits.parse::<u64>().is_ok(),
            Value::List(list) => list.iter().all(fits),
            Value::Dict(dict) => dict.iter().all(|(_, value)| fits(value)),
            _ => true,
        }
    }
    let names = ["vllm_xargs", "kv_transfer_params", "ec_transfer_params"];
    if names.iter().filter_map(|name| request.get(name)).all(fits) {
        return Ok(());
    }
    Err(ClientError::of(
        "extra_args",
        "extra_args integers must be between -2**63 and 2**64 - 1.",
    ))
}

fn repetition_detection(
    request: &ValidRequest,
) -> Result<Option<RepetitionDetection>, ClientError> {
    let Some(fields) = request.dict("repetition_detection") else {
        return Ok(None);
    };
    let int = |name: &str| fields.get(name).and_then(to_int).unwrap_or(0);
    // The request's validation has made the same checks before.
    RepetitionDetection::new(
        int("max_pattern_size"),
        int("min_pattern_size"),
        int("min_count"),
    )
    .map(Some)
    .map_err(|e| ClientError::new(e.message()))
}

/// Guided decoding is not part of the port. Rather than answer without the
/// constraint, it refuses the request.
fn refuse_grammars(request: &ValidRequest) -> Result<(), ClientError> {
    let format = request
        .dict("response_format")
        .and_then(|format| format.get_str("type"))
        .filter(|kind| *kind != "text");
    let parameter = match format {
        Some(_) => "response_format",
        None if request.get("structured_outputs").is_some() => "structured_outputs",
        None => return Ok(()),
    };
    Err(ClientError::of(
        parameter,
        format!("{parameter} needs guided decoding, which this server does not support."),
    ))
}

/// `InputProcessor.process_inputs` for one prompt with its images: what the
/// engine gets.
pub(crate) fn process_inputs(
    service: &Service,
    request: &ValidRequest,
    (prompt, images): (&[i64], &[PromptImage]),
    params: SamplingParams,
) -> Result<SamplingParams, Failure> {
    service.frontend.check_alive()?;
    let route = &service.route;
    params.verify(route.vocab_size())?;
    if service.config.speculative_decoding {
        params.verify_spec_decode()?;
    }
    if params.thinking_token_budget.is_some() && !service.config.parsers.limits_reasoning() {
        return Err(ClientError::new(
            "thinking_token_budget is set but reasoning_config is not configured. Please set \
             --reasoning-parser and/or --reasoning-config to use thinking_token_budget.",
        )
        .into());
    }
    verify_prompt_len(prompt.len(), route.max_model_len())?;
    let size = service.config.media.encoder_cache_size;
    if let Some(image) = images.iter().find(|image| image.tokens > size) {
        return Err(ClientError::new(format!(
            "The decoder prompt contains a(n) image item with {} embedding tokens, which exceeds \
             the pre-allocated encoder cache size {size}. Please reduce the input size or \
             increase the encoder cache size by setting --limit-mm-per-prompt at startup.",
            image.tokens
        ))
        .into());
    }
    verify_token_ids(prompt, route.tokenizer(), route.vocab_size(), None)?;
    let start = request.int("routed_experts_prompt_start").unwrap_or(0);
    let len = i64::try_from(prompt.len()).unwrap_or(i64::MAX);
    if !(0..=len).contains(&start) {
        return Err(ClientError::of(
            "routed_experts_prompt_start",
            format!(
                "routed_experts_prompt_start must be between 0 and the prompt length ({len}), \
                 inclusive."
            ),
        )
        .with_value(start)
        .into());
    }
    let params = route.complete(params)?;
    params.verify_sampler_limits()?;
    Ok(params)
}

/// `_validate_prompt_len`, with the advice for a model that takes images.
fn verify_prompt_len(len: usize, max_model_len: i64) -> Result<(), ClientError> {
    let fail = |message: String| Err(ClientError::new(message));
    let len = i64::try_from(len).unwrap_or(i64::MAX);
    if len == 0 {
        return fail("The decoder prompt cannot be empty".into());
    }
    if len > max_model_len {
        return fail(format!(
            "The decoder prompt (length {len}) is longer than the maximum model length of \
             {max_model_len}. Make sure that `max_model_len` is no smaller than the number of \
             text tokens plus multimodal tokens. For image inputs, the number of image tokens \
             depends on the number of images, and possibly their aspect ratios as well."
        ));
    }
    if len == max_model_len {
        return fail(format!(
            "The decoder prompt (length {len}) plus the number of requested output tokens (at \
             least 1) is longer than the maximum model length of {max_model_len}. Make sure that \
             `max_model_len` is no smaller than the number of text tokens (prompt + requested \
             output tokens)."
        ));
    }
    Ok(())
}

/// `validate_token_ids`: every id belongs to the model or the tokenizer.
pub(crate) fn verify_token_ids(
    ids: &[i64],
    tokenizer: &Tokenizer,
    vocab_size: i64,
    parameter: Option<&'static str>,
) -> Result<(), ClientError> {
    let tokens = i64::try_from(tokenizer.vocab_size()).unwrap_or(i64::MAX);
    let (min, max) = (ids.iter().min(), ids.iter().max());
    let outside = min
        .filter(|&&id| id < 0)
        .or_else(|| max.filter(|&&id| id >= tokens.max(vocab_size)));
    match outside {
        None => Ok(()),
        Some(id) => Err(ClientError {
            parameter,
            ..ClientError::new(format!("Token id {id} is out of vocabulary"))
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_request_has_1_to_16384_answers() {
        let allowed = |n| verify_num_sequences(n).is_ok();
        assert_eq!(
            [0, 1, 16384, 16385].map(allowed),
            [false, true, true, false]
        );
    }

    #[test]
    fn keys_of_a_bias_are_read_as_python_does() {
        for (text, want) in [
            ("12", Some(12)),
            (" -7\n", Some(-7)),
            ("+1_000", Some(1000)),
            ("007", Some(7)),
            ("99999999999999999999", Some(i64::MAX)),
            ("-99999999999999999999", Some(i64::MIN)),
            ("", None),
            ("1__0", None),
            ("_1", None),
            ("- 1", None),
            ("1.0", None),
        ] {
            assert_eq!(python_int(text), want, "{text:?}");
        }
    }
}
