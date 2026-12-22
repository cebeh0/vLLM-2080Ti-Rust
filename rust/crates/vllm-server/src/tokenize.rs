// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! `POST /tokenize` and `POST /detokenize`
//! (`entrypoints/serve/tokenize/serving.py`).

use serde::Serialize;

use crate::body::ValidRequest;
use crate::error::ApiError;
use crate::service::Service;
use crate::{chat, completion, json};

/// `TokenizeResponse`.
#[derive(Serialize)]
struct Tokens {
    count: usize,
    max_model_len: i64,
    tokens: Vec<i64>,
    token_strs: Option<Vec<Option<String>>>,
}

#[derive(Serialize)]
struct Text {
    prompt: String,
}

pub(crate) async fn tokenize(
    service: &Service,
    mut request: ValidRequest,
) -> Result<String, ApiError> {
    service.check_model(&request)?;
    let tokens = if request.class == "TokenizeChatRequest" {
        chat::tokenize_ids(service, &mut request).await?
    } else {
        completion::tokenize_ids(service, &request)?
    };
    let token_str = |&id: &i64| {
        let id = u32::try_from(id).ok()?;
        service.tokenizer().token_str(id)
    };
    Ok(json::response(&Tokens {
        count: tokens.len(),
        max_model_len: service.route.max_model_len(),
        token_strs: request
            .flag("return_token_strs")
            .then(|| tokens.iter().map(token_str).collect()),
        tokens,
    }))
}

pub(crate) fn detokenize(service: &Service, request: &ValidRequest) -> Result<String, ApiError> {
    service.check_model(request)?;
    let tokens = request.ints("tokens").unwrap_or_default();
    let prompt = completion::decode(service.tokenizer(), &tokens)?;
    Ok(json::response(&Text { prompt }))
}
