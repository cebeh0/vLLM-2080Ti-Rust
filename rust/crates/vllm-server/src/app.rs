// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The routes and what the reference's app puts around them: API keys
//! (`entrypoints/serve/middleware/authenticate.py`), CORS and the answers
//! of the framework (Starlette's `CORSMiddleware` and `Router`).

use std::convert::Infallible;
use std::future::Future;
use std::io;
use std::sync::Arc;

use axum::body::{to_bytes, Body};
use axum::extract::{Request, State};
use axum::http::header::{
    HeaderMap, HeaderName, HeaderValue, ACCESS_CONTROL_ALLOW_HEADERS, ACCESS_CONTROL_ALLOW_METHODS,
    ACCESS_CONTROL_ALLOW_ORIGIN, ACCESS_CONTROL_MAX_AGE, ACCESS_CONTROL_REQUEST_HEADERS,
    ACCESS_CONTROL_REQUEST_METHOD, ALLOW, AUTHORIZATION, CACHE_CONTROL, CONTENT_LENGTH,
    CONTENT_SECURITY_POLICY, CONTENT_TYPE, HOST, LOCATION, ORIGIN, REFERRER_POLICY, VARY,
};
use axum::http::{Method, StatusCode, Uri};
use axum::response::Response;
use axum::serve::ListenerExt;
use axum::Router;
use futures_util::StreamExt;
use serde::Serialize;
use tokio::net::TcpListener;
use vllm_text::parser::random_id;

use crate::body::{RequestKind, ValidRequest};
use crate::error::ApiError;
use crate::service::{now, Reply, Service};
use crate::{chat, completion, dashboard, json, tokenize};

/// `VLLM_VERSION` of the reference this server stands in for.
pub const VERSION: &str = "0.34.0";

/// Paths that need an API key if there is one.
const GUARDED_PREFIXES: [&str; 4] = ["/v1", "/v2", "/inference", "/cohere"];

const ALL_METHODS: [&str; 8] = [
    "DELETE", "GET", "HEAD", "OPTIONS", "PATCH", "POST", "PUT", "QUERY",
];

const JSON: &str = "application/json";

/// Serves the routes until `shutdown`, then lets running answers finish.
pub async fn serve(
    listener: TcpListener,
    service: Arc<Service>,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> io::Result<()> {
    let app = Router::new()
        .fallback(|State(service), request| handle(service, request))
        .with_state(service);
    let listener = listener.tap_io(|stream| {
        // Each token goes out at once. Without it the answer is as right.
        let _ = stream.set_nodelay(true);
    });
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown)
        .await
}

/// Answers a request.
pub async fn handle(service: Arc<Service>, request: Request) -> Response {
    let config = &service.config;
    let guarded = request.method() != Method::OPTIONS
        && GUARDED_PREFIXES
            .iter()
            .chain(service.dashboard.iter().map(|_| &dashboard::DATA_PATH))
            .any(|prefix| request.uri().path().starts_with(prefix));
    if guarded && !config.api_keys.is_empty() && !has_key(request.headers(), &config.api_keys) {
        return respond(401, JSON, r#"{"error":"Unauthorized"}"#.to_owned());
    }

    let origin = request.headers().get(ORIGIN).cloned();
    let Some(origin) = origin else {
        let mut response = route(&service, request).await;
        vary_by_origin(response.headers_mut());
        return response;
    };
    let any = config.allowed_origins.iter().any(|own| own == "*");
    let allowed = if any {
        Some(HeaderValue::from_static("*"))
    } else {
        let mut own = config.allowed_origins.iter();
        own.any(|own| own.as_bytes() == origin.as_bytes())
            .then_some(origin)
    };
    if request.method() == Method::OPTIONS
        && request
            .headers()
            .contains_key(ACCESS_CONTROL_REQUEST_METHOD)
    {
        return preflight(request.headers(), allowed);
    }
    let mut response = route(&service, request).await;
    let headers = response.headers_mut();
    if let Some(allowed) = allowed {
        headers.insert(ACCESS_CONTROL_ALLOW_ORIGIN, allowed);
    }
    vary_by_origin(headers);
    response
}

fn vary_by_origin(headers: &mut HeaderMap) {
    headers.insert(VARY, HeaderValue::from_static("Origin"));
}

/// `verify_token`: `Bearer` and one of the keys.
fn has_key(headers: &HeaderMap, keys: &[String]) -> bool {
    let Some(value) = headers.get(AUTHORIZATION) else {
        return false;
    };
    let value = value.as_bytes();
    let Some(space) = value.iter().position(|&b| b == b' ') else {
        return false;
    };
    let (scheme, given) = (&value[..space], &value[space + 1..]);
    // Every key is compared to its end, so that the time says nothing about
    // where they differ.
    let same = |key: &String| {
        let key = key.as_bytes();
        let differ = key.iter().zip(given).fold(0, |all, (a, b)| all | (a ^ b));
        key.len() == given.len() && std::hint::black_box(differ) == 0
    };
    let known = keys.iter().fold(false, |known, key| known | same(key));
    scheme.eq_ignore_ascii_case(b"bearer") && known
}

/// The answer to a browser that asks what it may send. `allowed` is the
/// origin to name, none if it is not on the list.
fn preflight(headers: &HeaderMap, allowed: Option<HeaderValue>) -> Response {
    let mut failures = Vec::new();
    if allowed.is_none() {
        failures.push("origin");
    }
    let method = headers.get(ACCESS_CONTROL_REQUEST_METHOD);
    if !ALL_METHODS
        .iter()
        .any(|own| method.is_some_and(|m| m == own))
    {
        failures.push("method");
    }
    let private_network = HeaderName::from_static("access-control-request-private-network");
    if headers.contains_key(&private_network) {
        failures.push("private-network");
    }
    let (status, text) = if failures.is_empty() {
        (200, "OK".to_owned())
    } else {
        (400, format!("Disallowed CORS {}", failures.join(", ")))
    };
    let mut response = respond(status, "text/plain; charset=utf-8", text);
    let own = response.headers_mut();
    own.insert(
        VARY,
        HeaderValue::from_static(
            "Origin, Access-Control-Request-Method, Access-Control-Request-Headers, \
             Access-Control-Request-Private-Network",
        ),
    );
    if let Some(allowed) = allowed {
        own.insert(ACCESS_CONTROL_ALLOW_ORIGIN, allowed);
    }
    let methods = HeaderValue::from_str(&ALL_METHODS.join(", ")).expect("names of methods");
    own.insert(ACCESS_CONTROL_ALLOW_METHODS, methods);
    own.insert(ACCESS_CONTROL_MAX_AGE, HeaderValue::from_static("600"));
    if let Some(requested) = headers.get(ACCESS_CONTROL_REQUEST_HEADERS) {
        own.insert(ACCESS_CONTROL_ALLOW_HEADERS, requested.clone());
    }
    response
}

#[derive(Debug, Clone, Copy)]
enum Route {
    Health,
    Ping,
    Models,
    Version,
    Load,
    Metrics,
    Completions,
    Chat,
    Tokenize,
    Detokenize,
    Dashboard,
    DashboardData,
}

impl Route {
    /// The route of a path with its methods.
    fn at(service: &Service, path: &str) -> Option<(Self, &'static [Method])> {
        const GET: &[Method] = &[Method::GET];
        const POST: &[Method] = &[Method::POST];
        Some(match path {
            "/health" => (Self::Health, GET),
            "/ping" => (Self::Ping, &[Method::GET, Method::POST]),
            "/v1/models" => (Self::Models, GET),
            "/version" => (Self::Version, GET),
            "/load" => (Self::Load, GET),
            "/v1/completions" => (Self::Completions, POST),
            "/v1/chat/completions" => (Self::Chat, POST),
            "/tokenize" => (Self::Tokenize, POST),
            "/detokenize" => (Self::Detokenize, POST),
            // Not in the reference.
            dashboard::PAGE_PATH if service.dashboard.is_some() => (Self::Dashboard, GET),
            dashboard::DATA_PATH if service.dashboard.is_some() => (Self::DashboardData, GET),
            // An app of its own, which takes every method and path below.
            _ if path == "/metrics" || path.starts_with("/metrics/") => (Self::Metrics, &[]),
            _ => return None,
        })
    }
}

async fn route(service: &Arc<Service>, request: Request) -> Response {
    let path = request.uri().path();
    let Some((route, methods)) = Route::at(service, path) else {
        let trimmed = path.trim_end_matches('/');
        return match Route::at(service, trimmed).filter(|_| trimmed != path) {
            Some(_) => redirect(request.headers(), request.uri(), trimmed),
            None => error(&ApiError::detail(404, "Not Found")),
        };
    };
    if let Some(first) = methods
        .first()
        .filter(|_| !methods.contains(request.method()))
    {
        let mut response = error(&ApiError::detail(405, "Method Not Allowed"));
        let allowed = HeaderValue::from_str(first.as_str()).expect("a method is a token");
        response.headers_mut().insert(ALLOW, allowed);
        return response;
    }
    match route {
        Route::Health if !service.frontend.is_alive() => respond(503, "", String::new()),
        Route::Health | Route::Ping => respond(200, "", String::new()),
        Route::Models => respond(200, JSON, models(service)),
        Route::Version => respond(200, JSON, format!(r#"{{"version":"{VERSION}"}}"#)),
        // The reference counts only with `--enable-server-load-tracking`.
        Route::Load => respond(200, JSON, r#"{"server_load":0}"#.to_owned()),
        Route::Metrics => {
            // Without statistics the reference's page has none of these either.
            let page = if service.config.log_stats {
                service.frontend.metrics.render()
            } else {
                String::new()
            };
            respond(200, "text/plain; version=0.0.4; charset=utf-8", page)
        }
        Route::Dashboard => dashboard_page(),
        Route::DashboardData => match dashboard::data(service).await {
            Ok(data) => {
                let mut response = respond(200, JSON, data);
                let now = HeaderValue::from_static("no-store");
                response.headers_mut().insert(CACHE_CONTROL, now);
                response
            }
            Err(failure) => error(&failure.into()),
        },
        Route::Completions | Route::Chat | Route::Tokenize | Route::Detokenize => {
            match answer(service, route, request).await {
                Ok(Reply::Json(body)) => respond(200, JSON, body),
                Ok(Reply::Events(events)) => {
                    let mut response =
                        Response::new(Body::from_stream(events.map(Ok::<_, Infallible>)));
                    let kind = HeaderValue::from_static("text/event-stream; charset=utf-8");
                    response.headers_mut().insert(CONTENT_TYPE, kind);
                    response
                }
                Err(failure) => error(&failure),
            }
        }
    }
}

/// The page of [`dashboard`]. It has everything in itself, and the browser may
/// not load anything else for it nor show it within another site.
fn dashboard_page() -> Response {
    let mut response = respond(200, "text/html; charset=utf-8", dashboard::PAGE.to_owned());
    let headers = response.headers_mut();
    let policy = "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; \
                  connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'";
    headers.insert(CONTENT_SECURITY_POLICY, HeaderValue::from_static(policy));
    headers.insert(CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    headers.insert(REFERRER_POLICY, HeaderValue::from_static("no-referrer"));
    response
}

/// The routes with a body.
async fn answer(service: &Arc<Service>, route: Route, request: Request) -> Result<Reply, ApiError> {
    let (parts, body) = request.into_parts();
    let header = |name: &str| -> Option<String> {
        // Latin-1, as HTTP has it.
        let value = parts.headers.get(name)?;
        Some(value.as_bytes().iter().map(|&b| char::from(b)).collect())
    };
    // Like the reference, without a limit for its size.
    let body = to_bytes(body, usize::MAX)
        .await
        .map_err(|_| ApiError::detail(400, "There was an error parsing the body"))?;
    let kind = match route {
        Route::Chat => RequestKind::Chat,
        Route::Completions => RequestKind::Completion,
        Route::Tokenize => RequestKind::Tokenize,
        _ => RequestKind::Detokenize,
    };
    let valid = ValidRequest::read(kind, header("content-type").as_deref(), &body)?;
    drop(body);
    let request_id = header("x-request-id");
    match kind {
        RequestKind::Chat => chat::create(service, valid, request_id.as_deref()).await,
        RequestKind::Completion => completion::create(service, &valid, request_id.as_deref()).await,
        RequestKind::Tokenize => tokenize::tokenize(service, valid).await.map(Reply::Json),
        RequestKind::Detokenize => tokenize::detokenize(service, &valid).map(Reply::Json),
    }
}

/// `text` with its length; without a type if it is empty.
fn respond(status: u16, kind: &'static str, text: String) -> Response {
    let length = HeaderValue::from(text.len());
    let mut response = Response::new(Body::from(text));
    *response.status_mut() = StatusCode::from_u16(status).expect("a status of HTTP");
    let headers = response.headers_mut();
    headers.insert(CONTENT_LENGTH, length);
    if !kind.is_empty() {
        headers.insert(CONTENT_TYPE, HeaderValue::from_static(kind));
    }
    response
}

fn error(error: &ApiError) -> Response {
    respond(error.status, JSON, error.to_json())
}

/// To the same path without slashes at its end.
fn redirect(headers: &HeaderMap, uri: &Uri, path: &str) -> Response {
    let mut response = respond(307, "", String::new());
    let host = headers.get(HOST).and_then(|host| host.to_str().ok());
    let query = uri.query().map_or_else(String::new, |q| format!("?{q}"));
    let target = match host {
        Some(host) => format!("http://{host}{path}{query}"),
        None => format!("{path}{query}"),
    };
    if let Ok(target) = HeaderValue::from_str(&target) {
        response.headers_mut().insert(LOCATION, target);
    }
    response
}

/// `show_available_models`.
fn models(service: &Service) -> String {
    #[derive(Serialize)]
    struct List<'a> {
        object: &'static str,
        data: Vec<Card<'a>>,
    }
    #[derive(Serialize)]
    struct Card<'a> {
        id: &'a str,
        object: &'static str,
        created: u64,
        owned_by: &'static str,
        root: &'a str,
        parent: (),
        max_model_len: i64,
        permission: [Permission; 1],
    }
    /// The defaults of `ModelPermission`: nobody reads them.
    #[derive(Serialize)]
    struct Permission {
        id: String,
        object: &'static str,
        created: u64,
        allow_create_engine: bool,
        allow_sampling: bool,
        allow_logprobs: bool,
        allow_search_indices: bool,
        allow_view: bool,
        allow_fine_tuning: bool,
        organization: &'static str,
        group: (),
        is_blocking: bool,
    }
    let created = now();
    let config = &service.config;
    let cards = config.served_model_names.iter().map(|name| Card {
        id: name,
        object: "model",
        created,
        owned_by: "vllm",
        root: &config.model,
        parent: (),
        max_model_len: service.route.max_model_len(),
        permission: [Permission {
            id: format!("modelperm-{}", random_id()),
            object: "model_permission",
            created,
            allow_create_engine: false,
            allow_sampling: true,
            allow_logprobs: true,
            allow_search_indices: false,
            allow_view: true,
            allow_fine_tuning: false,
            organization: "*",
            group: (),
            is_blocking: false,
        }],
    });
    json::response(&List {
        object: "list",
        data: cards.collect(),
    })
}
