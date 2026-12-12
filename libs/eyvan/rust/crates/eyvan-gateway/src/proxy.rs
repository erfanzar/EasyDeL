// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Axum HTTP/SSE reverse proxy implementing all 12 `/inference/*` routes,
//! `/healthz`, `/metrics`, pre-first-token failover, anti-SSRF pinned-IP dialing,
//! and scale-from-zero hold + wake.

use std::collections::HashSet;
use std::io;
use std::net::IpAddr;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Path, State};
use axum::http::header::{HeaderName, HeaderValue, CACHE_CONTROL, CONTENT_TYPE, HOST, RETRY_AFTER};
use axum::http::{HeaderMap, Method, Request, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use bytes::Bytes;
use futures_util::Stream;
use http_body::Body as HttpBody;
use http_body_util::{BodyExt, Full, LengthLimitError, Limited};
use hyper::body::Incoming;
use serde_json::{json, Value};
use tracing::warn;

use crate::router::{
    compute_prefix_chunk_hashes, extract_canonical_prefix, rank_replicas, RankedReplica,
    ReplicaRoutingCandidate, MAX_PREFIX_CHUNKS,
};
use crate::ssrf::{validate_and_pin_endpoint, PinnedEndpoint};
use crate::state::{GatewayState, InflightGuard, SnapshotDeployment};
use crate::sync::sync_snapshot_once;

const HOP_BY_HOP_HEADERS: &[&str] = &[
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "content-length",
    "content-encoding",
];

fn is_hop_by_hop(name: &str) -> bool {
    HOP_BY_HOP_HEADERS
        .iter()
        .any(|h| h.eq_ignore_ascii_case(name))
}

fn is_retryable_status(status: StatusCode) -> bool {
    matches!(
        status,
        StatusCode::BAD_GATEWAY | StatusCode::SERVICE_UNAVAILABLE | StatusCode::GATEWAY_TIMEOUT
    )
}

/// Build the complete Axum router for `eyvan-gateway`.
pub fn build_router(state: Arc<GatewayState>) -> Router {
    let max_body = state.config.max_body_bytes;
    Router::new()
        .route("/healthz", get(handle_healthz))
        .route("/metrics", get(handle_metrics))
        // 12 exact `/inference/*` routes from `eyvan/server/api/inference_routes.py`
        .route("/inference/v1/models", get(handle_models_unified))
        .route(
            "/inference/{deployment_ref}/v1/models",
            get(handle_models_scoped),
        )
        .route(
            "/inference/v1/chat/completions",
            post(handle_chat_completions_unified),
        )
        .route(
            "/inference/{deployment_ref}/v1/chat/completions",
            post(handle_chat_completions_scoped),
        )
        .route(
            "/inference/v1/completions",
            post(handle_completions_unified),
        )
        .route(
            "/inference/{deployment_ref}/v1/completions",
            post(handle_completions_scoped),
        )
        .route("/inference/v1/responses", post(handle_responses_unified))
        .route(
            "/inference/{deployment_ref}/v1/responses",
            post(handle_responses_scoped),
        )
        .route("/inference/v1/messages", post(handle_messages_unified))
        .route(
            "/inference/{deployment_ref}/v1/messages",
            post(handle_messages_scoped),
        )
        .route(
            "/inference/v1/messages/count_tokens",
            post(handle_count_tokens_unified),
        )
        .route(
            "/inference/{deployment_ref}/v1/messages/count_tokens",
            post(handle_count_tokens_scoped),
        )
        .layer(DefaultBodyLimit::max(max_body))
        .with_state(state)
}

async fn handle_healthz(State(state): State<Arc<GatewayState>>) -> Response {
    let body = json!({
        "status": "ok",
        "service": "eyvan-gateway",
        "version": env!("CARGO_PKG_VERSION"),
        "revision": state.current_revision(),
        "active_streams": state.metrics.active_streams(),
    });
    (StatusCode::OK, axum::Json(body)).into_response()
}

async fn handle_metrics(State(state): State<Arc<GatewayState>>) -> Response {
    let text = state.metrics.render_prometheus();
    (
        StatusCode::OK,
        [(
            CONTENT_TYPE,
            HeaderValue::from_static("text/plain; version=0.0.4; charset=utf-8"),
        )],
        text,
    )
        .into_response()
}

/// Format an OpenAI or Anthropic error JSON envelope matching `_format_error_response`.
pub fn format_error_response(
    status: StatusCode,
    message: &str,
    api_format: &str,
    error_type: &str,
    retry_after: Option<&str>,
) -> Response {
    let body = if api_format == "anthropic" {
        json!({
            "type": "error",
            "error": {
                "type": error_type,
                "message": message,
            }
        })
    } else {
        json!({
            "error": {
                "message": message,
                "type": error_type,
                "code": error_type,
            }
        })
    };
    let mut resp = (status, axum::Json(body)).into_response();
    if let Some(ra) = retry_after {
        if let Ok(hv) = HeaderValue::from_str(ra) {
            resp.headers_mut().insert(RETRY_AFTER, hv);
        }
    }
    resp
}

/// Extract presented API key from `Authorization: Bearer ...` or `x-api-key`.
fn extract_presented_api_key(headers: &HeaderMap) -> Option<String> {
    if let Some(auth_val) = headers.get(axum::http::header::AUTHORIZATION) {
        if let Ok(auth_str) = auth_val.to_str() {
            let trimmed = auth_str.trim();
            if trimmed.len() >= 7 && trimmed[..7].eq_ignore_ascii_case("bearer ") {
                let token = trimmed[7..].trim();
                if !token.is_empty() {
                    return Some(token.to_string());
                }
            }
        }
    }
    if let Some(x_key) = headers.get("x-api-key") {
        if let Ok(key_str) = x_key.to_str() {
            let trimmed = key_str.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

fn authenticate_request(
    state: &GatewayState,
    headers: &HeaderMap,
    deployment_ref: Option<&str>,
    requested_model: Option<&str>,
    api_format: &str,
) -> Result<Arc<SnapshotDeployment>, Response> {
    let Some(presented_key) = extract_presented_api_key(headers) else {
        return Err(format_error_response(
            StatusCode::UNAUTHORIZED,
            "invalid or missing API key",
            api_format,
            "authentication_error",
            None,
        ));
    };

    let Some(dep) = state.authenticate_api_key(&presented_key) else {
        return Err(format_error_response(
            StatusCode::UNAUTHORIZED,
            "invalid or missing API key",
            api_format,
            "authentication_error",
            None,
        ));
    };

    if let Some(dref) = deployment_ref {
        if dref != dep.id && dref != dep.slug {
            return Err(format_error_response(
                StatusCode::FORBIDDEN,
                "this API key is scoped to a different inference deployment",
                api_format,
                "authentication_error",
                None,
            ));
        }
    }

    if let Some(req_model) = requested_model {
        if !dep.matches_model(req_model) && req_model != dep.slug {
            let msg = format!(
                "model '{}' is not served by deployment '{}' (serves '{}')",
                req_model,
                dep.slug,
                dep.effective_model_name()
            );
            return Err(format_error_response(
                StatusCode::NOT_FOUND,
                &msg,
                api_format,
                "invalid_request_error",
                None,
            ));
        }
    }

    Ok(dep)
}

async fn handle_models_unified(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
) -> Response {
    handle_models(state, headers, None).await
}

async fn handle_models_scoped(
    State(state): State<Arc<GatewayState>>,
    Path(deployment_ref): Path<String>,
    headers: HeaderMap,
) -> Response {
    handle_models(state, headers, Some(deployment_ref.as_str())).await
}

async fn handle_models(
    state: Arc<GatewayState>,
    headers: HeaderMap,
    deployment_ref: Option<&str>,
) -> Response {
    let dep = match authenticate_request(&state, &headers, deployment_ref, None, "openai") {
        Ok(dep) => dep,
        Err(resp) => return resp,
    };

    let created_fallback = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64);
    let created = dep.created_at_epoch.unwrap_or(created_fallback);
    let owned_by = format!("eyvan:{}/{}", dep.org_id, dep.project_id);

    let mut seen: HashSet<String> = HashSet::new();
    let mut models_out: Vec<Value> = Vec::new();
    let names = std::iter::once(dep.effective_model_name().to_string())
        .chain(dep.model_aliases.iter().cloned());

    for model_id in names {
        if model_id.is_empty() || !seen.insert(model_id.clone()) {
            continue;
        }
        models_out.push(json!({
            "id": model_id,
            "object": "model",
            "created": created,
            "owned_by": owned_by,
            "eyvan_deployment_id": dep.id,
            "eyvan_deployment_slug": dep.slug,
            "eyvan_engine": dep.engine,
        }));
    }

    (
        StatusCode::OK,
        axum::Json(json!({
            "object": "list",
            "data": models_out,
        })),
    )
        .into_response()
}

// ------------------------------------------------------------------ 10 POST Proxy Endpoints

async fn handle_chat_completions_unified(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    handle_proxy(state, headers, body, None, "/v1/chat/completions", "openai").await
}

async fn handle_chat_completions_scoped(
    State(state): State<Arc<GatewayState>>,
    Path(deployment_ref): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    handle_proxy(
        state,
        headers,
        body,
        Some(deployment_ref.as_str()),
        "/v1/chat/completions",
        "openai",
    )
    .await
}

async fn handle_completions_unified(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    handle_proxy(state, headers, body, None, "/v1/completions", "openai").await
}

async fn handle_completions_scoped(
    State(state): State<Arc<GatewayState>>,
    Path(deployment_ref): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    handle_proxy(
        state,
        headers,
        body,
        Some(deployment_ref.as_str()),
        "/v1/completions",
        "openai",
    )
    .await
}

async fn handle_responses_unified(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    handle_proxy(state, headers, body, None, "/v1/responses", "openai").await
}

async fn handle_responses_scoped(
    State(state): State<Arc<GatewayState>>,
    Path(deployment_ref): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    handle_proxy(
        state,
        headers,
        body,
        Some(deployment_ref.as_str()),
        "/v1/responses",
        "openai",
    )
    .await
}

async fn handle_messages_unified(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    handle_proxy(state, headers, body, None, "/v1/messages", "anthropic").await
}

async fn handle_messages_scoped(
    State(state): State<Arc<GatewayState>>,
    Path(deployment_ref): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    handle_proxy(
        state,
        headers,
        body,
        Some(deployment_ref.as_str()),
        "/v1/messages",
        "anthropic",
    )
    .await
}

async fn handle_count_tokens_unified(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    handle_proxy(
        state,
        headers,
        body,
        None,
        "/v1/messages/count_tokens",
        "anthropic",
    )
    .await
}

async fn handle_count_tokens_scoped(
    State(state): State<Arc<GatewayState>>,
    Path(deployment_ref): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    handle_proxy(
        state,
        headers,
        body,
        Some(deployment_ref.as_str()),
        "/v1/messages/count_tokens",
        "anthropic",
    )
    .await
}

// ------------------------------------------------------------------ Scale-from-zero Hold & Routing

async fn ensure_awake_deployment(
    state: &GatewayState,
    initial: Arc<SnapshotDeployment>,
) -> Option<Arc<SnapshotDeployment>> {
    if initial.has_routable_replica() {
        return Some(initial);
    }

    if !initial.is_scaled_to_zero() {
        return Some(initial);
    }

    if let Some(ref cp) = state.control_plane {
        state.metrics.inc_scale_from_zero_wake();
        if let Err(err) = cp.wake_deployment(&initial.id).await {
            warn!(deployment_id = %initial.id, error = %err, "control-plane wake RPC failed");
        }
        let _ = sync_snapshot_once(state).await;
    }

    let deadline = Instant::now() + Duration::from_secs(initial.cold_start_hold_timeout_s.max(1));
    loop {
        let latest = state.get_deployment(&initial.id)?;
        if latest.has_routable_replica() {
            return Some(latest);
        }
        let now = Instant::now();
        if now >= deadline {
            return Some(latest);
        }
        let step = state
            .config
            .wake_poll_interval
            .min(deadline.saturating_duration_since(now));
        state.wait_for_snapshot_change(step).await;
        if let Some(cur) = state.get_deployment(&initial.id) {
            if cur.has_routable_replica() {
                return Some(cur);
            }
        } else {
            return None;
        }
        if state.control_plane.is_some() {
            let _ = sync_snapshot_once(state).await;
        }
    }
}

struct RankedPinnedCandidate {
    ranked: RankedReplica,
    pinned: PinnedEndpoint,
}

fn rank_pinned_candidates(
    state: &GatewayState,
    deployment: &SnapshotDeployment,
    chunk_hashes: &[[u8; 8]],
    now_mono: f64,
) -> Vec<RankedPinnedCandidate> {
    let default_cap = deployment.max_num_seqs.unwrap_or(32).max(1);
    let mut candidates: Vec<ReplicaRoutingCandidate> = Vec::new();
    let mut pinned_map: std::collections::HashMap<String, PinnedEndpoint> =
        std::collections::HashMap::new();

    for replica in &deployment.replicas {
        if !matches!(replica.state.as_str(), "ready" | "preemption_warn") {
            continue;
        }
        let Some(ref endpoint_url) = replica.endpoint_url else {
            continue;
        };
        if endpoint_url.trim().is_empty() {
            continue;
        }
        let pinned = match validate_and_pin_endpoint(
            endpoint_url,
            replica.pinned_cell_ip.as_deref(),
            state.config.allow_loopback_upstreams,
        ) {
            Ok(p) => p,
            Err(err) => {
                state.metrics.record_upstream_error("ssrf_blocked");
                warn!(
                    replica_id = %replica.replica_id,
                    endpoint_url = %endpoint_url,
                    pinned_cell_ip = ?replica.pinned_cell_ip,
                    reason = %err,
                    "skipping replica blocked by anti-SSRF pinned-IP validation"
                );
                continue;
            }
        };

        let ttft = state
            .replica_ttft_ms(&replica.replica_id)
            .or(replica.telemetry.ttft_ms_ewma);
        let capacity = replica
            .telemetry
            .max_generation_slots
            .unwrap_or(default_cap)
            .max(1);

        candidates.push(ReplicaRoutingCandidate {
            replica_id: replica.replica_id.clone(),
            endpoint_url: endpoint_url.clone(),
            is_preemption_warn: replica.state == "preemption_warn",
            running_requests: replica.telemetry.running_requests,
            waiting_requests: replica.telemetry.waiting_requests,
            router_inflight: state.replica_inflight(&replica.replica_id),
            capacity_seqs: capacity,
            kv_cache_utilization: replica.telemetry.kv_cache_utilization,
            ttft_ms_ewma: ttft,
        });
        pinned_map.insert(replica.replica_id.clone(), pinned);
    }

    if candidates.is_empty() {
        return Vec::new();
    }

    let eligible_ids: Vec<String> = candidates.iter().map(|c| c.replica_id.clone()).collect();
    let prefix_hits = {
        let idx_lock = state.prefix_index_for(deployment);
        let mut idx = idx_lock.lock().expect("per-deployment index lock poisoned");
        idx.match_fractions(chunk_hashes, &eligible_ids, now_mono)
    };
    let weights = deployment.router_policy.scoring_weights();
    let seed = state.next_tie_break_seed();
    let ranked = rank_replicas(&candidates, Some(&prefix_hits), Some(weights), seed);

    ranked
        .into_iter()
        .filter_map(|r| {
            pinned_map
                .remove(&r.replica_id)
                .map(|pinned| RankedPinnedCandidate { ranked: r, pinned })
        })
        .collect()
}

fn build_pinned_uri(pinned: &PinnedEndpoint, upstream_path: &str) -> Result<Uri, String> {
    let authority = match pinned.pinned_ip {
        IpAddr::V4(v4) => format!("{v4}:{}", pinned.port),
        IpAddr::V6(v6) => format!("[{v6}]:{}", pinned.port),
    };
    let clean_base = pinned.base_path.trim_end_matches('/');
    let clean_path = upstream_path.trim_start_matches('/');
    let full_path = if clean_base.is_empty() {
        format!("/{clean_path}")
    } else {
        format!("{clean_base}/{clean_path}")
    };
    let uri_str = format!("{}://{}{}", pinned.scheme, authority, full_path);
    uri_str
        .parse::<Uri>()
        .map_err(|e| format!("failed to build upstream URI: {e}"))
}

fn build_upstream_request(
    pinned: &PinnedEndpoint,
    upstream_path: &str,
    client_headers: &HeaderMap,
    upstream_api_key: &str,
    api_format: &str,
    body: Bytes,
) -> Result<Request<Full<Bytes>>, String> {
    let uri = build_pinned_uri(pinned, upstream_path)?;
    let mut builder = Request::builder().method(Method::POST).uri(uri);

    builder = builder.header(HOST, &pinned.host_header);

    let content_type = client_headers
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/json");
    builder = builder.header(CONTENT_TYPE, content_type);
    builder = builder.header("Authorization", format!("Bearer {upstream_api_key}"));

    if api_format == "anthropic" {
        builder = builder.header("x-api-key", upstream_api_key);
        if let Some(ver) = client_headers.get("anthropic-version") {
            builder = builder.header("anthropic-version", ver);
        }
        if let Some(beta) = client_headers.get("anthropic-beta") {
            builder = builder.header("anthropic-beta", beta);
        }
    }

    if let Some(accept) = client_headers.get("accept") {
        builder = builder.header("Accept", accept);
    }

    builder
        .body(Full::new(body))
        .map_err(|e| format!("failed constructing upstream HTTP request: {e}"))
}

fn build_client_response_headers(
    upstream_headers: &HeaderMap,
    deployment: &SnapshotDeployment,
    chosen: &RankedReplica,
    streaming: bool,
    default_media_type: &str,
) -> HeaderMap {
    let mut out = HeaderMap::new();
    for (k, v) in upstream_headers {
        let name = k.as_str();
        if !is_hop_by_hop(name) && !name.eq_ignore_ascii_case("content-type") {
            out.append(k.clone(), v.clone());
        }
    }
    let media_type = upstream_headers
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or(default_media_type);
    if let Ok(hv) = HeaderValue::from_str(media_type) {
        out.insert(CONTENT_TYPE, hv);
    }
    if let Ok(hv) = HeaderValue::from_str(&deployment.id) {
        out.insert(HeaderName::from_static("x-eyvan-deployment-id"), hv);
    }
    if let Ok(hv) = HeaderValue::from_str(&deployment.slug) {
        out.insert(HeaderName::from_static("x-eyvan-deployment-slug"), hv);
    }
    if let Ok(hv) = HeaderValue::from_str(&chosen.replica_id) {
        out.insert(HeaderName::from_static("x-eyvan-replica-id"), hv);
    }
    if let Ok(hv) = HeaderValue::from_str(&format!("{:.2}", chosen.prefix_hit_fraction)) {
        out.insert(HeaderName::from_static("x-eyvan-prefix-hit"), hv);
    }
    if streaming {
        out.insert(
            CACHE_CONTROL,
            HeaderValue::from_static("no-cache, no-transform"),
        );
        out.insert(
            HeaderName::from_static("x-accel-buffering"),
            HeaderValue::from_static("no"),
        );
    }
    out
}

/// Pull the first non-empty data chunk from an upstream SSE response BEFORE committing
/// response headers to the client so pre-first-token failures can fail over transparently.
async fn pull_first_chunk(
    incoming: &mut Incoming,
    read_timeout: Duration,
) -> Result<Bytes, String> {
    let fut = async {
        while let Some(frame_res) = incoming.frame().await {
            let frame =
                frame_res.map_err(|e| format!("upstream stream error before first token: {e}"))?;
            if let Ok(data) = frame.into_data() {
                if !data.is_empty() {
                    return Ok(data);
                }
            }
        }
        Ok(Bytes::new())
    };
    tokio::time::timeout(read_timeout, fut)
        .await
        .map_err(|_| "upstream timed out before first token".to_string())?
}

/// Zero-copy SSE byte stream yielding the pre-fetched first chunk followed by all
/// subsequent Hyper `Incoming` chunks, holding an RAII [`InflightGuard`] until end/drop.
struct SseProxyStream {
    first_chunk: Option<Bytes>,
    incoming: Incoming,
    _guard: InflightGuard,
}

impl Stream for SseProxyStream {
    type Item = Result<Bytes, io::Error>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        if let Some(first) = this.first_chunk.take() {
            if !first.is_empty() {
                return Poll::Ready(Some(Ok(first)));
            }
        }
        loop {
            match Pin::new(&mut this.incoming).poll_frame(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(None) => return Poll::Ready(None),
                Poll::Ready(Some(Err(err))) => {
                    return Poll::Ready(Some(Err(io::Error::other(err.to_string()))));
                }
                Poll::Ready(Some(Ok(frame))) => {
                    if let Ok(data) = frame.into_data() {
                        if !data.is_empty() {
                            return Poll::Ready(Some(Ok(data)));
                        }
                    }
                }
            }
        }
    }
}

struct ParsedRequestMeta {
    requested_model: Option<String>,
    wants_stream: bool,
    canonical_prefix: String,
}

fn parse_request_meta(body_bytes: &[u8]) -> Result<ParsedRequestMeta, ()> {
    if body_bytes.is_empty() {
        return Ok(ParsedRequestMeta {
            requested_model: None,
            wants_stream: false,
            canonical_prefix: String::new(),
        });
    }
    let val = serde_json::from_slice::<Value>(body_bytes).map_err(|_| ())?;
    if !val.is_object() {
        return Ok(ParsedRequestMeta {
            requested_model: None,
            wants_stream: false,
            canonical_prefix: String::new(),
        });
    }
    let requested_model = val
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let wants_stream = val.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let canonical_prefix = extract_canonical_prefix(&val);
    Ok(ParsedRequestMeta {
        requested_model,
        wants_stream,
        canonical_prefix,
    })
}

async fn handle_proxy(
    state: Arc<GatewayState>,
    headers: HeaderMap,
    body_bytes: Bytes,
    deployment_ref: Option<&str>,
    upstream_path: &str,
    api_format: &str,
) -> Response {
    // Parse JSON synchronously and drop the DOM tree before any `.await` so
    // concurrent open SSE streams never hold parsed JSON ASTs across awaits.
    let parsed_meta = match parse_request_meta(&body_bytes) {
        Ok(meta) => meta,
        Err(()) => {
            state.metrics.record_request(api_format, false);
            return format_error_response(
                StatusCode::BAD_REQUEST,
                "request body must be valid JSON",
                api_format,
                "invalid_request_error",
                None,
            );
        }
    };

    let initial_dep = match authenticate_request(
        &state,
        &headers,
        deployment_ref,
        parsed_meta.requested_model.as_deref(),
        api_format,
    ) {
        Ok(dep) => dep,
        Err(resp) => {
            state.metrics.record_request(api_format, false);
            return resp;
        }
    };
    let wants_stream = parsed_meta.wants_stream;
    let canonical_prefix = parsed_meta.canonical_prefix;

    let Some(dep) = ensure_awake_deployment(&state, initial_dep).await else {
        state.metrics.record_request(api_format, false);
        return format_error_response(
            StatusCode::NOT_FOUND,
            "inference deployment is no longer available",
            api_format,
            "not_found_error",
            None,
        );
    };

    let chunk_hashes = compute_prefix_chunk_hashes(
        &canonical_prefix,
        dep.router_policy.prefix_chunk_chars.max(1),
        MAX_PREFIX_CHUNKS,
    );
    drop(canonical_prefix);
    let now_mono = state.now_monotonic_secs();
    let ranked = rank_pinned_candidates(&state, &dep, &chunk_hashes, now_mono);
    if ranked.is_empty() {
        state.record_activity(&dep.id, None, 0.0, true);
        state.metrics.record_request(api_format, false);
        let msg = format!(
            "no ready replicas are currently serving deployment '{}'; warming up or scaling",
            dep.slug
        );
        return format_error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            &msg,
            api_format,
            "service_unavailable",
            Some("5"),
        );
    }

    let max_attempts = ranked.len().min(1 + dep.router_policy.max_connect_retries);
    let read_timeout =
        Duration::from_secs_f64(dep.router_policy.request_timeout_s.clamp(5.0, 3600.0));
    let mut last_error_detail = "upstream replica unavailable".to_string();

    for (attempt_idx, candidate) in ranked.iter().take(max_attempts).enumerate() {
        let chosen = &candidate.ranked;
        let pinned = &candidate.pinned;
        let mut guard = state.acquire_inflight(chosen.replica_id.clone());
        let started = Instant::now();

        let upstream_req = match build_upstream_request(
            pinned,
            upstream_path,
            &headers,
            &dep.upstream_api_key,
            api_format,
            body_bytes.clone(),
        ) {
            Ok(req) => req,
            Err(err) => {
                last_error_detail = err;
                state.metrics.record_upstream_error("other");
                guard.release_now();
                if attempt_idx + 1 < max_attempts {
                    state.metrics.inc_failover();
                    continue;
                }
                break;
            }
        };

        let upstream_resp =
            match tokio::time::timeout(read_timeout, state.http_client.request(upstream_req)).await
            {
                Ok(Ok(resp)) => resp,
                Ok(Err(err)) => {
                    last_error_detail = format!("replica {} failed: {err}", chosen.replica_id);
                    state.metrics.record_upstream_error("connect");
                    state.record_activity(&dep.id, Some(&chosen.replica_id), 0.0, true);
                    guard.release_now();
                    if attempt_idx + 1 < max_attempts {
                        state.metrics.inc_failover();
                        continue;
                    }
                    break;
                }
                Err(_) => {
                    last_error_detail = format!(
                        "replica {} timed out waiting for headers",
                        chosen.replica_id
                    );
                    state.metrics.record_upstream_error("timeout");
                    state.record_activity(&dep.id, Some(&chosen.replica_id), 0.0, true);
                    guard.release_now();
                    if attempt_idx + 1 < max_attempts {
                        state.metrics.inc_failover();
                        continue;
                    }
                    break;
                }
            };

        let status = upstream_resp.status();
        if is_retryable_status(status) && attempt_idx + 1 < max_attempts {
            last_error_detail = format!(
                "replica {} returned HTTP {}",
                chosen.replica_id,
                status.as_u16()
            );
            state.metrics.record_upstream_error("status_5xx");
            state.record_activity(&dep.id, Some(&chosen.replica_id), 0.0, true);
            drop(upstream_resp);
            guard.release_now();
            state.metrics.inc_failover();
            continue;
        }

        let upstream_ct = upstream_resp
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase();
        let is_sse = wants_stream || upstream_ct.contains("text/event-stream");
        let resp_headers = build_client_response_headers(
            upstream_resp.headers(),
            &dep,
            chosen,
            wants_stream || is_sse,
            if is_sse {
                "text/event-stream"
            } else {
                "application/json"
            },
        );
        let mut incoming = upstream_resp.into_body();

        if is_sse && status.is_success() {
            match pull_first_chunk(&mut incoming, read_timeout).await {
                Ok(first_chunk) => {
                    let ttft_ms = started.elapsed().as_secs_f64() * 1000.0;
                    state.record_ttft(&chosen.replica_id, ttft_ms);
                    state
                        .metrics
                        .record_prefix_lookup(chosen.prefix_hit_fraction);
                    if !chunk_hashes.is_empty() {
                        state.record_prefix_route(&dep, &chunk_hashes, &chosen.replica_id);
                    }
                    state.record_activity(
                        &dep.id,
                        Some(&chosen.replica_id),
                        chosen.prefix_hit_fraction,
                        false,
                    );
                    state.metrics.record_request(api_format, true);

                    let stream = SseProxyStream {
                        first_chunk: Some(first_chunk),
                        incoming,
                        _guard: guard,
                    };
                    let mut resp = Response::new(Body::from_stream(stream));
                    *resp.status_mut() = status;
                    *resp.headers_mut() = resp_headers;
                    return resp;
                }
                Err(err) => {
                    last_error_detail = format!("replica {} failed: {err}", chosen.replica_id);
                    state.metrics.record_upstream_error("pre_first_token");
                    state.record_activity(&dep.id, Some(&chosen.replica_id), 0.0, true);
                    drop(incoming);
                    guard.release_now();
                    if attempt_idx + 1 < max_attempts {
                        state.metrics.inc_failover();
                        continue;
                    }
                    break;
                }
            }
        }

        // Non-streaming response (or non-2xx error body) — bounded by `max_body_bytes`.
        let limited = Limited::new(incoming, state.config.max_body_bytes);
        let collected = match tokio::time::timeout(read_timeout, limited.collect()).await {
            Ok(Ok(col)) => col.to_bytes(),
            Ok(Err(err)) => {
                let too_large = err.is::<LengthLimitError>();
                guard.release_now();
                state.record_activity(&dep.id, Some(&chosen.replica_id), 0.0, true);
                if too_large {
                    state.metrics.record_upstream_error("other");
                    state.metrics.record_request(api_format, false);
                    return format_error_response(
                        StatusCode::BAD_GATEWAY,
                        "upstream response body exceeded maximum allowed gateway limit",
                        api_format,
                        "server_error",
                        None,
                    );
                }
                last_error_detail = format!("replica {} read error: {err}", chosen.replica_id);
                state.metrics.record_upstream_error("pre_first_token");
                if attempt_idx + 1 < max_attempts {
                    state.metrics.inc_failover();
                    continue;
                }
                break;
            }
            Err(_) => {
                last_error_detail = format!("replica {} timed out reading body", chosen.replica_id);
                state.metrics.record_upstream_error("timeout");
                state.record_activity(&dep.id, Some(&chosen.replica_id), 0.0, true);
                guard.release_now();
                if attempt_idx + 1 < max_attempts {
                    state.metrics.inc_failover();
                    continue;
                }
                break;
            }
        };
        guard.release_now();

        if status.is_success() {
            let ttft_ms = started.elapsed().as_secs_f64() * 1000.0;
            state.record_ttft(&chosen.replica_id, ttft_ms);
            state
                .metrics
                .record_prefix_lookup(chosen.prefix_hit_fraction);
            if !chunk_hashes.is_empty() {
                state.record_prefix_route(&dep, &chunk_hashes, &chosen.replica_id);
            }
            state.record_activity(
                &dep.id,
                Some(&chosen.replica_id),
                chosen.prefix_hit_fraction,
                false,
            );
            state.metrics.record_request(api_format, true);
        } else {
            if status.is_server_error() {
                state.metrics.record_upstream_error("status_5xx");
            }
            state.record_activity(&dep.id, Some(&chosen.replica_id), 0.0, true);
            state.metrics.record_request(api_format, false);
        }

        let mut resp = Response::new(Body::from(collected));
        *resp.status_mut() = status;
        *resp.headers_mut() = resp_headers;
        return resp;
    }

    state.metrics.record_request(api_format, false);
    let msg = format!(
        "all candidate replicas failed for deployment '{}': {}",
        dep.slug, last_error_detail
    );
    format_error_response(
        StatusCode::SERVICE_UNAVAILABLE,
        &msg,
        api_format,
        "service_unavailable",
        Some("2"),
    )
}
