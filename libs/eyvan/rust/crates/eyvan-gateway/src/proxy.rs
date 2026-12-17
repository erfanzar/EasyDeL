// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Axum HTTP/SSE reverse proxy implementing all 12 `/inference/*` routes,
//! `/healthz`, `/metrics`, pre-first-token failover, anti-SSRF pinned-IP dialing,
//! and scale-from-zero hold + wake.

use std::collections::HashSet;
use std::io;
use std::pin::Pin;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Path, State};
use axum::http::header::{
    HeaderName, HeaderValue, ACCEPT, AUTHORIZATION, CACHE_CONTROL, CONTENT_TYPE, HOST, RETRY_AFTER,
};
use axum::http::{HeaderMap, Method, Request, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use bytes::Bytes;
use eyvan_common::auth::extract_presented_api_key;
use futures_util::Stream;
use http_body::Body as HttpBody;
use http_body_util::{BodyExt, Full, LengthLimitError, Limited};
use hyper::body::Incoming;
use serde_json::{json, Value};
use smallvec::SmallVec;
use tracing::warn;

use crate::router::{
    hash_prefix_chunks_into, median_ttft_ref, parse_request_meta_streaming, score_replica_metrics,
    ScoreInput, MAX_PREFIX_CHUNKS,
};
use crate::state::{
    BakedEndpoint, GatewayState, InflightGuard, PreparedDeployment, PreparedReplica,
};
use crate::sync::sync_snapshot_once;

const HDR_DEP_ID: HeaderName = HeaderName::from_static("x-eyvan-deployment-id");
const HDR_DEP_SLUG: HeaderName = HeaderName::from_static("x-eyvan-deployment-slug");
const HDR_REPLICA_ID: HeaderName = HeaderName::from_static("x-eyvan-replica-id");
const HDR_PREFIX_HIT: HeaderName = HeaderName::from_static("x-eyvan-prefix-hit");
const HDR_ACCEL_BUFFERING: HeaderName = HeaderName::from_static("x-accel-buffering");
const HDR_X_API_KEY: HeaderName = HeaderName::from_static("x-api-key");
const HDR_ANTHROPIC_VERSION: HeaderName = HeaderName::from_static("anthropic-version");
const HDR_ANTHROPIC_BETA: HeaderName = HeaderName::from_static("anthropic-beta");

fn is_skipped_response_header(name: &str) -> bool {
    matches!(
        name,
        "connection"
            | "keep-alive"
            | "proxy-authenticate"
            | "proxy-authorization"
            | "te"
            | "trailers"
            | "transfer-encoding"
            | "upgrade"
            | "content-length"
            | "content-encoding"
            | "content-type"
    )
}

const ROUTES: [(&str, &str, usize, &str); 5] = [
    (
        "/inference/v1/chat/completions",
        "/inference/{deployment_ref}/v1/chat/completions",
        0,
        "openai",
    ),
    (
        "/inference/v1/completions",
        "/inference/{deployment_ref}/v1/completions",
        1,
        "openai",
    ),
    (
        "/inference/v1/responses",
        "/inference/{deployment_ref}/v1/responses",
        2,
        "openai",
    ),
    (
        "/inference/v1/messages",
        "/inference/{deployment_ref}/v1/messages",
        3,
        "anthropic",
    ),
    (
        "/inference/v1/messages/count_tokens",
        "/inference/{deployment_ref}/v1/messages/count_tokens",
        4,
        "anthropic",
    ),
];

/// Build the complete Axum router for `eyvan-gateway`.
pub fn build_router(state: Arc<GatewayState>) -> Router {
    let max_body = state.config.max_body_bytes;
    let mut router = Router::new()
        .route("/healthz", get(handle_healthz))
        .route("/metrics", get(handle_metrics))
        .route(
            "/inference/v1/models",
            get(|State(st): State<Arc<GatewayState>>, h: HeaderMap| async move {
                handle_models(st, h, None).await
            }),
        )
        .route(
            "/inference/{deployment_ref}/v1/models",
            get(|State(st): State<Arc<GatewayState>>, Path(r): Path<String>, h: HeaderMap| async move {
                handle_models(st, h, Some(&r)).await
            }),
        );

    for (unified, scoped, uri_idx, api_format) in ROUTES {
        router = router
            .route(
                unified,
                post(
                    move |State(st): State<Arc<GatewayState>>, h: HeaderMap, b: Bytes| async move {
                        handle_proxy(st, h, b, None, uri_idx, api_format).await
                    },
                ),
            )
            .route(
                scoped,
                post(
                    move |State(st): State<Arc<GatewayState>>,
                          Path(r): Path<String>,
                          h: HeaderMap,
                          b: Bytes| async move {
                        handle_proxy(st, h, b, Some(&r), uri_idx, api_format).await
                    },
                ),
            );
    }

    router
        .layer(DefaultBodyLimit::max(max_body))
        .with_state(state)
}

async fn handle_healthz(State(state): State<Arc<GatewayState>>) -> Response {
    axum::Json(json!({
        "status": "ok",
        "service": "eyvan-gateway",
        "version": env!("CARGO_PKG_VERSION"),
        "revision": state.current_revision(),
        "active_streams": state.metrics.active_streams(),
    }))
    .into_response()
}

async fn handle_metrics(State(state): State<Arc<GatewayState>>) -> Response {
    (
        [(
            CONTENT_TYPE,
            HeaderValue::from_static("text/plain; version=0.0.4; charset=utf-8"),
        )],
        state.metrics.render_prometheus(),
    )
        .into_response()
}

fn finish_resp(status: StatusCode, headers: HeaderMap, body: Body) -> Response {
    let mut resp = Response::new(body);
    *resp.status_mut() = status;
    *resp.headers_mut() = headers;
    resp
}

pub fn format_error_response(
    status: StatusCode,
    message: &str,
    api_format: &str,
    error_type: &str,
    retry_after: Option<&str>,
) -> Response {
    let body = if api_format == "anthropic" {
        json!({ "type": "error", "error": { "type": error_type, "message": message } })
    } else {
        json!({ "error": { "message": message, "type": error_type, "code": error_type } })
    };
    let mut resp = (status, axum::Json(body)).into_response();
    if let Some(hv) = retry_after.and_then(|ra| HeaderValue::from_str(ra).ok()) {
        resp.headers_mut().insert(RETRY_AFTER, hv);
    }
    resp
}

fn err_resp(status: StatusCode, message: &str, api_format: &str, kind: &str) -> Response {
    format_error_response(status, message, api_format, kind, None)
}

fn authenticate_request(
    state: &GatewayState,
    headers: &HeaderMap,
    deployment_ref: Option<&str>,
    requested_model: Option<&str>,
    api_format: &str,
) -> Result<Arc<PreparedDeployment>, Response> {
    let Some(prep) =
        extract_presented_api_key(headers).and_then(|k| state.authenticate_prepared(k))
    else {
        return Err(err_resp(
            StatusCode::UNAUTHORIZED,
            "invalid or missing API key",
            api_format,
            "authentication_error",
        ));
    };
    if deployment_ref.is_some_and(|r| r != prep.dep.id && r != prep.dep.slug) {
        return Err(err_resp(
            StatusCode::FORBIDDEN,
            "this API key is scoped to a different inference deployment",
            api_format,
            "authentication_error",
        ));
    }
    if let Some(req_model) = requested_model {
        if !prep.dep.matches_model(req_model) && req_model != prep.dep.slug {
            let msg = format!(
                "model '{req_model}' is not served by deployment '{}' (serves '{}')",
                prep.dep.slug,
                prep.dep.effective_model_name()
            );
            return Err(err_resp(
                StatusCode::NOT_FOUND,
                &msg,
                api_format,
                "invalid_request_error",
            ));
        }
    }
    Ok(prep)
}

async fn handle_models(
    state: Arc<GatewayState>,
    headers: HeaderMap,
    deployment_ref: Option<&str>,
) -> Response {
    let prep = match authenticate_request(&state, &headers, deployment_ref, None, "openai") {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let dep = &prep.dep;
    let created = dep.created_at_epoch.unwrap_or_else(|| {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs() as i64)
    });
    let owned_by = format!("eyvan:{}/{}", dep.org_id, dep.project_id);
    let mut seen = HashSet::new();
    let data: Vec<Value> = std::iter::once(dep.effective_model_name())
        .chain(dep.model_aliases.iter().map(String::as_str))
        .filter(|m| !m.is_empty() && seen.insert(*m))
        .map(|model_id| {
            json!({
                "id": model_id,
                "object": "model",
                "created": created,
                "owned_by": owned_by,
                "eyvan_deployment_id": dep.id,
                "eyvan_deployment_slug": dep.slug,
                "eyvan_engine": dep.engine,
            })
        })
        .collect();
    axum::Json(json!({ "object": "list", "data": data })).into_response()
}

async fn ensure_awake_deployment(
    state: &GatewayState,
    initial: Arc<PreparedDeployment>,
) -> Option<Arc<PreparedDeployment>> {
    if initial.dep.has_routable_replica() || !initial.dep.is_scaled_to_zero() {
        return Some(initial);
    }
    if let Some(ref cp) = state.control_plane {
        state.metrics.inc_scale_from_zero_wake();
        if let Err(err) = cp.wake_deployment(&initial.dep.id).await {
            warn!(deployment_id = %initial.dep.id, error = %err, "control-plane wake RPC failed");
        }
        let _ = sync_snapshot_once(state).await;
    }
    let deadline =
        Instant::now() + Duration::from_secs(initial.dep.cold_start_hold_timeout_s.max(1));
    loop {
        let latest = state.get_prepared_deployment(&initial.dep.id)?;
        let now = Instant::now();
        if latest.dep.has_routable_replica() || now >= deadline {
            return Some(latest);
        }
        state
            .wait_for_snapshot_change(state.config.wake_poll_interval.min(deadline - now))
            .await;
        let cur = state.get_prepared_deployment(&initial.dep.id)?;
        if cur.dep.has_routable_replica() {
            return Some(cur);
        }
        if state.control_plane.is_some() {
            let _ = sync_snapshot_once(state).await;
        }
    }
}

/// Rank pre-validated replicas directly by index (zero heap allocations for `<= 16` replicas).
fn rank_prepared_indices(
    state: &GatewayState,
    prep: &PreparedDeployment,
    chunk_hashes: &[[u8; 8]],
    now_mono: f64,
) -> SmallVec<[(usize, f64); 16]> {
    let mut valid: SmallVec<[usize; 16]> = SmallVec::new();
    for (idx, rep) in prep.prepared_replicas.iter().enumerate() {
        match &rep.baked {
            Ok(_) => valid.push(idx),
            Err(err) => {
                state.metrics.record_upstream_error("ssrf_blocked");
                warn!(
                    replica_id = %rep.replica_id,
                    endpoint_url = %rep.endpoint_url,
                    pinned_cell_ip = ?rep.pinned_cell_ip,
                    reason = %err,
                    "skipping replica blocked by anti-SSRF pinned-IP validation"
                );
            }
        }
    }
    if valid.is_empty() {
        return SmallVec::new();
    }

    let mut hits: SmallVec<[f64; 16]> = smallvec::smallvec![0.0; valid.len()];
    if !chunk_hashes.is_empty() {
        let ids: SmallVec<[&str; 16]> = valid
            .iter()
            .map(|&i| prep.prepared_replicas[i].replica_id.as_ref())
            .collect();
        prep.prefix_index
            .lock()
            .expect("index lock poisoned")
            .match_fractions_into(chunk_hashes, &ids, &mut hits, now_mono);
    }

    let mut ttft_vals: SmallVec<[f64; 16]> = valid
        .iter()
        .filter_map(|&i| {
            let r = &prep.prepared_replicas[i];
            r.runtime
                .ttft_ms()
                .or(r.telemetry_ttft_ms)
                .filter(|&v| v > 0.0)
        })
        .collect();
    let ttft_ref = median_ttft_ref(&mut ttft_vals);
    let weights = prep.dep.router_policy.scoring_weights();
    let seed = state.next_tie_break_seed();

    let mut scored: SmallVec<[(f64, u32, usize, f64); 16]> = valid
        .iter()
        .zip(&hits)
        .map(|(&rep_idx, &p_hit)| {
            let rep = &prep.prepared_replicas[rep_idx];
            let input = ScoreInput {
                replica_id: &rep.replica_id,
                p_hit,
                running: rep.running_requests,
                waiting: rep.waiting_requests,
                inflight_router: rep.runtime.inflight.load(Ordering::Relaxed).max(0),
                capacity_seqs: rep.capacity_seqs,
                kv_util: rep.kv_cache_utilization,
                ttft_ms: rep.runtime.ttft_ms().or(rep.telemetry_ttft_ms),
                is_preemption_warn: rep.is_preemption_warn,
            };
            let (rounded, tie, ..) = score_replica_metrics(&input, ttft_ref, weights, seed);
            (rounded, tie, rep_idx, p_hit.clamp(0.0, 1.0))
        })
        .collect();
    scored.sort_by(|a, b| (-a.0).total_cmp(&(-b.0)).then_with(|| a.1.cmp(&b.1)));
    scored.into_iter().map(|s| (s.2, s.3)).collect()
}

fn build_upstream_request(
    baked: &BakedEndpoint,
    prep: &PreparedDeployment,
    uri_idx: usize,
    api_format: &str,
    client_headers: &HeaderMap,
    body: Bytes,
) -> Result<Request<Full<Bytes>>, String> {
    let mut b = Request::builder()
        .method(Method::POST)
        .uri(baked.uris[uri_idx].clone()?);
    if let Some(ref h) = baked.host_header {
        b = b.header(HOST, h.clone());
    }
    b = b.header(
        CONTENT_TYPE,
        client_headers
            .get(CONTENT_TYPE)
            .cloned()
            .unwrap_or_else(|| HeaderValue::from_static("application/json")),
    );
    if let Some(ref auth) = prep.hdr_upstream_auth {
        b = b.header(AUTHORIZATION, auth.clone());
    }
    if api_format == "anthropic" {
        if let Some(ref key) = prep.hdr_upstream_x_api_key {
            b = b.header(HDR_X_API_KEY, key.clone());
        }
        for hdr in [HDR_ANTHROPIC_VERSION, HDR_ANTHROPIC_BETA] {
            if let Some(v) = client_headers.get(&hdr) {
                b = b.header(hdr, v.clone());
            }
        }
    }
    if let Some(accept) = client_headers.get(ACCEPT) {
        b = b.header(ACCEPT, accept.clone());
    }
    b.body(Full::new(body))
        .map_err(|e| format!("failed constructing upstream HTTP request: {e}"))
}

fn build_client_response_headers(
    upstream: &HeaderMap,
    prep: &PreparedDeployment,
    baked: &BakedEndpoint,
    prefix_hit: f64,
    streaming: bool,
    default_ct: HeaderValue,
) -> HeaderMap {
    let mut out = HeaderMap::with_capacity(upstream.len() + 7);
    for (k, v) in upstream {
        if !is_skipped_response_header(k.as_str()) {
            out.append(k.clone(), v.clone());
        }
    }
    out.insert(
        CONTENT_TYPE,
        upstream.get(CONTENT_TYPE).cloned().unwrap_or(default_ct),
    );
    for (name, val) in [
        (HDR_DEP_ID, &prep.hdr_dep_id),
        (HDR_DEP_SLUG, &prep.hdr_dep_slug),
        (HDR_REPLICA_ID, &baked.replica_id_hdr),
    ] {
        if let Some(ref hv) = val {
            out.insert(name, hv.clone());
        }
    }
    let h = (prefix_hit.clamp(0.0, 1.0) * 100.0).round() as u32;
    let buf = [
        b'0' + (h / 100) as u8,
        b'.',
        b'0' + ((h % 100) / 10) as u8,
        b'0' + (h % 10) as u8,
    ];
    out.insert(
        HDR_PREFIX_HIT,
        HeaderValue::from_bytes(&buf).expect("ASCII decimal"),
    );
    if streaming {
        out.insert(
            CACHE_CONTROL,
            HeaderValue::from_static("no-cache, no-transform"),
        );
        out.insert(HDR_ACCEL_BUFFERING, HeaderValue::from_static("no"));
    }
    out
}

async fn pull_first_chunk(incoming: &mut Incoming, timeout: Duration) -> Result<Bytes, String> {
    tokio::time::timeout(timeout, async {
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
    })
    .await
    .map_err(|_| "upstream timed out before first token".to_string())?
}

struct SseProxyStream {
    first_chunk: Option<Bytes>,
    incoming: Incoming,
    _guard: InflightGuard,
}

impl Stream for SseProxyStream {
    type Item = Result<Bytes, io::Error>;
    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        if let Some(first) = this.first_chunk.take().filter(|b| !b.is_empty()) {
            return Poll::Ready(Some(Ok(first)));
        }
        loop {
            match Pin::new(&mut this.incoming).poll_frame(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(None) => return Poll::Ready(None),
                Poll::Ready(Some(Err(e))) => {
                    return Poll::Ready(Some(Err(io::Error::other(e.to_string()))))
                }
                Poll::Ready(Some(Ok(f))) => {
                    if let Ok(d) = f.into_data() {
                        if !d.is_empty() {
                            return Poll::Ready(Some(Ok(d)));
                        }
                    }
                }
            }
        }
    }
}

fn record_success(
    state: &GatewayState,
    prep: &PreparedDeployment,
    rep: &PreparedReplica,
    chunk_hashes: &[[u8; 8]],
    prefix_hit: f64,
    started: Instant,
    api_format: &str,
) {
    state.record_ttft_runtime(&rep.runtime, started.elapsed().as_secs_f64() * 1000.0);
    state.metrics.record_prefix_lookup(prefix_hit);
    if !chunk_hashes.is_empty() {
        state.record_prefix_route_prepared(prep, chunk_hashes, &rep.runtime);
    }
    state.record_activity_runtime(&prep.runtime, Some(&rep.runtime), prefix_hit, false);
    state.metrics.record_request(api_format, true);
}

async fn handle_proxy(
    state: Arc<GatewayState>,
    headers: HeaderMap,
    body_bytes: Bytes,
    deployment_ref: Option<&str>,
    uri_idx: usize,
    api_format: &'static str,
) -> Response {
    let parsed = match parse_request_meta_streaming(&body_bytes) {
        Ok(m) => m,
        Err(_) => {
            state.metrics.record_request(api_format, false);
            return err_resp(
                StatusCode::BAD_REQUEST,
                "request body must be valid JSON",
                api_format,
                "invalid_request_error",
            );
        }
    };
    let initial = match authenticate_request(
        &state,
        &headers,
        deployment_ref,
        parsed.requested_model.as_deref(),
        api_format,
    ) {
        Ok(p) => p,
        Err(resp) => {
            state.metrics.record_request(api_format, false);
            return resp;
        }
    };
    let Some(prep) = ensure_awake_deployment(&state, initial).await else {
        state.metrics.record_request(api_format, false);
        return err_resp(
            StatusCode::NOT_FOUND,
            "inference deployment is no longer available",
            api_format,
            "not_found_error",
        );
    };

    let mut chunk_hashes: SmallVec<[[u8; 8]; 8]> = SmallVec::new();
    hash_prefix_chunks_into(
        &parsed.canonical_prefix,
        prep.dep.router_policy.prefix_chunk_chars.max(1),
        MAX_PREFIX_CHUNKS,
        |d| chunk_hashes.push(d),
    );
    drop(parsed.canonical_prefix);

    let ranked = rank_prepared_indices(&state, &prep, &chunk_hashes, state.now_monotonic_secs());
    if ranked.is_empty() {
        state.record_activity_runtime(&prep.runtime, None, 0.0, true);
        state.metrics.record_request(api_format, false);
        let msg = format!(
            "no ready replicas are currently serving deployment '{}'; warming up or scaling",
            prep.dep.slug
        );
        return format_error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            &msg,
            api_format,
            "service_unavailable",
            Some("5"),
        );
    }

    let max_attempts = ranked
        .len()
        .min(1 + prep.dep.router_policy.max_connect_retries);
    let read_timeout =
        Duration::from_secs_f64(prep.dep.router_policy.request_timeout_s.clamp(5.0, 3600.0));
    let mut last_err = "upstream replica unavailable".to_string();

    for (attempt_idx, &(rep_idx, prefix_hit)) in ranked.iter().take(max_attempts).enumerate() {
        let rep = &prep.prepared_replicas[rep_idx];
        let baked = rep.baked.as_ref().expect("pre-filtered valid endpoint");
        let mut guard = state.acquire_inflight_runtime(Arc::clone(&rep.runtime));
        let started = Instant::now();
        let has_next = attempt_idx + 1 < max_attempts;

        macro_rules! retry_or_break {
            ($kind:literal, $act:expr, $detail:expr) => {{
                last_err = $detail;
                state.metrics.record_upstream_error($kind);
                if $act {
                    state.record_activity_runtime(&prep.runtime, Some(&rep.runtime), 0.0, true);
                }
                guard.release_now();
                if has_next {
                    state.metrics.inc_failover();
                    continue;
                }
                break;
            }};
        }

        let upstream_req = match build_upstream_request(
            baked,
            &prep,
            uri_idx,
            api_format,
            &headers,
            body_bytes.clone(),
        ) {
            Ok(req) => req,
            Err(err) => retry_or_break!("other", false, err),
        };
        let upstream_resp =
            match tokio::time::timeout(read_timeout, state.http_client.request(upstream_req)).await
            {
                Ok(Ok(r)) => r,
                Ok(Err(e)) => retry_or_break!(
                    "connect",
                    true,
                    format!("replica {} failed: {e}", rep.replica_id)
                ),
                Err(_) => retry_or_break!(
                    "timeout",
                    true,
                    format!("replica {} timed out waiting for headers", rep.replica_id)
                ),
            };

        let status = upstream_resp.status();
        if matches!(
            status,
            StatusCode::BAD_GATEWAY | StatusCode::SERVICE_UNAVAILABLE | StatusCode::GATEWAY_TIMEOUT
        ) && has_next
        {
            drop(upstream_resp);
            retry_or_break!(
                "status_5xx",
                true,
                format!(
                    "replica {} returned HTTP {}",
                    rep.replica_id,
                    status.as_u16()
                )
            );
        }

        let is_sse = parsed.wants_stream
            || upstream_resp.headers().get(CONTENT_TYPE).is_some_and(|v| {
                v.as_bytes()
                    .windows(17)
                    .any(|w| w.eq_ignore_ascii_case(b"text/event-stream"))
            });
        let resp_headers = build_client_response_headers(
            upstream_resp.headers(),
            &prep,
            baked,
            prefix_hit,
            parsed.wants_stream || is_sse,
            HeaderValue::from_static(if is_sse {
                "text/event-stream"
            } else {
                "application/json"
            }),
        );
        let mut incoming = upstream_resp.into_body();

        if is_sse && status.is_success() {
            match pull_first_chunk(&mut incoming, read_timeout).await {
                Ok(first_chunk) => {
                    record_success(
                        &state,
                        &prep,
                        rep,
                        &chunk_hashes,
                        prefix_hit,
                        started,
                        api_format,
                    );
                    let stream = SseProxyStream {
                        first_chunk: Some(first_chunk),
                        incoming,
                        _guard: guard,
                    };
                    return finish_resp(status, resp_headers, Body::from_stream(stream));
                }
                Err(e) => {
                    drop(incoming);
                    retry_or_break!(
                        "pre_first_token",
                        true,
                        format!("replica {} failed: {e}", rep.replica_id)
                    );
                }
            }
        }

        let limited = Limited::new(incoming, state.config.max_body_bytes);
        let collected = match tokio::time::timeout(read_timeout, limited.collect()).await {
            Ok(Ok(col)) => col.to_bytes(),
            Ok(Err(e)) if e.is::<LengthLimitError>() => {
                guard.release_now();
                state.record_activity_runtime(&prep.runtime, Some(&rep.runtime), 0.0, true);
                state.metrics.record_upstream_error("other");
                state.metrics.record_request(api_format, false);
                return err_resp(
                    StatusCode::BAD_GATEWAY,
                    "upstream response body exceeded maximum allowed gateway limit",
                    api_format,
                    "server_error",
                );
            }
            Ok(Err(e)) => retry_or_break!(
                "pre_first_token",
                true,
                format!("replica {} read error: {e}", rep.replica_id)
            ),
            Err(_) => retry_or_break!(
                "timeout",
                true,
                format!("replica {} timed out reading body", rep.replica_id)
            ),
        };
        guard.release_now();

        if status.is_success() {
            record_success(
                &state,
                &prep,
                rep,
                &chunk_hashes,
                prefix_hit,
                started,
                api_format,
            );
        } else {
            if status.is_server_error() {
                state.metrics.record_upstream_error("status_5xx");
            }
            state.record_activity_runtime(&prep.runtime, Some(&rep.runtime), 0.0, true);
            state.metrics.record_request(api_format, false);
        }

        return finish_resp(status, resp_headers, Body::from(collected));
    }

    state.metrics.record_request(api_format, false);
    let msg = format!(
        "all candidate replicas failed for deployment '{}': {last_err}",
        prep.dep.slug
    );
    format_error_response(
        StatusCode::SERVICE_UNAVAILABLE,
        &msg,
        api_format,
        "service_unavailable",
        Some("2"),
    )
}
