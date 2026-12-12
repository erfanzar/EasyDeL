// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Axum 0.8 HTTP API for `eyvan-tracker`.
//!
//! Implements all 16 routes under `/api/v1/tracking/*` with exact parity to
//! `eyvan/track/tracker/app.py` and `phase3_api.py`:
//! - Constant-time bearer authentication (all routes except `/health`)
//! - `X-Eyvan-Run-Visibility`, `X-Eyvan-Run-Owner`, `X-Eyvan-Workload-Id` headers
//! - Gzip compression middleware (>= 1024 bytes)
//! - Exact JSON status codes, error payloads, and blob security headers

use std::sync::Arc;

use axum::body::Body;
use axum::extract::{Path, Request, State};
use axum::http::header::{self, HeaderName, HeaderValue};
use axum::http::{StatusCode, Uri};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use percent_encoding::{utf8_percent_encode, AsciiSet, CONTROLS};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;
use tower_http::compression::predicate::SizeAbove;
use tower_http::compression::CompressionLayer;

use crate::format::{validate_run_id, validate_sha256};
use crate::index::{annotate_availability, fetch_verified_blob, IndexError, TrackingIndex};
use crate::store::TrackingStore;

const BASE: &str = "/api/v1/tracking";

// Matches Python `urllib.parse.quote(value, safe="@._-")` (unreserved A-Z a-z 0-9 - . _ ~ plus @).
const HEADER_QUOTE_SET: &AsciiSet = &CONTROLS
    .add(b' ')
    .add(b'!')
    .add(b'"')
    .add(b'#')
    .add(b'$')
    .add(b'%')
    .add(b'&')
    .add(b'\'')
    .add(b'(')
    .add(b')')
    .add(b'*')
    .add(b'+')
    .add(b',')
    .add(b'/')
    .add(b':')
    .add(b';')
    .add(b'<')
    .add(b'=')
    .add(b'>')
    .add(b'?')
    .add(b'[')
    .add(b'\\')
    .add(b']')
    .add(b'^')
    .add(b'`')
    .add(b'{')
    .add(b'|')
    .add(b'}');

#[derive(Clone)]
pub struct AppState {
    pub store: TrackingStore,
    pub index: Arc<TrackingIndex>,
    pub token_sha256: Option<[u8; 32]>,
}

impl AppState {
    pub fn new(store: TrackingStore, index: Arc<TrackingIndex>, token: Option<String>) -> Self {
        let token_sha256 = token
            .filter(|t| !t.is_empty())
            .map(|t| Sha256::digest(t.as_bytes()).into());
        Self {
            store,
            index,
            token_sha256,
        }
    }
}

pub fn build_router(state: AppState) -> Router {
    let authed = Router::new()
        .route("/runs", get(list_runs))
        .route("/runs/{run_id}", get(run_detail))
        .route("/runs/{run_id}/series", get(series))
        .route("/runs/{run_id}/histograms", get(histograms))
        .route("/runs/{run_id}/episodes", get(episodes))
        .route("/runs/{run_id}/episodes/curve", get(episode_curve))
        .route("/runs/{run_id}/episodes/breakdown", get(episode_breakdown))
        .route("/runs/{run_id}/rollouts", get(rollouts))
        .route("/runs/{run_id}/rollouts/{rollout_id}", get(rollout_detail))
        .route("/runs/{run_id}/completions", get(completions))
        .route("/runs/{run_id}/completions/stats", get(completion_stats))
        .route(
            "/runs/{run_id}/completions/{completion_id}",
            get(completion_detail),
        )
        .route("/runs/{run_id}/tables", get(tables))
        .route("/runs/{run_id}/media", get(media))
        .route("/runs/{run_id}/blobs/{sha256}", get(blob))
        .layer(middleware::from_fn_with_state(
            state.clone(),
            require_bearer_auth,
        ));

    let api = Router::new()
        .route("/health", get(health))
        .merge(authed)
        .layer(middleware::from_fn_with_state(
            state.clone(),
            attach_run_access_headers,
        ))
        .with_state(state);

    Router::new().nest(BASE, api).layer(
        CompressionLayer::new()
            .gzip(true)
            .compress_when(SizeAbove::new(1024)),
    )
}

// =========================================================================
// Auth & Access-Header Middleware
// =========================================================================

async fn require_bearer_auth(
    State(state): State<AppState>,
    request: Request<Body>,
    next: Next,
) -> Response {
    if let Some(expected_hash) = state.token_sha256 {
        let supplied_header = request
            .headers()
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        let (scheme, supplied) = match supplied_header.split_once(' ') {
            Some((s, rest)) => (s, rest),
            None => ("", ""),
        };
        let supplied_hash: [u8; 32] = Sha256::digest(supplied.as_bytes()).into();
        let valid_token = bool::from(supplied_hash.ct_eq(&expected_hash));
        if !scheme.eq_ignore_ascii_case("bearer") || !valid_token {
            return (
                StatusCode::UNAUTHORIZED,
                [(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"))],
                Json(json!({"detail": "Bearer token required"})),
            )
                .into_response();
        }
    }
    next.run(request).await
}

async fn attach_run_access_headers(
    State(state): State<AppState>,
    request: Request<Body>,
    next: Next,
) -> Response {
    let path = request.uri().path().to_owned();
    let query = request.uri().query().unwrap_or("").to_owned();
    let mut response = next.run(request).await;
    if response.status() != StatusCode::OK {
        return response;
    }
    let Some(run_id_raw) = extract_run_id_from_path(&path) else {
        return response;
    };
    let run_id = percent_encoding::percent_decode_str(run_id_raw)
        .decode_utf8_lossy()
        .into_owned();
    let qp = QueryParams::parse(&query);
    let (Some(org_id), Some(project_id)) = (qp.get("org_id"), qp.get("project_id")) else {
        return response;
    };
    if org_id.is_empty() || project_id.is_empty() {
        return response;
    }
    let index = Arc::clone(&state.index);
    let org = org_id.to_owned();
    let proj = project_id.to_owned();
    let meta = tokio::task::spawn_blocking(move || index.run_access_metadata(&org, &proj, &run_id))
        .await
        .ok()
        .and_then(Result::ok)
        .flatten();
    if let Some(meta) = meta {
        let vis = if meta.visibility.is_empty() {
            "team".to_owned()
        } else {
            meta.visibility
        };
        let owner_enc = meta
            .owner
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(|s| utf8_percent_encode(s, HEADER_QUOTE_SET).to_string())
            .unwrap_or_default();
        let wid_enc = meta
            .workload_id
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(|s| utf8_percent_encode(s, HEADER_QUOTE_SET).to_string())
            .unwrap_or_default();
        if let Ok(v) = HeaderValue::from_str(&vis) {
            response
                .headers_mut()
                .insert(HeaderName::from_static("x-eyvan-run-visibility"), v);
        }
        if let Ok(v) = HeaderValue::from_str(&owner_enc) {
            response
                .headers_mut()
                .insert(HeaderName::from_static("x-eyvan-run-owner"), v);
        }
        if let Ok(v) = HeaderValue::from_str(&wid_enc) {
            response
                .headers_mut()
                .insert(HeaderName::from_static("x-eyvan-workload-id"), v);
        }
    }
    response
}

fn extract_run_id_from_path(path: &str) -> Option<&str> {
    let rest = path
        .strip_prefix("/api/v1/tracking/runs/")
        .or_else(|| path.strip_prefix("/runs/"))?;
    let run_id = rest.split('/').next()?;
    if run_id.is_empty() {
        None
    } else {
        Some(run_id)
    }
}

// =========================================================================
// Query parsing & standardized JSON error helpers
// =========================================================================

struct QueryParams {
    pairs: Vec<(String, String)>,
}

impl QueryParams {
    fn from_uri(uri: &Uri) -> Self {
        Self::parse(uri.query().unwrap_or(""))
    }

    fn parse(raw: &str) -> Self {
        let pairs = form_urlencoded::parse(raw.as_bytes())
            .map(|(k, v)| (k.into_owned(), v.into_owned()))
            .collect();
        Self { pairs }
    }

    /// Last value for scalar query param (matching FastAPI/Starlette `request.query_params.get`).
    fn get(&self, key: &str) -> Option<&str> {
        self.pairs
            .iter()
            .rev()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    fn get_all(&self, key: &str) -> Vec<String> {
        self.pairs
            .iter()
            .filter(|(k, _)| k == key)
            .map(|(_, v)| v.clone())
            .collect()
    }

    fn req_str(&self, key: &str) -> Result<String, Response> {
        self.get(key)
            .map(str::to_owned)
            .ok_or_else(invalid_params_resp)
    }

    fn opt_str_max(&self, key: &str, max_chars: usize) -> Result<Option<String>, Response> {
        match self.get(key) {
            None => Ok(None),
            Some(s) => {
                if s.chars().count() > max_chars {
                    Err(invalid_params_resp())
                } else {
                    Ok(Some(s.to_owned()))
                }
            }
        }
    }

    fn opt_usize(
        &self,
        key: &str,
        default: usize,
        min: usize,
        max: usize,
    ) -> Result<usize, Response> {
        match self.get(key) {
            None => Ok(default),
            Some(raw) => {
                let parsed: i128 = raw.parse().map_err(|_| invalid_params_resp())?;
                if parsed < (min as i128) || parsed > (max as i128) {
                    return Err(invalid_params_resp());
                }
                Ok(parsed as usize)
            }
        }
    }

    fn opt_i64(&self, key: &str, min: i64, max: i64) -> Result<Option<i64>, Response> {
        match self.get(key) {
            None => Ok(None),
            Some(raw) => {
                let parsed: i128 = raw.parse().map_err(|_| invalid_params_resp())?;
                if parsed < i128::from(min) || parsed > i128::from(max) {
                    return Err(invalid_params_resp());
                }
                Ok(Some(parsed as i64))
            }
        }
    }

    fn opt_offset(&self, key: &str) -> Result<u64, Response> {
        match self.get(key) {
            None => Ok(0),
            Some(raw) => {
                if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(invalid_params_resp());
                }
                // Accept arbitrarily large non-negative integers (like 10**100) and clamp to u64::MAX.
                Ok(raw.parse::<u64>().unwrap_or(u64::MAX))
            }
        }
    }

    fn opt_bool(&self, key: &str, default: bool) -> Result<bool, Response> {
        match self.get(key) {
            None => Ok(default),
            Some(raw) => match raw.to_ascii_lowercase().as_str() {
                "true" | "1" | "yes" | "on" | "t" | "y" => Ok(true),
                "false" | "0" | "no" | "off" | "f" | "n" => Ok(false),
                _ => Err(invalid_params_resp()),
            },
        }
    }
}

fn json_error(status: StatusCode, detail: &str) -> Response {
    (status, Json(json!({ "detail": detail }))).into_response()
}

fn invalid_params_resp() -> Response {
    json_error(
        StatusCode::BAD_REQUEST,
        "Invalid tracking request parameters",
    )
}

fn invalid_scope_resp() -> Response {
    json_error(
        StatusCode::BAD_REQUEST,
        "Invalid organization, project or run id",
    )
}

fn not_found_resp() -> Response {
    json_error(StatusCode::NOT_FOUND, "Tracking run not found")
}

fn validate_scope(qp: &QueryParams, run_id: Option<&str>) -> Result<(String, String), Response> {
    let org_id = qp.req_str("org_id")?;
    let project_id = qp.req_str("project_id")?;
    if validate_run_id(&org_id).is_err() || validate_run_id(&project_id).is_err() {
        return Err(invalid_scope_resp());
    }
    if let Some(rid) = run_id {
        if validate_run_id(rid).is_err() {
            return Err(invalid_scope_resp());
        }
    }
    Ok((org_id, project_id))
}

fn map_phase2_result(res: Result<Option<Value>, IndexError>) -> Response {
    match res {
        Ok(Some(v)) => Json(v).into_response(),
        Ok(None) => not_found_resp(),
        Err(IndexError::Validation(_)) => invalid_params_resp(),
        Err(_) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Tracking index query failed",
        ),
    }
}

// =========================================================================
// Route Handlers (16 endpoints)
// =========================================================================

async fn health(State(state): State<AppState>) -> Response {
    let index = Arc::clone(&state.index);
    let store_root = state.store.root().to_owned();
    let res = tokio::task::spawn_blocking(move || index.scan_state()).await;
    match res {
        Ok(Ok((indexed_segments, last_scan_at))) => Json(json!({
            "status": "ok",
            "service": "eyvan-tracker",
            "store": store_root,
            "indexed_segments": indexed_segments,
            "last_scan_at": last_scan_at,
        }))
        .into_response(),
        _ => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Tracking index unavailable",
        ),
    }
}

async fn list_runs(State(state): State<AppState>, uri: Uri) -> Response {
    let qp = QueryParams::from_uri(&uri);
    let (org_id, project_id) = match validate_scope(&qp, None) {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    let status = qp.get("status").map(str::to_owned);
    let limit = match qp.opt_usize("limit", 200, 1, usize::MAX) {
        Ok(l) => l,
        Err(resp) => return resp,
    };
    let index = Arc::clone(&state.index);
    let res = tokio::task::spawn_blocking(move || {
        index.list_runs(&org_id, &project_id, status.as_deref(), limit)
    })
    .await;
    match res {
        Ok(Ok(runs)) => Json(json!({ "runs": runs })).into_response(),
        Ok(Err(IndexError::Validation(_))) => invalid_params_resp(),
        _ => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Tracking index query failed",
        ),
    }
}

async fn run_detail(
    State(state): State<AppState>,
    Path(run_id): Path<String>,
    uri: Uri,
) -> Response {
    let qp = QueryParams::from_uri(&uri);
    let (org_id, project_id) = match validate_scope(&qp, Some(&run_id)) {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    let index = Arc::clone(&state.index);
    let res =
        tokio::task::spawn_blocking(move || index.run_detail(&org_id, &project_id, &run_id)).await;
    match res {
        Ok(r) => map_phase2_result(r),
        Err(_) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Tracking index query failed",
        ),
    }
}

async fn series(State(state): State<AppState>, Path(run_id): Path<String>, uri: Uri) -> Response {
    let qp = QueryParams::from_uri(&uri);
    let (org_id, project_id) = match validate_scope(&qp, Some(&run_id)) {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    let keys = qp.get_all("key");
    if keys.is_empty() || keys.len() > 32 {
        return invalid_params_resp();
    }
    let x = qp.get("x").unwrap_or("step").to_owned();
    let points = match qp.opt_usize("points", 1000, 1, 5000) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let rank = match qp.opt_i64("rank", 0, 9999) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let include_replayed = match qp.opt_bool("include_replayed", false) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let index = Arc::clone(&state.index);
    let res = tokio::task::spawn_blocking(move || {
        index.series(
            &org_id,
            &project_id,
            &run_id,
            &keys,
            &x,
            points,
            rank,
            include_replayed,
        )
    })
    .await;
    match res {
        Ok(Ok(Some(v))) => Json(v).into_response(),
        Ok(Ok(None)) => not_found_resp(),
        Ok(Err(IndexError::Validation(_))) => json_error(
            StatusCode::BAD_REQUEST,
            "Invalid metric keys, axis or series parameters",
        ),
        _ => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Tracking index query failed",
        ),
    }
}

async fn histograms(
    State(state): State<AppState>,
    Path(run_id): Path<String>,
    uri: Uri,
) -> Response {
    let qp = QueryParams::from_uri(&uri);
    let (org_id, project_id) = match validate_scope(&qp, Some(&run_id)) {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    let key = match qp.req_str("key") {
        Ok(k) => k,
        Err(resp) => return resp,
    };
    let x = qp.get("x").unwrap_or("step").to_owned();
    let points = match qp.opt_usize("points", 200, 1, 1000) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let bins = match qp.opt_usize("bins", 64, 1, 256) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let rank = match qp.opt_i64("rank", 0, 9999) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let index = Arc::clone(&state.index);
    let res = tokio::task::spawn_blocking(move || {
        index.histograms(&org_id, &project_id, &run_id, &key, &x, points, bins, rank)
    })
    .await;
    match res {
        Ok(r) => map_phase2_result(r),
        Err(_) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Tracking index query failed",
        ),
    }
}

async fn episodes(State(state): State<AppState>, Path(run_id): Path<String>, uri: Uri) -> Response {
    let qp = QueryParams::from_uri(&uri);
    let (org_id, project_id) = match validate_scope(&qp, Some(&run_id)) {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    let kind = qp.get("kind").map(str::to_owned);
    let actor = match qp.opt_str_max("actor", 64) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let env = match qp.opt_str_max("env", 128) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let limit = match qp.opt_usize("limit", 100, 1, 1000) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let offset = match qp.opt_offset("offset") {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let include_replayed = match qp.opt_bool("include_replayed", false) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let index = Arc::clone(&state.index);
    let res = tokio::task::spawn_blocking(move || {
        index.episodes(
            &org_id,
            &project_id,
            &run_id,
            kind.as_deref(),
            actor.as_deref(),
            env.as_deref(),
            limit,
            offset,
            include_replayed,
        )
    })
    .await;
    match res {
        Ok(r) => map_phase2_result(r),
        Err(_) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Tracking index query failed",
        ),
    }
}

async fn episode_curve(
    State(state): State<AppState>,
    Path(run_id): Path<String>,
    uri: Uri,
) -> Response {
    let qp = QueryParams::from_uri(&uri);
    let (org_id, project_id) = match validate_scope(&qp, Some(&run_id)) {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    let metric = qp.get("metric").unwrap_or("return").to_owned();
    let kind = qp.get("kind").unwrap_or("train").to_owned();
    let x = qp.get("x").unwrap_or("step").to_owned();
    let points = match qp.opt_usize("points", 200, 1, 2000) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let env = match qp.opt_str_max("env", 128) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let actor = match qp.opt_str_max("actor", 64) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let index = Arc::clone(&state.index);
    let res = tokio::task::spawn_blocking(move || {
        index.episode_curve(
            &org_id,
            &project_id,
            &run_id,
            &metric,
            &kind,
            &x,
            points,
            env.as_deref(),
            actor.as_deref(),
        )
    })
    .await;
    match res {
        Ok(r) => map_phase2_result(r),
        Err(_) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Tracking index query failed",
        ),
    }
}

async fn episode_breakdown(
    State(state): State<AppState>,
    Path(run_id): Path<String>,
    uri: Uri,
) -> Response {
    let qp = QueryParams::from_uri(&uri);
    let (org_id, project_id) = match validate_scope(&qp, Some(&run_id)) {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    let kind = qp.get("kind").unwrap_or("train").to_owned();
    let last = match qp.opt_usize("last", 200, 1, 5000) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let index = Arc::clone(&state.index);
    let res = tokio::task::spawn_blocking(move || {
        index.episode_breakdown(&org_id, &project_id, &run_id, &kind, last)
    })
    .await;
    match res {
        Ok(r) => map_phase2_result(r),
        Err(_) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Tracking index query failed",
        ),
    }
}

async fn rollouts(State(state): State<AppState>, Path(run_id): Path<String>, uri: Uri) -> Response {
    let qp = QueryParams::from_uri(&uri);
    let (org_id, project_id) = match validate_scope(&qp, Some(&run_id)) {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    let kind = qp.get("kind").map(str::to_owned);
    let actor = match qp.opt_str_max("actor", 64) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let limit = match qp.opt_usize("limit", 50, 1, 500) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let offset = match qp.opt_offset("offset") {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let include_replayed = match qp.opt_bool("include_replayed", false) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let index = Arc::clone(&state.index);
    let (org_q, proj_q, run_q) = (org_id.clone(), project_id.clone(), run_id.clone());
    let db_res = tokio::task::spawn_blocking(move || {
        index.rollouts_db(
            &org_q,
            &proj_q,
            &run_q,
            kind.as_deref(),
            actor.as_deref(),
            limit,
            offset,
            include_replayed,
        )
    })
    .await;
    match db_res {
        Ok(Ok(Some(mut val))) => {
            annotate_availability(&mut val, &state.store, &org_id, &project_id, &run_id).await;
            Json(val).into_response()
        }
        Ok(other) => map_phase2_result(other),
        Err(_) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Tracking index query failed",
        ),
    }
}

async fn rollout_detail(
    State(state): State<AppState>,
    Path((run_id, rollout_id)): Path<(String, String)>,
    uri: Uri,
) -> Response {
    let qp = QueryParams::from_uri(&uri);
    let (org_id, project_id) = match validate_scope(&qp, Some(&run_id)) {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    let index = Arc::clone(&state.index);
    let (org_q, proj_q, run_q) = (org_id.clone(), project_id.clone(), run_id.clone());
    let db_res = tokio::task::spawn_blocking(move || {
        index.rollout_detail_db(&org_q, &proj_q, &run_q, &rollout_id)
    })
    .await;
    match db_res {
        Ok(Ok(Some(mut val))) => {
            annotate_availability(&mut val, &state.store, &org_id, &project_id, &run_id).await;
            Json(val).into_response()
        }
        Ok(other) => map_phase2_result(other),
        Err(_) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Tracking index query failed",
        ),
    }
}

async fn completions(
    State(state): State<AppState>,
    Path(run_id): Path<String>,
    uri: Uri,
) -> Response {
    let qp = QueryParams::from_uri(&uri);
    let (org_id, project_id) = match validate_scope(&qp, Some(&run_id)) {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    let step = match qp.opt_i64("step", 0, i64::MAX) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let limit = match qp.opt_usize("limit", 50, 1, 500) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let offset = match qp.opt_offset("offset") {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let sort = qp.get("sort").unwrap_or("recent").to_owned();
    let include_replayed = match qp.opt_bool("include_replayed", false) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let index = Arc::clone(&state.index);
    let res = tokio::task::spawn_blocking(move || {
        index.completions(
            &org_id,
            &project_id,
            &run_id,
            step,
            limit,
            offset,
            &sort,
            include_replayed,
        )
    })
    .await;
    match res {
        Ok(r) => map_phase2_result(r),
        Err(_) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Tracking index query failed",
        ),
    }
}

async fn completion_stats(
    State(state): State<AppState>,
    Path(run_id): Path<String>,
    uri: Uri,
) -> Response {
    let qp = QueryParams::from_uri(&uri);
    let (org_id, project_id) = match validate_scope(&qp, Some(&run_id)) {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    let points = match qp.opt_usize("points", 200, 1, 2000) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let index = Arc::clone(&state.index);
    let res = tokio::task::spawn_blocking(move || {
        index.completion_stats(&org_id, &project_id, &run_id, points)
    })
    .await;
    match res {
        Ok(r) => map_phase2_result(r),
        Err(_) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Tracking index query failed",
        ),
    }
}

async fn completion_detail(
    State(state): State<AppState>,
    Path((run_id, completion_id)): Path<(String, String)>,
    uri: Uri,
) -> Response {
    let qp = QueryParams::from_uri(&uri);
    let (org_id, project_id) = match validate_scope(&qp, Some(&run_id)) {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    let index = Arc::clone(&state.index);
    let res = tokio::task::spawn_blocking(move || {
        index.completion_detail(&org_id, &project_id, &run_id, &completion_id)
    })
    .await;
    match res {
        Ok(r) => map_phase2_result(r),
        Err(_) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Tracking index query failed",
        ),
    }
}

async fn tables(State(state): State<AppState>, Path(run_id): Path<String>, uri: Uri) -> Response {
    let qp = QueryParams::from_uri(&uri);
    let (org_id, project_id) = match validate_scope(&qp, Some(&run_id)) {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    let key = qp.get("key").map(str::to_owned);
    let step = match qp.opt_i64("step", 0, i64::MAX) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let index = Arc::clone(&state.index);
    let (org_q, proj_q, run_q) = (org_id.clone(), project_id.clone(), run_id.clone());
    let db_res = tokio::task::spawn_blocking(move || {
        index.tables_db(&org_q, &proj_q, &run_q, key.as_deref(), step)
    })
    .await;
    match db_res {
        Ok(Ok(Some(mut val))) => {
            annotate_availability(&mut val, &state.store, &org_id, &project_id, &run_id).await;
            Json(val).into_response()
        }
        Ok(other) => map_phase2_result(other),
        Err(_) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Tracking index query failed",
        ),
    }
}

async fn media(State(state): State<AppState>, Path(run_id): Path<String>, uri: Uri) -> Response {
    let qp = QueryParams::from_uri(&uri);
    let (org_id, project_id) = match validate_scope(&qp, Some(&run_id)) {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    let key = qp.get("key").map(str::to_owned);
    let limit = match qp.opt_usize("limit", 100, 1, 1000) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let offset = match qp.opt_offset("offset") {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let index = Arc::clone(&state.index);
    let (org_q, proj_q, run_q) = (org_id.clone(), project_id.clone(), run_id.clone());
    let db_res = tokio::task::spawn_blocking(move || {
        index.media_db(&org_q, &proj_q, &run_q, key.as_deref(), limit, offset)
    })
    .await;
    match db_res {
        Ok(Ok(Some(mut val))) => {
            annotate_availability(&mut val, &state.store, &org_id, &project_id, &run_id).await;
            Json(val).into_response()
        }
        Ok(other) => map_phase2_result(other),
        Err(_) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Tracking index query failed",
        ),
    }
}

async fn blob(
    State(state): State<AppState>,
    Path((run_id, sha256)): Path<(String, String)>,
    uri: Uri,
) -> Response {
    let qp = QueryParams::from_uri(&uri);
    let (org_id, project_id) = match validate_scope(&qp, Some(&run_id)) {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    if validate_sha256(&sha256).is_err() {
        return invalid_params_resp();
    }
    let index = Arc::clone(&state.index);
    let (org_q, proj_q, run_q, sha_q) = (
        org_id.clone(),
        project_id.clone(),
        run_id.clone(),
        sha256.clone(),
    );
    let ref_res =
        tokio::task::spawn_blocking(move || index.blob_reference(&org_q, &proj_q, &run_q, &sha_q))
            .await;
    let reference = match ref_res {
        Ok(Ok(r)) => r,
        Ok(Err(IndexError::Validation(_))) => return invalid_params_resp(),
        _ => {
            return json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Tracking index query failed",
            )
        }
    };
    match fetch_verified_blob(
        reference,
        &org_id,
        &project_id,
        &run_id,
        &sha256,
        &state.store,
    )
    .await
    {
        Ok(Some((data, content_type))) => {
            let ct_header = HeaderValue::from_str(&content_type)
                .unwrap_or_else(|_| HeaderValue::from_static("application/octet-stream"));
            (
                StatusCode::OK,
                [
                    (header::CONTENT_TYPE, ct_header),
                    (
                        header::X_CONTENT_TYPE_OPTIONS,
                        HeaderValue::from_static("nosniff"),
                    ),
                    (
                        header::CONTENT_SECURITY_POLICY,
                        HeaderValue::from_static("default-src 'none'; sandbox"),
                    ),
                    (
                        header::CACHE_CONTROL,
                        HeaderValue::from_static("private, max-age=31536000, immutable"),
                    ),
                    (
                        header::CONTENT_DISPOSITION,
                        HeaderValue::from_static("inline"),
                    ),
                ],
                data,
            )
                .into_response()
        }
        Ok(None) => json_error(StatusCode::NOT_FOUND, "blob not available"),
        Err(IndexError::Validation(_)) => invalid_params_resp(),
        Err(IndexError::BlobIntegrity(_)) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "blob integrity check failed",
        ),
        Err(IndexError::Store(_)) => {
            json_error(StatusCode::BAD_GATEWAY, "Tracking blob store unavailable")
        }
        Err(IndexError::Db(_)) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Tracking index query failed",
        ),
    }
}
