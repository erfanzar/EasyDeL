// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Axum 0.8 HTTP API for `eyvan-tracker` (all 16 routes under `/api/v1/tracking/*`).

use std::sync::Arc;

use axum::body::Body;
use axum::extract::{Path, Request, State};
use axum::http::header::{self, HeaderName, HeaderValue};
use axum::http::{StatusCode, Uri};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use eyvan_common::auth::BearerAuthenticator;
use eyvan_common::http::JsonError;
use percent_encoding::{utf8_percent_encode, AsciiSet};
use serde_json::{json, Value};
use tower_http::compression::predicate::SizeAbove;
use tower_http::compression::CompressionLayer;

use crate::format::{validate_run_id, validate_sha256};
use crate::index::{
    annotate_availability, fetch_verified_blob, IndexError, Page, RunScope, TrackingIndex,
};
use crate::store::TrackingStore;

const BASE: &str = "/api/v1/tracking";
const BAD_PARAMS: &str = "Invalid tracking request parameters";
const HEADER_QUOTE_SET: &AsciiSet = &percent_encoding::NON_ALPHANUMERIC
    .remove(b'@')
    .remove(b'.')
    .remove(b'_')
    .remove(b'-')
    .remove(b'~');

#[derive(Clone)]
pub struct AppState {
    pub store: TrackingStore,
    pub index: Arc<TrackingIndex>,
    authenticator: Option<BearerAuthenticator>,
}

impl AppState {
    pub fn new(store: TrackingStore, index: Arc<TrackingIndex>, token: Option<String>) -> Self {
        let authenticator = token
            .filter(|t| !t.is_empty())
            .and_then(|t| BearerAuthenticator::new(&t).ok());
        Self {
            store,
            index,
            authenticator,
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

async fn require_bearer_auth(
    State(state): State<AppState>,
    request: Request<Body>,
    next: Next,
) -> Response {
    if state
        .authenticator
        .as_ref()
        .is_some_and(|a| !a.verify_bearer_header_ci(request.headers()))
    {
        return (
            StatusCode::UNAUTHORIZED,
            [(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"))],
            Json(json!({"detail": "Bearer token required"})),
        )
            .into_response();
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
    let Some(run_raw) = path
        .strip_prefix("/api/v1/tracking/runs/")
        .or_else(|| path.strip_prefix("/runs/"))
        .and_then(|rest| rest.split('/').next())
        .filter(|s| !s.is_empty())
    else {
        return response;
    };
    let qp = QueryParams::parse(&query);
    let (Some(org), Some(proj)) = (
        qp.get("org_id").filter(|s| !s.is_empty()),
        qp.get("project_id").filter(|s| !s.is_empty()),
    ) else {
        return response;
    };
    let run = percent_encoding::percent_decode_str(run_raw)
        .decode_utf8_lossy()
        .into_owned();
    let idx = Arc::clone(&state.index);
    let o = org.to_owned();
    let p = proj.to_owned();
    let meta = tokio::task::spawn_blocking(move || idx.run_access_metadata(RunScope(&o, &p, &run)))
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
        let enc = |opt: Option<&str>| {
            opt.filter(|s| !s.is_empty())
                .map(|s| utf8_percent_encode(s, HEADER_QUOTE_SET).to_string())
                .unwrap_or_default()
        };
        for (name, val) in [
            ("x-eyvan-run-visibility", vis),
            ("x-eyvan-run-owner", enc(meta.owner.as_deref())),
            ("x-eyvan-workload-id", enc(meta.workload_id.as_deref())),
        ] {
            if let Ok(hv) = HeaderValue::from_str(&val) {
                response
                    .headers_mut()
                    .insert(HeaderName::from_static(name), hv);
            }
        }
    }
    response
}

struct QueryParams(Vec<(String, String)>);

impl QueryParams {
    fn parse(raw: &str) -> Self {
        Self(
            form_urlencoded::parse(raw.as_bytes())
                .map(|(k, v)| (k.into_owned(), v.into_owned()))
                .collect(),
        )
    }

    fn scoped(uri: &Uri, run_id: Option<&str>) -> Result<(Self, String, String), Response> {
        let qp = Self::parse(uri.query().unwrap_or(""));
        let org = qp.req_str("org_id")?;
        let proj = qp.req_str("project_id")?;
        if validate_run_id(&org).is_err()
            || validate_run_id(&proj).is_err()
            || run_id.is_some_and(|r| validate_run_id(r).is_err())
        {
            return Err(json_error(
                StatusCode::BAD_REQUEST,
                "Invalid organization, project or run id",
            ));
        }
        Ok((qp, org, proj))
    }

    fn get(&self, key: &str) -> Option<&str> {
        self.0
            .iter()
            .rev()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    fn get_all(&self, key: &str) -> Vec<String> {
        self.0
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

    fn opt_str(&self, key: &str) -> Option<String> {
        self.get(key).map(str::to_owned)
    }

    fn str_or(&self, key: &str, default: &str) -> String {
        self.get(key).unwrap_or(default).to_owned()
    }

    fn opt_str_max(&self, key: &str, max_chars: usize) -> Result<Option<String>, Response> {
        match self.get(key) {
            None => Ok(None),
            Some(s) if s.chars().count() <= max_chars => Ok(Some(s.to_owned())),
            Some(_) => Err(invalid_params_resp()),
        }
    }

    fn opt_int(&self, key: &str, min: i128, max: i128) -> Result<Option<i128>, Response> {
        let Some(raw) = self.get(key) else {
            return Ok(None);
        };
        let p: i128 = raw.parse().map_err(|_| invalid_params_resp())?;
        if p < min || p > max {
            Err(invalid_params_resp())
        } else {
            Ok(Some(p))
        }
    }

    fn opt_usize(
        &self,
        key: &str,
        default: usize,
        min: usize,
        max: usize,
    ) -> Result<usize, Response> {
        Ok(self
            .opt_int(key, min as i128, max as i128)?
            .map_or(default, |v| v as usize))
    }

    fn opt_i64(&self, key: &str, min: i64, max: i64) -> Result<Option<i64>, Response> {
        Ok(self
            .opt_int(key, i128::from(min), i128::from(max))?
            .map(|v| v as i64))
    }

    fn opt_offset(&self, key: &str) -> Result<u64, Response> {
        match self.get(key) {
            None => Ok(0),
            Some(raw) if !raw.is_empty() && raw.bytes().all(|b| b.is_ascii_digit()) => {
                Ok(raw.parse().unwrap_or(u64::MAX))
            }
            Some(_) => Err(invalid_params_resp()),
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

    fn page(&self, def_lim: usize, max_lim: usize, with_replayed: bool) -> Result<Page, Response> {
        Ok(Page {
            limit: self.opt_usize("limit", def_lim, 1, max_lim)?,
            offset: self.opt_offset("offset")?,
            include_replayed: if with_replayed {
                self.opt_bool("include_replayed", false)?
            } else {
                false
            },
        })
    }
}

fn json_error(status: StatusCode, detail: &str) -> Response {
    JsonError::new(status, detail, None).into_response()
}

fn invalid_params_resp() -> Response {
    json_error(StatusCode::BAD_REQUEST, BAD_PARAMS)
}

fn query_failed_resp() -> Response {
    json_error(
        StatusCode::INTERNAL_SERVER_ERROR,
        "Tracking index query failed",
    )
}

fn map_opt_result(res: Result<Option<Value>, IndexError>, bad_msg: &str) -> Response {
    match res {
        Ok(Some(v)) => Json(v).into_response(),
        Ok(None) => json_error(StatusCode::NOT_FOUND, "Tracking run not found"),
        Err(IndexError::Validation(_)) => json_error(StatusCode::BAD_REQUEST, bad_msg),
        Err(_) => query_failed_resp(),
    }
}

async fn run_scoped<F>(
    st: &AppState,
    org: String,
    proj: String,
    run: String,
    annotate: bool,
    bad_msg: &str,
    f: F,
) -> Result<Response, Response>
where
    F: FnOnce(&TrackingIndex, RunScope<'_>) -> Result<Option<Value>, IndexError> + Send + 'static,
{
    let idx = Arc::clone(&st.index);
    let o = org.clone();
    let p = proj.clone();
    let r = run.clone();
    Ok(
        match tokio::task::spawn_blocking(move || f(&idx, RunScope(&o, &p, &r))).await {
            Ok(Ok(Some(mut val))) => {
                if annotate {
                    annotate_availability(&mut val, &st.store, RunScope(&org, &proj, &run)).await;
                }
                Json(val).into_response()
            }
            Ok(other) => map_opt_result(other, bad_msg),
            Err(_) => query_failed_resp(),
        },
    )
}

async fn health(State(st): State<AppState>) -> Response {
    let idx = Arc::clone(&st.index);
    let root = st.store.root().to_owned();
    match tokio::task::spawn_blocking(move || idx.scan_state()).await {
        Ok(Ok((segs, last))) => Json(json!({
            "status": "ok", "service": "eyvan-tracker", "store": root,
            "indexed_segments": segs, "last_scan_at": last,
        }))
        .into_response(),
        _ => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Tracking index unavailable",
        ),
    }
}

async fn list_runs(State(st): State<AppState>, uri: Uri) -> Result<Response, Response> {
    let (qp, org, proj) = QueryParams::scoped(&uri, None)?;
    let status = qp.opt_str("status");
    let limit = qp.opt_usize("limit", 200, 1, usize::MAX)?;
    let idx = Arc::clone(&st.index);
    Ok(
        match tokio::task::spawn_blocking(move || {
            idx.list_runs(&org, &proj, status.as_deref(), limit)
        })
        .await
        {
            Ok(Ok(runs)) => Json(json!({ "runs": runs })).into_response(),
            Ok(Err(IndexError::Validation(_))) => invalid_params_resp(),
            _ => query_failed_resp(),
        },
    )
}

async fn run_detail(
    State(st): State<AppState>,
    Path(run): Path<String>,
    uri: Uri,
) -> Result<Response, Response> {
    let (_, org, proj) = QueryParams::scoped(&uri, Some(&run))?;
    run_scoped(&st, org, proj, run, false, BAD_PARAMS, |i, s| {
        i.run_detail(s)
    })
    .await
}

async fn series(
    State(st): State<AppState>,
    Path(run): Path<String>,
    uri: Uri,
) -> Result<Response, Response> {
    let (qp, org, proj) = QueryParams::scoped(&uri, Some(&run))?;
    let keys = qp.get_all("key");
    if keys.is_empty() || keys.len() > 32 {
        return Err(invalid_params_resp());
    }
    let x = qp.str_or("x", "step");
    let pts = qp.opt_usize("points", 1000, 1, 5000)?;
    let rk = qp.opt_i64("rank", 0, 9999)?;
    let inc = qp.opt_bool("include_replayed", false)?;
    let msg = "Invalid metric keys, axis or series parameters";
    run_scoped(&st, org, proj, run, false, msg, move |i, s| {
        i.series(s, &keys, &x, pts, rk, inc)
    })
    .await
}

async fn histograms(
    State(st): State<AppState>,
    Path(run): Path<String>,
    uri: Uri,
) -> Result<Response, Response> {
    let (qp, org, proj) = QueryParams::scoped(&uri, Some(&run))?;
    let key = qp.req_str("key")?;
    let x = qp.str_or("x", "step");
    let pts = qp.opt_usize("points", 200, 1, 1000)?;
    let bins = qp.opt_usize("bins", 64, 1, 256)?;
    let rk = qp.opt_i64("rank", 0, 9999)?;
    run_scoped(&st, org, proj, run, false, BAD_PARAMS, move |i, s| {
        i.histograms(s, &key, &x, pts, bins, rk)
    })
    .await
}

async fn episodes(
    State(st): State<AppState>,
    Path(run): Path<String>,
    uri: Uri,
) -> Result<Response, Response> {
    let (qp, org, proj) = QueryParams::scoped(&uri, Some(&run))?;
    let kind = qp.opt_str("kind");
    let actor = qp.opt_str_max("actor", 64)?;
    let env = qp.opt_str_max("env", 128)?;
    let page = qp.page(100, 1000, true)?;
    run_scoped(&st, org, proj, run, false, BAD_PARAMS, move |i, s| {
        i.episodes(s, kind.as_deref(), actor.as_deref(), env.as_deref(), page)
    })
    .await
}

async fn episode_curve(
    State(st): State<AppState>,
    Path(run): Path<String>,
    uri: Uri,
) -> Result<Response, Response> {
    let (qp, org, proj) = QueryParams::scoped(&uri, Some(&run))?;
    let metric = qp.str_or("metric", "return");
    let kind = qp.str_or("kind", "train");
    let x = qp.str_or("x", "step");
    let pts = qp.opt_usize("points", 200, 1, 2000)?;
    let env = qp.opt_str_max("env", 128)?;
    let actor = qp.opt_str_max("actor", 64)?;
    run_scoped(&st, org, proj, run, false, BAD_PARAMS, move |i, s| {
        i.episode_curve(s, &metric, &kind, &x, pts, env.as_deref(), actor.as_deref())
    })
    .await
}

async fn episode_breakdown(
    State(st): State<AppState>,
    Path(run): Path<String>,
    uri: Uri,
) -> Result<Response, Response> {
    let (qp, org, proj) = QueryParams::scoped(&uri, Some(&run))?;
    let kind = qp.str_or("kind", "train");
    let last = qp.opt_usize("last", 200, 1, 5000)?;
    run_scoped(&st, org, proj, run, false, BAD_PARAMS, move |i, s| {
        i.episode_breakdown(s, &kind, last)
    })
    .await
}

async fn rollouts(
    State(st): State<AppState>,
    Path(run): Path<String>,
    uri: Uri,
) -> Result<Response, Response> {
    let (qp, org, proj) = QueryParams::scoped(&uri, Some(&run))?;
    let kind = qp.opt_str("kind");
    let actor = qp.opt_str_max("actor", 64)?;
    let page = qp.page(50, 500, true)?;
    run_scoped(&st, org, proj, run, true, BAD_PARAMS, move |i, s| {
        i.rollouts_db(s, kind.as_deref(), actor.as_deref(), page)
    })
    .await
}

async fn rollout_detail(
    State(st): State<AppState>,
    Path((run, rid)): Path<(String, String)>,
    uri: Uri,
) -> Result<Response, Response> {
    let (_, org, proj) = QueryParams::scoped(&uri, Some(&run))?;
    run_scoped(&st, org, proj, run, true, BAD_PARAMS, move |i, s| {
        i.rollout_detail_db(s, &rid)
    })
    .await
}

async fn completions(
    State(st): State<AppState>,
    Path(run): Path<String>,
    uri: Uri,
) -> Result<Response, Response> {
    let (qp, org, proj) = QueryParams::scoped(&uri, Some(&run))?;
    let step = qp.opt_i64("step", 0, i64::MAX)?;
    let sort = qp.str_or("sort", "recent");
    let page = qp.page(50, 500, true)?;
    run_scoped(&st, org, proj, run, false, BAD_PARAMS, move |i, s| {
        i.completions(s, step, &sort, page)
    })
    .await
}

async fn completion_stats(
    State(st): State<AppState>,
    Path(run): Path<String>,
    uri: Uri,
) -> Result<Response, Response> {
    let (qp, org, proj) = QueryParams::scoped(&uri, Some(&run))?;
    let pts = qp.opt_usize("points", 200, 1, 2000)?;
    run_scoped(&st, org, proj, run, false, BAD_PARAMS, move |i, s| {
        i.completion_stats(s, pts)
    })
    .await
}

async fn completion_detail(
    State(st): State<AppState>,
    Path((run, cid)): Path<(String, String)>,
    uri: Uri,
) -> Result<Response, Response> {
    let (_, org, proj) = QueryParams::scoped(&uri, Some(&run))?;
    run_scoped(&st, org, proj, run, false, BAD_PARAMS, move |i, s| {
        i.completion_detail(s, &cid)
    })
    .await
}

async fn tables(
    State(st): State<AppState>,
    Path(run): Path<String>,
    uri: Uri,
) -> Result<Response, Response> {
    let (qp, org, proj) = QueryParams::scoped(&uri, Some(&run))?;
    let key = qp.opt_str("key");
    let step = qp.opt_i64("step", 0, i64::MAX)?;
    run_scoped(&st, org, proj, run, true, BAD_PARAMS, move |i, s| {
        i.tables_db(s, key.as_deref(), step)
    })
    .await
}

async fn media(
    State(st): State<AppState>,
    Path(run): Path<String>,
    uri: Uri,
) -> Result<Response, Response> {
    let (qp, org, proj) = QueryParams::scoped(&uri, Some(&run))?;
    let key = qp.opt_str("key");
    let page = qp.page(100, 1000, false)?;
    run_scoped(&st, org, proj, run, true, BAD_PARAMS, move |i, s| {
        i.media_db(s, key.as_deref(), page)
    })
    .await
}

async fn blob(
    State(st): State<AppState>,
    Path((run, sha256)): Path<(String, String)>,
    uri: Uri,
) -> Result<Response, Response> {
    let (_, org, proj) = QueryParams::scoped(&uri, Some(&run))?;
    if validate_sha256(&sha256).is_err() {
        return Err(invalid_params_resp());
    }
    let idx = Arc::clone(&st.index);
    let o = org.clone();
    let p = proj.clone();
    let r = run.clone();
    let s = sha256.clone();
    let reference =
        match tokio::task::spawn_blocking(move || idx.blob_reference(RunScope(&o, &p, &r), &s))
            .await
        {
            Ok(Ok(r)) => r,
            Ok(Err(IndexError::Validation(_))) => return Err(invalid_params_resp()),
            _ => return Err(query_failed_resp()),
        };
    Ok(
        match fetch_verified_blob(reference, RunScope(&org, &proj, &run), &sha256, &st.store).await
        {
            Ok(Some((data, content_type))) => {
                let ct = HeaderValue::from_str(&content_type)
                    .unwrap_or_else(|_| HeaderValue::from_static("application/octet-stream"));
                (
                    StatusCode::OK,
                    [
                        (header::CONTENT_TYPE, ct),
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
            Err(IndexError::Db(_)) => query_failed_resp(),
        },
    )
}
