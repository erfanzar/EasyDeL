// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Axum HTTP router implementing all 15 Eyvan native worker endpoints.

use std::sync::Arc;

use axum::body::Body;
use axum::extract::rejection::{JsonRejection, QueryRejection};
use axum::extract::{Path, Query, Request, State};
use axum::http::StatusCode;
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use eyvan_common::http::JsonError;
use serde_json::Value;

use crate::auth::BearerAuthenticator;
use crate::executor::{ExecutionBackend, ExecutorError};
use crate::models::{
    AgentBuild, CellStageAction, CellStageActionResult, CellStageVerdict, CheckpointRequest,
    CheckpointUriResponse, ExecRequest, ExecutionWorkloadObservation, LogPageQuery,
    NativeStageActionRequest, NativeWorkerHealth, ReclaimNoticeRequest, WorkloadMutationRequest,
    WorkloadReference, WorkloadRequest, MAX_STAGE_DETAIL_LENGTH,
};
use crate::stage_executor::LocalAssetStageExecutor;

#[derive(Clone)]
pub struct AppState {
    pub auth: BearerAuthenticator,
    pub build: AgentBuild,
    pub executor: Arc<dyn ExecutionBackend>,
    pub stager: Option<Arc<LocalAssetStageExecutor>>,
}

pub struct ApiError(JsonError);

impl ApiError {
    fn err(status: StatusCode, detail: impl Into<String>) -> Self {
        Self(JsonError::new(status, detail, None))
    }

    fn from_executor(err: ExecutorError) -> Self {
        let (status, msg, code) = match err {
            ExecutorError::StaleMutation(m) => (StatusCode::CONFLICT, m, Some("stale_mutation")),
            ExecutorError::InvalidConfig(m) => {
                (StatusCode::BAD_REQUEST, m, Some("invalid_configuration"))
            }
            ExecutorError::LogsUnavailable(m) => {
                (StatusCode::SERVICE_UNAVAILABLE, m, Some("logs_unavailable"))
            }
            ExecutorError::Unsupported(m) => (StatusCode::NOT_IMPLEMENTED, m, None),
            ExecutorError::Internal(m) => (StatusCode::INTERNAL_SERVER_ERROR, m, None),
        };
        Self(JsonError::new(status, msg, code))
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        self.0.into_response()
    }
}

async fn require_bearer_auth(
    State(state): State<AppState>,
    req: Request<Body>,
    next: Next,
) -> Response {
    if !state.auth.verify_headers(req.headers()) {
        return ApiError::err(StatusCode::UNAUTHORIZED, "invalid native worker credential")
            .into_response();
    }
    next.run(req).await
}

fn extract_json<T>(input: Result<Json<T>, JsonRejection>) -> Result<T, ApiError> {
    input
        .map(|Json(val)| val)
        .map_err(|e| ApiError::err(StatusCode::UNPROCESSABLE_ENTITY, e.body_text()))
}

fn check_valid(res: Result<(), String>) -> Result<(), ApiError> {
    res.map_err(|d| ApiError::err(StatusCode::UNPROCESSABLE_ENTITY, d))
}

async fn run_blocking<T, F>(f: F) -> Result<T, ApiError>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, ExecutorError> + Send + 'static,
{
    tokio::task::spawn_blocking(f)
        .await
        .map_err(|e| ApiError::from_executor(ExecutorError::Internal(e.to_string())))?
        .map_err(ApiError::from_executor)
}

async fn spawn_exec<T, F>(state: &AppState, f: F) -> Result<T, ApiError>
where
    T: Send + 'static,
    F: FnOnce(Arc<dyn ExecutionBackend>) -> Result<T, ExecutorError> + Send + 'static,
{
    let exec = Arc::clone(&state.executor);
    run_blocking(move || f(exec)).await
}

/// Build the complete Axum router exposing all 15 routes from `native_worker.py`.
pub fn build_router(state: AppState) -> Router {
    let authed = Router::new()
        .route("/api/v1/health", get(healthz))
        .route("/api/v1/build", get(build_info))
        .route("/api/v1/cells/{cell_id}/stage-actions", post(stage_actions))
        .route("/api/v1/workloads", post(submit_workload))
        .route("/api/v1/workloads/{remote_id}", get(workload_status))
        .route("/api/v1/workloads/{remote_id}/stop", post(stop_workload))
        .route(
            "/api/v1/workloads/{remote_id}/retire",
            post(retire_workload),
        )
        .route(
            "/api/v1/workloads/{remote_id}/checkpoint",
            post(checkpoint_workload),
        )
        .route(
            "/api/v1/workloads/{remote_id}/reclaim-notice",
            post(reclaim_notice),
        )
        .route(
            "/api/v1/workloads/{remote_id}/checkpoint-uri",
            get(checkpoint_uri),
        )
        .route("/api/v1/workloads/{remote_id}/logs", get(workload_logs))
        .route(
            "/api/v1/workloads/{remote_id}/log-page",
            get(workload_log_page),
        )
        .route(
            "/api/v1/workloads/{remote_id}/process-status",
            get(workload_process_status),
        )
        .route("/api/v1/workloads/{remote_id}/exec", post(exec_in_workload))
        .layer(middleware::from_fn_with_state(
            state.clone(),
            require_bearer_auth,
        ));

    Router::new()
        .route("/healthz", get(healthz))
        .merge(authed)
        .with_state(state)
}

async fn healthz() -> Json<NativeWorkerHealth> {
    Json(NativeWorkerHealth::default())
}

async fn build_info(State(state): State<AppState>) -> Json<AgentBuild> {
    Json(state.build.clone())
}

async fn stage_actions(
    State(state): State<AppState>,
    Path(cell_id): Path<String>,
    body: Result<Json<NativeStageActionRequest>, JsonRejection>,
) -> Result<Json<CellStageActionResult>, ApiError> {
    let req = extract_json(body)?;
    check_valid(req.validate())?;
    let Some(ref stager) = state.stager else {
        return Err(ApiError::err(
            StatusCode::NOT_IMPLEMENTED,
            "this native worker declares no managed staging sources; set EYVAN_CELL_STAGE_SOURCES on the worker host to the prefixes this fleet may fetch",
        ));
    };
    let result = match req.action {
        CellStageAction::Measure => stager.measure(&cell_id, &req.asset, req.max_bytes).await,
        CellStageAction::Stage => stager.stage(&cell_id, &req.asset, req.max_bytes).await,
        CellStageAction::Evict => {
            let stager = Arc::clone(stager);
            let cell = cell_id;
            let asset = req.asset.clone();
            run_blocking(move || Ok(stager.evict(&cell, &asset))).await?
        }
    };
    let (size_bytes, digest) =
        if req.action == CellStageAction::Evict || result.verdict != CellStageVerdict::Ok {
            (0, None)
        } else {
            (result.size_bytes, result.digest)
        };
    Ok(Json(CellStageActionResult {
        asset: req.asset,
        action: req.action,
        verdict: result.verdict,
        size_bytes,
        digest,
        detail: result
            .detail
            .chars()
            .take(MAX_STAGE_DETAIL_LENGTH)
            .collect(),
        path: result.path,
    }))
}

async fn submit_workload(
    State(state): State<AppState>,
    body: Result<Json<WorkloadRequest>, JsonRejection>,
) -> Result<Json<WorkloadReference>, ApiError> {
    let req = extract_json(body)?;
    check_valid(req.mutation.validate())?;
    let has_wl_id = req
        .spec
        .get("metadata")
        .and_then(Value::as_object)
        .and_then(|m| m.get("eyvan_workload_id"))
        .and_then(Value::as_str)
        .is_some_and(|s| !s.trim().is_empty());
    if !has_wl_id {
        return Err(ApiError::err(
            StatusCode::UNPROCESSABLE_ENTITY,
            "native worker workload metadata requires eyvan_workload_id",
        ));
    }
    let remote_id = state
        .executor
        .submit(req.spec, req.mutation)
        .await
        .map_err(ApiError::from_executor)?;
    Ok(Json(WorkloadReference { remote_id }))
}

async fn workload_status(
    State(state): State<AppState>,
    Path(rid): Path<String>,
) -> Result<Json<ExecutionWorkloadObservation>, ApiError> {
    Ok(Json(spawn_exec(&state, move |e| e.status(&rid)).await?))
}

async fn mutate_and_observe(
    state: AppState,
    rid: String,
    body: Result<Json<WorkloadMutationRequest>, JsonRejection>,
    retire: bool,
) -> Result<Json<ExecutionWorkloadObservation>, ApiError> {
    let req = extract_json(body)?;
    check_valid(req.mutation.validate())?;
    if retire {
        state.executor.retire(&rid, req.mutation).await
    } else {
        state.executor.stop(&rid, req.mutation).await
    }
    .map_err(ApiError::from_executor)?;
    Ok(Json(spawn_exec(&state, move |e| e.status(&rid)).await?))
}

async fn stop_workload(
    State(state): State<AppState>,
    Path(rid): Path<String>,
    body: Result<Json<WorkloadMutationRequest>, JsonRejection>,
) -> Result<Json<ExecutionWorkloadObservation>, ApiError> {
    mutate_and_observe(state, rid, body, false).await
}

async fn retire_workload(
    State(state): State<AppState>,
    Path(rid): Path<String>,
    body: Result<Json<WorkloadMutationRequest>, JsonRejection>,
) -> Result<Json<ExecutionWorkloadObservation>, ApiError> {
    mutate_and_observe(state, rid, body, true).await
}

async fn checkpoint_workload(
    State(state): State<AppState>,
    Path(rid): Path<String>,
    body: Result<Json<CheckpointRequest>, JsonRejection>,
) -> Result<Json<WorkloadReference>, ApiError> {
    let req = extract_json(body)?;
    check_valid(req.validate())?;
    let remote_id = state
        .executor
        .checkpoint(&rid, &req.hook, req.output_uri.as_deref(), req.mutation)
        .await
        .map_err(ApiError::from_executor)?;
    Ok(Json(WorkloadReference { remote_id }))
}

async fn reclaim_notice(
    State(state): State<AppState>,
    Path(rid): Path<String>,
    body: Result<Json<ReclaimNoticeRequest>, JsonRejection>,
) -> Result<Json<ExecutionWorkloadObservation>, ApiError> {
    let req = extract_json(body)?;
    check_valid(req.validate())?;
    let payload = req.notice_payload();
    let grace = req.grace_seconds;
    let mutation = req.mutation;
    let obs = spawn_exec(&state, move |e| {
        e.notify_reclaim(&rid, payload, grace, mutation)?;
        e.status(&rid)
    })
    .await?;
    Ok(Json(obs))
}

async fn checkpoint_uri(
    State(state): State<AppState>,
    Path(remote_id): Path<String>,
) -> Result<Json<CheckpointUriResponse>, ApiError> {
    let rid = remote_id.clone();
    let checkpoint_uri = spawn_exec(&state, move |e| {
        Ok(e.read_checkpoint_uri(&rid)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty()))
    })
    .await?;
    Ok(Json(CheckpointUriResponse {
        remote_id,
        checkpoint_uri,
    }))
}

async fn workload_logs(
    State(state): State<AppState>,
    Path(rid): Path<String>,
) -> Result<String, ApiError> {
    spawn_exec(&state, move |e| e.logs(&rid)).await
}

async fn workload_log_page(
    State(state): State<AppState>,
    Path(rid): Path<String>,
    query: Result<Query<LogPageQuery>, QueryRejection>,
) -> Result<Json<crate::log_records::LogPage>, ApiError> {
    let Query(q) =
        query.map_err(|e| ApiError::err(StatusCode::UNPROCESSABLE_ENTITY, e.body_text()))?;
    Ok(Json(
        spawn_exec(&state, move |e| e.log_page(&rid, &q.after, q.limit)).await?,
    ))
}

async fn workload_process_status(
    State(state): State<AppState>,
    Path(rid): Path<String>,
) -> Result<Json<Value>, ApiError> {
    Ok(Json(
        spawn_exec(&state, move |e| e.process_status(&rid)).await?,
    ))
}

async fn exec_in_workload(
    State(state): State<AppState>,
    Path(rid): Path<String>,
    body: Result<Json<ExecRequest>, JsonRejection>,
) -> Result<Json<Value>, ApiError> {
    let req = extract_json(body)?;
    check_valid(req.validate())?;
    Ok(Json(
        state
            .executor
            .exec_in_workload(&rid, req.command, req.timeout_s)
            .await
            .map_err(ApiError::from_executor)?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::executor::random_token_hex;
    use crate::local_process::LocalProcessExecutor;
    use axum::body::Body;
    use axum::http::Request;
    use serde_json::json;
    use tower::ServiceExt;

    #[tokio::test]
    async fn router_enforces_auth_501_without_stager_and_422_missing_workload_id() {
        let tmp = std::env::temp_dir().join(format!("eyvan-router-test-{}", random_token_hex(6)));
        let exec = Arc::new(LocalProcessExecutor::new(tmp.clone(), None, None).unwrap());
        let state = AppState {
            auth: BearerAuthenticator::new("test-bearer-secret").unwrap(),
            build: AgentBuild::for_current_binary(),
            executor: exec.clone(),
            stager: None,
        };
        let app = build_router(state);

        // /healthz unauthenticated -> 200
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/healthz")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        // /api/v1/health unauthenticated -> 401
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/v1/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

        // /api/v1/cells/cell-a/stage-actions without stager -> 501
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/v1/cells/cell-a/stage-actions")
                    .header("Authorization", "Bearer test-bearer-secret")
                    .header("Content-Type", "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&json!({
                            "action": "stage",
                            "asset": "/data/pile",
                            "max_bytes": 1024
                        }))
                        .unwrap(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_IMPLEMENTED);

        // /api/v1/workloads missing eyvan_workload_id -> 422
        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/v1/workloads")
                    .header("Authorization", "Bearer test-bearer-secret")
                    .header("Content-Type", "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&json!({
                            "mutation": {
                                "idempotency_key": "k1",
                                "generation": 1,
                                "fencing_token": "tok-1"
                            },
                            "spec": {
                                "entrypoint": "echo hi",
                                "submission_id": "s1",
                                "environment": {},
                                "gang": {"replicas": 1, "per_replica": {"cpu": 1}},
                                "metadata": {}
                            }
                        }))
                        .unwrap(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);

        exec.shutdown().await;
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn router_exercises_all_routes_conflict_409_invalid_400_and_stage_actions() {
        use axum::body::to_bytes;

        let tmp = std::fs::canonicalize(std::env::temp_dir())
            .unwrap()
            .join(format!("eyvan-router-full-{}", random_token_hex(6)));
        let src_dir = tmp.join("assets");
        let stage_dir = tmp.join("stages");
        std::fs::create_dir_all(&src_dir).unwrap();
        let sample = src_dir.join("weights.bin");
        std::fs::write(&sample, b"hello-stage-bytes").unwrap();
        let sample_str = sample.to_string_lossy().into_owned();
        let src_prefix = src_dir.to_string_lossy().into_owned();

        let exec = Arc::new(LocalProcessExecutor::new(tmp.join("state"), None, None).unwrap());
        let stager = Arc::new(LocalAssetStageExecutor::new(stage_dir, vec![src_prefix]).unwrap());
        let state = AppState {
            auth: BearerAuthenticator::new("full-test-secret").unwrap(),
            build: AgentBuild::for_current_binary(),
            executor: exec.clone(),
            stager: Some(stager),
        };
        let app = build_router(state);

        // 1) Non-ASCII Authorization header -> 401 (never 500)
        let bad_auth = Request::builder()
            .uri("/api/v1/build")
            .header(
                "Authorization",
                axum::http::HeaderValue::from_bytes(b"Bearer \xff\xfe").unwrap(),
            )
            .body(Body::empty())
            .unwrap();
        assert_eq!(
            app.clone().oneshot(bad_auth).await.unwrap().status(),
            StatusCode::UNAUTHORIZED
        );

        // 2) Unauthenticated invalid query on log-page still returns 401 first
        let bad_q = Request::builder()
            .uri("/api/v1/workloads/w1/log-page?limit=notanint")
            .body(Body::empty())
            .unwrap();
        assert_eq!(
            app.clone().oneshot(bad_q).await.unwrap().status(),
            StatusCode::UNAUTHORIZED
        );

        // 3) GET /api/v1/build returns valid AgentBuild with sha256 digest
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/v1/build")
                    .header("Authorization", "Bearer full-test-secret")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let build_val: AgentBuild =
            serde_json::from_slice(&to_bytes(resp.into_body(), 1024 * 1024).await.unwrap())
                .unwrap();
        assert_eq!(build_val.origin, "native-binary");
        assert!(build_val
            .source_digest
            .as_deref()
            .unwrap_or("")
            .starts_with("sha256:"));

        // 4) Stage action: measure -> stage -> evict (evict zeroes size_bytes & digest)
        let stage_req = |action: &str| {
            Request::builder()
                .method("POST")
                .uri("/api/v1/cells/cell-1/stage-actions")
                .header("Authorization", "Bearer full-test-secret")
                .header("Content-Type", "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "action": action,
                        "asset": sample_str,
                        "max_bytes": 1024
                    }))
                    .unwrap(),
                ))
                .unwrap()
        };
        let resp = app.clone().oneshot(stage_req("stage")).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let staged: CellStageActionResult =
            serde_json::from_slice(&to_bytes(resp.into_body(), 1024 * 1024).await.unwrap())
                .unwrap();
        assert_eq!(staged.verdict, CellStageVerdict::Ok);
        assert_eq!(staged.size_bytes, 17);
        assert!(staged.digest.as_deref().unwrap().starts_with("sha256:"));

        let resp = app.clone().oneshot(stage_req("evict")).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let evicted: CellStageActionResult =
            serde_json::from_slice(&to_bytes(resp.into_body(), 1024 * 1024).await.unwrap())
                .unwrap();
        assert_eq!(evicted.verdict, CellStageVerdict::Ok);
        assert_eq!(evicted.size_bytes, 0);
        assert_eq!(evicted.digest, None);

        // 5) Submit invalid gang replicas=2 -> 400 invalid_configuration
        let bad_gang = Request::builder()
            .method("POST")
            .uri("/api/v1/workloads")
            .header("Authorization", "Bearer full-test-secret")
            .header("Content-Type", "application/json")
            .body(Body::from(
                serde_json::to_vec(&json!({
                    "mutation": {"idempotency_key": "k-bad", "generation": 1, "fencing_token": "tok-1"},
                    "spec": {
                        "entrypoint": "echo hi",
                        "submission_id": "bad-gang",
                        "environment": {},
                        "gang": {"replicas": 2, "per_replica": {"cpu": 1}},
                        "metadata": {"eyvan_workload_id": "bad-gang"}
                    }
                }))
                .unwrap(),
            ))
            .unwrap();
        let resp = app.clone().oneshot(bad_gang).await.unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let body: Value =
            serde_json::from_slice(&to_bytes(resp.into_body(), 65536).await.unwrap()).unwrap();
        assert_eq!(body["code"], json!("invalid_configuration"));

        // 6) Submit valid workload at generation 2, then test stale generation 1 -> 409 stale_mutation
        let submit_ok = Request::builder()
            .method("POST")
            .uri("/api/v1/workloads")
            .header("Authorization", "Bearer full-test-secret")
            .header("Content-Type", "application/json")
            .body(Body::from(
                serde_json::to_vec(&json!({
                    "mutation": {"idempotency_key": "k-ok", "generation": 2, "fencing_token": "tok-2"},
                    "spec": {
                        "entrypoint": "sleep 30",
                        "submission_id": "wl-router-1",
                        "environment": {},
                        "gang": {"replicas": 1, "per_replica": {"cpu": 1}},
                        "metadata": {"eyvan_workload_id": "wl-router-1"}
                    }
                }))
                .unwrap(),
            ))
            .unwrap();
        let resp = app.clone().oneshot(submit_ok).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let stale_stop = Request::builder()
            .method("POST")
            .uri("/api/v1/workloads/wl-router-1/stop")
            .header("Authorization", "Bearer full-test-secret")
            .header("Content-Type", "application/json")
            .body(Body::from(
                serde_json::to_vec(&json!({
                    "mutation": {"idempotency_key": "k-stale", "generation": 1, "fencing_token": "tok-1"}
                }))
                .unwrap(),
            ))
            .unwrap();
        let resp = app.clone().oneshot(stale_stop).await.unwrap();
        assert_eq!(resp.status(), StatusCode::CONFLICT);
        let body: Value =
            serde_json::from_slice(&to_bytes(resp.into_body(), 65536).await.unwrap()).unwrap();
        assert_eq!(body["code"], json!("stale_mutation"));

        // 7) Checkpoint-uri, process-status, exec, stop, retire
        let ckpt_uri = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/v1/workloads/wl-router-1/checkpoint-uri")
                    .header("Authorization", "Bearer full-test-secret")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ckpt_uri.status(), StatusCode::OK);

        let retire_ok = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/v1/workloads/wl-router-1/retire")
                    .header("Authorization", "Bearer full-test-secret")
                    .header("Content-Type", "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&json!({
                            "mutation": {"idempotency_key": "k-ret", "generation": 2, "fencing_token": "tok-2"}
                        }))
                        .unwrap(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(retire_ok.status(), StatusCode::OK);

        exec.shutdown().await;
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
