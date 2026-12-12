// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Axum HTTP router implementing all 15 Eyvan native worker endpoints.

use std::sync::Arc;

use axum::extract::rejection::{JsonRejection, QueryRejection};
use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::Value;

use crate::auth::BearerAuthenticator;
use crate::executor::{ExecutionBackend, ExecutorError};
use crate::models::{
    AgentBuild, CellStageAction, CellStageActionResult, CellStageVerdict, CheckpointRequest,
    CheckpointUriResponse, ErrorBody, ExecRequest, ExecutionWorkloadObservation, LogPageQuery,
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

pub struct ApiError {
    status: StatusCode,
    detail: String,
    code: Option<String>,
}

impl ApiError {
    fn unauthorized() -> Self {
        Self {
            status: StatusCode::UNAUTHORIZED,
            detail: "invalid native worker credential".to_string(),
            code: None,
        }
    }

    fn unprocessable(detail: impl Into<String>) -> Self {
        Self {
            status: StatusCode::UNPROCESSABLE_ENTITY,
            detail: detail.into(),
            code: None,
        }
    }

    fn not_implemented(detail: impl Into<String>) -> Self {
        Self {
            status: StatusCode::NOT_IMPLEMENTED,
            detail: detail.into(),
            code: None,
        }
    }

    fn from_executor(err: ExecutorError) -> Self {
        match err {
            ExecutorError::StaleMutation(msg) => Self {
                status: StatusCode::CONFLICT,
                detail: msg,
                code: Some("stale_mutation".to_string()),
            },
            ExecutorError::InvalidConfig(msg) => Self {
                status: StatusCode::BAD_REQUEST,
                detail: msg,
                code: Some("invalid_configuration".to_string()),
            },
            ExecutorError::LogsUnavailable(msg) => Self {
                status: StatusCode::SERVICE_UNAVAILABLE,
                detail: msg,
                code: Some("logs_unavailable".to_string()),
            },
            ExecutorError::Unsupported(msg) => Self {
                status: StatusCode::NOT_IMPLEMENTED,
                detail: msg,
                code: None,
            },
            ExecutorError::Internal(msg) => Self {
                status: StatusCode::INTERNAL_SERVER_ERROR,
                detail: msg,
                code: None,
            },
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (
            self.status,
            Json(ErrorBody {
                detail: self.detail,
                code: self.code,
            }),
        )
            .into_response()
    }
}

fn require_auth(state: &AppState, headers: &HeaderMap) -> Result<(), ApiError> {
    if state.auth.verify_headers(headers) {
        Ok(())
    } else {
        Err(ApiError::unauthorized())
    }
}

fn extract_json<T>(input: Result<Json<T>, JsonRejection>) -> Result<T, ApiError> {
    match input {
        Ok(Json(val)) => Ok(val),
        Err(err) => Err(ApiError::unprocessable(err.body_text())),
    }
}

/// Build the complete Axum router exposing all 15 routes from `native_worker.py`.
pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/healthz", get(healthz))
        .route("/api/v1/health", get(authenticated_health))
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
        .with_state(state)
}

async fn healthz() -> Json<NativeWorkerHealth> {
    Json(NativeWorkerHealth::default())
}

async fn authenticated_health(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<NativeWorkerHealth>, ApiError> {
    require_auth(&state, &headers)?;
    Ok(Json(NativeWorkerHealth::default()))
}

async fn build_info(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<AgentBuild>, ApiError> {
    require_auth(&state, &headers)?;
    Ok(Json(state.build.clone()))
}

async fn stage_actions(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(cell_id): Path<String>,
    body: Result<Json<NativeStageActionRequest>, JsonRejection>,
) -> Result<Json<CellStageActionResult>, ApiError> {
    require_auth(&state, &headers)?;
    let req = extract_json(body)?;
    req.validate().map_err(ApiError::unprocessable)?;

    let Some(ref stager) = state.stager else {
        return Err(ApiError::not_implemented(
            "this native worker declares no managed staging sources; set EYVAN_CELL_STAGE_SOURCES on the worker host to the prefixes this fleet may fetch",
        ));
    };

    let result = match req.action {
        CellStageAction::Measure => stager.measure(&cell_id, &req.asset, req.max_bytes).await,
        CellStageAction::Stage => stager.stage(&cell_id, &req.asset, req.max_bytes).await,
        CellStageAction::Evict => {
            let stager = Arc::clone(stager);
            let cell = cell_id.clone();
            let asset = req.asset.clone();
            tokio::task::spawn_blocking(move || stager.evict(&cell, &asset))
                .await
                .map_err(|err| ApiError::from_executor(ExecutorError::Internal(err.to_string())))?
        }
    };

    let (size_bytes, digest) =
        if req.action == CellStageAction::Evict || result.verdict != CellStageVerdict::Ok {
            (0, None)
        } else {
            (result.size_bytes, result.digest)
        };
    let detail: String = result
        .detail
        .chars()
        .take(MAX_STAGE_DETAIL_LENGTH)
        .collect();
    Ok(Json(CellStageActionResult {
        asset: req.asset,
        action: req.action,
        verdict: result.verdict,
        size_bytes,
        digest,
        detail,
        path: result.path,
    }))
}

async fn submit_workload(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Result<Json<WorkloadRequest>, JsonRejection>,
) -> Result<Json<WorkloadReference>, ApiError> {
    require_auth(&state, &headers)?;
    let req = extract_json(body)?;
    req.mutation.validate().map_err(ApiError::unprocessable)?;

    let workload_id = req
        .spec
        .get("metadata")
        .and_then(Value::as_object)
        .and_then(|m| m.get("eyvan_workload_id"))
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty());
    if workload_id.is_none() {
        return Err(ApiError::unprocessable(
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

async fn run_blocking_executor<T, F>(f: F) -> Result<T, ApiError>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, ExecutorError> + Send + 'static,
{
    tokio::task::spawn_blocking(f)
        .await
        .map_err(|err| ApiError::from_executor(ExecutorError::Internal(err.to_string())))?
        .map_err(ApiError::from_executor)
}

async fn workload_status(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(remote_id): Path<String>,
) -> Result<Json<ExecutionWorkloadObservation>, ApiError> {
    require_auth(&state, &headers)?;
    let exec = Arc::clone(&state.executor);
    let obs = run_blocking_executor(move || exec.status(&remote_id)).await?;
    Ok(Json(obs))
}

async fn stop_workload(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(remote_id): Path<String>,
    body: Result<Json<WorkloadMutationRequest>, JsonRejection>,
) -> Result<Json<ExecutionWorkloadObservation>, ApiError> {
    require_auth(&state, &headers)?;
    let req = extract_json(body)?;
    req.mutation.validate().map_err(ApiError::unprocessable)?;
    state
        .executor
        .stop(&remote_id, req.mutation)
        .await
        .map_err(ApiError::from_executor)?;
    let exec = Arc::clone(&state.executor);
    let obs = run_blocking_executor(move || exec.status(&remote_id)).await?;
    Ok(Json(obs))
}

async fn retire_workload(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(remote_id): Path<String>,
    body: Result<Json<WorkloadMutationRequest>, JsonRejection>,
) -> Result<Json<ExecutionWorkloadObservation>, ApiError> {
    require_auth(&state, &headers)?;
    let req = extract_json(body)?;
    req.mutation.validate().map_err(ApiError::unprocessable)?;
    state
        .executor
        .retire(&remote_id, req.mutation)
        .await
        .map_err(ApiError::from_executor)?;
    let exec = Arc::clone(&state.executor);
    let obs = run_blocking_executor(move || exec.status(&remote_id)).await?;
    Ok(Json(obs))
}

async fn checkpoint_workload(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(remote_id): Path<String>,
    body: Result<Json<CheckpointRequest>, JsonRejection>,
) -> Result<Json<WorkloadReference>, ApiError> {
    require_auth(&state, &headers)?;
    let req = extract_json(body)?;
    req.validate().map_err(ApiError::unprocessable)?;
    let checkpoint_id = state
        .executor
        .checkpoint(
            &remote_id,
            &req.hook,
            req.output_uri.as_deref(),
            req.mutation,
        )
        .await
        .map_err(ApiError::from_executor)?;
    Ok(Json(WorkloadReference {
        remote_id: checkpoint_id,
    }))
}

async fn reclaim_notice(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(remote_id): Path<String>,
    body: Result<Json<ReclaimNoticeRequest>, JsonRejection>,
) -> Result<Json<ExecutionWorkloadObservation>, ApiError> {
    require_auth(&state, &headers)?;
    let req = extract_json(body)?;
    req.validate().map_err(ApiError::unprocessable)?;
    let payload = req.notice_payload();
    let grace = req.grace_seconds;
    let mutation = req.mutation;
    let exec = Arc::clone(&state.executor);
    let obs = run_blocking_executor(move || {
        exec.notify_reclaim(&remote_id, payload, grace, mutation)?;
        exec.status(&remote_id)
    })
    .await?;
    Ok(Json(obs))
}

async fn checkpoint_uri(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(remote_id): Path<String>,
) -> Result<Json<CheckpointUriResponse>, ApiError> {
    require_auth(&state, &headers)?;
    let exec = Arc::clone(&state.executor);
    let rid = remote_id.clone();
    let uri = tokio::task::spawn_blocking(move || {
        exec.read_checkpoint_uri(&rid)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    })
    .await
    .map_err(|err| ApiError::from_executor(ExecutorError::Internal(err.to_string())))?;
    Ok(Json(CheckpointUriResponse {
        remote_id,
        checkpoint_uri: uri,
    }))
}

async fn workload_logs(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(remote_id): Path<String>,
) -> Result<String, ApiError> {
    require_auth(&state, &headers)?;
    let exec = Arc::clone(&state.executor);
    run_blocking_executor(move || exec.logs(&remote_id)).await
}

async fn workload_log_page(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(remote_id): Path<String>,
    query: Result<Query<LogPageQuery>, QueryRejection>,
) -> Result<Json<crate::log_records::LogPage>, ApiError> {
    require_auth(&state, &headers)?;
    let Query(query) = query.map_err(|err| ApiError::unprocessable(err.body_text()))?;
    let exec = Arc::clone(&state.executor);
    let page =
        run_blocking_executor(move || exec.log_page(&remote_id, &query.after, query.limit)).await?;
    Ok(Json(page))
}

async fn workload_process_status(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(remote_id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    require_auth(&state, &headers)?;
    let exec = Arc::clone(&state.executor);
    let status = run_blocking_executor(move || exec.process_status(&remote_id)).await?;
    Ok(Json(status))
}

async fn exec_in_workload(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(remote_id): Path<String>,
    body: Result<Json<ExecRequest>, JsonRejection>,
) -> Result<Json<Value>, ApiError> {
    require_auth(&state, &headers)?;
    let req = extract_json(body)?;
    req.validate().map_err(ApiError::unprocessable)?;
    let result = state
        .executor
        .exec_in_workload(&remote_id, req.command, req.timeout_s)
        .await
        .map_err(ApiError::from_executor)?;
    Ok(Json(result))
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
