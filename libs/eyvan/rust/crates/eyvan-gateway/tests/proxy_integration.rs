// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! End-to-end Tokio/Axum integration tests for `eyvan-gateway`.

use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::Router;
use bytes::Bytes;
use futures_util::stream;
use serde_json::{json, Value};
use tokio::io::AsyncWriteExt;
use tokio::net::TcpListener;

use eyvan_gateway::proxy::build_router;
use eyvan_gateway::state::{
    sha256_hex, GatewayConfig, GatewaySnapshot, GatewayState, SnapshotDeployment, SnapshotReplica,
    SnapshotReplicaTelemetry, SnapshotRouterPolicy,
};
use eyvan_gateway::sync::ControlPlaneClient;

async fn spawn_axum(app: Router) -> (SocketAddr, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (addr, handle)
}

type CallLog = Arc<Mutex<Vec<(String, Option<String>)>>>;

#[derive(Clone, Default)]
struct MockUpstreamState {
    label: String,
    fail_status: Option<u16>,
    calls: CallLog,
}

async fn mock_openai_handler(
    State(st): State<MockUpstreamState>,
    uri: axum::http::Uri,
    headers: HeaderMap,
    body: Bytes,
) -> impl IntoResponse {
    let auth = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    st.calls
        .lock()
        .unwrap()
        .push((uri.path().to_string(), auth));

    if let Some(code) = st.fail_status {
        return (
            StatusCode::from_u16(code).unwrap(),
            axum::Json(json!({"error": "upstream failed"})),
        )
            .into_response();
    }

    let parsed: Value = serde_json::from_slice(&body).unwrap_or_else(|_| json!({}));
    if parsed.get("stream").and_then(Value::as_bool) == Some(true) {
        let label = st.label.clone();
        let chunks = vec![
            Ok::<Bytes, std::io::Error>(Bytes::from(format!(
                "data: {{\"choices\":[{{\"delta\":{{\"content\":\"hi-{label}\"}}}}]}}\n\n"
            ))),
            Ok(Bytes::from("data: [DONE]\n\n")),
        ];
        return (
            StatusCode::OK,
            [("content-type", "text/event-stream")],
            Body::from_stream(stream::iter(chunks)),
        )
            .into_response();
    }

    if uri.path() == "/v1/messages" {
        return (
            StatusCode::OK,
            axum::Json(json!({
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": format!("anthropic-{}", st.label)}],
                "x_api_key_seen": headers.get("x-api-key").and_then(|v| v.to_str().ok()),
                "anthropic_version_seen": headers.get("anthropic-version").and_then(|v| v.to_str().ok()),
            })),
        )
            .into_response();
    }

    if uri.path() == "/v1/messages/count_tokens" {
        return (StatusCode::OK, axum::Json(json!({"input_tokens": 42}))).into_response();
    }

    (
        StatusCode::OK,
        axum::Json(json!({
            "id": "cmpl_1",
            "replica": st.label,
            "path": uri.path(),
        })),
    )
        .into_response()
}

fn mock_upstream_router(st: MockUpstreamState) -> Router {
    Router::new()
        .route("/v1/chat/completions", post(mock_openai_handler))
        .route("/v1/completions", post(mock_openai_handler))
        .route("/v1/responses", post(mock_openai_handler))
        .route("/v1/messages", post(mock_openai_handler))
        .route("/v1/messages/count_tokens", post(mock_openai_handler))
        .with_state(st)
}

fn make_deployment(
    id: &str,
    slug: &str,
    key: &str,
    state: &str,
    desired: i64,
    replicas: Vec<SnapshotReplica>,
) -> SnapshotDeployment {
    SnapshotDeployment {
        id: id.to_string(),
        slug: slug.to_string(),
        name: slug.to_string(),
        org_id: "org-a".to_string(),
        project_id: "proj-a".to_string(),
        state: state.to_string(),
        desired_replicas: desired,
        revision: 1,
        created_at_epoch: Some(1_765_576_800),
        api_key_sha256: sha256_hex(key),
        upstream_api_key: key.to_string(),
        engine: "esurge".to_string(),
        model: "Qwen/Qwen3-8B".to_string(),
        served_model_name: Some("qwen3-8b".to_string()),
        effective_served_name: "qwen3-8b".to_string(),
        model_aliases: vec!["qwen-8b".to_string()],
        max_num_seqs: Some(16),
        cold_start_hold_timeout_s: 5,
        router_policy: SnapshotRouterPolicy::default(),
        replicas,
    }
}

#[tokio::test]
async fn all_12_inference_routes_sse_failover_and_metrics_work() {
    let up_a_state = MockUpstreamState {
        label: "rep-a".to_string(),
        fail_status: None,
        calls: Arc::new(Mutex::new(Vec::new())),
    };
    let up_b_state = MockUpstreamState {
        label: "rep-b".to_string(),
        fail_status: Some(503),
        calls: Arc::new(Mutex::new(Vec::new())),
    };
    let (addr_a, _ha) = spawn_axum(mock_upstream_router(up_a_state.clone())).await;
    let (addr_b, _hb) = spawn_axum(mock_upstream_router(up_b_state.clone())).await;

    let key = "eyv_inf_test_synthetic_key_0001";
    let gw_state = Arc::new(GatewayState::new(
        GatewayConfig {
            gateway_id: "gw-it".to_string(),
            allow_loopback_upstreams: true,
            wake_poll_interval: Duration::from_millis(20),
            snapshot_poll_interval: Duration::from_millis(50),
            activity_flush_interval: Duration::from_secs(15),
            max_body_bytes: 1024 * 1024,
        },
        None,
    ));

    // Give rep-b higher preference initially (idle, lower KV) so request tries rep-b (503) and fails over to rep-a!
    let dep = make_deployment(
        "inf_dep_1",
        "qwen3-8b",
        key,
        "active",
        2,
        vec![
            SnapshotReplica {
                replica_id: "rep-b".to_string(),
                state: "ready".to_string(),
                endpoint_url: Some(format!("http://{addr_b}")),
                cell_id: Some("cell-b".to_string()),
                pinned_cell_ip: Some("127.0.0.1".to_string()),
                telemetry: SnapshotReplicaTelemetry {
                    running_requests: 0,
                    waiting_requests: 0,
                    kv_cache_utilization: Some(0.05),
                    ttft_ms_ewma: Some(10.0),
                    max_generation_slots: Some(16),
                },
            },
            SnapshotReplica {
                replica_id: "rep-a".to_string(),
                state: "ready".to_string(),
                endpoint_url: Some(format!("http://{addr_a}")),
                cell_id: Some("cell-a".to_string()),
                pinned_cell_ip: Some("127.0.0.1".to_string()),
                telemetry: SnapshotReplicaTelemetry {
                    running_requests: 4,
                    waiting_requests: 0,
                    kv_cache_utilization: Some(0.50),
                    ttft_ms_ewma: Some(80.0),
                    max_generation_slots: Some(16),
                },
            },
        ],
    );
    gw_state.apply_snapshot(GatewaySnapshot {
        revision: 1,
        unchanged: false,
        generated_at: None,
        deployments: vec![dep],
    });

    let (gw_addr, _hgw) = spawn_axum(build_router(Arc::clone(&gw_state))).await;
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let base = format!("http://{gw_addr}");

    // Healthz
    let hz: Value = client
        .get(format!("{base}/healthz"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(hz["status"], "ok");
    assert_eq!(hz["revision"], 1);

    // Unauthenticated rejected with 401
    let unauth = client
        .get(format!("{base}/inference/v1/models"))
        .send()
        .await
        .unwrap();
    assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

    // Scoped wrong slug rejected with 403
    let wrong_scope = client
        .get(format!("{base}/inference/other-slug/v1/models"))
        .bearer_auth(key)
        .send()
        .await
        .unwrap();
    assert_eq!(wrong_scope.status(), StatusCode::FORBIDDEN);

    // Models unified & scoped
    for path in ["/inference/v1/models", "/inference/qwen3-8b/v1/models"] {
        let resp: Value = client
            .get(format!("{base}{path}"))
            .bearer_auth(key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(resp["object"], "list");
        let ids: Vec<&str> = resp["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["id"].as_str().unwrap())
            .collect();
        assert_eq!(ids, vec!["qwen3-8b", "qwen-8b"]);
    }

    // Wrong model rejected with 404
    let wrong_model = client
        .post(format!("{base}/inference/v1/chat/completions"))
        .bearer_auth(key)
        .json(&json!({"model": "unknown-model", "messages": []}))
        .send()
        .await
        .unwrap();
    assert_eq!(wrong_model.status(), StatusCode::NOT_FOUND);

    // SSE streaming fails over from rep-b (503) to rep-a and streams unbuffered without gzip!
    let long_prompt = "You are a distributed systems engineer. ".repeat(20);
    let sse_resp = client
        .post(format!("{base}/inference/v1/chat/completions"))
        .bearer_auth(key)
        .header("Accept-Encoding", "gzip")
        .json(&json!({
            "model": "qwen3-8b",
            "stream": true,
            "messages": [
                {"role": "system", "content": long_prompt},
                {"role": "user", "content": "Hello"}
            ]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(sse_resp.status(), StatusCode::OK);
    assert_eq!(
        sse_resp.headers().get("x-eyvan-replica-id").unwrap(),
        "rep-a"
    );
    assert_eq!(sse_resp.headers().get("x-accel-buffering").unwrap(), "no");
    assert!(sse_resp.headers().get("content-encoding").is_none());
    let sse_text = sse_resp.text().await.unwrap();
    assert!(sse_text.contains("hi-rep-a"));
    assert!(sse_text.contains("data: [DONE]"));

    // Test all remaining 9 POST routes (scoped + unified completions/responses/messages/count_tokens)
    let route_checks = [
        (
            "/inference/qwen3-8b/v1/chat/completions",
            "/v1/chat/completions",
        ),
        ("/inference/v1/completions", "/v1/completions"),
        ("/inference/qwen3-8b/v1/completions", "/v1/completions"),
        ("/inference/v1/responses", "/v1/responses"),
        ("/inference/qwen3-8b/v1/responses", "/v1/responses"),
    ];
    for (route, expected_upstream) in route_checks {
        let resp = client
            .post(format!("{base}{route}"))
            .bearer_auth(key)
            .json(&json!({"model": "qwen3-8b", "prompt": "hi"}))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "route {route} failed");
        let v: Value = resp.json().await.unwrap();
        assert_eq!(v["path"], expected_upstream);
    }

    // Anthropic routes with x-api-key + anthropic-version
    for route in ["/inference/v1/messages", "/inference/qwen3-8b/v1/messages"] {
        let resp = client
            .post(format!("{base}{route}"))
            .header("x-api-key", key)
            .header("anthropic-version", "2023-06-01")
            .json(&json!({"model": "qwen-8b", "messages": [{"role": "user", "content": "hi"}]}))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let v: Value = resp.json().await.unwrap();
        assert_eq!(v["type"], "message");
        assert_eq!(v["x_api_key_seen"], key);
        assert_eq!(v["anthropic_version_seen"], "2023-06-01");
    }

    for route in [
        "/inference/v1/messages/count_tokens",
        "/inference/qwen3-8b/v1/messages/count_tokens",
    ] {
        let resp = client
            .post(format!("{base}{route}"))
            .header("x-api-key", key)
            .json(&json!({"model": "qwen-8b", "messages": [{"role": "user", "content": "hi"}]}))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let v: Value = resp.json().await.unwrap();
        assert_eq!(v["input_tokens"], 42);
    }

    // Prometheus metrics verify failover + TTFT + 0 active streams after completion!
    let metrics_text = client
        .get(format!("{base}/metrics"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(metrics_text.contains("eyvan_gateway_active_streams 0"));
    assert!(metrics_text.contains("eyvan_gateway_failovers_total "));
    assert!(metrics_text.contains("eyvan_gateway_ttft_seconds_count "));
    assert_eq!(gw_state.tracked_inflight_replica_count(), 0);
}

#[tokio::test]
async fn pre_first_token_broken_sse_connection_fails_over_cleanly() {
    // Raw TCP server that sends 200 text/event-stream headers with chunked encoding, then immediately aborts before first chunk!
    let bad_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let bad_addr = bad_listener.local_addr().unwrap();
    let _bad_task = tokio::spawn(async move {
        while let Ok((mut sock, _)) = bad_listener.accept().await {
            tokio::spawn(async move {
                let mut buf = [0u8; 4096];
                let _ = tokio::io::AsyncReadExt::read(&mut sock, &mut buf).await;
                let _ = sock
                    .write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n",
                    )
                    .await;
                let _ = sock.flush().await;
                // Abrupt drop without sending any chunk or terminating 0\r\n\r\n -> invalid truncated chunked stream!
                drop(sock);
            });
        }
    });

    let good_state = MockUpstreamState {
        label: "good-rep".to_string(),
        fail_status: None,
        calls: Arc::new(Mutex::new(Vec::new())),
    };
    let (good_addr, _hgood) = spawn_axum(mock_upstream_router(good_state)).await;

    let key = "eyv_inf_test_synthetic_key_0002";
    let gw_state = Arc::new(GatewayState::new(
        GatewayConfig {
            gateway_id: "gw-failover".to_string(),
            allow_loopback_upstreams: true,
            wake_poll_interval: Duration::from_millis(20),
            snapshot_poll_interval: Duration::from_millis(50),
            activity_flush_interval: Duration::from_secs(15),
            max_body_bytes: 1024 * 1024,
        },
        None,
    ));

    let dep = make_deployment(
        "inf_dep_failover",
        "failover-slug",
        key,
        "active",
        2,
        vec![
            SnapshotReplica {
                replica_id: "bad-sse-rep".to_string(),
                state: "ready".to_string(),
                endpoint_url: Some(format!("http://{bad_addr}")),
                cell_id: None,
                pinned_cell_ip: Some("127.0.0.1".to_string()),
                telemetry: SnapshotReplicaTelemetry {
                    kv_cache_utilization: Some(0.05),
                    ..Default::default()
                },
            },
            SnapshotReplica {
                replica_id: "good-rep".to_string(),
                state: "ready".to_string(),
                endpoint_url: Some(format!("http://{good_addr}")),
                cell_id: None,
                pinned_cell_ip: Some("127.0.0.1".to_string()),
                telemetry: SnapshotReplicaTelemetry {
                    running_requests: 8,
                    kv_cache_utilization: Some(0.70),
                    ..Default::default()
                },
            },
        ],
    );
    gw_state.apply_snapshot(GatewaySnapshot {
        revision: 1,
        unchanged: false,
        generated_at: None,
        deployments: vec![dep],
    });

    let (gw_addr, _hgw) = spawn_axum(build_router(Arc::clone(&gw_state))).await;
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let resp = client
        .post(format!("http://{gw_addr}/inference/v1/chat/completions"))
        .bearer_auth(key)
        .json(&json!({"model": "qwen3-8b", "stream": true, "messages": [{"role": "user", "content": "hi"}]}))
        .send()
        .await
        .unwrap();

    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers().get("x-eyvan-replica-id").unwrap(),
        "good-rep"
    );
    let body = resp.text().await.unwrap();
    assert!(body.contains("hi-good-rep"));
    assert_eq!(gw_state.metrics.active_streams(), 0);
}

#[tokio::test]
async fn scale_from_zero_calls_wake_and_holds_until_ready() {
    let good_state = MockUpstreamState {
        label: "woken-rep".to_string(),
        fail_status: None,
        calls: Arc::new(Mutex::new(Vec::new())),
    };
    let (up_addr, _hup) = spawn_axum(mock_upstream_router(good_state)).await;

    let key = "eyv_inf_test_synthetic_key_0003";
    let woke = Arc::new(AtomicUsize::new(0));
    let woke_clone = Arc::clone(&woke);
    let up_addr_str = format!("http://{up_addr}");

    let cp_router = Router::new()
        .route(
            "/api/v1/internal/gateway/snapshot",
            get({
                let woke = Arc::clone(&woke);
                let up_addr_str = up_addr_str.clone();
                move || {
                    let woke = Arc::clone(&woke);
                    let up_addr_str = up_addr_str.clone();
                    async move {
                        let is_awake = woke.load(Ordering::SeqCst) > 0;
                        let dep = if is_awake {
                            make_deployment(
                                "inf_zero",
                                "zero-slug",
                                key,
                                "active",
                                1,
                                vec![SnapshotReplica {
                                    replica_id: "woken-rep".to_string(),
                                    state: "ready".to_string(),
                                    endpoint_url: Some(up_addr_str),
                                    cell_id: None,
                                    pinned_cell_ip: Some("127.0.0.1".to_string()),
                                    telemetry: SnapshotReplicaTelemetry::default(),
                                }],
                            )
                        } else {
                            make_deployment(
                                "inf_zero",
                                "zero-slug",
                                key,
                                "scaled_to_zero",
                                0,
                                vec![],
                            )
                        };
                        axum::Json(GatewaySnapshot {
                            revision: if is_awake { 2 } else { 1 },
                            unchanged: false,
                            generated_at: None,
                            deployments: vec![dep],
                        })
                    }
                }
            }),
        )
        .route(
            "/api/v1/internal/gateway/deployments/{id}/wake",
            post(
                move |axum::extract::Path(id): axum::extract::Path<String>| {
                    let woke = Arc::clone(&woke_clone);
                    async move {
                        woke.fetch_add(1, Ordering::SeqCst);
                        axum::Json(json!({
                            "deployment_id": id,
                            "state": "active",
                            "desired_replicas": 1,
                        }))
                    }
                },
            ),
        );

    let (cp_addr, _hcp) = spawn_axum(cp_router).await;
    let cp_client = ControlPlaneClient::new(
        format!("http://{cp_addr}"),
        "synthetic-internal-token".to_string(),
    )
    .unwrap();

    let gw_state = Arc::new(GatewayState::new(
        GatewayConfig {
            gateway_id: "gw-zero".to_string(),
            allow_loopback_upstreams: true,
            wake_poll_interval: Duration::from_millis(20),
            snapshot_poll_interval: Duration::from_millis(50),
            activity_flush_interval: Duration::from_secs(15),
            max_body_bytes: 1024 * 1024,
        },
        Some(cp_client),
    ));
    eyvan_gateway::sync::sync_snapshot_once(&gw_state)
        .await
        .unwrap();

    let (gw_addr, _hgw) = spawn_axum(build_router(Arc::clone(&gw_state))).await;
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let resp = client
        .post(format!("http://{gw_addr}/inference/v1/chat/completions"))
        .bearer_auth(key)
        .json(&json!({"model": "qwen3-8b", "messages": [{"role": "user", "content": "wake!"}]}))
        .send()
        .await
        .unwrap();

    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(woke.load(Ordering::SeqCst), 1);
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["replica"], "woken-rep");
}

#[tokio::test]
async fn oversized_non_streaming_upstream_response_is_rejected_with_502() {
    let huge_upstream = Router::new().route(
        "/v1/chat/completions",
        post(|| async move {
            let oversized = "x".repeat(8192);
            (StatusCode::OK, oversized)
        }),
    );
    let (up_addr, _hup) = spawn_axum(huge_upstream).await;

    let key = "eyv_inf_test_synthetic_key_0004";
    let gw_state = Arc::new(GatewayState::new(
        GatewayConfig {
            gateway_id: "gw-limit".to_string(),
            allow_loopback_upstreams: true,
            wake_poll_interval: Duration::from_millis(20),
            snapshot_poll_interval: Duration::from_millis(50),
            activity_flush_interval: Duration::from_secs(15),
            max_body_bytes: 2048,
        },
        None,
    ));
    let dep = make_deployment(
        "inf_limit",
        "limit-slug",
        key,
        "active",
        1,
        vec![SnapshotReplica {
            replica_id: "huge-rep".to_string(),
            state: "ready".to_string(),
            endpoint_url: Some(format!("http://{up_addr}")),
            cell_id: None,
            pinned_cell_ip: Some("127.0.0.1".to_string()),
            telemetry: SnapshotReplicaTelemetry::default(),
        }],
    );
    gw_state.apply_snapshot(GatewaySnapshot {
        revision: 1,
        unchanged: false,
        generated_at: None,
        deployments: vec![dep],
    });

    let (gw_addr, _hgw) = spawn_axum(build_router(Arc::clone(&gw_state))).await;
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let resp = client
        .post(format!("http://{gw_addr}/inference/v1/chat/completions"))
        .bearer_auth(key)
        .json(&json!({"model": "qwen3-8b", "messages": [{"role": "user", "content": "hi"}]}))
        .send()
        .await
        .unwrap();

    assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
    assert_eq!(gw_state.metrics.active_streams(), 0);
    assert_eq!(gw_state.tracked_inflight_replica_count(), 0);
}
